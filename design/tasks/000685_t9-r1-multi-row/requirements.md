# Requirements: Multi-Row Split-K Attention Blocks for Chunk Prefill

## Background

On the chunk path (`forward_prompt_chunk`), attention runs row by row: `push_qsa_attention`
(`metal/src/engine/q36_metal.cpp:480`) loops the decode path's per-row dispatch sequence once per
chunk row per layer. In the split-K range (n_pos > 8,192 cells, or `STRATA_Q36M_ATTN_SK=1`) that is
**two dispatches per token row per QSA layer** (`k_attn_sk_part` + `k_attn_sk_merge`) — at a
512-token chunk ~10,240 attention dispatches per chunk on this model's 10 QSA layers. This is the
dispatch storm the review's §13 lists as T9's fallback rung: *multi-row blocks through the existing
row-blocked SK pair — dispatches ÷ B at the same envelope class, no new kernel family* — a
lower-risk first step on the way to T9's full 2D fused FlashAttention.

The kernels already support it: `k_attn_sk_part` takes a `row0` base and derives each threadgroup's
own token/head (`row = row0 + g.y`, `t = row / H`), and the harness's stage 13
(`metal/tests/q36_chunk_parity.cpp:1177`) already runs row blocks of 16 rows (4 tokens at the test's
H=4) against the per-token form, bit-identical on Metal. What has never run: blocks of B *tokens*
per dispatch at n_chunk > 1, pos0 > 0, and the GQA-folded part kernel multi-row.

This ticket also folds in **T13's dispatch-count instrumentation** (roadmap `docs/QWEN36_METAL_ROADMAP.md`
T13): a counter at the single command-encoder choke point, one stderr line per chunk, per bucket —
its before/after counts are this ticket's mechanism evidence, replacing the static ~20,480/chunk
estimate (review §11 scoreboard, labeled unverified).

Working agreement (2026-10-20 rev. 2): development and sandbox verification here; Metal compiles and
runtime gates run on the owner's M2, interactively — the implementer says so in the ticket chat and
stops whenever the next step needs the M2.

## User Stories

1. **As an operator reading long prompts on Apple Silicon**, I want the chunk path's split-K
   attention to dispatch B token rows per part/merge pair instead of one, so the per-chunk dispatch
   count (and the per-dispatch barrier count inside each layer graph) drops ~B× with the same
   kernels and the same per-row arithmetic.
2. **As a maintainer**, I want this behind an opt-in knob read once per process (the
   `STRATA_Q36M_SYNC_EVERY` / `q36_gdn_wy` pattern) so the MTP verify window never mixes paths, with
   bit-identity as the parity target — the SK pair's per-row accumulation order is unchanged by
   blocking, so no rel-bound envelope is needed in this rung (that contract belongs to the fused
   T9 follow-up).
3. **As a maintainer reviewing the T9/T10 evidence**, I want measured dispatch counts per chunk,
   per bucket (attention / GEMV family / other), printed at the single encode choke point, so the
   static ~20,480 estimate is replaced by numbers and T9/T10 cite before/after counts.

## Acceptance Criteria

Gates prefixed **S** are verified in this sandbox; gates prefixed **M** are owner-run on the M2
(the interactive points — the implementer stops and hands over the exact commands).

1. **[S] Full non-Metal build** green — the change touches only `metal/` sources plus nothing
   shared; the standard Linux build proves no shared-header breakage.
2. **[S] Host-sim bit-identity**: a host simulation (`sk_rows_parity_sim.cpp` in this task folder,
   the `gqa_parity_sim.cpp` method) transcribes the SK pair (unfolded + folded part kernel, both
   blocking forms) loop for loop, shares only the reduction primitives, and reports ALL
   BIT-IDENTICAL for every (pos0, nt, B, variant) shape in the design's shape list — including
   n_chunk > 1, blocks straddling 256-cell chunk boundaries, a partial tail block, the cap-straddle
   run (rows below the 8,192 cap stay per-row while the block forms above it), and the B=1 arm
   matching today's dispatch records exactly.
3. **[S] Knob-off is a no-op**: with the knob unset, the emitted dispatch sequence, scratch and
   pipelines are unchanged (the sim's B=1 record-equality arm + code review; no new dispatches, no
   new allocations on the default path).
4. **[M] Compile**: `q36_compile_test` green (pipeline set unchanged; the folded part kernel's edit
   recompiles).
5. **[M] Chunk parity**: `q36_chunk_parity` all-OK including the new multi-row stage(s) —
   multi-token blocks (n_chunk > 1, pos0 > 0, partial tails; unfolded and folded part kernels)
   memcmp-equal to the per-token form.
6. **[M] Ladder A (the core)**: forced SK with `STRATA_Q36M_ATTN_ROWS=16` vs forced SK without it —
   10/10 token-identical on the 10 parity prompts at `--ctx 4096` with **`--prefill 512` in the args**
   (without it the prompt read is token-by-token, every push is rows=1, and the blocked path is
   never exercised — the comparison degenerates to a knob-presence check)
   (`tools/qwen35/q36_solo_gate.py` + `q36_cmp_gate.py`), run twice.
7. **[M] Ladder B (composition)**: `STRATA_Q36M_ATTN_SK=1 STRATA_Q36M_ATTN_GQA=1` with and without
   the rows knob — 10/10 token-identical, same `--prefill 512` requirement as ladder A.
8. **[M] Default byte-identity**: knob unset — the base json matches the pre-change build's 10/10.
9. **[M] Dispatch counts (the mechanism evidence)**: with `STRATA_Q36M_DISPATCH_LOG=1`,
   `--prefill 512`, SK forced: one chunk's line before (B=1) vs after (B=16) — the attn bucket
   drops ~B×, the gemv/other buckets unchanged; counts recorded in the ticket chat and then in
   `docs/QWEN36_METAL.md`.
10. **[M] The hypothesis's short before/after**: one size (the 2,048-token cell of
    `tools/qwen35/q36_prefill_bench.py`), SK forced, rows off vs on, 2–3 rounds, recorded in the
    ticket chat. This is the working agreement's "short before/after validation of its own
    hypothesis" — not a benchmark matrix, and its result does not gate the ticket either way
    (the falsifiability clause, review §12.1, is exactly what this rung runs).
11. **[M] Cap-straddle cross-check in production shape** — preferred: one ~8.3k-token prompt at
    `--ctx 16384`, `--prefill 512`, no SK force, rows off vs on, token-identical (also captures the
    dispatch counter in production shape, where SK auto-engages). Acceptable fallback when a long
    prompt is awkward with the existing fixture: the same check under forced SK on a shorter
    prompt — with the noted limitation that the straddle's runtime branch (k_attn rows interleaved
    with SK blocks inside one real chunk) is then covered by the host sim only.

## Non-Goals

- No 2D fused FlashAttention and no multi-row form for the `k_attn` range (n_pos ≤ 8,192 without
  the SK force): k_attn has no row0 mechanism and its all-scores-in-threadgroup structure cannot
  take a B-row block without becoming a different kernel — that is T9's fused follow-up.
- No default flips (the rows knob, `STRATA_Q36M_ATTN_SK`, `--prefill`).
- No benchmark publication, no hours-class ablation matrices (Benchmark Day card owns those).
- No CUDA/HIP engine changes (`src/qwen35/q36_engine.cu` has the same redundancy; Metal-only here,
  no shared headers touched).
- No dispatch counter inside `run_graph_seg` (the SSD-streaming variant) — the M2 measurement
  config does not stream; adding it there later is a 3-line follow-up if a streaming config ever
  needs the counts.

## Open Questions

None — all four resolved in review (Gemini-3.8-Flash, 2026-10-20; owner concurs):

1. **Fold composition: COMPOSE.** The `k_attn_sk_part_gqa` edit is 3 lines of index arithmetic;
   `Dispatch::grid[3]` defaults `{1,1,1}` so `grid[2] = 1` is fully backward compatible; AC 2 (sim)
   and AC 7 (ladder B) enforce bit-identity on the composition before anything touches a production
   path.
2. **Stderr line: GATED** behind `STRATA_Q36M_DISPATCH_LOG=1` (the read-once `STRATA_Q36M_SYNC_EVERY`
   pattern). Production stderr stays clean (JSON-RPC stdio framing, runner logs); test scripts
   export the flag when collecting evidence.
3. **Knob name: `STRATA_Q36M_ATTN_ROWS`** — fits the `STRATA_Q36M_ATTN_*` family; the startup guard
   prints both numbers (B and the `SK_ROWS_MAX / H` max) so token rows and query rows are never
   confused.
4. **Ladder 11: forced-SK fallback approved**, with the coverage caveat recorded in AC 11: under
   the fallback, the straddle's runtime branch is sim-tested only; the long-prompt run stays
   preferred because it costs minutes and closes that residual.

Two calibrations recorded from the same review (no decision changes): the GQA fold alone cuts KV
*traffic* ~8x (H/HKV = 8) — the 16x figure is fold **+ `--kv-f16`** on KV bytes (review §11); and
the dispatch/barrier collapse is the *hypothesized* term, not a promised speedup — the review's
falsifiability clause (§12.1) is exactly what this rung's short before/after tests, and its result
does not gate the ticket.
