# Design: GQA-Folded Attention — One K/V Read per KV-Head Group

## Where attention runs today

One shared helper serves three callers — `push_qsa_attention`
(`metal/src/engine/q36_metal.cpp:374`, the `02d7aeec` pattern: shared, not mirrored): the decode step
(`forward_token`), the chunk path (`forward_prompt_chunk`, which now threads `sk_force` and the MTP
verify window's state overrides), and the MTP draft block's rows (`push_mtp_block_row`, against the
draft block's own KV cache `s.mtp_kc`/`s.mtp_vc` — T4's `--mtp N`).

- n_pos <= 8,192 (`SK_TG_CAP`): one `k_attn` dispatch per query row — grid (H), 128 threads,
  scores in dynamic threadgroup memory (`d.tg_mem = n_pos * 4`), one-pass structure:
  per-thread scores over cells p = tid (mod 128) -> global max (per-thread max, simd_max,
  4-simdgroup tree) -> exp + per-thread partial sums reduced by `block_sum` (128 threads,
  4 simdgroups) -> P·V: each thread owns output dims i = tid (mod 128), walking p ascending -> 
  `out = (acc * inv_sum) * sigm(gate)`.
- n_pos > 8,192, or `STRATA_Q36M_ATTN_SK=1`: `k_attn_sk_part` (grid (n_chunk, H), 256 threads,
  one partial per (query row, 256-cell chunk) into `sk_pacc`/`sk_pm`/`sk_pl`) + `k_attn_sk_merge`
  (grid (H), folds the chunks online-softmax style, `out = num / den * sigm(gate)`).

Geometry (runtime, from the GGUF via `read_geometry`; cross-checked against the upstream config):
H = 16, HKV = 2, so HG = H/HKV = 8 query heads per KV head; D = 256; 10 QSA layers;
`kvh = h / HG`. KV traffic per attention layer per token is 2 (K+V) x H x n_pos x D floats — every
query head of a group re-reads the same cells. Folded, it is 2 x HKV x n_pos x D plus a score-scratch
round trip (HG x n_pos, ~256x smaller than the KV term): ~1/7.7 of today at depth (8x on the KV term).

## New kernels (`metal/kernels/q36.metal`)

### Path A — the `k_attn` range (n_pos <= 8,192)

A folded kernel cannot keep k_attn's "all scores in threadgroup memory" structure: HG x n_pos
scores (8 x 8,192 floats = 256 KB) is past the 32 KB threadgroup ceiling. The fold splits k_attn's
one pass into two dispatches over one score scratch of HG x ctx floats + HG floats of per-head max
(allocated knob-gated at startup next to the split-K scratch, so `cx.allocated()` counts it in the
working-set refusal; reused per row — dispatch barriers separate rows):

1. `k_attn_gqa_part` — grid (HKV), 128 threads, per KV head kvh:
   - Cooperatively stage the group's HG q rows in dynamic threadgroup memory (HG x D floats).
   - Thread tid handles cells p = tid (mod 128): read the K row once, compute the HG dot products
     (i ascending 0..D-1, one fp chain per (head, cell)), scores to scratch.
   - Per-head max with k_attn's tree (any tree gives the same value — max is exact); mx[h] to scratch.
2. `k_attn_gqa_merge` — grid (HKV), 128 threads, per kvh:
   - Thread tid walks p = tid (mod 128): e = exp(score - mx) written back to scratch; per-thread
     partial sums in the same order, reduced by the same `block_sum` tree (fp addition order is
     load-bearing — see the contract).
   - P·V: for each output dim i = tid (mod 128) and each h, one accumulator chain walking p
     ascending; each loaded V element shared across the group's HG chains. Stage e in per-tile
     threadgroup buffers (HG x SK_CELLS floats) so the chains read threadgroup, not device.
   - `out[h][i] = (acc * (1/sum)) * sigm(gate[h][i])` — k_attn's exact final expression (a reciprocal
     multiply, NOT the split-K merge's `num/den` division).

Occupancy note: grid (HKV) = 2 threadgroups on this model. Variants that preserve the contract are
allowed where they help: split the output dims across more threadgroups (each (h, i) chain stays in
one thread; each dim's V cells still read once per kvh), and/or compute the max in the merge kernel
from the score scratch (order-free) to keep the part kernel position-parallel. Every variant must
pass the gate-2 ladder.

### Path B — the split-K range (n_pos > 8,192, or `STRATA_Q36M_ATTN_SK=1`)

`k_attn_sk_part_gqa` — grid (n_chunk, HKV), 256 threads. The threadgroup (chunk c, kvh) covers the
group's HG rows (row = row0 + g.y*HG + h_local; contiguous inside the row block, so the row
arithmetic and the `q`/`att` indexing are unchanged). Per cell j: read the K row once, HG dots in
the part kernel's exact chain (i ascending 0..SK_HD-1). Per head h: the same `sk_max`/`sk_sum` trees
over the chunk's 256 scores; the P·V partial per (h, dim j) walks the chunk's cells ascending, each
V element loaded once and shared across the HG chains. Partials go to the same
`sk_pacc`/`sk_pm`/`sk_pl` slots as today ((row - row0) * n_chunk + c), so **`k_attn_sk_merge` runs
unchanged** and sees bit-identical partials.

Threadgroup staging: qs (HG x SK_HD) + scores (HG x SK_CELLS) = HG x 512 x 4 B — 16 KB at HG=8.
Path A's staging (HG x D qs; HG x SK_CELLS e-tiles) fits the same bound.

## The bit-parity contract

Per query head h, the folded path must produce the same floats as the path it replaces:

| quantity  | contract |
|-----------|----------|
| score     | sum over i ascending 0..D-1 of q[h][i]*k[kvh][p][i], one fp chain (same FMA contraction), then *scale. q may come from threadgroup staging — same values. |
| mx        | max over p — exact, any reduction tree. |
| e         | exp(score - mx), same operands, computed once per (h, p). |
| sum       | per-thread partials over p = tid (mod 128) ascending, then the same reduction tree the path uses (path A: 128-thread `block_sum`; path B: per-chunk 256-thread `sk_sum`, then the unchanged merge's weighted fold). |
| P·V       | one fp chain per (h, i), p ascending 0..n_pos-1; the e and v operands may be staged/shared, the chain may not be split or tiled across threads (that re-rounds). |
| out       | path A: `(acc * (1/sum)) * sigm(gate)`; path B: whatever the unchanged merge does. |

FLOPs stay exact: no score recompute, no exp recompute — the only new traffic is the score-scratch
write/read. Q staged in threadgroup, e written back to the score scratch in the sum phase and read
from staged tiles in the P·V phase.

## Engagement, guards, plumbing

- `const bool gqa = env_flag("STRATA_Q36M_ATTN_GQA")` beside the SK knob
  (`q36_metal.cpp:1629`); threaded alongside `sk_force` into `forward_token` (the 4 call sites),
  `forward_prompt_chunk` (a parameter since T4 — it already threads `sk_force`), and the MTP helpers
  (`push_mtp_block_row`, `mtp_draft`, `mtp_verify`, `mtp_commit` — the MTP draft rows and the
  verify window's `(mtp_d + 1)`-row chunk pass are ordinary `push_qsa_attention` callers, so the
  fold reaches them through the same parameter). The selection lives inside `push_qsa_attention`:
  fold on -> path A pair replaces `k_attn`, `k_attn_sk_part_gqa` replaces `k_attn_sk_part`
  (merge common).
- Startup guards, knob-gated, printed like the `head_dim 256` refusals: HG < 2 (the fold is a
  no-op); HG x (D + SK_CELLS) x 4 B + slack vs the documented 32,768 B `maxThreadgroupMemoryLength`
  (no accessor in `mtl_rt.h` — hardcode with a comment). HG=8 needs 16 KB. Refuse, don't fall back.
- Pipeline creation unconditional (the SK pattern) so the compile test covers the new MSL.
- Scratch: HG x ctx floats of scores + HG floats of max, allocated beside the split-K scratch.

## Known gotchas (from this codebase's history)

- **Reduction-slot reuse race**: `sk_max`/`sk_sum` end with a barrier BEFORE the `sh[0]` read;
  back-to-back calls can race the next call's `sh[sgid]` write against the previous read (the
  `block_sum` round-20 race shape, fixed only in `block_sum`). The current part kernel calls each
  once; the folded part kernel calls them HG times back-to-back — give each head its own slots
  (`threadgroup float sh[HG][8]`, ~64 B) or interpose a barrier. Do NOT modify `sk_max`/`sk_sum`
  themselves: the unfolded kernels must stay byte-identical. (The same latent shape exists in the
  current part kernel's sk_max->sk_sum pair; out of scope here.)
- **Dispatch count**: path A doubles the per-row dispatches (2 vs 1). At 512-token chunks that is
  ~512 extra small dispatches per chunk — noise next to the 22-40 s chunk cost, but worth a look in
  the decode profile (10 extra dispatches per token).
- **Default path byte-identity**: knob off -> no new dispatches, no scratch, only dead
  pipeline-creation and guard branches. The ladder proves it (gate 5).
- MSL program-scope constants are `enum`, not `constexpr`.

## Out of scope

Default flips (the fold, `--prefill` — T3 measured and declined the latter); the CUDA engine's same
redundancy (`src/qwen35/q36_engine.cu`, a later ticket); FP16 KV (T5); MTP behavior changes (T4 is
merged — this task only threads the flag through its helpers, exactly as `sk_force` already is);
the QSA indexer (not implemented on Metal — attention is dense over all cells there).

## Implementation notes (from the implementation pass)

- **Validation without Metal**: this sandbox has no macOS/Metal, so gates 1-4 cannot run here.
  What WAS verified: a host-side bit-parity simulation, `gqa_parity_sim.cpp` in this task folder
  (build: `g++ -O2 -o gqa_parity_sim gqa_parity_sim.cpp && ./gqa_parity_sim`). It transcribes both
  the reference kernels (k_attn, k_attn_sk_part + the shared merge) and the folded kernels loop
  for loop, sharing only the reduction primitives, and compares every float bit-for-bit:
  **ALL BIT-IDENTICAL** at 17 shapes (path A at n_pos 1..8192 including the 127/128/129 and
  8191/8192 boundaries; path B partials + merged outputs at decode and chunk-row offsets,
  n_chunk up to 33 / pos 8192). Remaining M2-only risks: the MSL compile itself (gate 1), FMA
  contraction equivalence (same expression shapes + safe math make this a formality), barrier
  placement (reviewed against the block_sum/sk_max race history).
- **The simulation caught a real bug before it could fail gate 2**: the first path-A scratch
  layout had no KV-head dimension — both kvh threadgroups wrote the same `[head-local][cell]`
  rows (n_pos=1 masks it: exp(s-s)=1 makes the output score-independent). Fixed to
  `[head][cell]` indexed by the GLOBAL head (scratch = H x ctx floats); the merge reads
  `scr + h * n_pos`. Lesson: per-group scratch layouts need the group dimension spelled out even
  when each dispatch "owns" one group — the dispatch grid holds all groups at once.
- **Threading deviation from the approved design** (recorded, deliberate): instead of threading a
  `gqa` parameter alongside `sk_force` (~15 signature edits), `push_qsa_attention` reads
  `env_flag("STRATA_Q36M_ATTN_GQA")` at the point of use — the established `STRATA_Q36M_TRACE`
  pattern (env_flag at line 158, precedent at lines 464/916). Every caller (decode, chunk rows,
  MTP draft rows, verify window) gets the fold with zero threading to miss; run() reads the same
  env once for the guard and the scratch allocation. Signatures unchanged; the SK knob's threading
  is untouched.
- **Merge-kernel max variant taken** (allowed by the design): path A's merge finds each head's max
  from the score scratch (exact, any tree) instead of the part kernel writing it — one less scratch
  buffer, and the part kernel stays position-parallel with no per-thread HG arrays.
- **Path B structure**: per-head sections that are k_attn_sk_part's body with hh-offset indexing;
  per-head sh slots (`shs + hh*8`) plus an interposed barrier between sk_max and sk_sum (the
  unfolded kernel's back-to-back pair has the documented latent same-sh race — the folded kernel
  closes it; the unfolded kernels are untouched). The K row and V cells are re-walked per head but
  hit L1 (1 KB row / 1 KB column per thread, back-to-back walks) — device/L2 traffic is 1x per
  (kvh, chunk), which is the fold's point.
- **Threadgroup budgets (measured by construction)**: path A part = HG*D*4 B (8 KB at HG=8);
  path A merge = n_pos*4 B — exactly k_attn's score budget (proven at 32,768 B by SK_TG_CAP);
  path B = HG*(SK_HD+8+SK_CELLS)*4 = 2,080*HG B -> HG <= 15 at the 32 KB ceiling. The startup
  guard prints both numbers and refuses.
- **Sim harness gotcha worth remembering**: the sim's deep shapes need q/gate sized for
  (row0 + H) rows (row = t*H + h grows with pos0) — undersized buffers read OOB heap and both
  sides "pass" or fail nondeterministically; and the merge's nc = ceil(npos/SK_CELLS) must match
  the dispatched n_chunk or the merge reads past the partials (the engine keeps these consistent
  per row by construction).

## Wrap-up state and follow-up ticket caveats (2026-10-19, updated after the live deep-decode finding)

M2 gates reported by the user's run (Gemini driving): compile test green; forced-fold ladder 10/10;
SK+GQA and MTP+GQA cross-checks 10/10; `q36_chunk_parity` 38/38. The LIVE deep-context test then found
the first merge-kernel revision collapsing deep decode to 2.7-3.2 tok/s (vs the 8 tok/s no-fold
baseline at pos ~4,100): the (HKV)-grid merge looped the heads inside one threadgroup - bit-identical
output (the sim was right about parity) but the per-head V re-walks streamed the whole n_pos x D
slice through a too-small L1 once per head (V traffic UNFOLDED) on 2 threadgroups / 256 threads.
FIXED on the branch: the head loop hoisted into the grid - merge grid (HKV, HG) = 16 threadgroups
with k_attn's own per-head body; the score pass position-tiled (HKV, ceil(n_pos/128)). Every chain's
arithmetic unchanged (host sim re-proven, 3 seeds x 2 gain variants). The deep-decode/read deltas of
the FIXED pair are the pending M2 measurement (§8's commands).

The user's post-merge direction: prefill speed is the showcase target; T5 (FP16 KV + sampling
profile) is deferred; Gemini scoped four tickets. Vetting notes for whoever picks them up:

1. **Ticket "fix deep decode" (Gemini's #1) was the merge-kernel bug - fixed on this branch** (see
   above), not a separate ticket. What REMAINS as the follow-up experiment: the V-SHARED merge
   variant - one thread owning one output dim's HG chains p-outer (`v` loaded once per (p, dim),
   8 chains updated per load; per-tile e staging HG x TILE in threadgroup memory): V traffic 1x
   (vs v2's per-head-once) BUT occupancy is capped at HKV x D = 512 threads by the parity contract
   (a chain per (h, i) must stay in one thread, p-ascending; splitting the p range across
   threadgroups re-rounds the chain tail). The depth regime looks latency-bound (the no-fold
   baseline's effective KV bandwidth is ~2 GB/s, not 100), so in-flight-load count decides:
   512 threads x 8-chain ILP ~ 2,048 threads x 2-chain ILP - plausible win, MEASURE IT behind the
   knob before flipping anything. Grid shape: (HKV, D / dims-per-thread) dim-tiles; p cannot tile.
2. **Draft-vocab subset head for MTP (Gemini's #2): legit, no dependencies.** Matches the CUDA
   engine's STRATA_Q36_DRAFT_VOCAB and T4's verdict. Parity-safe by construction: drafts only
   PROPOSE; the verify window's main-model argmax still decides, so the kept text is unchanged.
   The full-vocab draft head GEMV reads ~2.5 GB per draft row at this vocab - that is the whole
   MTP problem on a 100 GB/s bus; a 4-8K subset is ~40-80 MB.
3. **FP16 KV cache (Gemini's #3 = deferred T5): legit, no hard dependencies, but sequence it AFTER
   the deep-decode fix is measured** - it multiplies whatever the attention fix achieves (~2x on
   the same KV-read term at depth, plus the cache-memory halving). NOT bit-parity (fp16 storage
   rounds the cached values): opt-in with the documented text difference, per the roadmap's T5
   scope. The fp32 unpack happens in the attention kernels' dot loops - the fold's scratch scores
   stay fp32.
4. **Associative scan + tiled GEMM (Gemini's #4): legit as the prefill lever, do it LAST and with
   relaxed-gate expectations.** Both reorder fp arithmetic (the scan reassociates the recurrence's
   composition; MMA has its own K-dim order) - the structural 10/10 contract cannot hold; the gate
   story is opt-in knob + EMPIRICAL 10/10 twice + documented tolerance + an explicit fallback if
   empirical identity fails (T2's history shows ULP reordering CAN flip greedy tokens). The
   1,500-3,000 tok/s projection is the doc's Section 4 estimate, not a measurement - scope the
   ticket around the measured delta, whatever it is. Depends on the deep-decode fix being measured
   first (the read's depth term must be honestly attributed before the GDN term is optimized).
   Note the GDN scan is position-INDEPENDENT work: it fixes the flat per-chunk cost, the fold
   (K side) fixes the position-growing term - both needed for the full prefill win.

Order: deep-decode fix (done, measure next) -> draft-vocab (independent, safe win) -> scan+GEMM
(the big prefill lift) -> FP16 KV (the multiplier). The chunk-ladder-with-fold check and the
16K bench from the runbook are the immediate M2 items for THIS branch.

## Notes for the implementer

- Tooling: `tools/qwen35/q36_solo_gate.py` (greedy tokens of the 10 parity prompts -> json),
  `q36_cmp_gate.py` (compare two jsons, exit 1 on mismatch), `q36_chunk_parity` (38-stage
  bit-identity harness). The 4K ladder is the oracle; verify against the same-day base json, not a
  stored one.
- Depth benchmark (gate 4): `tools/qwen35/q36_prefill_bench.py` (landed with T3) is the tool — it
  appends `--prefill` itself, generates deterministic seeded ids per (size, round) so the prefix
  matcher never hides a read, discards the cold warm-up, and records TTFT, prompt tok/s AND decode
  tok/s per row into JSON with the date. Two runs, same build, same day, env knob off then on:
  `--args "--native $Q36_MODEL --ctx 16384" --sizes 2048,4098 --chunks 0,512 --rounds 3 --gen 128` —
  the TTFT/prompt tok/s medians are the read delta (the ~243 s baseline at 4,098), the decode tok/s
  median is the decode-at-depth delta (pos ~4,100-4,226, the 8 tok/s baseline); the 2K cell shows
  the depth trend cheaply and mirrors T3's table shape. The env knob propagates
  through the tool to the engine (inherited environment); the tool's own >=5x flip verdict is not
  this gate's — read the raw rows. `bench/results/<date>-m2-q36-gqa/` for the two JSONs.
- The `--prefill` default flip was measured and NOT taken (T3, merged): the chunk path reads
  1.24-1.51x the token-by-token rate, the gain shrinking with depth as the KV re-read grows; the
  flip scaffold sits at `default_prefill_chunk = 0` behind a measured >=5x gate. The fold's numbers
  feed that question later — if the fold makes the chunked read much faster at depth, the flip
  case changes; that decision stays out of this task.
- MTP (T4, merged) is opt-in and off by default; the fold reaches its draft rows and verify windows
  through the shared helper automatically. Cheap cross-check: `--mtp 2` with and without the fold
  -> 10/10 (same argument as the SK cross-check: the folded kernels reproduce the unfolded rows'
  floats exactly).
- Cheap extra check: `STRATA_Q36M_ATTN_SK=1` with and without the fold should be 10/10 identical
  (the folded part reproduces the part kernel's partials exactly).
- Files this task touches: `metal/kernels/q36.metal`, `metal/src/engine/q36_metal.cpp`,
  `metal/tests/q36_compile_test.cpp`, `docs/QWEN36_METAL.md`,
  `docs/QWEN36_METAL_ROADMAP.md` (T6 State line). The doc's GQA section lands as §8, mirroring
  §6 (split-K + chunk prefill + the T3 bench table) and §7 (MTP): what it is, the knob, the
  guards, the gates with commands, the measured numbers with hardware + date. No shared headers ->
  the CUDA/HIP/SYCL builds are untouched; say so in the PR description (the contributing rule).
