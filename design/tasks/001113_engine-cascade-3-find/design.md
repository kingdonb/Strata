# Design: Cascade-3: find why chunked prefill does not repeat run to run, and where it departs from decode

## What exists today (read, do not rebuild)

- **The measurement** (PR #169, branch `feature/001112-cascade-3-path-parity`): `--path-parity`
  in `c3_main.cpp` (`run_path_parity_gpu`, ~L4643) runs a token file twice from a reset slot —
  pass A token-by-token via the decode path's host-logits tail
  (`c3_gpu_bridge_decode_step_sample` + `c3_gpu_bridge_host_logits`), pass B through
  `C3GpuEngine::prefill_chunk_rows` (`gpu/c3_gpu_engine.cu` ~L4361: the chunked trunk, then a
  per-position decode-shaped lm_head tail) — and compares rows host-side with the pure
  arithmetic in `c3_path_parity.hpp` (pinned by `c3_path_parity_test.cpp`). It prints flips,
  gaps, max/mean abs; it does not dump rows or per-block state.
- **The block walks.** `prefill_chunk` (~L3817) gathers the chunk's embeddings into
  `d_x_chunk_`, then runs all 52 blocks over the whole chunk, switching on `BlockKind`
  (MAMBA2 / ATTENTION / MOE), with a residual add over the chunk after every block (~L4304)
  and the last row moving into `d_x_` for the tail. `decode_step_impl_` is the per-token twin
  writing `d_x_`. MoE on the prefill path: gate GEMM → routing top-k on GPU → **one readback
  of the ids** (~L3962) → the host buckets the chunk's (token, k) slots by expert gid →
  resident experts run on the GPU, cold/low-count ones ride the CPU pool (the prefill-side
  hybrid, PR #149; knob `STRATA_CPU_PREFILL_MAX_TOKENS`) → combine sums each token's six rows
  **in selection order** (`c3_gpu_moe_combine_kernel` — deterministic).
- **The state that survives a slot reset.** `reset_slot_` clears conv/SSM/KV state but NOT the
  expert slot pool's LRU residency or the per-expert promotion counters
  (`kC3CpuMissPromoteThreshold = 4`: a non-resident expert runs on the CPU pool for three
  consecutive misses, then promotes to the GPU H2D overlap road on the fourth). The CPU pool
  itself claims bitwise-identical outputs across thread counts and epochs
  (`c3_cpu_moe_pool.hpp` header contract; `c3_cpu_moe_pool_test.cpp` holds it).
- **The knobs** the suspect experiments need, all already present: `--vram-experts-mb N`
  (CLI, VRAM expert pool budget), `STRATA_CPU_EXPERTS` (`0` = pool off, `N` = fixed thread
  count), `STRATA_C3_CUDA_GRAPHS=0` (decode graphs opt-out; the graphs PR's own check showed
  bitwise parity vs the direct road), `STRATA_CPU_PREFILL_MAX_TOKENS` (prefill hybrid group
  size).
- **Known non-suspects from the static read** (to be confirmed by R4, not assumed): the trunk
  has exactly 3 `atomicAdd` sites, all in the on-card sampler, none in the block walks; the
  routing ids come back to the host before any bucketing.

## Investigation shape

Part A is a funnel: cheap repro (R1, R2) → block bisect (R3) → five one-experiment suspects
(R4), where each step's result picks the next probe. Part B reuses the same capture for the
prefill-vs-decode table (R5). The capture is the only new engine code.

## Design decisions

### D1 — per-block residual capture: a null-gated member, armed only by parity paths

New in `gpu/c3_gpu_engine.hpp`:

```cpp
struct C3BlockCapture {          // armed by the parity paths only; null in serving
    float* host_rows;            // [cap_blocks][cap_rows][d_model], caller-owned
    int*   route_ids;            // [cap_moe_blocks][cap_rows][kTopK] or nullptr
    int cap_blocks, cap_rows, captured_blocks;   // captured_blocks = how far it filled
};
C3BlockCapture* block_capture_ = nullptr;        // engine member, never set by serving
```

After each block's residual add, `prefill_chunk` and `decode_step_impl_` check the member
(`if (block_capture_) ...`) and `cudaMemcpyAsync` D2H: the whole chunk's rows
(`d_x_chunk_`, n×d_model) on the prefill walk, the one row (`d_x_`) per token on the decode
walk; at each MoE block's existing readback the top-k ids join the capture when armed. The
branch is null in every serving call — no behavior change, an unmeasurable cost — and the
capture is stream-ordered on the caller's stream like every other readback. The decode walk's
capture runs with `STRATA_C3_CUDA_GRAPHS=0`: the graphs bake the dense segments, and an armed
copy inside a captured segment would be illegal; graphs-off is documented bitwise-identical.
Rejected alternative: duplicating the decode walk in the parity tool to avoid touching
`decode_step_impl_` — a second walk is a drift risk and more lines than one null-gated branch.

Sizes (prose-02-short, 64 ids, d_model 2688): blocks capture = 53 blocks × 64 rows × 2688 ×
4 B ≈ 36.5 MB per pass; logits rows = 64 × 131072 × 4 B ≈ 33.6 MB per pass; route ids ≈ 23 ×
64 × 6 × 4 B ≈ 35 KB. All fit in host RAM / `.scratch/` comfortably.

### D2 — CLI: extend `--path-parity` with three parity-only knobs (c3_main.cpp)

- `--parity-dump-dir DIR` — write the pass rows as raw float32 binaries with a 64-byte header
  (magic, kind, rows, d_model, vocab): `rows_decode.bin`, `rows_prefill.bin`,
  `rows_prefill2.bin`, `blocks_decode.bin`, `blocks_prefill.bin`, `blocks_prefill2.bin`,
  `routes.bin` (the two prefill passes' routing ids, tagged per pass). Dump implies the block
  capture where a blocks file is named.
- `--parity-prefill-twice` — run pass B twice from the same `reset_slot` (R2), dumping both.
- `--parity-blocks` — arm the per-block capture (defaults on when `--parity-dump-dir` is set
  with `blocks_*` names; kept explicit for the B run without row dumps).

Validation mirrors the newest mode: each knob dies unless `--path-parity` is set; the mode
stays GPU-only, bf16-only, one slot, one file. Dispatch order per invocation becomes:
pass A (decode, capture) → `reset_slot` → pass B (prefill, capture) → [`reset_slot` → pass
B again when `--parity-prefill-twice`] → report unchanged → dumps flushed + sha256 printed.

### D3 — capture is memcpy-only; the comparison arithmetic is Python

No new C++ arithmetic: capture copies, dumps write bytes. The analysis lives in a committed
`tools/cascade3_block_compare.py` (~120 lines, stdlib + the repo's dump-header convention):

- two `rows_*.bin` → per-run sha256, the first differing position, per-position max-abs at
  that position;
- two `blocks_*.bin` (or blocks vs blocks across passes) → the per-block table (max, mean abs
  over all captured rows), the first block past a threshold, the block with the largest
  per-block mean, and the first block whose output differs at all;
- `routes.bin` across two passes → the first MoE block whose routing ids differ, else "ids
  identical in all 23 MoE blocks".

Pinned by `tools/test_cascade3_block_compare.py` (pytest, synthetic buffers: exact-repro →
zero table; a known single-element delta → right first-block/first-position; a routes flip →
right block reported). If implementation drifts any arithmetic into C++, that piece gets a
CPU ctest beside `c3_path_parity_test.cpp` instead (R7).

### D4 — the five suspects as five one-experiment probes (R4)

| id | suspect | experiment | reading |
| --- | --- | --- | --- |
| S1 | CPU-miss pool thread order | rerun the R1 protocol with `STRATA_CPU_EXPERTS=1`, then with `--vram-experts-mb` sized so nothing spills (pool never activates — the load line confirms) | drift gone in both ⇒ pool ordering implicated; gone only when nothing spills ⇒ the split itself; unchanged ⇒ ruled out |
| S2 | eviction / promotion order | the R2 in-process double run + per-MoE-block hit/miss and promotion counters printed when the capture is armed; compare the two passes' splits | pass 2 differs while pass 1's own dumps repeat within the pass ⇒ state that survives `reset_slot` (residency/promotion) is the carrier |
| S3 | cuBLAS algorithms | read the R2/R3 bisect: the algo pick is fixed per handle+shape, so an in-process double run that is exact rules per-process algo choice out as the run-to-run carrier; if the first-differing block is a dense GEMM block, one extra probe (same chunk, same process, twice) pins it | recorded with the bisect's evidence, not assumed |
| S4 | scratch reads past the written chunk | the R3 first-differing block on the 64-id file vs a padded run (256/512 ids, chunk still one) + a static audit of every launch in the differing block for grids bound to `max_chunk_`/fixed sizes instead of `n_tokens` | a block that only drifts on short chunks ⇒ ruled in; a named kernel line ⇒ the ≤20-line fix bar applies |
| S5 | atomics / scatter-adds in grouping | static audit (3 atomicAdd sites, all sampler-side; combine sums in selection order) + `routes.bin` equality across passes | ids equal + block output differs ⇒ grouping is deterministic, the expert compute or scratch is the carrier; ids differ ⇒ the routing top-k kernel is implicated |

The bisect (R3) runs before the suspects: it names the block, so S1–S5 are read against the
block's kind instead of shotgunning all five blindly.

### D5 — run protocol on the sandbox Ada

Same recipe as PR #169's (see its design.md for the worked commands): Docker build inside
`nvidia/cuda:13.0.2-devel-ubuntu24.04` (`-DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`,
plus a `sm_120` compile-only pass), binary + `libcudart/cublas/cublasLt.so.13*` +
`libstdc++.so.6*` staged into `.scratch/cudalibs/`, executed on the host via
`LD_LIBRARY_PATH=$PWD/.scratch/cudalibs timeout 120 ...` (`--gpus all` fails under rootless
Docker). Pack: the `kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata`
`cascade3-q4g32-bf16trunk.c3q` from `.scratch/` (sha256-checked against the value the earlier
tasks recorded). Shared-GPU rule: `nvidia-smi` first, wait-and-recheck (5 min, up to 6×) if
foreign memory is held, never kill what we did not start. Every run's stdout and dump hashes
land in `.scratch/find-notes.md` as they happen (turns are short).

### D6 — the docs edit

`docs/CASCADE3.md`, "Prefill path vs decode path": append after the existing run-to-run
paragraph (a) the R3 first-differing block + kind, (b) a five-row suspect-outcome table (ruled
in / ruled out / not tested + command), (c) the 52-row R5 table (block, kind, max abs, mean
abs), (d) the cause paragraph stated exactly as strongly as the evidence supports — "not
found; these five ruled out" is an acceptable outcome written plainly — and (e) the not-run
list kept explicit. Existing measured tables stay untouched.

### D7 — the ≤20-line fix bar (conditional)

Only two shapes are plausibly obviously-right: a kernel reading scratch past the written
chunk (S4 names the line), or a missing sync before a capture/read. If one shows itself: fix
it in the same PR, re-run the R1 protocol to exactness (5/5 identical dumps), rerun the
affected ctest, and say in the PR which Done-when lines the fix retires. Anything else —
including any change to the hybrid split policy, the LRU, or the routing kernel — is a named
follow-up ticket; this PR reports only. `metal/` untouched regardless.

### D8 — scope and size

| piece | est. lines |
| --- | --- |
| `C3BlockCapture` + null-gated hooks in the two walks + bridge glue | ~90 |
| `c3_main.cpp`: 3 args, validation, dumps, sha256 lines | ~150 |
| `tools/cascade3_block_compare.py` + pytest | ~180 |
| `docs/CASCADE3.md` | ~70 |
| **total** | **~490** |

Under the 600-line bar with margin. No `.ids` files change; no serving-path file changes
beyond the two null-gated checks.

## Validation plan (what the PR body lists)

- `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja` + build + ctest
  (all green, count reported; the new pytest runs via `python3 -m pytest
  tools/test_cascade3_block_compare.py -q`).
- `python3 tools/check_no_ggml.py --sources` → 0 problems.
- Docker CUDA compile sm_89 + sm_120 compile-only pass.
- 1-shot GPU: the R1/R2/R3/R5 protocol on the Ada with the real pack — those runs are the
  ticket's output.
- Not run: RTX 5060 Ti (`chudmax`), sm_120 on hardware, Metal build, full `tools/check`
  (skipped per the sandbox policy).

## Notes for the implementing agent (things the research established)

- The decode path reproduced exactly in all 7 prior reruns; the prefill drift appeared on
  prose-02 twice in one build, while chat-02 matched within builds but moved across builds —
  the carrier is neither purely per-process nor purely per-binary. The R2 in-process double
  run is the sharpest discriminator; run it early.
- The pool's bitwise-identical-across-threads contract is unit-tested (`c3_cpu_moe_pool_test.cpp`)
  — do not re-litigate the pool's arithmetic; test its *activation pattern* (S1/S2) instead.
- The promotion counter (`kC3CpuMissPromoteThreshold = 4`) and the LRU are engine-level, not
  slot-level: pass B of a `--path-parity` run starts over the residency pass A left behind.
  That is part of the measured symptom's shape, not a bug in the measurement.
- `prose-02-short.ids` is 64 ids (first 64 of `prose-02.ids`), whitespace-separated, BOS
  first; the serving chunk on the Ada is 512, so the short file is a deliberately
  short-chunk-in-big-scratch run (S4's shape) and the full file is one 263-token chunk.
- The parity run's report (flips/gaps) must print unchanged in this ticket — the dumps are
  additive; keep `c3_path_parity.hpp` untouched (its arithmetic is already pinned).
- The dump header convention follows `c3_logits_dump.hpp`'s (fixed-size header, sha256 of the
  token file where applicable); reuse its sha256 helper rather than adding one.
