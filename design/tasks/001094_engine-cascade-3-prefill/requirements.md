# Requirements: Prefill-Side Hybrid CPU-Miss MoE for Low-Count Cold Experts

## Background

PR #143 wired the AVX2 `C3CpuMoePool` into `decode_step()` only, cutting miss-heavy decode
H2D PCIe traffic by 66–70% (+34.7% decode on the RTX 4000 SFF Ada). The chunked prefill path
(`C3GpuEngine::prefill_chunk()`) still streams every off-card activated expert.

Measured on `chudmax` (RTX 5060 Ti 16 GB, PCIe Gen3 x8): every 512-token `prefill_chunk()`
activates almost all 128 experts/layer and streams ~1,069 uncached experts × 5.35 MiB ≈
5.72 GiB over PCIe (~1.1 s/chunk). Within a chunk, ~40–60 cold off-card experts receive only
1–3 tokens each: ~1.0 ms of PCIe streaming per 5.35 MiB expert to execute a 1–3 token matmul.

## User Stories

1. As an engine operator serving long prompts on a 16 GB card, I want low-count cold prefill
   experts computed on the CPU pool while the GPU streams and computes heavy ones and the
   resident hits, so my prefill chunk time drops.
2. As a benchmark owner, I want an env switch that turns the behavior off entirely, so I can
   run exact A/B parity and before/after benchmarks.
3. As a developer, I want the decode CPU-miss path and the pool's barrier machinery untouched,
   so the +34.7% decode win and the PR #145 deadlock fix are not put at risk.

## Requirements

- **R1 — Cold-group split.** In `prefill_chunk()`'s grouped MoE loop, when the decode CPU-miss
  mode is active (`cpu_miss_active_`) and the new threshold is > 0, partition each MoE layer's
  cold (non-resident, non-admitted) groups by token count:
  - heavy (count > T): unchanged — stream via the existing `h2d_stream_` ping-pong + cuBLAS
    BF16 GEMM (high arithmetic intensity);
  - light (1 ≤ count ≤ T): never streamed, never admitted — computed on `C3CpuMoePool` from
    the pinned `h_expert_store_` while the GPU runs resident hits, heavy misses, and the
    shared expert.
- **R2 — No cache disturbance.** Light experts must never evict a hot VRAM resident, take an
  LRU slot, or touch the decode promote counters (`miss_count_`). Prefill routing behavior
  (which experts land where) is byte-for-byte the same as today.
- **R3 — Staging and upload.** Light slots' pre-norm rows are staged host-side as **FP32** (the
  same `d_x_norm_chunk_` rows a GPU GEMV would read) via one small gather + one D2H per layer;
  each light slot's `[d_model]` FP32 output is uploaded into its perm row of
  `d_moe_obuf_chunk_` before `c3_gpu_launch_moe_combine_batch()`. The routing-weight multiply
  stays with the combine, like every GPU row's.
- **R4 — Pool multi-token support.** `C3CpuMoePool` accepts one job per (token, expert) pair
  with a per-job activation row, using the existing `start_async`/`wait` and the existing
  two-pass barrier unchanged. The decode call site keeps compiling and behaving unchanged.
- **R5 — Env knob.** `STRATA_CPU_PREFILL_MAX_TOKENS`: unset → 2; `0` → disabled (exact
  pre-change parity); 1–8 → the threshold T; anything else → 2. The prefill path is only
  active when the decode CPU-miss mode is active (`STRATA_CPU_EXPERTS` != 0, Q4G32 experts,
  pool deeper than top-k).
- **R6 — Zero extra VRAM when dormant.** No new allocation unless the mode is active. When
  active, staging is bounded by `min(max_chunk × top_k, n_experts × T)` rows (~2.75 MB per
  buffer at the default T=2, 512-token chunks) — no unbounded growth, no overflow path.
- **R7 — Observability.** Light groups increment `perf_.expert_misses` (per group) and
  `perf_.cpu_expert_runs` (per slot) and never `perf_.h2d_bytes`. The startup log's cpu-miss
  line mentions the prefill threshold when active.

## Acceptance Criteria

- **A1** Standalone CMake + CTest for `engine/src/cascade3` passes 100%, including new pool
  tests (per-job x rows, mixed shared/per-job dispatches) and new policy tests (env parse
  matrix); `c3_cpu_moe_pool_test` passes 10× back-to-back under `timeout 30`.
- **A2** `python3 tools/check_no_ggml.py --sources` reports 0 problems.
- **A3** CUDA 13.0.2 Docker compile (`sm_89` and `sm_120`) with `-Wall -Wextra` is clean.
- **A4** ONE GPU parity run on the RTX 4000 SFF Ada: `strata-cascade3 --prefill-parity` A/B
  with `STRATA_CPU_PREFILL_MAX_TOKENS=0` vs `2` (small `--vram-experts-mb` to force misses):
  greedy continuation identical between the two settings, printed hidden/logit comparisons
  within the standing tolerance, and perf counters showing `cpu_expert_runs > 0` with lower
  `h2d_bytes` under knob 2.
- **A5** With the knob unset, `decode_step_impl_` behaves exactly as before (no decode-side
  behavior change; the only shared-code edit is a defaulted job member the decode path never
  sets).

## Open Questions

- The ~19.5 GB Cascade-3 `.c3q` pack is not present in this sandbox right now (the earlier
  `--prefill-parity 16` runs used one). Should the implementer re-download the pack here for
  the one-shot A/B parity run, or will you run A4 on `chudmax` and record the numbers (PR
  stays Draft until then, per CONTRIBUTING)?
- Confirm the intended semantics when a cold group's count is exactly T (light) vs T+1
  (heavy) — the design assumes light = `count <= T`, matching "1–3 token experts" with
  T default 2. Any reason you want the default at 3 instead?
