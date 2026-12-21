# Implementation Tasks: Cascade-3 Q-Tiled FlashAttention-2 Prefill (Br=4/8)

## Code (fork working tree — kingdonb/Strata only, never upstream)

- [x] Branch from the fork's main. In `engine/src/cascade3/gpu/c3_gpu_engine.cu`, replace
      `c3_gpu_attn_prefill_kernel` with `c3_gpu_attn_prefill_tiled_kernel<kQTile>` (grid
      `(kNKVHeads, ceil(n_tokens/kQTile))`; per-warp `q/m/l/a` arrays for Br rows with
      `#pragma unroll` row loops; 16-token KV tile loaded once per CTA; per-row clamped KV
      range `[0, pos+t_base+r+1)` — no -inf masking; tail rows with `t_base+r >= n_tokens`
      inert). Explicitly instantiate kQTile = 4 and 8.
- [x] Update the launcher `c3_gpu_launch_attn_prefill` (grid math + shipped
      `kC3GpuAttnPrefillBr` constant; signature unchanged), move it out of the anonymous
      namespace and declare it in `c3_gpu_engine.hpp` (precedent: `c3_gpu_run_sample_kernels`).
      Refresh the .cu/.hpp comments to the new shape.
- [x] Add `c3_gpu_attn_prefill_cuda_test.cu` (frozen verbatim copy of the pre-change kernel as
      the reference; cases pos {0, 63, 256, 4096, 16384} × n_tokens {1, 4, 5, 7, 8, 128, 511,
      512}; splitmix-filled BF16 cache + FP32 Q; assert max abs diff ≤ 1e-4, print the max;
      skip cleanly with no card) and register it in `gpu/CMakeLists.txt` in the CUDA block.

## Local validation (this sandbox — no card reachable from containers)

- [ ] Build + run the CPU suites: `cmake -S engine/src/cascade3 -B build-c3`, build, `ctest`;
      same for `engine/src/cascade3/gpu` (lru test; CUDA side skipped without a toolkit).
- [x] `python3 tools/check_no_ggml.py --sources` → 0 problems (74 files carry provenance
      wording, 0 problems, with the new/edited gpu files in the tree).
- [~] `python3 tools/check` (the whole check, not just the changed folder).
- [~] CUDA compile (two parts):
  - [x] one-off `nvcc -Xptxas=-v` compile of `c3_gpu_engine.cu` in the pinned CUDA 13.0.2
        devel container (sm_120 and sm_80) — REG/STACK/LOCAL recorded below, all clean.
  - [ ] the full image build: `docker build -f engine/src/cascade3/docker/Dockerfile -t
        strata-cascade3:latest engine/src/cascade3` (compiles the whole tree for sm_120).

  Progress note (2026-12-21): the cascade3 CPU ctest passes 10/11 in this sandbox;
  `c3_cpu_moe_pool_test` hits its fixed `TIMEOUT 300` at 300.1 s — a sandbox-speed
  characteristic, not a regression: the test's sources (`c3_cpu_moe_pool_test.cpp`,
  `c3_cpu_moe_pool.hpp`) are untouched by this diff, so its binary is identical to main's.
  ptxas (CUDA 13.0.2): sm_120 — Br=4: 64 regs, Br=8: 96 regs; sm_80 — Br=4: 80 regs,
  Br=8: 128 regs; all four: 0 bytes stack frame, 0 spill stores, 0 spill loads, 8 KiB smem.

## On chudmax (RTX 5060 Ti 16 GB — docker GPU passthrough is blocked in the sandbox)

- [ ] Build + run the gpu ctest on the card: the new parity test must pass (max abs diff
      ≤ 1e-4, 0.0 expected) and the existing `c3_gpu_sample_cuda_test` must stay green.
- [ ] Same-day before/after benchmarks: 512-token chunk prefill ms + tok/s at ~1K, 8K, 16K
      (doc protocol adds 64K/120K); drift slope vs the 2026-12-21 baseline (+40 ms/1K); decode
      tok/s and short-context chunk time unchanged within noise; note run-to-run variance.
- [ ] Apply the Br decision rule: ship Br=4 unless Br=8 is spill-free AND faster on chudmax;
      record both instantiations' ptxas numbers either way.

## Docs + PR

- [ ] Update `docs/CASCADE3.md` (optimization list item for this kernel) with the measured
      chudmax numbers — no claim without a measurement.
- [ ] Fill `.github/pull_request_template.md` verbatim and in order (Problem and result,
      Related discussion, Scope and cleanroom, Approach, Validation with Passed/Failed/Not run
      kept separate and compile checks separate from card runs, Quality and parity
      (`n/a — kernel shape/schedule change, per-token math unchanged` if it truly doesn't
      apply), Limits). Title: `[Engine] Cascade-3: Q-tiled FlashAttention-2 prefill (Br=4/8)
      to stop long-context drift`. Keep it Draft until the chudmax parity + benchmarks are
      recorded.
- [ ] Propose the PR to the kingdonb/Strata fork (base: fork main). Never Niko1221/Strata.
