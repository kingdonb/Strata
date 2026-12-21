# Requirements: Cascade-3 GPU Decode — Fused Dual RMSNorm and Batched Multi-Expert Q4G32

## Problem

One Cascade-3 decode token enqueues ~650+ tiny CUDA kernel launches
(`engine/src/cascade3/gpu/c3_gpu_engine.cu`, `decode_step_impl_`), and at ~3.9-5.4 µs of
launch overhead each (measured in task 001084) most of a token's time is launch latency,
not math:

- **Staging, per block (all 52 + final norm):** a single-output RMSNorm launch
  (`c3_gpu_rmsnorm_kernel`, 1 block / 256 threads), then a separate `f32_to_bf16` launch
  over the same 2688 floats (53 sites: 23 Mamba + 23 MoE + 6 attention + 1 final norm),
  then a separate grid-stride `residual_add` (52 sites). The bf16 converter re-reads
  `d_x_norm_` that the RMSNorm just wrote — one extra full read + write roundtrip and two
  extra launches per block.
- **Routed MoE experts, per block (23 blocks):** up to 6 resident experts × 3 launches
  each (Q4G32 up GEMV → `c3_moe_cuda_squ_relu` → Q4G32 down GEMV), each launch re-reading
  `d_x_norm_` / `d_moe_h_` separately — up to 414 launches per token, plus the shared
  expert's `squ_relu` + `f32_to_bf16` pair (2 × 23).

## User Stories

1. As a user running Cascade-3 on an NVIDIA GPU, I want a decode token's norm/residual
   staging and routed-expert math issued in far fewer kernel launches, so tokens decode
   faster without any change to model outputs.
2. As a maintainer, I want every fused/batched kernel to be the previous kernels' math
   transcription (same expressions, same reduction order), so results stay in the same
   parity class and a greedy-token spot check can gate the change.
3. As a maintainer, I want zero extra VRAM and no new allocations, so the memory plan
   (`c3_memory_plan.hpp`) and the release VRAM numbers stay valid.

## Scope

- New fused kernels + decode-loop rewiring in `engine/src/cascade3/gpu/c3_gpu_engine.cu`
  (decode path only) and a batched multi-expert Q4G32 GEMV in
  `engine/src/cascade3/quant/c3_q4g32_cuda.cuh`.
- Per the agreed design: (1) a dual-output RMSNorm (FP32 + BF16 in one pass) with the
  previous block's residual add fused in; (2) fused `squ_relu` + `f32_to_bf16` for the
  shared expert (and the BF16 routed-expert branch, same two-line shape); (3) a batched
  up/down Q4G32 GEMV pair that runs all resident hits in 2 launches with `squ_relu` fused
  into the up pass, into the existing dead `d_moe_h_chunk_` scratch.

## Non-Goals

- No prefill (`prefill_chunk_impl_`) changes: its kernels, launchers and tail stay
  byte-for-byte. The old single-output `c3_gpu_rmsnorm_kernel`, `residual_add_kernel` and
  `f32_to_bf16` utilities remain (prefill uses them).
- No changes to mixer internals (Mamba-2 conv/SSM/dt, attention split/reduce, gate/sigmoid/
  route/combine), the CPU-miss pool, the LRU, buffer sizes, or any API/bridge signature.
- No CPU reference changes (`c3_q4g32.hpp` stays the format spec), no new dependencies,
  no CUDA graphs (a possible follow-up, not agreed here).

## Acceptance Criteria

1. **Parity (the gate):** on chudmax, an old-vs-new same-weights greedy spot check
   (ad-hoc harness, task-001084 pattern) produces identical greedy tokens; the in-repo
   chunked-vs-sequential GPU parity (`c3_main.cpp`, `debug_read_hidden`) still agrees.
2. **Launch counts drop** (verified by code inspection plus one `nsys`/trace run recorded
   in the PR): per all-hits MoE block the routed path enqueues 2 Q4G32 launches instead of
   up to 18; per block the norm/residual staging drops from 3 kernels to 1; the shared
   expert's relu+bf16 pair drops from 2 launches to 1.
3. **Exact math preserved:** every fused/batched kernel is the previous expression sequence
   (same fmaf order, same warp-shuffle fold order, `relu2` applied to the identical stored
   value, BF16 via the same `__float2bfloat16` round-to-nearest-even); combine rows keep
   their original `k` order (the batched down pass writes `d_moe_obuf_ + row_idx[k] * d_model`).
4. **Zero extra VRAM:** no new `alloc_dev_` calls; the batched hit activations alias
   `d_moe_h_chunk_` (`max_chunk_ × 6 × 1856` floats, always allocated, dead during decode).
5. **CPU suites green:** the Cascade-3 ctest suites (config, e2e, quant, gpu, pool,
   miss-policy — plus the new batched-kernel CUDA test if kept, which skips itself without
   a card) pass.
6. **Cleanroom:** `python tools/check_no_ggml.py --sources` reports 0 problems; the CUDA
   Docker build (`engine/src/cascade3/docker/Dockerfile`, sm_120) compiles with 0 warnings.
7. **PR:** to kingdonb/Strata only, title starts `[Engine]`, body fills
   `.github/pull_request_template.md` verbatim; unmeasured speedups are labeled as
   unconfirmed static analysis.

## Open Questions

1. Shallow expert pool (`lru_.capacity() < kTopK`): keep that degraded fallback path
   per-expert unchanged (my default — smallest diff, rare config), or batch its hits too?
2. New CUDA unit test `c3_gpu_moe_batch_cuda_test.cu` (batched vs single-expert GEMV,
   bitwise, skip-without-a-card like the sibling CUDA tests): include it, or rely on the
   one GPU parity run? (Recommend include — it is the cheapest bitwise gate for the
   refactor of the lane math into a shared inline helper.)
3. The prefill tail reuses `c3_gpu_launch_rmsnorm` + `f32_to_bf16`
   (`c3_gpu_engine.cu:2552-2553`): leave untouched (decode-only, my default), or adopt the
   dual kernel there too as a 1-line follow-up?
4. Is `nsys` available on chudmax for the before/after launch-count evidence, or should the
   count come from a quick env-gated counter or trace-free reasoning in the PR?
