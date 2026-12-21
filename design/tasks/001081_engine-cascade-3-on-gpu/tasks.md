# Implementation Tasks: Cascade-3 On-GPU Sampled Decode (4-Byte D2H)

## Host sampler refactor

- [ ] `gpu/c3_gpu_sampling.hpp`: extract `c3_gpu_sample_token_u(logits, n, p, double u, prob, order)` (the existing body with the draw removed); `c3_gpu_sample_token` keeps its greedy early-return BEFORE the draw, then draws once and calls the core. No behavior change for CPU/GPU callers.
- [ ] `gpu/c3_gpu_sampling_test.cpp`: add wrapper/core equivalence (same seed → same token and same post-state), one-draw-per-sampled-step RNG progression, greedy consumes no draw, and the core never touches the RNG.

## GPU engine (`gpu/c3_gpu_engine.{hpp,cu}`)

- [ ] Add `C3GpuSampleCand`, `C3GpuSampleState`, `kC3SampleMaxCand = 1024`, `kC3SampleLogitCutoff = -14.0f`, `kC3SampleBlocks = 128` (hpp, under `__CUDACC__`).
- [ ] Add K1b `c3_gpu_sample_max_final_kernel` (1 block x `argmax_blocks_` threads → `state->zmax`), K2 `c3_gpu_sample_sum_kernel` (128 x 256: double exp-sum via per-block reduce + `atomicAdd`, candidate collect with cutoff, overflow-aware count), K3 `c3_gpu_sample_pick_kernel` (1 x 256: shared bitonic sort desc-by-prob / asc-by-id, top-k then top-p mirror of the CPU branch order, guard → sentinel `-1`, `target = (double)u * kept_sum`, `target < acc` walk, `cand[kept-1].id` tail, write `d_argmax_out_[0]`).
- [ ] Add free `c3_gpu_run_sample_kernels(...)` (state memset → K1a reuse of `c3_gpu_argmax_partial_kernel` → K1b → K2 → K3) and public `decode_step_sample_gpu(slot, token, params, u, out_token, stream)`; on `-1` stage `d_logits_` → `h_logits_`; `kv_pos_` advances on every path.
- [ ] Refactor `decode_step`'s trunk into `decode_step_impl_(…, tail mode {Argmax, LogitsHost, SampleGpu}, …)`; existing `decode_step` signature and behavior unchanged (greedy byte-identical, `want_logits_host` path intact, `prefill_chunk` untouched).
- [ ] `init()`: allocate `d_sample_state_` (16 B) + `d_sample_cand_` (8 KiB) via `alloc_dev_`; `destroy()`: free and null both.

## Bridge and host wiring

- [ ] `c3_gpu_bridge.hpp` / `.cu`: `c3_gpu_bridge_decode_step_sample_gpu(engine, slot, token, const C3SampleParams&, float u, int* out_token, void* stream)` forwarder (bridge header includes `gpu/c3_gpu_sampling.hpp`); keep `c3_gpu_bridge_decode_step_sample` / `host_logits` intact.
- [ ] `c3_main.cpp` `GpuEngine::sample_next_`: draw `u` once, call the new bridge entry, on `tok < 0` fall back to `c3_gpu_sample_token_u` on `host_logits()` with the SAME `u`; update the sampled-path comments and startup log text (sampling on card, exact host fallback).

## GPU parity test

- [ ] Add `gpu/c3_gpu_sample_cuda_test.cu`: synthetic peaked logits (token-id equality vs the host core across a temperature/top_p/top_k/seed matrix, same `u` both sides) and flat-overflow logits (GPU → `-1`, host fallback token == host sampler token); register in `gpu/CMakeLists.txt` (CUDA-only build, ctest entry with a no-device skip guard in `main`).

## Validation and delivery

- [ ] CPU-only: `cmake -S engine/src/cascade3 -B build-c3 && cmake --build build-c3 -j && ctest --test-dir build-c3 --output-on-failure` → 10/10 pass.
- [ ] Cleanroom: `python3 tools/check_no_ggml.py --sources` → 0 problems.
- [ ] CUDA compile in `nvidia/cuda:13.0.2-devel-ubuntu24.04`: `cmake -S engine/src/cascade3 -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 && cmake --build build --target strata-cascade3 c3_gpu_sample_cuda_test`.
- [ ] ONE GPU parity run in that container (`--gpus all`): `c3_gpu_sample_cuda_test` passes (peaked equality + overflow fallback). No benchmark loops.
- [ ] Optional pre-merge: `python tools/check` (only the cascade3 cmake / cuda-compile steps can be affected).
- [ ] Push the branch and propose the PR titled `[Engine] Cascade-3: on-GPU top-k/top-p/temperature sampling` against the fork (kingdonb/Strata) — never upstream Niko1221/Strata; Draft with a note if the GPU parity run could not execute.
