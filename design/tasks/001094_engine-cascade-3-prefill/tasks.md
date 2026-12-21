# Implementation Tasks: Prefill-Side Hybrid CPU-Miss MoE for Low-Count Cold Experts

## Pool: per-job activation rows (zero barrier redesign)

- [x] Add defaulted `const float* x = nullptr` to `C3CpuExpertJob` in `engine/src/cascade3/gpu/c3_cpu_moe_pool.hpp` (null = the dispatch's shared `x_`); `run_pass1_chunk` reads `jobs_[job].x ? jobs_[job].x : x_`; update the header's API-contract comment (one job per token-expert pair, per-job row, decode call site unchanged).
- [x] Extend `engine/src/cascade3/gpu/c3_cpu_moe_pool_test.cpp`: per-job x rows produce each token's correct output vs the scalar canon; a mixed dispatch (some jobs with `x`, some null → shared) matches two separate dispatches; repeat across the existing thread-count matrix {1, 2, 4, 6}.

## Env knob, policy, and engine state

- [ ] Add `kC3CpuPrefillMaxTokensDefault = 2` and `c3_parse_cpu_prefill_max_env()` to `engine/src/cascade3/gpu/c3_gpu_engine.hpp` (unset/empty → 2; `0` → 0; 1–8 → value; negative, > 8, or non-numeric → 2), next to the existing `STRATA_CPU_EXPERTS` helpers.
- [ ] Add to `C3GpuEngine` (hpp): `cpu_prefill_max_tokens_`, `cpu_prefill_rows_` (bound `min(max_chunk × top_k, kNExperts × T)`), staging pointers `h_cpu_prefill_xn_`/`h_cpu_prefill_out_` (pinned), `d_moe_xg_cpu_`/`d_moe_light_perm_` (device), `ev_cpu_xn_`, and a `cpu_prefill_max_tokens()` getter.
- [ ] Extend `engine/src/cascade3/gpu/c3_cpu_miss_policy_test.cpp` with the new env parse matrix (unset → 2, "0" → 0, "1"/"3"/"8" pass through, "9"/"-1"/"nonsense"/"2x" → 2).
- [ ] `C3GpuEngine::init` (cu): parse the env; when `cpu_miss_active_ && T > 0`, `cudaHostAlloc` the two pinned stages, `cudaMalloc`-style-alloc the two device stages, create `ev_cpu_xn_`; count pinned bytes as the existing stages do. Dormant engines allocate nothing.
- [ ] `C3GpuEngine::destroy` (cu): free the new pinned/device stages and destroy `ev_cpu_xn_`; reset the new members.

## Prefill wiring (`c3_gpu_engine.cu`)

- [ ] Add `c3_gpu_moe_gather_rows_f32_kernel` + `c3_gpu_launch_moe_gather_rows_f32(src, perm, dst, d_model, top_k, n_rows, stream)` beside the existing BF16 gather (same perm convention: row = `perm[p] / top_k`).
- [ ] In `prefill_chunk()`'s MOE block, after the existing warm-fill split: partition `cold_groups` into `heavy_groups` and a light list by `group_count <= cpu_prefill_max_tokens_` (skipped entirely when dormant or T == 0, leaving today's behavior bit-for-bit).
- [ ] Light staging: build `light_perm[]` (flat slot ids from the light groups' contiguous perm ranges) and `light_row[]` (obuf perm rows); H2D `light_perm`, run the FP32 gather from `d_x_norm_chunk_` into `d_moe_xg_cpu_`, D2H into `h_cpu_prefill_xn_`, record `ev_cpu_xn_` on `stream`.
- [ ] Re-feed the existing cold prefetch + ping-pong loops with `heavy_groups` (mechanical rename; counters unchanged).
- [ ] After the shared expert: `cudaEventSynchronize(ev_cpu_xn_)`; build one `C3CpuExpertJob` per light slot (x = staged row, expert = `h_expert_store_ + gid * expert_bytes_`, out = `h_cpu_prefill_out_` row); `cpu_pool_.start_async`.
- [ ] Before the combine: `cpu_pool_.wait()`, then one H2D copy per light slot into `d_moe_obuf_chunk_ + light_row[c] * d_model` on `stream`.
- [ ] Perf counters: per light group `++perf_.expert_misses` and `perf_.cpu_expert_runs += count`, no `h2d_bytes`; verify heavy/resident accounting is untouched.

## Bridge, log, docs

- [ ] Add `c3_gpu_bridge_cpu_prefill_max_tokens()` to `engine/src/cascade3/c3_gpu_bridge.{hpp,cu}`; extend the startup cpu-miss log line in `c3_main.cpp` (`run_serve_gpu`) to mention the prefill threshold when the path is active.

## Validation (per project guidelines — skip `tools/check --only py-tests`)

- [ ] Standalone CMake + CTest: `.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure` — 100% pass.
- [ ] Stress: run `c3_cpu_moe_pool_test` 10× back-to-back under `timeout 30` (0 failures).
- [ ] Cleanroom: `python3 tools/check_no_ggml.py --sources` → 0 problems; scratch artifacts cleaned from `.scratch/`.
- [ ] Docker CUDA compile (no host `nvcc`): `nvidia/cuda:13.0.2-devel-ubuntu24.04`, `-DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89` with `-Wall -Wextra`, then repeat with `sm_120` — both clean.
- [ ] ONE GPU parity A/B on the RTX 4000 SFF Ada (binary + `.scratch/cudalibs/` recipe from `docs/ENVIRONMENT.md`): `strata-cascade3 --prefill-parity` with a small `--vram-experts-mb` to force misses, `STRATA_CPU_PREFILL_MAX_TOKENS=0` vs `2` — greedy continuation identical, printed comparisons within standing tolerance, `perf_.cpu_expert_runs > 0` and lower `h2d_bytes` under knob 2. If the `.c3q` pack is unavailable in the sandbox, run the CPU tests + compiles here and keep the PR Draft with the parity run marked pending on `chudmax`.
- [ ] PR to `kingdonb/Strata` only, title `[Engine] …`, fill `.github/pull_request_template.md` in order.
