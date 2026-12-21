# Implementation Tasks: Cascade-3 GPU Sampling (temperature, top-k, top-p, seed)

## C++ — shared host sampler

- [~] Add `engine/src/cascade3/gpu/c3_gpu_sampling.hpp`: `C3SampleParams`, `c3_gpu_sample_token()`, `c3_gpu_splitmix_seed()`, `c3_gpu_splitmix64()`, `c3_gpu_draw01()` — move the `CpuEngine::sample` body verbatim (include `../runtime/c3_forward.hpp` for `c3_argmax`; plain params, no serve/ dependency).
- [ ] Add `engine/src/cascade3/gpu/c3_gpu_sampling_test.cpp`: greedy → argmax; same seed → same token sequence / different seed → different; `top_k=1, temperature>0` == greedy per step; top_p cutoff on a two-peak synthetic row; full-vocab path; RNG replay across steps.
- [ ] Register `c3_gpu_sampling_test` in `engine/src/cascade3/CMakeLists.txt` (parent level, next to `c3_config_test`/`c3_e2e_test`, so it runs in the CPU-only and CUDA builds).

## C++ — CPU engine refactor

- [ ] Make `CpuEngine::sample()` a thin wrapper over `c3_gpu_sample_token()` using its existing `prob_`/`order_`/`rng_` members (behavior-identical; RNG seeding at prefill unchanged).

## C++ — GPU engine

- [ ] `gpu/c3_gpu_engine.hpp`: extend `decode_step(..., bool need_logits = true, bool want_logits_host = false)`; add pinned `h_logits_` member and `const float* host_logits() const`; update the class comment (greedy = on-card argmax; `temperature > 0` = host sample from the copied row).
- [ ] `gpu/c3_gpu_engine.cu`: `init()` allocates `h_logits_` via `cudaHostAlloc` (`kC3GpuVocab * sizeof(float)`, counted in `pinned_bytes_`); `destroy()` frees it; `decode_step` with `want_logits_host=true` skips the argmax kernels, D2H-copies `d_logits_` → `h_logits_`, syncs, advances `kv_pos_`, sets `*out_token = 0`.
- [ ] `c3_gpu_bridge.hpp`/`.cu`: add `c3_gpu_bridge_decode_step_sample(engine, slot, token, stream)` and `c3_gpu_bridge_host_logits(engine)` (keep `c3_gpu_bridge_decode_step_ex`'s signature unchanged).
- [ ] `c3_main.cpp` `GpuEngine`: add `rng_`/`prob_`/`order_` members; new `sample_next_(slot, token, req, next_id, err)` helper (bridge sample-decode + `c3_gpu_sample_token` on `host_logits()`); restructure `step()` — remove the `gpu_greedy_only` rejection, seed `rng_` at the request's prefill, route the last prefill token and each continuation step through `sample_next_` when `req.temperature > 0.0f`, else keep `decode_tok_` exactly as today.
- [ ] `c3_main.cpp` comments/log/usage: header comment (L59-64 area), `usage()` `--backend cuda` text, and the startup log line now saying `ERR gpu_greedy_only` — all describe the supported sampling (greedy stays on-card argmax; `temperature <= 0` ignores `top_k`/`top_p`, matching the CPU engine).

## Python — serve wiring

- [ ] `terminal/serve/cascade3_kind.py`: implement `sampling_keys()` — emit `temperature` (> 0), `top_p` (< 1.0), `top_k` (int ≥ 1, no cap), `seed` (> 0) with the sibling kinds' type guards; everything else dropped; `None`/empty → `""`; update the docstring (no longer greedy-only).
- [ ] `terminal/serve/server.py`: `self.cascade3_engine = cascade3_kind.is_cascade3_exe(exe)` in `StrataEngine.__init__`; `cascade3: bool = False` kwarg with early dispatch in `sampling_keys()`; pass `cascade3=getattr(self, "cascade3_engine", False)` in both `generate()` and `generate_batched()`; add cascade3 to `pen_from_key()`'s exclusions.

## Tests

- [ ] `terminal/serve/test_cascade3_kind.py`: pin the `sampling_keys` matrix (temperature 0/absent/0.7, top_p ≥ 1 / 0.95, top_k 0 / 40 / non-int, seed 0 / 42 / non-int, `None`, all four together; no `min_p`/penalty/`logprobs` keys ever emitted).
- [ ] `terminal/tests/terminal/test_cascade3_control.py`: update L62 `sampling_keys({"temperature": 0.7}) == ""` → `" temperature=0.7"`; assert `StrataEngine.sampling_keys(..., cascade3=True)` dispatch (import as other serve tests do).

## Validation

- [ ] CPU-only cascade3 build: `cmake -S engine/src/cascade3 -B build-cascade3 && cmake --build build-cascade3 -j && ctest --test-dir build-cascade3 --output-on-failure` (includes the new sampler test; `c3_e2e_test` greedy stays green after the `CpuEngine::sample` refactor).
- [ ] CUDA compile when a toolkit is present: `cmake -S engine/src/cascade3 -B build-cascade3-cuda -DSTRATA_CASCADE3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120` + build the `strata-cascade3` target (as `tools/fork/cascade3_release.sh` does).
- [ ] `python -m pytest terminal/serve/test_cascade3_kind.py terminal/tests/terminal/test_cascade3_control.py` (from `terminal/`).
- [ ] Whole check before the merge run: `python tools/check`; cleanliness: `python tools/check_no_ggml.py --sources`.
- [ ] On a card, if available (post-merge/review otherwise, per Open Question 4): greedy request byte-identical to pre-change output; seeded sampled request replays twice; note the D2H overhead measured on hardware (no number without a measurement).
