# Implementation Tasks: Fuse Sampled Prefill Tail into prefill_chunk and Report cascade-3 Family in /health

- [ ] Engine: extend `C3GpuEngine::prefill_chunk` in `engine/src/cascade3/gpu/c3_gpu_engine.hpp` with defaulted `const C3SampleParams* sample = nullptr, float u = 0.0f` and update its doc comment (sample implies the lm_head tail; `-1` sentinel stages `host_logits()`; same-`u` host fallback; temperature <= 0 is a caller bug)
- [ ] Engine: in `engine/src/cascade3/gpu/c3_gpu_engine.cu`, add the `sample->temperature <= 0.0f` validation and the sampled-tail branch (`c3_gpu_run_sample_kernels` + 4-byte D2H + sync + `-1` row staging) before the greedy argmax tail in `prefill_chunk`; update the file-top and `prefill_chunk` overview comments
- [ ] Engine: add `c3_gpu_bridge_prefill_chunk_sample` to `engine/src/cascade3/c3_gpu_bridge.hpp/.cu` (sibling of `c3_gpu_bridge_prefill_chunk`, forwarding with `need_logits=true, &params, u`) with the sentinel-contract comment
- [ ] Engine: extend `GpuEngine::prefill_chunk_` in `engine/src/cascade3/c3_main.cpp` with defaulted sample args and the two-way bridge dispatch, keeping the existing token/KV checks and error shapes
- [ ] Engine: rewrite `GpuEngine::step()`'s chunked prefill loop (`chunked` road covers all `n_prompt`; last chunk draws `u` once, passes the sample params, applies the same-`u` host fallback on `tok < 0`; `sample_next_` skipped when `sampled_in_tail`; sequential road and greedy path unchanged)
- [ ] Server: add `FAMILY = "cascade-3"` to `terminal/serve/cascade3_kind.py`; insert `"cascade-3" if svc.cascade3` into the `set_family(...)` chain in `terminal/serve/server.py` (`_main`, after the `nemochonk` term)
- [ ] Server: add `test_family_string` to `terminal/serve/test_cascade3_kind.py` (constant equals `"cascade-3"` and is in `MODEL_IDS`)
- [ ] Validate: standalone CMake + CTest (`.venv/bin/cmake -S engine/src/cascade3 -B .scratch/build-c3 -G Ninja && .venv/bin/cmake --build .scratch/build-c3 -j && .venv/bin/ctest --test-dir .scratch/build-c3 --output-on-failure`) — all green, 10/10 as on main
- [ ] Validate: `.venv/bin/python -m pytest terminal/serve/test_cascade3_kind.py -q`
- [ ] Validate: `python3 tools/check_no_ggml.py --sources` — 0 problems
- [ ] Validate: Docker CUDA compile in `nvidia/cuda:13.0.2-devel-ubuntu24.04` with `-DCMAKE_CUDA_ARCHITECTURES=89`, `-Wall -Wextra` — 0 warnings (clean `.scratch/` before committing)
- [ ] Validate: 1-shot GPU smoke of `c3_gpu_sample_cuda_test` on the sandbox RTX 4000 (binary + `libcudart`/`libcublas`/`libstdc++` copies in `.scratch/cudalibs/`, `LD_LIBRARY_PATH=... timeout 30 ...` on the host)
- [ ] Git: commit on a task branch, push to `origin` (kingdonb/Strata fork only), propose the PR titled `[Engine] Cascade-3: fuse the sampled prefill tail into prefill_chunk and fix /health family` with `.github/pull_request_template.md` filled verbatim and in order
