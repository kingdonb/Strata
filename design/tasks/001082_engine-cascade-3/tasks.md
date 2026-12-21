# Implementation Tasks: Cascade-3 AVX2 Q4G32 dot_x4 Kernel and CPU MoE Worker Pool

- [x] Create `engine/src/cascade3/quant/c3_q4g32_avx2.hpp`: header-only, includes only
      std headers + `c3_q4g32.hpp`; AVX2 body in a `__attribute__((target("avx2,fma,f16c")))`
      function guarded `#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))`;
      function-local `static const bool` dispatch via `__builtin_cpu_supports("avx2"/"fma"/"f16c")`;
      scalar fallback loops `c3_q4g32_dot_row_fp32` + optional squ_relu.
- [x] Implement the pinned AVX2 group math in `c3_q4g32_gemv_rows_cpu`: F16C scale decode,
      the lo/hi nibble unpack (`xor 8, sub 8`, `unpacklo/hi_epi8` natural column order),
      int8 -> int32 -> float widening, x loaded once per group into 4 `__m256`, per-row
      horizontal-summed partial dot scaled by `_mm256_fmadd_ps`, tail rows < 4 handled with
      masked stores, fused `apply_squ_relu` (`v > 0 ? v*v : 0`) at store time.
- [x] Extend `engine/src/cascade3/quant/c3_q4g32_test.cpp`: AVX2-vs-scalar parity
      (max_abs_diff < 1e-4) for cols=2688/rows=1856 and cols=1856/rows=2688, tail row
      counts 1/3/5/7, edge rows (all-zero scale, all-negative q, extreme FP16 scales),
      squ_relu on/off and negative-zeroing cases.
- [x] Create `engine/src/cascade3/gpu/c3_cpu_moe_pool.hpp`: `C3CpuExpertJob` +
      `C3CpuMoePool` (std-only, zero CUDA types), dormant-by-default `start(n_threads)`,
      two-pass dispatch over atomic 4-row chunk claims (pass 1 up + squ_relu into
      pool-owned scratch `h[job]`, generation barrier, pass 2 down into `job->out`),
      blocking `run_experts` = `start_async` + `wait`, spin-then-park
      (~2000 `_mm_pause`/`yield` then condition variable) for wake, barrier, and done
      waits, destructor joins everything.
- [~] Create `engine/src/cascade3/gpu/c3_cpu_moe_pool_test.cpp`: parity vs the serial
      scalar chain (1e-4) across n_jobs 1..6 x threads {1,2,4,6}; bitwise-identical
      outputs across thread counts and 100+ consecutive epochs (small dims) + full-dims
      spot-checks; dormant (0-thread) lifecycle; blocking vs async equality; clean
      shutdown; CTest `TIMEOUT` set.
- [ ] Register the pool test in `engine/src/cascade3/CMakeLists.txt` next to
      `c3_gpu_sampling_test` (one `add_executable` + `add_test` block, same warning
      flags, no architecture flags anywhere).
- [ ] Validate: standalone `cmake + ctest` green for `engine/src/cascade3/quant` and
      `engine/src/cascade3` (all existing targets still pass, CPU-only, no CUDA needed).
- [ ] Validate: `python3 tools/check_no_ggml.py --sources` reports 0 problems; the new
      files contain no ggml/llama.cpp-derived code or wording.
- [ ] Push the branch to the fork remote and propose the PR titled
      `[Engine] Cascade-3: AVX2+FMA+F16C Q4G32 dot_x4 kernel and CPU MoE worker pool`
      (kingdonb fork only, never upstream; PR body follows
      `.github/pull_request_template.md` in order).
