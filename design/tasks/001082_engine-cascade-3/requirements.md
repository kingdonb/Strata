# Requirements: Cascade-3 AVX2 Q4G32 dot_x4 Kernel and CPU MoE Worker Pool

## Problem

Cascade-3 (Nemotron-Labs Cascade-3-30B-A3B, nemotron_h_moe) has 23 MoE blocks of 128 routed
experts. When experts miss the GPU's VRAM pool, upstream Strata v0.2.37 runs the missed
experts on host CPU threads **concurrently** with the GPU's hits and shared expert
(`engine/src/core/cpu_moe_pool.cpp` policy + the NemoChonk SYCL pool precedent in
`engine/src/nemochonk/sycl/ncsy/ncsy_cpu_moe.hpp`). Cascade-3 has no such CPU path yet: its
Q4G32 quantized experts (`engine/src/cascade3/quant/c3_q4g32.hpp`) can only be executed by
the CUDA GEMV, so a CPU fallback and GPU-overlap execution both require portable,
zero-CUDA building blocks. This ticket (Part 1 of 2) builds those blocks cleanly in
standalone headers + unit tests. Part 2 (sibling ticket) wires them into
`C3GpuEngine::decode_step()`.

## User Stories

- As a user serving Cascade-3 on a card where routed experts spill out of VRAM, my missed
  experts execute on idle CPU cores in parallel with the GPU's work instead of serializing
  behind PCIe copies — once Part 2 wires this in.
- As a maintainer porting the upstream architecture, I get reusable, dependency-free
  building blocks with proven parity (AVX2 kernel vs the scalar spec, pool vs serial
  reference) so Part 2 is pure wiring, not numerics debugging.
- As a developer on Apple Silicon / ARM64 / pre-AVX2 x86_64, every Cascade-3 CPU test
  builds and passes on my machine too: the AVX2 path is runtime-dispatched with a scalar
  fallback, and no global `-mavx2` CMake flag ever reaches the compiler.

## Scope

In (all new files unless noted):

- `engine/src/cascade3/quant/c3_q4g32_avx2.hpp` — header-only AVX2+FMA+F16C Q4G32 dot_x4
  kernel with runtime dispatch and scalar fallback.
- `engine/src/cascade3/gpu/c3_cpu_moe_pool.hpp` — header-only, std-only CPU MoE worker
  pool (spin-then-park, two-pass expert execution, async launch + wait).
- Kernel tests added into the existing `engine/src/cascade3/quant/c3_q4g32_test.cpp`.
- New pool test `engine/src/cascade3/gpu/c3_cpu_moe_pool_test.cpp`, registered as a CTest
  target in `engine/src/cascade3/CMakeLists.txt` (the same parent-level registration the
  existing `c3_gpu_sampling_test` uses, so the CPU-only configure runs it).
- One `add_executable` + `add_test` block in `engine/src/cascade3/CMakeLists.txt`.

Out:

- `engine/src/cascade3/gpu/c3_gpu_engine.cu` / `.hpp` — owned by the sibling ticket
  (001072 overlap work). Zero edits, zero includes of it from the new files.
- No changes to `c3_q4g32.hpp`, the .c3q pack format, `c3_config.hpp`, the serve layer,
  docs, or any other engine family.
- No global `-mavx2` / `/arch:AVX2` CMake flags anywhere.
- No benchmarks or performance claims (Part 2 measures end-to-end).

## Acceptance Criteria

- **AC1 — Portable dispatch, zero SIGILL**: `c3_q4g32_avx2.hpp` compiles on x86_64 and
  ARM64 without any architecture CMake flag. The AVX2 body sits in a function decorated
  `__attribute__((target("avx2,fma,f16c")))` (GCC/Clang x86_64 only, guarded
  `#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))`); dispatch is a
  function-local `static const bool` built from `__builtin_cpu_supports("avx2") && fma &&
  f16c`. On any host without those features (ARM64, older x86_64, MSVC), the scalar
  fallback (a per-row `c3_q4g32_dot_row_fp32` loop with optional squ_relu) runs and the
  AVX2 body is never executed. Nothing in either new header pulls CUDA or third-party
  code.
- **AC2 — Kernel parity**: on an AVX2 host, `c3_q4g32_gemv_rows_cpu` matches
  `c3_q4g32_dot_row_fp32` with max_abs_diff < 1e-4 for the real Cascade-3 MoE shapes
  (cols=2688/rows=1856 up, cols=1856/rows=2688 down), for tail row counts 1, 3, 5, 7, and
  for edge rows (all-zero scale, all-negative q, extreme FP16 scales, squ_relu on and off,
  negative squ_relu zeroing, zero output). Tests pass bitwise-deterministically regardless
  of chunk tile position.
- **AC3 — Pool parity, determinism, lifecycle**: `C3CpuMoePool` runs 1..6 expert jobs and
  produces outputs within 1e-4 of the serial scalar reference
  (`c3_q4g32_dot_row_fp32` + squ_relu + `c3_q4g32_dot_row_fp32`), bitwise-identical across
  thread counts {1, 2, 4, 6} and across 100+ consecutive epochs, with 0 threads spawned in
  the dormant (`start(0)`) mode, and a destructor that joins every thread with no hang.
  `run_experts(...)` (blocking) and `start_async(...)` + `wait()` produce identical
  results.
- **AC4 — Idle cost**: between dispatches, parked workers sleep on a condition variable
  after ~2000 pause/yield spins, so idle CPU usage is 0% (no busy loops).
- **AC5 — Validation all green**: standalone `cmake + ctest` for `engine/src/cascade3/quant`
  and `engine/src/cascade3` pass 100% (existing targets keep passing); new targets are
  registered and pass in the CPU-only configure (no CUDA, no GPU, no downloads needed);
  `python3 tools/check_no_ggml.py --sources` reports 0 problems.
- **AC6 — Cleanroom + hygiene**: the new files contain no ggml/llama.cpp-derived code or
  wording, follow the repo's engine-family layout, and the PR is titled
  `[Engine] Cascade-3: AVX2+FMA+F16C Q4G32 dot_x4 kernel and CPU MoE worker pool` against
  the kingdonb fork (never upstream Niko1221/Strata).

## Open Questions

1. **Dormant execution semantics**: when `start(0)` was called (or start never called) and
   `run_experts` is invoked, we assume the two passes execute **serially on the calling
   thread** (correct results, zero threads ever spawned) rather than being a no-op. The
   ticket only says "n_threads == 0 spawns nothing". Confirm serial-on-caller is wanted.
2. **Epoch-loop test dimensions**: the 100+ epoch parity sweep is planned over small
   synthetic dims (e.g. cols 64/128) to keep test time in seconds, with the real
   Cascade-3 dims (2688/1856) checked once per thread count. The ticket reads as if the
   epoch loop itself may want full dims — confirm the bounded matrix is acceptable, or
   accept a slower (tens of seconds) full-dims sweep.
3. **Test placement**: kernel tests go into the existing `c3_q4g32_test.cpp` binary (the
   ticket's first option) and the pool test becomes a new target registered in
   `engine/src/cascade3/CMakeLists.txt`. Confirm this split (rather than one new
   combined test target) is the intent.
