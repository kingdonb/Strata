# Design: Cascade-3 AVX2 Q4G32 dot_x4 Kernel and CPU MoE Worker Pool

## Context (what the codebase already gives us)

- **The scalar spec**: `strata::cascade3::quant::c3_q4g32_dot_row_fp32(packed, x, cols)` in
  `engine/src/cascade3/quant/c3_q4g32.hpp:241` accumulates
  `acc = fmaf(q * scale, x, acc)` in column order. Format constants: `kC3Q4GroupSize=32`,
  `kC3Q4GroupBytes=18`, `kC3Q4NibbleBytes=16`; per group, 2 FP16 scale bytes (LE) then 16
  packed bytes, lo nibble = even column, hi = odd column, `q = (nibble ^ 8) - 8`.
- **Cascade-3 dims** (`c3_config.hpp`): `hidden_size = 2688` (d_model),
  `moe_intermediate = 1856`. Up matrix is [1856 x 2688] (cols=2688, 1856 rows), down is
  [2688 x 1856] (cols=1856, 2688 rows). One expert is one contiguous slot, up rows then
  down rows (see the layout comment in `gpu/c3_gpu_engine.hpp:126`).
- **Per-function AVX2 is an established pattern here**: `q4_moe_cpu.cpp:494`,
  `ling32_vision.cpp:452`, `ncx_vision_cpu.cpp:24` all decorate single functions with
  `__attribute__((target("avx2,fma,f16c")))` instead of a global flag. Follow it.
- **The pool precedent** is `engine/src/nemochonk/sycl/ncsy/ncsy_cpu_moe.hpp` +
  `ncsy_cpu_moe_avx2.cpp`: persistent workers, spin up to 2000 `_mm_pause()` iterations,
  then `condition_variable::wait` on a `wake_gen_` epoch counter; dispatch does
  `wake_gen_.fetch_add(1, acq_rel)`; `submit()` + `wait()` + `busy()`, non-copyable,
  destructor joins. Our pool is the same shape, specialized to Cascade-3's two-pass
  (up -> squ_relu -> down) Q4G32 math and a generation barrier between the passes.
- **CMake placement precedent**: CPU tests of `gpu/` code register in the parent
  `engine/src/cascade3/CMakeLists.txt` (comment at L60: "registered here, not in gpu/
  (which only folds in under STRATA_CASCADE3_CUDA), so the plain CPU-only build runs it").
  `quant/` stays standalone-only (never folded in yet); its tests run via its own
  configure.

## Component 1 — `engine/src/cascade3/quant/c3_q4g32_avx2.hpp` (header-only)

Namespace `strata::cascade3::quant`, includes only `<cstdint>`, `<cstddef>`, `<immintrin.h>`
(inside the x86_64 guard), and the sibling `c3_q4g32.hpp`. Zero CUDA, zero third-party.

Public surface:

```cpp
// One dispatch entry. Rows are back-to-back Q4G32 rows of `cols` weights
// (stride = c3_q4g32_row_bytes(cols)); packed points at the first row.
// out[r] = dot(row_r, x)  (x has `cols` floats),
// optionally fused: out[r] = v > 0 ? v*v : 0.
void c3_q4g32_gemv_rows_cpu(const uint8_t* packed, const float* x, int cols,
                            int n_rows, float* out, bool apply_squ_relu);
```

- **Dispatch**: function-local `static const bool has_avx2 = __builtin_cpu_supports("avx2")
  && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");` (thread-safe init,
  no init-order hazards). True -> `c3_q4g32_gemv_rows_avx2`; false (ARM64, old x86_64,
  MSVC) -> scalar fallback loop of `c3_q4g32_dot_row_fp32` + optional squ_relu.
- **AVX2 body** (GCC/Clang x86_64 only:
  `#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))`), one function
  decorated `__attribute__((target("avx2,fma,f16c")))` — every intrinsic stays inline in
  that one function so no helper needs its own attribute.
- **Group math (pinned by the ticket, one group = 18 bytes)**:
  - Scale: `_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(scale_bits)))` (F16C; the low
    scale byte feeds the dword).
  - Nibbles: `b = _mm_loadu_si128((const __m128i*)(grp + 2))`;
    `v0f = _mm_set1_epi8(0x0F)`, `v8 = _mm_set1_epi8(8)`;
    `lo = _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(b, v0f), v8), v8);`
    `hi = _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(_mm_srli_epi16(b, 4), v0f), v8), v8);`
    `q0_15 = _mm_unpacklo_epi8(lo, hi);` (columns 0..15, natural order)
    `q16_31 = _mm_unpackhi_epi8(lo, hi);` (columns 16..31).
  - Sign-extend each 16-lane int8 vector to int32 lanes (`_mm256_cvtepi8_epi32` twice per
    half), convert to float (`_mm256_cvtepi32_ps`), giving 4 x `__m256` of q per group.
- **dot_x4 tiling** (`rows 4r..4r+3`): load `x[g*32 .. g*32+31]` once into 4 `__m256`
  registers (shared by all 4 rows), then for each row unpack its 16 bytes and multiply-add
  against the shared x registers into per-row 32-lane partial vectors; horizontal-sum to
  one partial per row; `acc_r = fma(partial_r, scale_g, acc_r)` via `_mm256_fmadd_ps` on
  the per-row scalar accumulator. Tail rows (< 4): run the same kernel with the missing
  lanes pointed at an earlier valid row of the chunk and skip their stores, so every row
  gets identical math (bitwise determinism regardless of tile position).
- **Fused squ_relu** at store time: `out[r] = v > 0 ? v*v : 0` when `apply_squ_relu`.

Parity note for reviewers: the AVX2 kernel folds the scale after a per-group 32-lane
partial dot, while the scalar spec folds it per element — a different FP32 addition order,
hence the 1e-4 tolerance in the tests (the same class of reorder the CUDA kernel already
documents against the scalar spec).

## Component 2 — `engine/src/cascade3/gpu/c3_cpu_moe_pool.hpp` (header-only, std-only)

Namespace `strata::cascade3::gpu` (or a `moe` nested namespace — keep consistent with the
gpu/ files). Includes `<atomic> <condition_variable> <mutex> <thread> <vector> <cstdint>`
plus `../quant/c3_q4g32.hpp` and `../quant/c3_q4g32_avx2.hpp`. Zero CUDA types so it
compiles and tests on Mac/Linux CPU-only nodes.

```cpp
struct C3CpuExpertJob {
    const uint8_t* expert;  // slot base: moe_inter up rows, then d_model down rows
    float* out;             // [d_model] output (routing-weight multiply is Part 2's job)
};

class C3CpuMoePool {
public:
    void start(int n_threads);   // 0 -> dormant, spawns nothing; re-call joins + respawns
    int  threads() const;
    // Blocking convenience: dispatch both passes, return when done.
    void run_experts(const C3CpuExpertJob* jobs, int n_jobs, const float* x_norm,
                     int d_model, int moe_inter, size_t up_bytes);
    // Non-blocking launch for GPU overlap (Part 2): returns immediately; the job array
    // and every buffer it points at must stay valid until wait() returns.
    void start_async(const C3CpuExpertJob* jobs, int n_jobs, const float* x_norm,
                     int d_model, int moe_inter, size_t up_bytes);
    void wait();                 // block until the in-flight dispatch completes
    ~C3CpuMoePool();             // joins all workers, zero hangs
    // non-copyable, like ncsy's pool
};
```

- **Dormant by default**: constructor spawns nothing; only `start(n)` spawns `n` workers.
- **Two passes per dispatch** (the ticket's contract):
  - *Pass 1*: the `n_jobs * moe_inter` up rows are claimed from an atomic counter in
    4-row chunks; each chunk calls `c3_q4g32_gemv_rows_cpu(up_row_base, x_norm, d_model,
    ..., apply_squ_relu=true)` into the pool-owned scratch `h[job][moe_inter]`. Down base
    for a job = `job->expert + (size_t)moe_inter * up_bytes`.
  - **Barrier**: a generation-counter barrier over the `n_threads` workers — arrive with
    release after a worker's pass-1 claims are exhausted, wait with acquire for the phase
    flip; waiters spin ~2000 `_mm_pause()` (x86) / `yield()` iterations, then sleep on the
    pool's condition variable. This guarantees every pass-2 reader sees all pass-1 writes.
  - *Pass 2*: the `n_jobs * d_model` down rows are claimed in 4-row chunks the same way;
    each chunk calls `c3_q4g32_gemv_rows_cpu(down_row_base, h[job], moe_inter, ...,
    apply_squ_relu=false)` into `job->out`.
- **Synchronization shape** (copied from the proven ncsy loop): dispatch stores the job
  pointer + dims, then bumps a wake epoch (`acq_rel`); workers wake, drain their pass
  chunks, hit the barrier, drain pass 2, arrive at the completion barrier; the last
  arriver marks done and wakes `wait()`. `wait()` itself spin-then-parks on the done
  generation. Contract: one dispatch in flight at a time — `wait()` before the next
  `start_async`; the destructor asserts/assumes no in-flight dispatch (callers `wait()`
  first) and then sets stop, notifies, and joins.
- **Scratch**: the pool owns `h` storage sized `max_n_jobs * moe_inter` floats, grown on
  dispatch when needed (allocation happens on the dispatching caller thread before the
  wake bump — never inside a worker). `n_jobs == 0` is a no-op.
- **Dormant dispatch** (`threads() == 0`): `start_async` executes both passes serially on
  the calling thread and `wait()` returns immediately — correct results, zero threads ever
  created (open question 1 in requirements.md confirms this reading).

## Component 3 — Tests

- **Kernel tests** extend `engine/src/cascade3/quant/c3_q4g32_test.cpp` (its existing
  hand-rolled `check()` harness, no test framework): parity of `c3_q4g32_gemv_rows_cpu`
  vs `c3_q4g32_dot_row_fp32` (max_abs_diff < 1e-4) over cols=2688 rows=1856, cols=1856
  rows=2688, tails 1/3/5/7, plus all-zero, negative, extreme-scale, and squ_relu
  on/off cases. On non-AVX2 hosts the same tests exercise the scalar fallback path (the
  dispatcher is the public surface), so the suite is green everywhere.
- **Pool test** `engine/src/cascade3/gpu/c3_cpu_moe_pool_test.cpp` (same hand-rolled
  harness): parity vs the serial scalar chain within 1e-4; bitwise equality across thread
  counts {1,2,4,6} and 100+ epochs (small synthetic dims to stay fast) + full-dims
  spot-checks; dormant (0-thread) lifecycle; blocking vs async-path equality; clean
  shutdown; CTest `TIMEOUT` property so a regression can't hang CI.

## Key decisions and rationale

1. **Runtime dispatch + target attribute, never a global flag** — matches the repo's
   existing pattern, keeps non-AVX2 hosts (and the Mac ARM64 builds) compiling and
   passing, and makes SIGILL impossible by construction.
2. **One AVX2 entry point (the rows GEMV), not a separate 1-row kernel** — the tail-row
   handling inside the tile covers rows 1..N; fewer paths to keep in parity.
3. **Barrier between passes, not per-job dependency tracking** — ncsy tracks per-job
   readiness because its two passes interleave per item; Cascade-3's simple
   up-then-down-per-job shape makes one generation barrier strictly simpler and obviously
   correct.
4. **Register the pool test in `engine/src/cascade3/CMakeLists.txt`** — the only shared
   file this ticket edits (one target block). Coordination point: sibling ticket 001072
   owns `c3_gpu_engine.cu` only, so no conflict is expected.
5. **No ggml/llama.cpp references in the new files' comments** — the cleanroom source scan
   flags provenance wording; the new code is original.
6. **Pool scratch is pool-owned and preallocated on dispatch** — keeps the worker loop
   allocation-free and mirrors how the engine will pass per-job output pointers in Part 2.

## Validation plan (implementation phase)

```sh
# 1. Kernel tests (quant/ is standalone-only today)
cmake -S engine/src/cascade3/quant -B .scratch/c3-quant-build && cmake --build .scratch/c3-quant-build -j
ctest --test-dir .scratch/c3-quant-build --output-on-failure

# 2. Pool test + all cascade3 CPU tests
cmake -S engine/src/cascade3 -B .scratch/c3-build && cmake --build .scratch/c3-build -j
ctest --test-dir .scratch/c3-build --output-on-failure

# 3. Cleanroom
python3 tools/check_no_ggml.py --sources   # 0 problems
```

Then push the branch and propose the PR titled
`[Engine] Cascade-3: AVX2+FMA+F16C Q4G32 dot_x4 kernel and CPU MoE worker pool`
(kingdonb fork; PR body fills `.github/pull_request_template.md` in order).

## Implementation Notes (added during implementation)

- **Two concurrency bugs were found and fixed by stress tests, both worth remembering:**
  1. *Missed phase notification*: any code path that flips `phase_` must notify under
     `wake_mu_` - the lone-executor barrier arrival (`participants_ <= 1`) and the
     invalid-dims early return originally stored the phase without notifying, so a
     parked `wait()` slept forever. Rule adopted: **every `phase_` flip notifies under
     the mutex; every notify takes the mutex first.**
  2. *The epoch snapshot race*: the first design woke workers on a `wake_gen_` counter
     each worker snapshotted (`seen`). A worker thread that started executing AFTER the
     first dispatch's bump snapshotted the already-bumped value, treated the dispatch as
     consumed, and parked forever. Fix: the wake rides on the phase itself
     (`phase_ == kPhaseRun` = a dispatch is staged) - state, not a counter, so there is
     no snapshot a late-starting worker can miss. `wake_gen_` was deleted.
- **AVX2 kernel bug caught by the parity matrix before any test was written**: the first
  version decoded the group's FP16 scale from `packed + g*18` (row 0's group) for all
  four tile lanes. Every row carries its own scale every 18 bytes; only lane 0 was ever
  right. The scale decode now sits inside the per-lane loop (4 F16C decodes per group;
  the x load stays shared, which is the dot_x4 win). Lesson: make the probe data have
  per-row-varying scales AND non-uniform nibbles, or tile bugs hide.
- **Parity bounds in the tests follow the file's existing convention**: 1e-4 *absolute*
  on realistic serving magnitudes (activations ~N(0, 0.05), weights ~N(0, 0.02) - the
  FP32 reorder error scales with magnitude, so adversarial large data would need a
  relative bound), 1e-4 *relative* on std-normal data (mirroring `test_dot_parity`),
  and the fused-squ_relu comparison uses the composed bound
  `|a^2-b^2| <= |a-b|*(|a|+|b|)` plus a bitwise check that the flag stores squ(raw) of
  the same kernel exactly.
- **Toolchain gotcha**: cmake/ninja/ctest are not on PATH in this sandbox - they live in
  the project venv (`/home/retro/work/Strata/.venv/bin/cmake`); see `docs/ENVIRONMENT.md`
  ("pytest, cmake, ninja, ctest ready"). The scratch build dirs live under `.scratch/`.
- **`git push` of the code branch needs no extra credential steps**; the specs repo's
  commit-msg hook enforces conventional commits (the code repo's hook accepts the
  longer `feat(engine): ...` subjects with a <= 99 char warning).
- Stress evidence for the final header: 6 thread counts x 200 epochs x 6 jobs, mixed
  blocking/async dispatch, byte-exact vs the serial reference, clean under TSan (0
  warnings) and ASan+UBSan.

## Learnings for future agents

- Cascade-3's tree is deliberately standalone per subdirectory: `quant/` is not folded
  into the cascade3 configure at all yet, and `gpu/` folds in only under
  `STRATA_CASCADE3_CUDA` — so a CPU test of `gpu/` code must be registered at the parent
  level to run in the plain CPU-only build (the `c3_gpu_sampling_test` pattern).
- The scalar Q4G32 file is *the* numeric spec; every GPU/CPU fast path is judged against
  it with a 1e-4 absolute tolerance because fast paths legitimately reorder FP32 adds.
- The NemoChonk SYCL pool (`ncsy_cpu_moe.hpp/.cpp`) is the reference spin-then-park
  worker pool in this repo; copy its condvar shape (and its destructor's
  lock-around-bump-before-notify) rather than inventing a new one - but note its `wait()`
  is a pure spin; this pool's `wait()` spin-then-parks, and its wake signal is the phase
  itself (see Implementation Notes for why an epoch counter could not work).
- `tools/check_no_ggml.py --sources` passes with 0 problems at commit `48123043a`; keep
  new files free of ggml/llama wording so it stays that way.
