# Design: Cascade-3 GPU Decode — Fused Dual RMSNorm and Batched Multi-Expert Q4G32

Grounding facts (verified in the tree): trunk = 52 blocks = 23 Mamba + 23 MoE + 6
attention (`c3_config.hpp` pattern, static-checked); `kDModel = 2688` (`C3AttnDims`),
`kTopK = 6`, `kMoeIntermediate = 1856`, `kSharedIntermediate = 3712` (`C3MoeDims`); both
GEMV widths (2688 up-input, 1856 down-input) satisfy `c3_q4g32_cols_ok`. Decode path only.

## 1. Fused dual-output RMSNorm (+ optional residual add) — `c3_gpu_engine.cu`

One new kernel + launcher replaces the decode loop's per-block staging:

```cuda
__global__ void c3_gpu_rmsnorm_dual_kernel(
    const float* __restrict__ x, const float* __restrict__ m,   // m nullable
    const float* __restrict__ w, float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16, int n, float eps);
cudaError_t c3_gpu_launch_rmsnorm_dual(const float* x, const float* m, const float* w,
                                       float* out_f32, __nv_bfloat16* out_bf16,
                                       int n, float eps, cudaStream_t stream);
```

- Same shape as today's `c3_gpu_rmsnorm_kernel`: 1 block, 256 threads, warp partial sums +
  thread-0 serial warp fold, `inv = 1/sqrtf(total/n + eps)`. Pass 1 accumulates
  `sq += (m ? x[i]+m[i] : x[i])²`. Pass 2 recomputes `t`, writes **`x[i] = t` in place**,
  `out_f32[i] = w[i] * (t * inv)`, `out_bf16[i] = __float2bfloat16(out_f32[i])`.
- **The in-place `x[i] = t` write is required, not optional:** `debug_read_hidden` reads
  `d_x_` and its contract ("the last token's pre-final-norm residual stream") and the
  chunked-vs-sequential parity check in `c3_main.cpp` both depend on `d_x_` holding every
  block's residual add. The fused kernel therefore does exactly what the removed
  `residual_add` launch did, plus the norm, in one pass.
- All four device pointers are distinct buffers (`d_x_`, `d_m_out_`, `d_x_norm_`,
  `d_x_bf16_`), so `__restrict__` holds.
- **Bitwise equivalence:** today the separate `residual_add` stores `x[i]+m[i]` and the
  RMSNorm re-reads that stored float; a float store/load roundtrip is exact, so the fused
  `t` is the same value, and `out_bf16` converts the same float the old `f32_to_bf16`
  re-read from `out_f32`. Same expressions, same reduction order → same bits.
- Decode loop rewiring (`decode_step_impl_`):
  - Block 0's norm: `m = nullptr` (the stream starts fresh from the embedding
    `bf16_to_f32`, unchanged).
  - Blocks 1..51: `m = d_m_out_` (the previous block's mixer output — nothing reads
    `d_x_`/`d_m_out_` in between), and the per-block `c3_gpu_launch_residual_add`
    (L2057) and `f32_to_bf16(d_x_norm_ → d_x_bf16_)` (Mamba L1785, attention L1806,
    MoE L1856) disappear.
  - Final norm (L2069): `m = d_m_out_` when `need_logits`; when `!need_logits` the last
    block's add stays a standalone `c3_gpu_launch_residual_add` so `d_x_` stays correct
    for `debug_read_hidden` (no fused norm exists to absorb it).
  - The old `c3_gpu_rmsnorm_kernel`/`residual_add`/`f32_to_bf16` kernels and launchers
    stay — the prefill path uses them (L2538, L2552-2553).

Net: 53 rmsnorm + 53 d_x_bf16 staging + 52 residual launches per token → 53 dual norms
(+1 residual when `!need_logits`); one full `d_x_norm_` read roundtrip per block removed.

## 2. Fused squ_relu + f32→bf16 — `c3_gpu_engine.cu`

```cuda
__global__ void c3_gpu_squ_relu_bf16_kernel(float* __restrict__ h,
                                            __nv_bfloat16* __restrict__ h_bf16, int n);
cudaError_t c3_gpu_launch_squ_relu_bf16(float* h, __nv_bfloat16* h_bf16, int n,
                                        cudaStream_t stream);
```

Grid-stride (block 256, grid cap 4096 — mirror `c3_moe_cuda_squ_relu`'s shape). Thread does
`v = h[i]; r = v > 0 ? v*v : 0; h[i] = r; h_bf16[i] = __float2bfloat16(r);` — the two old
kernels' composition on the same value (exact float roundtrip between them today), so the
bits are unchanged. Used by `run_shared_expert` (3712 floats) and the BF16 routed-expert
branch of `run_expert_k` (1856): 1 launch replaces 2, in both the shallow- and deep-pool
paths. `c3_moe_cuda_squ_relu` itself stays in use for the per-expert miss path (relu on the
FP32 up output, no bf16 staging there) and for prefill.

## 3. Batched multi-expert Q4G32 decode — `c3_q4g32_cuda.cuh`

```cuda
inline constexpr int kC3Q4BatchMax = 6;   // Cascade-3's top_k; the engine static_asserts
struct C3Q4BatchedPtrs { const uint8_t* ptr[kC3Q4BatchMax]; int row_idx[kC3Q4BatchMax]; };

__global__ void c3_q4g32_batched_gemv_kernel(
    C3Q4BatchedPtrs ptrs, const float* __restrict__ x_base, size_t x_stride,
    float* __restrict__ out_base, size_t out_stride, int cols, int n_rows,
    int n_hits, bool apply_relu2);
cudaError_t c3_q4g32_cuda_gemv_batched(C3Q4BatchedPtrs ptrs, const float* d_x_base,
    size_t x_stride, float* d_out_base, size_t out_stride, int cols, int n_rows,
    int n_hits, bool apply_relu2, cudaStream_t stream);
```

- The struct is **passed by value in kernel args**: zero device alloc, zero H2D pointer
  table. Tail entries past `n_hits` are never read (`blockIdx.y < n_hits` by construction;
  grid.y = n_hits).
- **One kernel, unified addressing:** block = (4 warps = 4 rows, hit `blockIdx.y`); row
  `row = blockIdx.x * 4 + warp`, guarded `row < n_rows`. The expert's packed base is
  `ptrs.ptr[h]`, its input vector `x_base + h * x_stride`, and its output row base
  `out_base + row_idx[h] * out_stride`. Lane math is hoisted verbatim into
  `__device__ __forceinline__ c3_q4g32_dot_row(prow, x_row, cols)` (the existing kernel's
  loop body moved, not rewritten: same nibble decode, same FP16 widen, same `fmaf`
  sequence, same 16/8/4/2/1 shuffle fold, same float2 fast path) and both the untouched
  single-expert kernel and the batched kernel call it. When `apply_relu2`, lane 0 stores
  `acc > 0 ? acc*acc : 0` — the `squ_relu` kernel's exact expression on the identical
  stored value.
- The two decode launches per MoE block (deep-pool path, Q4G32, in place of the per-hit
  `run_expert_k` loop at L2016-2019; misses and CPU misses stay per-k, unchanged):
  - **Batched Up** (`apply_relu2 = true`): `ptr[i] = d_expert_pool_ + hit_slot[i] *
    expert_bytes_`, `row_idx[i] = i`, `x_base = d_x_norm_` (`x_stride = 0` — all hits
    share it, L2-friendly), `out_base = d_moe_h_chunk_`, `out_stride = kMoeIntermediate`,
    `cols = d_model`, `n_rows = kMoeIntermediate`. Fits exactly:
    `d_moe_h_chunk_` is `max_chunk_ × kTopK × kMoeIntermediate` floats, `max_chunk_ ≥ 1`,
    and it is allocated unconditionally in `alloc_all` — dead during decode today
    (prefill-only), so the alias is zero extra VRAM. Row bases are 8-byte aligned
    (1856 × 4 B), so the float2 fast path still applies.
  - **Batched Down** (`apply_relu2 = false`): `ptr[i] = pool base + expert_up_bytes_`
    (the down matrix starts there, as today), `row_idx[i] = hit_k[i]` (the original
    combine row), `x_base = d_moe_h_chunk_`, `x_stride = kMoeIntermediate`,
    `out_base = d_moe_obuf_`, `out_stride = d_model`, `cols = kMoeIntermediate`,
    `n_rows = d_model`. Combine order is preserved because every obuf row keeps its
    original `k`.
- `n_hits == 0` → the engine skips both launches; the launcher validates
  `1 ≤ n_hits ≤ kC3Q4BatchMax`, `n_rows > 0`, `c3_q4g32_cols_ok(cols)`, non-null required
  pointers, and returns `cudaErrorInvalidValue` otherwise (stream rules unchanged: caller's
  stream, no syncs, `cudaGetLastError()`).
- Shallow-pool path (`lru_.capacity() < kTopK`) and the BF16-expert dtype keep today's
  per-k code (default decision; see requirements Open Question 1).
- Header comment blocks (`c3_gpu_engine.cu` L1-80 pipeline sketch, the `.cuh` stream/buffer
  contracts) gain the new kernels' entries.

## Decisions & Rationale

- **Fuse residual into the norm's kernel (in-place `d_x_` write)** rather than a separate
  fused add kernel: one launch instead of two, and `debug_read_hidden`'s contract is kept
  by construction. The `!need_logits` tail keeps the standalone add for the same reason.
- **Alias `d_moe_h_chunk_` instead of allocating `d_moe_h_batched_`**: the request's
  zero-VRAM constraint; the buffer is provably large enough and unused during decode.
- **Hoist the lane math into a shared forceinline helper** instead of duplicating the Q4G32
  loop: one source of truth for the bit-exact transcription; the new bitwise batched-vs-
  single test (if kept) proves the refactor changed no bits.
- **`row_idx` doubles as the up pass's activation row index** (identity) so one output
  formula serves both launches instead of adding an addressing flag.
- **Validation stays the approver's list** (CPU ctest + cleanroom + Docker compile + one
  GPU greedy-parity run on chudmax); official benchmarks remain chudmax's job, per task
  001084's precedent.

## Implementation Notes (recorded during implementation)

- All changes landed in one commit on `feature/001085-cascade-3-gpu-decode`
  (`perf(engine): fuse Cascade-3 decode norm staging and batch the resident-hit Q4G32 GEMVs`):
  5 files, +590/−35 — the quant header, the engine .cu/.hpp, the gpu CMakeLists, and the new
  test. No CPU reference, plan, bridge or serve file changed.
- **Signature gotcha:** the fused norm kernel writes `x` in place, so its param must be
  `float* __restrict__ x` — `const float*` fails nvcc with "expression must be a modifiable
  lvalue" (caught by the Docker compile, fixed, rebuilt clean).
- **Compile/validation environment (this sandbox):** no nvcc, no cmake locally; docker only.
  Ad-hoc `docker run` containers lose /tmp and apt installs between runs — mount a host dir
  for the build tree and install cmake+ninja inside the same run. The sandbox's NVIDIA driver
  is too old for the CUDA 13 runtime, so every GPU ctest entry exercises its skip path
  ("no CUDA device (CUDA driver version is insufficient...), skipped") — exactly the designed
  behavior, and the reason the GPU parity run needs chudmax.
- **Commit hook:** local commits must be conventional (`perf(engine): ...`); the `[Engine]`
  title lives on the PR (server-side squash titles bypass the local hook, as history shows).
- **Validation run here:** `python tools/check_no_ggml.py --sources` → 0 problems; the full
  Docker image builds (the gpu/ standalone loop compiles the engine AND the new test, 0
  warnings from touched files; the only warnings are the pre-existing
  `runtime/c3_forward.hpp:168` #550-D ones); the image's default CPU test run passes ("all
  Cascade-3 CPU tests passed"); gpu standalone ctest 4/4 (LRU ran, three CUDA tests skipped
  without a card); quant standalone ctest 2/2.
- **Launch-count by construction (static analysis, not a measurement):** at 6 resident hits
  the fused+batched decode removes ~495 enqueues/token — routed MoE 414 → 46 (2 × 23
  blocks), shared relu2+bf16 46 → 23, norm/residual/bf16 staging 158 → 53 (+1 residual when
  the step wants no logits) — vs the request's ~650+ baseline accounting. The measured
  per-token counts and the greedy-parity result belong to the chudmax run.
- **chudmax parity runbook** (the one GPU check the request asks for):
  1. Build the baseline binary from the parent commit (`git worktree add` at 5b4325937, or
     rebuild the image with that source) and this branch's `strata-cascade3`.
  2. Same weights, same tokens: `strata-cascade3 --prefill-parity N --pack FILE.c3q
     [--parity-tokens-file FILE]` on both binaries (the real-weights chunked-vs-sequential
     parity: first argmax, an 8-token greedy continuation, hidden/conv/ssm agreement).
  3. Expect identical printed tokens on both builds; record the parity lines + an
     `nsys profile --stats` kernel-launch count of one parity run per build in the PR.

## Learnings / Codebase Notes (for future agents)

- The Q4G32 CUDA kernels are header-only under `C3_Q4G32_CUDA_IMPLEMENTATION`; exactly one
  TU defines the macro (`c3_q4g32_cuda.cu`, and `c3_gpu_engine.cu` defines it too). The
  engine's `run_expert_k` slot layout: up matrix at `slot_base`, down at
  `slot_base + expert_up_bytes_` (`c3_q4g32_expert_up_bytes(2688, 1856)` = 1856 × 84 × 18 B).
- `d_moe_h_chunk_` is prefill-only scratch today — free for decode to alias. It is
  allocated unconditionally (`alloc_all`, `max_chunk_ ≥ 1`), so no conditional fallback is
  needed.
- The decode loop's one sync per MoE block (expert-ids readback at L1868-1871) and the
  CPU-miss piggyback (`h_x_norm_` copy of `d_x_norm_` before the gate, L1853-1855) are
  untouched by this design; the fused norm still writes `d_x_norm_` before both.
- `debug_read_hidden` + the chunked-vs-sequential parity in `c3_main.cpp` pin `d_x_`'s
  semantics; any restructure of residual adds must leave `d_x_` = the full pre-final-norm
  stream after every step.
- The prefill path shares `c3_gpu_launch_rmsnorm`, `residual_add`, `f32_to_bf16` — never
  delete them; scope edits to `decode_step_impl_`.
- Sibling precedents: task 001084 added a bf16 mirror output to the Mamba gated-norm kernel
  (the same fusion pattern this task applies to the RMSNorm); its parity harness is ad hoc
  run-and-discard (kept out of the repo); chudmax is the fork's benchmark host.
- Cascade-3 is CUDA-only (its own tree + Docker image, sm_120): no HIP/SYCL/Metal builds
  are triggered by changes under `engine/src/cascade3/`.
