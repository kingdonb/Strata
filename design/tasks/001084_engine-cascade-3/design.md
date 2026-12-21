# Design: Coalesced Warp-Per-Row Float4 Mamba-2 SSM Decode Kernel

## Current State

`engine/src/cascade3/mamba2/c3_mamba2_cuda.cuh:155-176` — one thread per
`(head, dim)` row, serial loop over 128 state floats:

```cuda
for (int s = 0; s < kDState; ++s) {
    state[s] = dec * state[s] + dt_h * b[s] * x;   // read-modify-write, 512 B stride
    acc += c[s] * state[s];
}
```

Threads in a warp hold consecutive `idx`, so for any fixed `s` the warp touches 32
addresses 512 bytes apart — for both the state read and the state write. Geometry
(`C3Mamba2Dims`, `c3_mamba2_ref.hpp:44-59`): `kDInner=4096`, `kNHeads=64`, `kHeadDim=64`,
`kNGroups=8`, `kDState=128`. Group of head h: `g = h / 8`, so heads 0..7 share B/C row 0,
etc. Call sites: `c3_mamba2_decode_device` (same file, ~L244-250) and
`C3GpuEngine::decode_step` `BlockKind::MAMBA2` (`engine/src/cascade3/gpu/c3_gpu_engine.cu:1398-1400`).

## Decisions

1. **Replace the kernel in place, same name and signature** (over adding a second
   `..._warp_kernel`): no dead code, both call sites change only their launch geometry,
   and the header's declarations/comments stay truthful.
2. **One shared launch helper** `c3_mamba2_ssm_decode_launch(...)` (inline, in the `.cuh`)
   that checks 16-byte alignment of `conv_out` and `ssm_state` bases, launches with the
   fixed geometry, and returns `cudaGetLastError()`. Both call sites call it. This keeps
   the geometry in exactly one place and turns a would-be misaligned-address fault into a
   `cudaErrorInvalidValue`. All current buffers are direct `cudaMalloc` allocations
   (256-byte aligned) and every row offset is a 512-byte multiple, so the check always
   passes in practice; it guards future callers of `c3_mamba2_decode_device` (e.g. the
   probe path in `c3_main.cpp` passes its own scratch).
3. **Warp-only reduction, zero `__syncthreads()`**: each block = 4 warps = 4 rows;
   `idx = blockIdx.x * 4 + warp`. Since `kHeadDim = 64` is a multiple of 4, all 4 rows in
   a block share one head h → same `g`, `dec`, `dt_h`, `d_skip[h]` (cheap scalar loads).
   The dot reduces with `__shfl_down_sync(0xffffffff, p, 16/8/4/2/1)` inside each warp.

## New Kernel (sketch)

```cuda
// block: 128 threads = 4 warps = 4 consecutive (head, dim) rows; lane owns 4 state floats.
__global__ void c3_mamba2_ssm_decode_kernel(const float* conv_out, const float* dt,
                                            const float* decay, const float* d_skip, float* y,
                                            float* ssm_state) {
    using D = C3Mamba2Dims;                       // static_asserts: kDInner % 4 == 0, kDState % 4 == 0
    const int row  = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);  // 4 rows/block
    const int lane = threadIdx.x & 31;
    const int h = row / D::kHeadDim;
    const int g = h / (D::kNHeads / D::kNGroups);
    float4*       st4 = reinterpret_cast<float4*>(ssm_state + (size_t)row * D::kDState);
    const float4* b4  = reinterpret_cast<const float4*>(conv_out + D::kDInner + (size_t)g * D::kDState);
    const float4* c4  = reinterpret_cast<const float4*>(conv_out + D::kDInner + D::kBC + (size_t)g * D::kDState);
    const float dec = decay[h], dt_h = dt[h], x = conv_out[row];
    const float k = dt_h * x;                     // hoisted: the B*x term's scale
    float4 st = st4[lane];                        // coalesced: 32 lanes x 16 B = 512 B contiguous
    const float4 bv = b4[lane];                   // same rows for all rows of group g -> L1/L2 cached
    const float4 cv = c4[lane];
    st.x = fmaf(k, bv.x, dec * st.x);             // ... .y .z .w likewise
    st4[lane] = st;                               // coalesced write-back
    float p = cv.x * st.x + cv.y * st.y + cv.z * st.z + cv.w * st.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffffu, p, off);
    if (lane == 0) y[row] = p + d_skip[h] * x;
}
```

Traffic per warp: one row = 512 B read + 512 B write, fully coalesced (4 x 128-byte
transactions each). Per token: 4 MiB moved per layer, 92 MiB across 23 layers — the same
bytes as before, now at full efficiency.

## Alignment (why the `float4` casts are safe)

- `ssm_state`: base `d_mamba_ssm_` is `cudaMalloc`'d (≥256 B aligned); per-layer stride
  `kSsmStatePerSlot = 524288` floats = 2 MiB; row stride 128 floats = 512 B. Every row base
  is 16-byte aligned.
- B/C rows: `conv_out = ip + kInProjRows` where `kInProjRows = 10304` floats = 41,216 B
  (a multiple of 16); `+kDInner` (16,384 B) and `+kBC` (4,096 B) and `g * kDState` (512 B
  steps) are all 16-byte multiples. So B/C row bases are 16-byte aligned iff `ip` is —
  `d_ip_` and the probe's scratch are `cudaMalloc`'d. The launch helper checks `conv_out`
  and `ssm_state` anyway and rejects misalignment.

## Call-Site Changes

- `c3_mamba2_cuda.cuh` `c3_mamba2_decode_device`: replace the 256-thread launch with
  `C3_MAMBA2_CUDA_CHECK(c3_mamba2_ssm_decode_launch(conv_out, dt, decay, dw.d_skip, y,
  ssm_state, stream));`
- `c3_gpu_engine.cu` `decode_step` (MAMBA2): same helper with `mb.d_skip`.
- `c3_mamba2_prefill_sequential_device` and the `c3_main.cpp` probe inherit the change (no
  edits). The header comment block (top of file, ~L77-81) is updated to describe the
  warp-per-row shape.

## Bonus: bf16 Mirror in the Gated Norm

`decode_step` currently runs `c3_mamba2_gated_norm_kernel` then a separate
`c3_gpu_launch_f32_to_bf16(y, d_vec_bf16_, kDInner, stream)` — 23 extra launches per token
(one per Mamba-2 block), each converting only 8 KB.

Change: add a fifth parameter `__nv_bfloat16* y_bf16` to `c3_mamba2_gated_norm_kernel`
(declaration + definition + both call sites). After the existing in-place FP32 write, when
`y_bf16 != nullptr` write `y_bf16[i] = __float2bfloat16(y[i])` (round-to-nearest-even —
bit-identical to `c3_gpu_f32_to_bf16_kernel`, `c3_gpu_engine.cu:237-241`). Then:

- engine `decode_step` passes `d_vec_bf16_` and drops the separate conversion launch;
- `c3_mamba2_decode_device` passes `nullptr` (it needs FP32 y for its own FP32 out_proj
  gemv — behavior unchanged);
- the FP32 in-place write stays in both paths (the kernel reads pre-norm y and writes
  normalized y back to the same buffer; `d_vec_bf16_` is already sized `kQDim * 2` = 8 KB).
- Requires `#include <cuda_bf16.h>` in the `.cuh` (CUDA-only header — allowed).

If the bonus grows beyond this (e.g. skipping the FP32 write), stop — that changes the
kernel's in-place contract and is not needed.

## Parity & Validation

1. CPU (no GPU needed): the standalone mamba2 tree and the full cascade3 tree tests.
   Commands as documented in `engine/src/cascade3/mamba2/CMakeLists.txt:4-7` and
   `engine/src/cascade3/gpu/CMakeLists.txt:4-8` (`cmake -S engine/src/cascade3/... -B
   .scratch/... && ctest --test-dir .scratch/... --output-on-failure`).
2. Cleanroom: `python tools/check_no_ggml.py --sources` (0 problems); no MMQ code added.
3. CUDA compile: `podman build -f engine/src/cascade3/docker/Dockerfile -t
   strata-cascade3:latest engine/src/cascade3` (sm_120, no GPU needed, 0 warnings) and one
   build with `--build-arg CUDA_ARCHS="75;80;86;89;120"` (the release set from
   `tools/fork/cascade3_release.sh`).
4. GPU parity (chudmax): a temporary harness (run-and-discard, not committed) instantiates
   both kernels — the previous body kept locally for comparison, the new one — on random
   and edge inputs (zero state, decay≈0/1, large dt), compares resulting state and y.
   Gate: max |Δ| < 1e-5. Bitwise state equality reported as an observation.
   Numerics note: the reduction order for y changes (warp tree vs serial), so y parity is
   by tolerance; the state update is one fma deep, so it is expected at ulp level — but
   the old loop's exact contraction (which product nvcc rounded) is not assumed.
5. Benchmarks (chudmax): decode tok/s old vs new, multiple interleaved runs, decode and
   prefill both reported. No merge if not faster (CONTRIBUTING rule).

## Learnings / Codebase Notes (for future agents)

- The Mamba-2 kernels are header-only under `C3_MAMBA2_CUDA_IMPLEMENTATION` in
  `c3_mamba2_cuda.cuh`; exactly one TU defines the macro (`c3_mamba2_cuda.cu`, and
  `c3_gpu_engine.cu` defines it too for its own include). Kernel *launches* live at two
  sites: the `.cuh`'s `c3_mamba2_decode_device` and `C3GpuEngine::decode_step`.
- The CPU reference (`c3_mamba2_ref.hpp`) owns the spec and layouts; GPU kernels transcribe
  it step for step and are not expected to be bitwise vs CPU (FP32 order differs).
- Cascade-3 trunk: 52 blocks = 23 M + 23 E + 6 * (`c3_config.hpp:185-190` static-checked);
  SSM state 524,288 FP32/layer/slot = 2 MiB → 46 MiB/slot across 23 Mamba layers.
- Tests are colocated with sources, registered per-directory with ctest; CPU tests never
  need CUDA. GPU-side validation is the Docker image (compiles sm_120 GPU-less) + a real
  card. The fork's benchmark/release host is `chudmax` (`tools/fork/cascade3_release.sh`).
- Cleanroom gates: `python tools/check_no_ggml.py --sources`; MMQ check on binaries.
- PRs: fork repo only, `[Engine]` title prefix, template verbatim, never upstream.
