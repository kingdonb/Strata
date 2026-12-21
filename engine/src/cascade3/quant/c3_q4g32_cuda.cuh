// engine/src/cascade3/quant/c3_q4g32_cuda.cuh - the Cascade-3 Q4G32 GEMV on the GPU: one
// warp per output row, reading the packed Q4G32 bytes straight out of VRAM. Plain CUDA, no
// library GEMM, no engine code, no third-party code.
//
// The kernel transcribes the math of c3_q4g32.hpp step for step (the CPU file owns the
// format and the spec; geometry is cols, which must satisfy c3_q4g32_cols_ok). The FP32
// addition orders differ from the CPU's - a lane sums its own columns first and a warp
// reduction folds the 32 lane sums - so the kernel is not bitwise-equal to the CPU reference;
// the CPU file is the spec, this file is the GPU shape of the same math, and the engine
// tickets check the two against each other on the GPU.
//
// The mapping (G = 32 = the warp size): a warp walks its row group by group. In group g,
// lane l owns column 32*g + l - its nibble sits (lo = even column, hi = odd column) in byte
// g*18 + 2 + l/2 - and contributes fmaf(q * scale, x, acc) with x[32*g + l]. Every lane
// reads one packed byte per group through __ldg (neighbours share the byte, one coalesced
// fetch), the scale is decoded once by lane 0 and broadcast with __shfl_sync, and the 32
// lane sums fold to lane 0 with __shfl_down_sync in the fixed 16/8/4/2/1 order - the same
// order every launch, so GPU results stay comparable across runs. The x reads go one float2
// per lane pair when x's base is 8-byte aligned (a cudaMalloc buffer is; the launcher's
// contract does not promise it, so a misaligned x falls back to one scalar __ldg per lane) -
// a read-shape change, not a math change: same q, same scale, same x value, same fmaf
// sequence, same reduction order, so the outputs are the previous kernel's bitwise. The
// launcher packs 4 warps (128 threads = 4 rows) per block. No temporary dequant buffer: the
// packed bytes are the only weight traffic.
//
// The scale is the hardware widen: the two little-endian FP16 scale bytes go through
// __half2float(__ushort_as_half(bits)) - the exact float c3_fp16_unpack computes on every
// finite pattern (normals and subnormals included; a NaN stays NaN) - one instruction
// instead of the branchy bit decode.
//
// Stream rules (the point of this file): every kernel launch is bound to the cudaStream_t
// argument. No default stream, no cudaDeviceSynchronize, no stream created or destroyed
// here: the caller owns the stream and the ordering, and the launchers return cudaError_t
// instead of throwing or exiting.
//
// Inclusion rules: this is a CUDA-only header (never include it from CPU code). The kernel
// and host-function definitions sit under C3_Q4G32_CUDA_IMPLEMENTATION so the header can be
// included by any .cu without duplicate symbols; exactly one translation unit defines the
// macro before the include - that is c3_q4g32_cuda.cu in this directory, and the gpu/
// engine's c3_gpu_engine.cu the same way.
//
// Buffers (all device-resident, caller-owned; the launchers never allocate and never sync):
//   packed  [n_rows * row_bytes(cols)] the pack's Q4G32 tensor bytes, rows back to back
//           (as written by c3_quantize; the caller maps the entry's data_offset + data_bytes)
//   x       [cols]  the input vector
//   out     [n_rows] one dot product per row
// The batched launcher (c3_q4g32_cuda_gemv_batched) runs n_hits of these shapes in one
// launch: n_hits packed bases and n_hits output rows ride in the by-value C3Q4BatchedPtrs,
// x_stride = 0 shares one x across the hits (the decode's d_x_norm_) and a per-hit row is
// x_base + hit * x_stride, apply_relu2 folds the squ_relu pass into the up pass's store.
#pragma once

#include "c3_q4g32.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::cascade3 {
namespace quant {

// --- device helpers (inline, safe to use from any .cu) ---

// The two's-complement INT4 q of a 4-bit nibble: (nib ^ 8) - 8 sign-extends it
// (0x9 -> -7, 0xF -> -1, 0x0 -> -8, 0x7 -> +7).
__device__ __forceinline__ int c3_q4g32_nibble_q(unsigned nib) {
    return static_cast<int>(nib ^ 8u) - 8;
}

// Error check: an erroring cuda call returns its code from the enclosing function.
#ifndef C3_Q4G32_CUDA_CHECK
#define C3_Q4G32_CUDA_CHECK(call)                                          \
    do {                                                                   \
        const cudaError_t c3_q4g32_check_rc_ = (call);                     \
        if (c3_q4g32_check_rc_ != cudaSuccess) return c3_q4g32_check_rc_;  \
    } while (0)
#endif

// --- kernels (declarations; the definitions sit under C3_Q4G32_CUDA_IMPLEMENTATION below) ---

// out[row] = dot(packed_row, x): one warp per row, the packed bytes straight from VRAM.
// blockDim.x must be a multiple of 32 (the launcher uses 128 = 4 rows per block); cols must
// satisfy c3_q4g32_cols_ok (the launcher checks).
__global__ void c3_q4g32_gemv_kernel(const uint8_t* __restrict__ packed,
                                     const float* __restrict__ x, float* __restrict__ out,
                                     int cols, int n_rows);

// The batched decode GEMV's pointer bundle, passed BY VALUE in the kernel's args: one
// packed-matrix base and one output row per resident expert, so a multi-expert launch
// needs no device pointer table and no H2D copy of one.  row_idx[h] picks the output
// row's base in out_stride units - the activation row for the up pass, the original
// combine row k for the down pass - and entries past n_hits are never read (the launch
// grid is exactly n_hits deep in blockIdx.y).
inline constexpr int kC3Q4BatchMax = 6;  // Cascade-3's top_k; the engine static_asserts its bound

struct C3Q4BatchedPtrs {
    const uint8_t* ptr[kC3Q4BatchMax];
    int row_idx[kC3Q4BatchMax];
};

// All n_hits resident experts' GEMVs in one launch: grid (ceil(n_rows / 4), n_hits), block
// 128 (4 warps = 4 rows per block, one hit per grid.y).  The same lane math as the single
// kernel (c3_q4g32_dot_row), so the same bits come back; apply_relu2 folds the squ_relu
// pass into lane 0's store on the up pass, and the down pass writes each expert's rows
// straight into out_base + row_idx[hit] * out_stride so a caller's combine order survives
// untouched.  blockDim.x must be a multiple of 32; cols must satisfy c3_q4g32_cols_ok.
__global__ void c3_q4g32_batched_gemv_kernel(C3Q4BatchedPtrs ptrs, const float* __restrict__ x_base,
                                             size_t x_stride, float* __restrict__ out_base,
                                             size_t out_stride, int cols, int n_rows, int n_hits,
                                             bool apply_relu2);

// h[i] = max(h[i], 0)^2 over a device buffer (the expert MLP's activation), grid-stride -
// the pass c3_moe_cuda_squ_relu runs, kept here so a Q4G32 caller can apply it after the up
// GEMV without pulling the MoE header in.
__global__ void c3_q4g32_cuda_relu2_kernel(float* __restrict__ x, int n);

// --- host launchers (the definitions sit under C3_Q4G32_CUDA_IMPLEMENTATION below) ---

// One Q4G32 GEMV out[n_rows] = Packed[n_rows x cols] @ x[cols], on stream. cudaErrorInvalidValue
// for a null pointer among the required ones, a non-positive n_rows, or a cols the group
// format does not apply to. No sync: the caller reads the results through its own stream
// ordering.
cudaError_t c3_q4g32_cuda_gemv(const uint8_t* __restrict__ d_packed, const float* __restrict__ d_x,
                               float* __restrict__ d_out, int cols, int n_rows,
                               cudaStream_t stream);

// The batched shape of the same GEMV: n_hits (1..kC3Q4BatchMax) packed matrices in one
// launch on stream.  x_stride = 0 points every hit's input at the shared x (the decode's
// d_x_norm_); a per-hit input row is x_base + hit * x_stride.  Output row bases are
// out_base + row_idx[hit] * out_stride.  cudaErrorInvalidValue for a null d_x_base /
// d_out_base / per-hit packed base, an out-of-range n_hits, a non-positive n_rows, or a
// cols the group format does not apply to.  No sync: the caller reads the results through
// its own stream ordering.
cudaError_t c3_q4g32_cuda_gemv_batched(C3Q4BatchedPtrs ptrs, const float* __restrict__ d_x_base,
                                       size_t x_stride, float* __restrict__ d_out_base,
                                       size_t out_stride, int cols, int n_rows, int n_hits,
                                       bool apply_relu2, cudaStream_t stream);

// One squared-ReLU pass over n floats of a device buffer, on stream (the up GEMV's output
// before the down GEMV, in the engine's expert MLP shape). cudaErrorInvalidValue for a null
// pointer or a negative n. No sync: the caller reads the results through its own stream
// ordering.
cudaError_t c3_q4g32_cuda_relu2(float* __restrict__ d_x, int n, cudaStream_t stream);

// Dequantize a Q4G32 weight matrix [n_rows x cols] into BF16 row-major [n_rows x cols], on
// stream, so batched prefill can run cuBLAS BF16 Tensor Core GEMM over all tokens routed to
// one expert instead of looping per-token GEMV.
__global__ void c3_q4g32_dequant_bf16_kernel(const uint8_t* __restrict__ packed,
                                             __nv_bfloat16* __restrict__ out, int cols,
                                             int n_rows);
cudaError_t c3_q4g32_cuda_dequant_bf16(const uint8_t* __restrict__ d_packed,
                                       __nv_bfloat16* __restrict__ d_out, int cols, int n_rows,
                                       cudaStream_t stream);

#ifdef C3_Q4G32_CUDA_IMPLEMENTATION

// One packed row's dot with x[cols]: the single GEMV kernel's loop moved verbatim (same
// nibble decode, same FP16 widen, same x read shapes, same fmaf sequence, same 16/8/4/2/1
// fold), so the single and the batched kernels answer the same bits.  The whole warp calls
// it together - the callers' row guards are warp-uniform - so the full-mask shuffles hold;
// lane 0 returns the row's sum, the other lanes' returns are unused.
__device__ __forceinline__ float c3_q4g32_dot_row(const uint8_t* __restrict__ prow,
                                                  const float* __restrict__ x, int gmax) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    // The x read path: one float2 per lane pair when x's base is 8-byte aligned (a cudaMalloc
    // buffer is; the launcher's contract does not promise it), one scalar __ldg per lane
    // otherwise.  The check is uniform over the grid, so the branch inside the loop is one
    // perfectly predicted jump, not a divergence.
    const bool x_vec = (reinterpret_cast<uintptr_t>(x) & (sizeof(float2) - 1u)) == 0u;
    float acc = 0.0f;
    for (int g = 0; g < gmax; ++g) {
        const uint8_t* grp = prow + static_cast<size_t>(g) * kC3Q4GroupBytes;
        float s = 0.0f;
        if (lane == 0) {  // the group's FP16 scale, 2 bytes LE, one hardware widen
            const unsigned sb = static_cast<unsigned>(__ldg(grp)) |
                                (static_cast<unsigned>(__ldg(grp + 1)) << 8);
            s = __half2float(__ushort_as_half(static_cast<unsigned short>(sb)));
        }
        s = __shfl_sync(0xFFFFFFFFu, s, 0);                  // one decode, every lane uses it
        const unsigned byte = __ldg(grp + 2 + (lane >> 1));  // byte k holds columns 2k and 2k+1
        const unsigned nib = (byte >> ((lane & 1u) << 2)) & 0xFu;  // lo = even, hi = odd
        const int q = c3_q4g32_nibble_q(nib);
        const size_t col = static_cast<size_t>(g) * kC3Q4GroupSize + static_cast<size_t>(lane);
        float xc;
        if (x_vec) {  // the lane pair (2k, 2k+1) shares one float2: even lane .x, odd lane .y
            const float2 x2 =
                __ldg(reinterpret_cast<const float2*>(x + col - static_cast<size_t>(lane & 1)));
            xc = (lane & 1) ? x2.y : x2.x;
        } else {
            xc = __ldg(x + col);
        }
        acc = fmaf(static_cast<float>(q) * s, xc, acc);
    }
    // fold the 32 lane sums into lane 0, always in this order (deterministic across launches)
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    return acc;
}

__global__ void c3_q4g32_gemv_kernel(const uint8_t* __restrict__ packed, const float* __restrict__ x,
                                     float* __restrict__ out, int cols, int n_rows) {
    const int warps_per_block = static_cast<int>(blockDim.x >> 5);
    const int row = static_cast<int>(blockIdx.x) * warps_per_block +
                    static_cast<int>(threadIdx.x >> 5);
    if (row >= n_rows) return;

    const int gmax = cols / kC3Q4GroupSize;  // the launcher checked cols % 32 == 0
    const uint8_t* prow = packed + static_cast<size_t>(row) *
                                       (static_cast<size_t>(gmax) * kC3Q4GroupBytes);
    const float acc = c3_q4g32_dot_row(prow, x, gmax);
    if ((threadIdx.x & 31u) == 0u) out[row] = acc;
}

__global__ void c3_q4g32_batched_gemv_kernel(C3Q4BatchedPtrs ptrs, const float* __restrict__ x_base,
                                             size_t x_stride, float* __restrict__ out_base,
                                             size_t out_stride, int cols, int n_rows, int n_hits,
                                             bool apply_relu2) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warps_per_block = static_cast<int>(blockDim.x >> 5);
    const int hit = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.x) * warps_per_block +
                    static_cast<int>(threadIdx.x >> 5);
    if (row >= n_rows) return;  // warp-uniform (row and hit both are): the warp leaves together

    const int gmax = cols / kC3Q4GroupSize;  // the launcher checked cols % 32 == 0
    const uint8_t* prow = ptrs.ptr[hit] + static_cast<size_t>(row) *
                                          (static_cast<size_t>(gmax) * kC3Q4GroupBytes);
    float acc = c3_q4g32_dot_row(prow, x_base + static_cast<size_t>(hit) * x_stride, gmax);
    if (lane == 0) {
        if (apply_relu2) acc = acc > 0.0f ? acc * acc : 0.0f;  // the squ_relu pass, fused
        out_base[static_cast<size_t>(ptrs.row_idx[hit]) * out_stride + static_cast<size_t>(row)] =
            acc;
    }
}

cudaError_t c3_q4g32_cuda_gemv(const uint8_t* __restrict__ d_packed, const float* __restrict__ d_x,
                               float* __restrict__ d_out, int cols, int n_rows,
                               cudaStream_t stream) {
    if (d_packed == nullptr || d_x == nullptr || d_out == nullptr) return cudaErrorInvalidValue;
    if (n_rows <= 0 || !c3_q4g32_cols_ok(cols)) return cudaErrorInvalidValue;
    const int block = 128;  // 4 warps = 4 rows per block
    const unsigned grid = static_cast<unsigned>((n_rows + (block / 32) - 1) / (block / 32));
    c3_q4g32_gemv_kernel<<<dim3(grid), dim3(static_cast<unsigned>(block)), 0, stream>>>(
        d_packed, d_x, d_out, cols, n_rows);
    return cudaGetLastError();
}

cudaError_t c3_q4g32_cuda_gemv_batched(C3Q4BatchedPtrs ptrs, const float* __restrict__ d_x_base,
                                       size_t x_stride, float* __restrict__ d_out_base,
                                       size_t out_stride, int cols, int n_rows, int n_hits,
                                       bool apply_relu2, cudaStream_t stream) {
    if (d_x_base == nullptr || d_out_base == nullptr) return cudaErrorInvalidValue;
    if (n_hits <= 0 || n_hits > kC3Q4BatchMax) return cudaErrorInvalidValue;
    if (n_rows <= 0 || !c3_q4g32_cols_ok(cols)) return cudaErrorInvalidValue;
    for (int i = 0; i < n_hits; ++i)
        if (ptrs.ptr[i] == nullptr) return cudaErrorInvalidValue;
    const int block = 128;  // 4 warps = 4 rows per block; one hit per grid.y
    const unsigned gx = static_cast<unsigned>((n_rows + (block / 32) - 1) / (block / 32));
    const dim3 grid(gx, static_cast<unsigned>(n_hits));
    c3_q4g32_batched_gemv_kernel<<<grid, dim3(static_cast<unsigned>(block)), 0, stream>>>(
        ptrs, d_x_base, x_stride, d_out_base, out_stride, cols, n_rows, n_hits, apply_relu2);
    return cudaGetLastError();
}

__global__ void c3_q4g32_cuda_relu2_kernel(float* __restrict__ x, int n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = x[i];
        x[i] = v > 0.0f ? v * v : 0.0f;
    }
}

cudaError_t c3_q4g32_cuda_relu2(float* __restrict__ d_x, int n, cudaStream_t stream) {
    if (d_x == nullptr || n < 0) return cudaErrorInvalidValue;
    if (n == 0) return cudaSuccess;
    const int block = 256;
    int grid = (n + block - 1) / block;
    if (grid > 4096) grid = 4096;  // grid-stride: the tail elements loop
    c3_q4g32_cuda_relu2_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(d_x, n);
    return cudaGetLastError();
}

// The batched-prefill dequant: out[row, col] = bf16(q(row, col) * scale(row, col / 32)).  The
// fast path takes the STRATA_DQ_FAST store shape (src/kernels/cuda/dequant_bf16.cu's Q6_K /
// IQ4_XS warp kernels): a warp covers 8 groups at a time, 4 lanes per group, and one lane
// decodes the 8 consecutive values its group's packed bytes 4*(lane&3) .. +3 hold - 4 __ldg
// byte reads (the packed base's alignment is not promised, so no 4-byte load), one group scale
// (the group's first lane decodes the 2 FP16 bytes and the quartet shares it with one
// __shfl_sync), 4 bf16 pairs through __floats2bfloat162_rn, and one 16-byte uint4 store.  Every
// value is the scalar path's expression on the same operands - the same nibble math, the same
// FP16 widen, the same q * scale product, and a conversion that rounds to nearest even exactly
// like __float2bfloat16 - so the two paths write the same bits.  The uint4 store needs the row
// base 16-byte aligned (a cudaMalloc buffer is; cols % 32 == 0 keeps every (group, lane) store
// offset 16-byte aligned behind it): the check is uniform over the grid, so an unaligned d_out
// just takes the scalar fallback below - the previous shape, one lane per column, unchanged.  A
// warp's 8-group batch can hang off the row's last groups (gmax % 8): the tail quartets re-read
// the last group and store nothing, so the __shfl_sync keeps its full mask.  The launcher packs
// 4 warps (128 threads = 4 rows) per block, unchanged.
__global__ void c3_q4g32_dequant_bf16_kernel(const uint8_t* __restrict__ packed,
                                             __nv_bfloat16* __restrict__ out, int cols,
                                             int n_rows) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warps_per_block = static_cast<int>(blockDim.x >> 5);
    const int row = static_cast<int>(blockIdx.x) * warps_per_block +
                    static_cast<int>(threadIdx.x >> 5);
    if (row >= n_rows) return;
    const int gmax = cols / kC3Q4GroupSize;
    const uint8_t* prow = packed + static_cast<size_t>(row) *
                                       (static_cast<size_t>(gmax) * kC3Q4GroupBytes);
    __nv_bfloat16* orow = out + static_cast<size_t>(row) * static_cast<size_t>(cols);
    if ((reinterpret_cast<uintptr_t>(orow) & (sizeof(uint4) - 1u)) == 0u) {
        // the STRATA_DQ_FAST path: 8 groups per warp iteration, 4 lanes per group
        for (int g0 = 0; g0 < gmax; g0 += 8) {
            const int gq = g0 + (lane >> 2);          // this quartet's group within the batch of 8
            const int g = gq < gmax ? gq : gmax - 1;  // a tail quartet re-reads the last group
            const int t = lane & 3;                   // 8 values = the group's 4 packed bytes 4*t..
            const uint8_t* grp = prow + static_cast<size_t>(g) * kC3Q4GroupBytes;
            float s = 0.0f;
            if (t == 0) {  // the group's FP16 scale, 2 bytes LE, one decode, quartet-wide
                const unsigned sb = static_cast<unsigned>(__ldg(grp)) |
                                    (static_cast<unsigned>(__ldg(grp + 1)) << 8);
                s = __half2float(__ushort_as_half(static_cast<unsigned short>(sb)));
            }
            s = __shfl_sync(0xFFFFFFFFu, s, lane & ~3);  // one decode, every lane of the quartet uses it
            const uint32_t word =
                static_cast<uint32_t>(__ldg(grp + 2 + t * 4)) |
                (static_cast<uint32_t>(__ldg(grp + 3 + t * 4)) << 8) |
                (static_cast<uint32_t>(__ldg(grp + 4 + t * 4)) << 16) |
                (static_cast<uint32_t>(__ldg(grp + 5 + t * 4)) << 24);
            uint32_t pairs[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned byte = (word >> (i * 8)) & 0xFFu;  // columns 8t+2i (lo) and 8t+2i+1 (hi)
                const int q0 = c3_q4g32_nibble_q(byte & 0xFu);
                const int q1 = c3_q4g32_nibble_q(byte >> 4);
                const __nv_bfloat162 p = __floats2bfloat162_rn(static_cast<float>(q0) * s,
                                                               static_cast<float>(q1) * s);
                pairs[i] = static_cast<uint32_t>(__bfloat16_as_ushort(p.x)) |
                           (static_cast<uint32_t>(__bfloat16_as_ushort(p.y)) << 16);
            }
            if (gq < gmax) {
                *reinterpret_cast<uint4*>(orow + static_cast<size_t>(g) * kC3Q4GroupSize +
                                          static_cast<size_t>(t) * 8u) =
                    make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
            }
        }
        return;
    }
    // the scalar fallback: the previous shape, one lane per column (an unaligned d_out)
    for (int g = 0; g < gmax; ++g) {
        const uint8_t* grp = prow + static_cast<size_t>(g) * kC3Q4GroupBytes;
        float s = 0.0f;
        if (lane == 0) {
            const unsigned sb = static_cast<unsigned>(__ldg(grp)) |
                                (static_cast<unsigned>(__ldg(grp + 1)) << 8);
            s = __half2float(__ushort_as_half(static_cast<unsigned short>(sb)));
        }
        s = __shfl_sync(0xFFFFFFFFu, s, 0);
        const unsigned byte = __ldg(grp + 2 + (lane >> 1));
        const unsigned nib = (byte >> ((lane & 1u) << 2)) & 0xFu;
        const int q = c3_q4g32_nibble_q(nib);
        orow[static_cast<size_t>(g) * kC3Q4GroupSize + static_cast<size_t>(lane)] =
            __float2bfloat16(static_cast<float>(q) * s);
    }
}

cudaError_t c3_q4g32_cuda_dequant_bf16(const uint8_t* __restrict__ d_packed,
                                       __nv_bfloat16* __restrict__ d_out, int cols, int n_rows,
                                       cudaStream_t stream) {
    if (d_packed == nullptr || d_out == nullptr) return cudaErrorInvalidValue;
    if (n_rows <= 0 || !c3_q4g32_cols_ok(cols)) return cudaErrorInvalidValue;
    const int block = 128;  // 4 warps = 4 rows per block
    const unsigned grid = static_cast<unsigned>((n_rows + (block / 32) - 1) / (block / 32));
    c3_q4g32_dequant_bf16_kernel<<<dim3(grid), dim3(static_cast<unsigned>(block)), 0, stream>>>(
        d_packed, d_out, cols, n_rows);
    return cudaGetLastError();
}

#endif  // C3_Q4G32_CUDA_IMPLEMENTATION

}  // namespace quant
}  // namespace strata::cascade3
