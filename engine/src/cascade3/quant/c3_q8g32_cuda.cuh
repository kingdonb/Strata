// engine/src/cascade3/quant/c3_q8g32_cuda.cuh - Cascade-3 Q8G32 GPU kernels (spike for
// v2 trunk + lm_head quantization, ticket spt_01mad6fz4fyb2nwp6w1zh1p8vr).
//
// Two cleanroom primitives, matching c3_q4g32_cuda.cuh's stream and inclusion contract:
//   1. c3_q8g32_gemv_kernel: warp-per-row decode GEMV reading packed Q8G32 bytes straight
//      out of VRAM (4 warps/block = 4 rows/block, lane l owns column 32*g + l, hardware
//      __half2float scale broadcast, __shfl_down_sync 16/8/4/2/1 reduction).
//   2. c3_q8g32_dequant_bf16_kernel: 128-bit uint4 coalesced Q8G32 -> BF16 dequantizer
//      (4 lanes per 32-element group, each lane writes 8 BF16 elements = 1 uint4 store)
//      feeding cuBLAS BF16 Tensor Core GEMMs on chunked prefill.
//
// Zero default stream, zero allocations, zero third-party / ggml code.  Exactly one .cu
// defines C3_Q8G32_CUDA_IMPLEMENTATION before including this header (c3_q8g32_cuda.cu).
#pragma once

#include "c3_q8g32.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::cascade3 {
namespace quant {

#ifndef C3_Q8G32_CUDA_CHECK
#define C3_Q8G32_CUDA_CHECK(call)                                          \
    do {                                                                   \
        const cudaError_t c3_q8g32_check_rc_ = (call);                     \
        if (c3_q8g32_check_rc_ != cudaSuccess) return c3_q8g32_check_rc_;  \
    } while (0)
#endif

__global__ void c3_q8g32_gemv_kernel(const uint8_t* __restrict__ packed,
                                     const float* __restrict__ x, float* __restrict__ out,
                                     int cols, int n_rows);

__global__ void c3_q8g32_dequant_bf16_kernel(const uint8_t* __restrict__ packed,
                                             __nv_bfloat16* __restrict__ out, int cols,
                                             int n_rows);

cudaError_t c3_q8g32_cuda_gemv(const uint8_t* packed, const float* x, float* out, int cols,
                               int n_rows, cudaStream_t stream);

cudaError_t c3_q8g32_cuda_dequant_bf16(const uint8_t* packed, __nv_bfloat16* out, int cols,
                                       int n_rows, cudaStream_t stream);

#ifdef C3_Q8G32_CUDA_IMPLEMENTATION

__device__ __forceinline__ float c3_q8g32_load_scale(const uint8_t* gp) {
    const uint16_t bits = static_cast<uint16_t>(__ldg(gp)) |
                          (static_cast<uint16_t>(__ldg(gp + 1)) << 8);
    return __half2float(__ushort_as_half(bits));
}

__global__ void c3_q8g32_gemv_kernel(const uint8_t* __restrict__ packed,
                                     const float* __restrict__ x, float* __restrict__ out,
                                     int cols, int n_rows) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= n_rows) return;

    const int n_groups = cols / kC3Q8GroupSize;
    const size_t rb = static_cast<size_t>(n_groups) * kC3Q8GroupBytes;
    const uint8_t* rp = packed + static_cast<size_t>(row) * rb;
    float acc = 0.0f;

    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* gp = rp + static_cast<size_t>(g) * kC3Q8GroupBytes;
        float scale = 0.0f;
        if (lane == 0) scale = c3_q8g32_load_scale(gp);
        scale = __shfl_sync(0xffffffffu, scale, 0);
        const int8_t q = static_cast<int8_t>(__ldg(gp + 2 + lane));
        const float xv = __ldg(x + g * kC3Q8GroupSize + lane);
        acc = fmaf(static_cast<float>(q) * scale, xv, acc);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) out[row] = acc;
}

__global__ void c3_q8g32_dequant_bf16_kernel(const uint8_t* __restrict__ packed,
                                             __nv_bfloat16* __restrict__ out, int cols,
                                             int n_rows) {
    // 4 lanes per 32-element group; each lane produces 8 BF16 values packed into one uint4.
    const int n_groups = cols / kC3Q8GroupSize;
    const size_t total_quads = static_cast<size_t>(n_rows) * static_cast<size_t>(n_groups) * 4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total_quads) return;

    const int lane_in_grp = static_cast<int>(tid & 3u);
    const size_t grp_global = tid >> 2;
    const int row = static_cast<int>(grp_global / static_cast<size_t>(n_groups));
    const int g = static_cast<int>(grp_global - static_cast<size_t>(row) * n_groups);

    const uint8_t* gp = packed + (static_cast<size_t>(row) * n_groups + g) * kC3Q8GroupBytes;
    const float scale = c3_q8g32_load_scale(gp);
    const int8_t* qp = reinterpret_cast<const int8_t*>(gp + 2 + lane_in_grp * 8);

    uint32_t packed_bf16[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float w0 = static_cast<float>(__ldg(qp + i * 2 + 0)) * scale;
        const float w1 = static_cast<float>(__ldg(qp + i * 2 + 1)) * scale;
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(w0, w1);
        packed_bf16[i] = *reinterpret_cast<const uint32_t*>(&b2);
    }

    const size_t out_elem =
        (static_cast<size_t>(row) * cols) + static_cast<size_t>(g * kC3Q8GroupSize + lane_in_grp * 8);
    *reinterpret_cast<uint4*>(out + out_elem) =
        make_uint4(packed_bf16[0], packed_bf16[1], packed_bf16[2], packed_bf16[3]);
}

cudaError_t c3_q8g32_cuda_gemv(const uint8_t* packed, const float* x, float* out, int cols,
                               int n_rows, cudaStream_t stream) {
    if (packed == nullptr || x == nullptr || out == nullptr || !c3_q8g32_cols_ok(cols) ||
        n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    constexpr int kWarpsPerBlock = 4;
    constexpr int kThreads = kWarpsPerBlock * 32;
    const int grid = (n_rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    c3_q8g32_gemv_kernel<<<grid, kThreads, 0, stream>>>(packed, x, out, cols, n_rows);
    return cudaGetLastError();
}

cudaError_t c3_q8g32_cuda_dequant_bf16(const uint8_t* packed, __nv_bfloat16* out, int cols,
                                       int n_rows, cudaStream_t stream) {
    if (packed == nullptr || out == nullptr || !c3_q8g32_cols_ok(cols) || n_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    if ((reinterpret_cast<uintptr_t>(out) & 15u) != 0) return cudaErrorInvalidValue;
    const int n_groups = cols / kC3Q8GroupSize;
    const size_t total_quads = static_cast<size_t>(n_rows) * static_cast<size_t>(n_groups) * 4;
    constexpr int kThreads = 256;
    const int grid = static_cast<int>((total_quads + kThreads - 1) / kThreads);
    c3_q8g32_dequant_bf16_kernel<<<grid, kThreads, 0, stream>>>(packed, out, cols, n_rows);
    return cudaGetLastError();
}

#endif  // C3_Q8G32_CUDA_IMPLEMENTATION

}  // namespace quant
}  // namespace strata::cascade3
