// engine/src/cascade3/gpu/c3_gpu_engine.cu - the one translation unit of the Cascade-3
// GPU execution engine (c3_gpu_engine.hpp carries the interface and the CPU-checkable
// pieces; this file compiles the whole CUDA side).
//
// What one decode_step(slot, token, ...) enqueues, in order, on the caller's stream (the
// missed experts' H2D copies ride the engine's H2D stream underneath, see the 'E' bullet):
//
//   0. the token's embedding row (BF16) -> the residual stream (FP32);
//   1. per block: the fused pre-norm kernel (the RMSNorm writes BOTH norm outputs - the
//      FP32 row the Q4G32 routed GEMVs read and the BF16 mirror the cuBLAS projections
//      read - and folds the previous block's residual add in from the second block on,
//      writing the updated stream back to d_x_ in place; no separate f32_to_bf16 or
//      residual-add launches), then the mixer;
//      - 'M': cuBLAS in_proj (BF16 [10304 x 2688] -> FP32 [10304]) into the sibling
//        scratch layout (ip | conv_out | dt | decay | y), then the existing
//        c3_mamba2_{conv_decode,dt_decay,ssm_decode,gated_norm}_kernel, then cuBLAS
//        out_proj ([2688 x 4096]);
//      - '*': cuBLAS q/k/v ([4096|256|256] x 2688), the KV append kernel (BF16 planes at
//        the slot's current position), the existing c3_attn_decode_kernel (the token sees
//        itself: the launch's cache_pos is the position plus one), then cuBLAS o
//        ([2688 x 4096]);
//      - 'E': cuBLAS gate ([128 x 2688]), the sigmoid kernel, the existing
//        c3_moe_route_topk_kernel (the biased top-6; the ids come back to the host - the
//        step's one sync per MoE block - to drive the expert cache), then the host splits
//        the six distinct experts into resident hits and misses: a pool at least top-6
//        deep seats every miss's LRU slot up front (this token's hits and in-flight miss
//        slots pinned for the pass), starts the first two miss copies on the H2D stream
//        and runs the hits and the shared expert on the caller's stream underneath, then
//        each miss waits its copy's event and runs the up/down pair - cuBLAS GEMVs on the
//        checkpoint's BF16 bytes (expert_dtype BF16), or the Q4G32 warp-per-row GEMV
//        straight over the pack's packed bytes with the FP32 inputs (expert_dtype Q4G32,
//        no dequant scratch; the resident HITS run as two batched launches - all hits' up
//        projections in one launch with the squ_relu pass fused into its store, then all
//        hits' down projections in one launch into their original combine rows, the
//        activations living in the prefill-only d_moe_h_chunk_ scratch) - with the
//        existing c3_moe_squ_relu kernel between a miss's pair, and
//        the down into the expert's original row of the combine buffer (experts are
//        immutable, so a reseat is a relabel, never a write-back); a shallower pool keeps
//        the old inline path, a miss copying on the caller's stream right before its pair;
//        the shared expert the same way into its own buffer, always BF16/cuBLAS with the
//        squ_relu pass and its BF16 mirror fused into one launch; the
//        combine kernel sums the six rows in selection order and adds the shared output
//        last;
//   2. the final norm_f (the last block's residual add folded in, the BF16 mirror written
//      in the same pass - or, when the step wants no logits, the standalone residual add
//      keeps d_x_ at the full stream), cuBLAS lm_head ([131072 x 2688]), then one of three tails: the
//      two-kernel greedy argmax (the token id comes back through the pinned stage and the
//      stream is synchronized), the sampled path's full-row staging (want_logits_host), or
//      the on-card sampled decode (decode_step_sample_gpu): three small kernels sample
//      temperature / top-k / top-p from the row and copy back 4 bytes, with the exact host
//      sampler (gpu/c3_gpu_sampling.hpp) answering the -1 rows the card cannot.  The
//      chunked prefill's tail on its last token (prefill_chunk, need_logits) runs the same
//      greedy argmax, or - with sample params (a sampled request's prompt, so the old
//      trailing single-token decode_step disappears) - the same on-card sampled decode with
//      the same -1 staging; the KV position advances before either tail, and no tail touches
//      KV again.
//
// Every launch, every memcpy and every cuBLAS call names a stream - the caller's for
// compute, the engine's H2D stream for the expert copies that run underneath it (prefill's
// cold groups, decode's misses); the GEMV helper rebinds the handle per call
// (cublasSetStream), the helper launchers pass the stream to every <<<...>>>, and the two
// host readbacks are cudaMemcpyAsync on the caller's stream.  No default stream anywhere,
// no cudaDeviceSynchronize.
//
// The FP32 reduction orders differ from the CPU reference's (tree over serial, cuBLAS
// over the serial dot): the cuBLAS pieces and the RMSNorm/argmax kernels are parity by
// tolerance; the sibling kernels keep their own contracts.  The Mamba-2 SSM decode's state
// update stays a per-element fma, but its C*h dot reduces in warp-tree order (the
// coalesced warp-per-row shape), so the step is parity by tolerance too - measured against
// the previous kernel and the CPU reference within a few FP32 ulps (see the PR's parity
// run).
//
// Inclusion shape: the three sibling kernel headers and the Q4G32 GEMV header are included
// under their implementation macros (exactly the shape their own .cu files use), so the
// definitions - their kernels and host launchers, and this engine - all live in this one TU
// and the library links nothing but cudart and cublas.  A binary links this library OR any
// sibling c3_<name>_cuda library, never both.
#define C3_MAMBA2_CUDA_IMPLEMENTATION
#include "../mamba2/c3_mamba2_cuda.cuh"
#define C3_ATTN_CUDA_IMPLEMENTATION
#include "../attn/c3_attn_cuda.cuh"
#define C3_MOE_CUDA_IMPLEMENTATION
#include "../moe/c3_moe_cuda.cuh"
#define C3_Q4G32_CUDA_IMPLEMENTATION
#include "../quant/c3_q4g32_cuda.cuh"

#include "c3_gpu_engine.hpp"
#include "../c3_host_snap_cache.hpp"  // the KV host buffer's chunk order (the layout contract)
#include "../plan/c3_memory_plan.hpp" // the KV tier ladder (kv_initial_tier / kv_next_tier)

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::cascade3::gpu {

static_assert(C3MoeDims::kTopK <= quant::kC3Q4BatchMax,
              "the batched Q4G32 decode's pointer bundle must hold the router's top-k");

// The decode kernels' per-step scalars (C3StepScalars in the hpp): the direct road passes
// them as kernel arguments (C3StepArg), the captured CUDA-graph road reads them from the
// engine's device block through pointers the graph bakes (C3StepDev - a graph launch
// cannot change a kernel argument, but it cannot stop a kernel loading memory either).
// One kernel body serves both roads; the compiler folds what a kernel does not use.
struct C3StepArg {
    int pos_v = 0;
    int cache_pos_v = 0;
    int n_splits_v = 0;
    __device__ int pos() const { return pos_v; }
    __device__ int cache_pos() const { return cache_pos_v; }
    __device__ int n_splits() const { return n_splits_v; }
};
struct C3StepDev {
    const int* pos_p = nullptr;
    const int* cache_pos_p = nullptr;
    const int* n_splits_p = nullptr;
    __device__ int pos() const { return *pos_p; }
    __device__ int cache_pos() const { return *cache_pos_p; }
    __device__ int n_splits() const { return *n_splits_p; }
};

namespace {

// ---- file-local launchers: one cudaError_t per kernel, stream always explicit ----

cudaError_t c3_gpu_launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, int n,
                                      cudaStream_t stream) {
    if (src == nullptr || dst == nullptr || n <= 0) return cudaErrorInvalidValue;
    const int block = 256;
    int grid = (n + block - 1) / block;
    if (grid > 1024) grid = 1024;  // grid-stride: the tail elements loop
    c3_gpu_f32_to_bf16_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(src, dst, n);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_bf16_to_f32(const __nv_bfloat16* src, float* dst, int n,
                                      cudaStream_t stream) {
    if (src == nullptr || dst == nullptr || n <= 0) return cudaErrorInvalidValue;
    const int block = 256;
    int grid = (n + block - 1) / block;
    if (grid > 1024) grid = 1024;
    c3_gpu_bf16_to_f32_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(src, dst, n);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_residual_add(float* x, const float* m, int n, cudaStream_t stream) {
    if (x == nullptr || m == nullptr || n <= 0) return cudaErrorInvalidValue;
    const int block = 256;
    const int grid = (n + block - 1) / block;
    c3_gpu_residual_add_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(x, m, n);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_sigmoid(const float* logits, float* scores, int n, cudaStream_t stream) {
    if (logits == nullptr || scores == nullptr || n <= 0) return cudaErrorInvalidValue;
    const int block = 128;
    const int grid = (n + block - 1) / block;
    c3_gpu_sigmoid_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(logits, scores, n);
    return cudaGetLastError();
}

// One block, 256 threads, grid-stride inside the block: n is 2688 here.
cudaError_t c3_gpu_launch_rmsnorm(const float* x, const float* w, float* out, int n, float eps,
                                  cudaStream_t stream) {
    if (x == nullptr || w == nullptr || out == nullptr || n <= 0) return cudaErrorInvalidValue;
    c3_gpu_rmsnorm_kernel<<<dim3(1), dim3(256), 0, stream>>>(x, w, out, n, eps);
    return cudaGetLastError();
}

// The decode path's fused pre-norm: m (the previous block's d_m_out_) may be null on a
// step's first block.  One block, 256 threads: the single kernel's exact geometry.
cudaError_t c3_gpu_launch_rmsnorm_dual(float* x, const float* m, const float* w,
                                       float* out_f32, __nv_bfloat16* out_bf16, int n, float eps,
                                       cudaStream_t stream) {
    if (x == nullptr || w == nullptr || out_f32 == nullptr || out_bf16 == nullptr || n <= 0)
        return cudaErrorInvalidValue;
    c3_gpu_rmsnorm_dual_kernel<<<dim3(1), dim3(256), 0, stream>>>(x, m, w, out_f32, out_bf16, n, eps);
    return cudaGetLastError();
}

// The expert activations' squ_relu pass with the BF16 mirror folded in: one launch where
// c3_moe_cuda_squ_relu + c3_gpu_launch_f32_to_bf16 ran two (the shared expert, and the
// BF16 routed experts' up chain).
cudaError_t c3_gpu_launch_squ_relu_bf16(float* h, __nv_bfloat16* h_bf16, int n,
                                        cudaStream_t stream) {
    if (h == nullptr || h_bf16 == nullptr || n <= 0) return cudaErrorInvalidValue;
    const int block = 256;
    int grid = (n + block - 1) / block;
    if (grid > 4096) grid = 4096;  // grid-stride: the tail elements loop
    c3_gpu_squ_relu_bf16_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(h,
                                                                                           h_bf16,
                                                                                           n);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_kv_append(__nv_bfloat16* cache, int slot, int layer, int pos, int capacity,
                                    const float* k, const float* v, cudaStream_t stream) {
    if (cache == nullptr || k == nullptr || v == nullptr || capacity <= 0 || pos < 0 ||
        pos >= capacity)
        return cudaErrorInvalidValue;
    c3_gpu_kv_append_bf16_kernel<<<dim3(1), dim3((unsigned)C3AttnDims::kKVPerTokenPerLayer), 0, stream>>>(
        cache, slot, layer, pos, capacity, k, v);
    return cudaGetLastError();
}

// The graphs road's twin: the KV position comes from the engine's device scalar block
// (C3StepScalars::pos - the kernel loads it, a captured kernel argument would be frozen).
cudaError_t c3_gpu_launch_kv_append_dev(__nv_bfloat16* cache, int slot, int layer, int capacity,
                                        const int* pos_dev, const float* k, const float* v,
                                        cudaStream_t stream) {
    if (cache == nullptr || k == nullptr || v == nullptr || capacity <= 0 || pos_dev == nullptr)
        return cudaErrorInvalidValue;
    c3_gpu_kv_append_bf16_dev_kernel<<<dim3(1), dim3((unsigned)C3AttnDims::kKVPerTokenPerLayer), 0, stream>>>(
        cache, slot, layer, pos_dev, capacity, k, v);
    return cudaGetLastError();
}

// The quantized twin: the same one token, its 4 plane rows quantized per row (each row's
// 128 threads reduce max|v| through shared memory, the row's first thread rounds the scale
// to FP16 and re-reads it, every thread stores its byte and the first thread the scale).
template <int kKvQ, typename Step>  // 1 = Q8, 2 = FP8 (the storage selector, compile-time)
__global__ void c3_gpu_kv_append_q_kernel(uint8_t* __restrict__ data, uint16_t* __restrict__ scales,
                                          int slot, int layer, Step step, int capacity,
                                          const float* __restrict__ k, const float* __restrict__ v) {
    using A = C3AttnDims;
    constexpr int kRow = A::kHeadDim;        // 128 elements per plane row
    constexpr int kRows = 2 * A::kNKVHeads;  // K|V x 2 heads = 4 rows per token per layer
    constexpr float kQmax = kKvQ == 2 ? 448.0f : 127.0f;
    __shared__ float warp_max[16];           // 512 threads = 16 warps: the dot-reduce partials
    __shared__ float row_scale[kRows];       // the DECODED fp16 scale the encode divides by
    __shared__ uint16_t row_scale_bits[kRows];
    const int pos = step.pos();

    const int i = static_cast<int>(threadIdx.x);  // one thread per (row, element)
    const int row = i / kRow;
    const int d = i - row * kRow;
    const int kv = row / A::kNKVHeads;            // 0 = K, 1 = V
    const int head = row - kv * A::kNKVHeads;
    const int rest = head * kRow + d;             // the row's offset in the [kKVDim] k / v
    const float val = kv == 0 ? k[rest] : v[rest];

    const int warp = i >> 5;
    const int lane = i & 31;
    float a = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, off));
    if (lane == 0) warp_max[warp] = a;
    __syncthreads();
    if (i == row * kRow) {  // the row's first thread (its warps are [row*4, row*4+3])
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) m = fmaxf(m, warp_max[row * 4 + w]);
        const uint16_t sb = c3_kvq_scale_bits(m > 0.0f ? m / kQmax : 1.0f);
        row_scale_bits[row] = sb;
        row_scale[row] = c3_kvq_scale_f32(sb);  // the encode divides by the DECODED scale
    }
    __syncthreads();

    const float s = row_scale[row];
    const size_t dbase = c3_kvq_data_plane_base(slot, layer, kv, head, capacity) +
                         (size_t)pos * (size_t)kRow + (size_t)d;
    if (kKvQ == 2) {
        data[dbase] = c3_kvq_e4m3_encode(val / s);  // the format saturates at +-448
    } else {
        const int q = static_cast<int>(rintf(val / s));
        const int qc = q > 127 ? 127 : (q < -127 ? -127 : q);
        data[dbase] = static_cast<uint8_t>(static_cast<int8_t>(qc));
    }
    if (d == 0)
        scales[c3_kvq_scale_plane_base(slot, layer, kv, head, capacity) + pos] = row_scale_bits[row];
}

cudaError_t c3_gpu_launch_moe_combine(const float* obuf, const float* shared_out, const float* w,
                                      float* out, int d_model, int top_k, cudaStream_t stream) {
    if (obuf == nullptr || shared_out == nullptr || w == nullptr || out == nullptr || d_model <= 0 ||
        top_k <= 0)
        return cudaErrorInvalidValue;
    const int block = 256;
    const int grid = (d_model + block - 1) / block;
    c3_gpu_moe_combine_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(
        obuf, shared_out, w, out, d_model, top_k);
    return cudaGetLastError();
}

// (The greedy tail's launcher lives beside the kernels below; the header declares it.)

// ---- the chunked prefill's launchers: the same shape rules the step's use ----

cudaError_t c3_gpu_launch_embed_gather(const __nv_bfloat16* embed, const int* tokens, float* x,
                                       int d_model, int n_tokens, cudaStream_t stream) {
    if (embed == nullptr || tokens == nullptr || x == nullptr || d_model <= 0 || n_tokens <= 0)
        return cudaErrorInvalidValue;
    const int block = 256;
    int grid = (n_tokens * d_model + block - 1) / block;
    if (grid > 1024) grid = 1024;  // grid-stride: the tail rows loop
    c3_gpu_embed_gather_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(
        embed, tokens, x, d_model, n_tokens);
    return cudaGetLastError();
}

// One token per block, 256 threads: the single-token kernel's exact reduce, token-indexed.
cudaError_t c3_gpu_launch_rmsnorm_batch(const float* x, const float* w, float* out, int n, float eps,
                                        int n_tokens, cudaStream_t stream) {
    if (x == nullptr || w == nullptr || out == nullptr || n <= 0 || n_tokens <= 0)
        return cudaErrorInvalidValue;
    c3_gpu_rmsnorm_batch_kernel<<<dim3((unsigned)n_tokens), dim3(256), 0, stream>>>(x, w, out, n, eps);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_kv_append_chunk(__nv_bfloat16* cache, int slot, int layer, int pos,
                                          int capacity, const float* k, const float* v,
                                          int n_tokens, cudaStream_t stream) {
    if (cache == nullptr || k == nullptr || v == nullptr || capacity <= 0 || n_tokens <= 0 ||
        pos < 0 || pos + n_tokens > capacity)
        return cudaErrorInvalidValue;
    const int block = 256;
    int grid = (n_tokens * C3AttnDims::kKVPerTokenPerLayer + block - 1) / block;
    if (grid > 1024) grid = 1024;
    c3_gpu_kv_append_chunk_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(
        cache, slot, layer, pos, capacity, k, v, n_tokens);
    return cudaGetLastError();
}

// The quantized twin: one block per (chunk token, plane row), 128 threads = the row's
// elements - the single-token kernel's per-row scale reduce, token-indexed by the grid.
template <int kKvQ>
__global__ void c3_gpu_kv_append_chunk_q_kernel(uint8_t* __restrict__ data,
                                                uint16_t* __restrict__ scales, int slot, int layer,
                                                int pos, int capacity, const float* __restrict__ k,
                                                const float* __restrict__ v, int n_tokens) {
    using A = C3AttnDims;
    constexpr int kRow = A::kHeadDim;
    constexpr float kQmax = kKvQ == 2 ? 448.0f : 127.0f;
    __shared__ float warp_max[4];  // 128 threads = 4 warps
    __shared__ float s_shared;
    __shared__ uint16_t sb_shared;

    const int t = static_cast<int>(blockIdx.x);   // the chunk token
    if (t >= n_tokens) return;
    const int row = static_cast<int>(blockIdx.y);  // 0..3 = K|V x 2 heads
    const int kv = row / A::kNKVHeads;
    const int head = row - kv * A::kNKVHeads;
    const int d = static_cast<int>(threadIdx.x);   // 0..127, the row's element
    const int warp = d >> 5;
    const int lane = d & 31;
    const float val = kv == 0 ? k[(size_t)t * (size_t)A::kKVDim + (size_t)head * kRow + d]
                              : v[(size_t)t * (size_t)A::kKVDim + (size_t)head * kRow + d];

    float a = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, off));
    if (lane == 0) warp_max[warp] = a;
    __syncthreads();
    if (d == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) m = fmaxf(m, warp_max[w]);
        sb_shared = c3_kvq_scale_bits(m > 0.0f ? m / kQmax : 1.0f);
        s_shared = c3_kvq_scale_f32(sb_shared);
    }
    __syncthreads();

    const float s = s_shared;
    const size_t dbase = c3_kvq_data_plane_base(slot, layer, kv, head, capacity) +
                         (size_t)(pos + t) * (size_t)kRow + (size_t)d;
    if (kKvQ == 2) {
        data[dbase] = c3_kvq_e4m3_encode(val / s);
    } else {
        const int q = static_cast<int>(rintf(val / s));
        const int qc = q > 127 ? 127 : (q < -127 ? -127 : q);
        data[dbase] = static_cast<uint8_t>(static_cast<int8_t>(qc));
    }
    if (d == 0)
        scales[c3_kvq_scale_plane_base(slot, layer, kv, head, capacity) + pos + t] = sb_shared;
}

// (The chunked attention's launcher, c3_gpu_launch_attn_prefill, lives beside the tile
// kernel it launches, after the kernels - declared in the hpp for the parity test.)

cudaError_t c3_gpu_launch_moe_gather_rows(const __nv_bfloat16* x, const int* perm, __nv_bfloat16* xg,
                                          int cols, int top_k, int n_rows, cudaStream_t stream) {
    if (x == nullptr || perm == nullptr || xg == nullptr || cols <= 0 || top_k <= 0 || n_rows <= 0)
        return cudaErrorInvalidValue;
    const int block = 256;
    int grid = (n_rows * cols + block - 1) / block;
    if (grid > 1024) grid = 1024;
    c3_gpu_moe_gather_rows_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(
        x, perm, xg, cols, top_k, n_rows);
    return cudaGetLastError();
}

// The prefill hybrid's FP32 variant: the same perm convention (row = perm[p] / top_k),
// staging the light slots' x_norm rows for the CPU pool's D2H - the exact rows the
// count==1 GPU GEMV path reads, so a CPU-run row stays in the GPU rows' parity class.
cudaError_t c3_gpu_launch_moe_gather_rows_f32(const float* x, const int* perm, float* xg,
                                              int cols, int top_k, int n_rows,
                                              cudaStream_t stream) {
    if (x == nullptr || perm == nullptr || xg == nullptr || cols <= 0 || top_k <= 0 ||
        n_rows <= 0)
        return cudaErrorInvalidValue;
    const int block = 256;
    int grid = (n_rows * cols + block - 1) / block;
    if (grid > 1024) grid = 1024;
    c3_gpu_moe_gather_rows_f32_kernel<<<dim3((unsigned)grid), dim3((unsigned)block), 0, stream>>>(
        x, perm, xg, cols, top_k, n_rows);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_moe_combine_batch(const float* obuf, const float* shared_out,
                                            const float* w, const int* perm_inv, float* out,
                                            int d_model, int top_k, int n_tokens,
                                            cudaStream_t stream) {
    if (obuf == nullptr || shared_out == nullptr || w == nullptr || perm_inv == nullptr ||
        out == nullptr || d_model <= 0 || top_k <= 0 || n_tokens <= 0)
        return cudaErrorInvalidValue;
    const dim3 grid((unsigned)((d_model + 255) / 256), (unsigned)n_tokens);
    c3_gpu_moe_combine_batch_kernel<<<grid, dim3(256), 0, stream>>>(obuf, shared_out, w, perm_inv,
                                                                    out, d_model, top_k, n_tokens);
    return cudaGetLastError();
}

}  // namespace

// The quantized KV append launchers: external linkage (declared in the hpp - the parity
// test drives them against the host quantizer's bytes; the engine calls them from the
// decode step and the chunked prefill).  Their kernels live in the anonymous namespace
// above; the launchers pick the storage instantiation from the dtype.
cudaError_t c3_gpu_launch_kv_append_q(uint8_t* data, uint16_t* scales, int slot, int layer,
                                      int pos, int capacity, const float* k, const float* v,
                                      C3KvDtype dtype, cudaStream_t stream) {
    if (data == nullptr || scales == nullptr || k == nullptr || v == nullptr || capacity <= 0 ||
        pos < 0 || pos >= capacity)
        return cudaErrorInvalidValue;
    C3StepArg st;
    st.pos_v = pos;
    if (dtype == C3KvDtype::FP8)
        c3_gpu_kv_append_q_kernel<2>
            <<<dim3(1), dim3((unsigned)C3AttnDims::kKVPerTokenPerLayer), 0, stream>>>(
                data, scales, slot, layer, st, capacity, k, v);
    else
        c3_gpu_kv_append_q_kernel<1>
            <<<dim3(1), dim3((unsigned)C3AttnDims::kKVPerTokenPerLayer), 0, stream>>>(
                data, scales, slot, layer, st, capacity, k, v);
    return cudaGetLastError();
}

// The graphs road's twin: the position comes from the engine's device scalar block.
cudaError_t c3_gpu_launch_kv_append_q_dev(uint8_t* data, uint16_t* scales, int slot, int layer,
                                          int capacity, const int* pos_dev, const float* k,
                                          const float* v, C3KvDtype dtype, cudaStream_t stream) {
    if (data == nullptr || scales == nullptr || k == nullptr || v == nullptr || capacity <= 0 ||
        pos_dev == nullptr)
        return cudaErrorInvalidValue;
    C3StepDev st;
    st.pos_p = pos_dev;
    if (dtype == C3KvDtype::FP8)
        c3_gpu_kv_append_q_kernel<2>
            <<<dim3(1), dim3((unsigned)C3AttnDims::kKVPerTokenPerLayer), 0, stream>>>(
                data, scales, slot, layer, st, capacity, k, v);
    else
        c3_gpu_kv_append_q_kernel<1>
            <<<dim3(1), dim3((unsigned)C3AttnDims::kKVPerTokenPerLayer), 0, stream>>>(
                data, scales, slot, layer, st, capacity, k, v);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_kv_append_chunk_q(uint8_t* data, uint16_t* scales, int slot, int layer,
                                            int pos, int capacity, const float* k, const float* v,
                                            int n_tokens, C3KvDtype dtype, cudaStream_t stream) {
    if (data == nullptr || scales == nullptr || k == nullptr || v == nullptr || capacity <= 0 ||
        n_tokens <= 0 || pos < 0 || pos + n_tokens > capacity)
        return cudaErrorInvalidValue;
    const dim3 grid((unsigned)n_tokens, (unsigned)(2 * C3AttnDims::kNKVHeads));
    if (dtype == C3KvDtype::FP8)
        c3_gpu_kv_append_chunk_q_kernel<2><<<grid, dim3((unsigned)C3AttnDims::kHeadDim), 0, stream>>>(
            data, scales, slot, layer, pos, capacity, k, v, n_tokens);
    else
        c3_gpu_kv_append_chunk_q_kernel<1><<<grid, dim3((unsigned)C3AttnDims::kHeadDim), 0, stream>>>(
            data, scales, slot, layer, pos, capacity, k, v, n_tokens);
    return cudaGetLastError();
}

// ---- the kernels ----

__global__ void c3_gpu_f32_to_bf16_kernel(const float* __restrict__ src,
                                          __nv_bfloat16* __restrict__ dst, int n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = __float2bfloat16(src[i]);  // round to nearest even, as the cache helper does
}

__global__ void c3_gpu_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src,
                                          float* __restrict__ dst, int n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = __bfloat162float(src[i]);
}

__global__ void c3_gpu_residual_add_kernel(float* __restrict__ x, const float* __restrict__ m,
                                           int n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) x[i] += m[i];
}

__global__ void c3_gpu_sigmoid_kernel(const float* __restrict__ logits, float* __restrict__ scores,
                                      int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) scores[i] = 1.0f / (1.0f + expf(-logits[i]));  // the router's FP32 sigmoid
}

// The pre-norm RMSNorm, c3_forward.hpp's c3_rmsnorm on the card: out = w * (x * inv) with
// inv = 1/sqrt(mean(x^2) + eps) - the eps inside the sqrt, so a zero vector norms to
// zero.  The sum of squares reduces over the block's threads (the CPU reference sums
// serially; the values agree to FP32 rounding).  One block handles the whole n.
__global__ void c3_gpu_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                      float* __restrict__ out, int n, float eps) {
    __shared__ float warp_red[32];  // the warps' partial sums (blockDim <= 1024)
    __shared__ float inv_rms;       // thread 0's result, broadcast
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sq += x[i] * x[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_red[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        const int warps = ((int)blockDim.x + 31) >> 5;
        for (int wi = 0; wi < warps; ++wi) total += warp_red[wi];
        inv_rms = 1.0f / sqrtf(total / (float)n + eps);  // sqrt + divide, not rsqrtf: the CPU's form
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = w[i] * (x[i] * inv_rms);
}

// The decode path's pre-norm, the single kernel above with the two staging launches folded
// in: an optional residual add (m, null on a block whose predecessor left nothing to add)
// and the BF16 mirror the BF16/cuBLAS projections read - the f32_to_bf16 launch over the
// same 2688 floats and its full re-read of out_f32 both disappear.  The updated residual
// stream is written back to x IN PLACE: d_x_ must leave every block holding the pre-final-
// norm stream (debug_read_hidden's contract, and the chunked-vs-sequential parity reads
// it).  Same shape, same reduce order, same expressions as the single kernel - a float's
// store/load roundtrip is exact, so the folded add's t and the BF16 conversion of the
// normed value are the old kernels' own bits.  The m-null branch stays separate from the
// add branch so a pure norm never touches x (an x[i] + 0.0f would flip -0.0 to +0.0).
__global__ void c3_gpu_rmsnorm_dual_kernel(float* __restrict__ x, const float* __restrict__ m,
                                           const float* __restrict__ w, float* __restrict__ out_f32,
                                           __nv_bfloat16* __restrict__ out_bf16, int n, float eps) {
    __shared__ float warp_red[32];  // the warps' partial sums (blockDim <= 1024)
    __shared__ float inv_rms;       // thread 0's result, broadcast
    float sq = 0.0f;
    if (m == nullptr) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) sq += x[i] * x[i];
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float t = x[i] + m[i];
            sq += t * t;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_red[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        const int warps = ((int)blockDim.x + 31) >> 5;
        for (int wi = 0; wi < warps; ++wi) total += warp_red[wi];
        inv_rms = 1.0f / sqrtf(total / (float)n + eps);  // sqrt + divide, not rsqrtf: the CPU's form
    }
    __syncthreads();
    if (m == nullptr) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = w[i] * (x[i] * inv_rms);
            out_f32[i] = v;
            out_bf16[i] = __float2bfloat16(v);
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float t = x[i] + m[i];
            x[i] = t;  // the residual add's in-place write, folded in
            const float v = w[i] * (t * inv_rms);
            out_f32[i] = v;
            out_bf16[i] = __float2bfloat16(v);
        }
    }
}

// The expert activations' squ_relu pass with the BF16 mirror folded in: h[i] = max(h[i], 0)^2
// (c3_moe_squ_relu_kernel's expression) and h_bf16[i] = bf16(that) in one launch - the
// separate f32_to_bf16 over the same floats and its re-read of h disappear.  The old pair's
// composition on the same value (the intermediate r is what the old pair stored and
// re-read), so the bits are unchanged.
__global__ void c3_gpu_squ_relu_bf16_kernel(float* __restrict__ h,
                                            __nv_bfloat16* __restrict__ h_bf16, int n) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = h[i];
        const float r = v > 0.0f ? v * v : 0.0f;
        h[i] = r;
        h_bf16[i] = __float2bfloat16(r);
    }
}

// Appends one token's K and V ([kv_dim] each, [kv_head][head_dim]) to the slot's BF16
// planes for `layer` at `pos` - c3_attn_cache_append's write, one kernel instead of four
// copies.  One thread per (K|V, head, dim) element of the token, 512 threads.
__global__ void c3_gpu_kv_append_bf16_kernel(__nv_bfloat16* __restrict__ cache, int slot, int layer,
                                             int pos, int capacity, const float* __restrict__ k,
                                             const float* __restrict__ v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C3AttnDims::kKVPerTokenPerLayer) return;
    const int kv = i / (C3AttnDims::kNKVHeads * C3AttnDims::kHeadDim);          // 0 = K, 1 = V
    const int rest = i - kv * (C3AttnDims::kNKVHeads * C3AttnDims::kHeadDim);   // head * 128 + d
    const int head = rest / C3AttnDims::kHeadDim;
    const int d = rest - head * C3AttnDims::kHeadDim;
    const float val = kv == 0 ? k[rest] : v[rest];
    const size_t base = c3_attn_kv_plane_base(slot, layer, kv, head, C3AttnDims::kNLayers,
                                              C3AttnDims::kNKVHeads, capacity, C3AttnDims::kHeadDim);
    cache[base + (size_t)pos * (size_t)C3AttnDims::kHeadDim + (size_t)d] = __float2bfloat16(val);
}

// The graphs road's twin: the KV position loads from the engine's device scalar block
// (C3StepScalars::pos) instead of a kernel argument a captured graph would freeze.
__global__ void c3_gpu_kv_append_bf16_dev_kernel(__nv_bfloat16* __restrict__ cache, int slot,
                                                 int layer, const int* __restrict__ pos,
                                                 int capacity, const float* __restrict__ k,
                                                 const float* __restrict__ v) {
    const int pos_i = *pos;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C3AttnDims::kKVPerTokenPerLayer) return;
    const int kv = i / (C3AttnDims::kNKVHeads * C3AttnDims::kHeadDim);          // 0 = K, 1 = V
    const int rest = i - kv * (C3AttnDims::kNKVHeads * C3AttnDims::kHeadDim);   // head * 128 + d
    const int head = rest / C3AttnDims::kHeadDim;
    const int d = rest - head * C3AttnDims::kHeadDim;
    const float val = kv == 0 ? k[rest] : v[rest];
    const size_t base = c3_attn_kv_plane_base(slot, layer, kv, head, C3AttnDims::kNLayers,
                                              C3AttnDims::kNKVHeads, capacity, C3AttnDims::kHeadDim);
    cache[base + (size_t)pos_i * (size_t)C3AttnDims::kHeadDim + (size_t)d] = __float2bfloat16(val);
}

// The MoE block's combination, c3_moe_block's step 6 on the card: out = (the routed rows
// weighted and summed left to right in selection order) + the shared expert's output.
// One thread per hidden element; the weights are the router's (on the card).
__global__ void c3_gpu_moe_combine_kernel(const float* __restrict__ obuf,
                                          const float* __restrict__ shared_out,
                                          const float* __restrict__ w, float* __restrict__ out,
                                          int d_model, int top_k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_model) return;
    float acc = w[0] * obuf[i];
    for (int k = 1; k < top_k; ++k)
        acc += w[k] * obuf[(size_t)k * (size_t)d_model + (size_t)i];
    out[i] = acc + shared_out[i];
}

// ---- the argmax (the greedy pick; ties go to the lower logit index, as c3_argmax does) ----

namespace {

__device__ __forceinline__ bool c3_gpu_argmax_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

}  // namespace

__global__ void c3_gpu_argmax_partial_kernel(const float* __restrict__ logits,
                                             C3GpuArgmaxPartial* __restrict__ partials, int n) {
    __shared__ float s_v[32];
    __shared__ int s_i[32];
    __shared__ int s_nf[32];
    float best_v = __int_as_float(0xff800000);  // -inf
    int best_i = -1;
    int nf = 0;  // this thread's share of the row's non-finite logits (the F5 flag)
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = logits[i];
        if (!isfinite(v)) nf = 1;  // the flag rides the same read every logit already gets
        if (c3_gpu_argmax_better(v, i, best_v, best_i)) {
            best_v = v;
            best_i = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
        nf |= __shfl_down_sync(0xffffffffu, nf, off);
        if (c3_gpu_argmax_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
        s_nf[warp] = nf;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int warps = ((int)blockDim.x + 31) >> 5;
        int block_nf = s_nf[0];
        for (int wi = 1; wi < warps; ++wi) {
            block_nf |= s_nf[wi];
            if (c3_gpu_argmax_better(s_v[wi], s_i[wi], best_v, best_i)) {
                best_v = s_v[wi];
                best_i = s_i[wi];
            }
        }
        partials[blockIdx.x].v = best_v;
        partials[blockIdx.x].i = best_i;
        partials[blockIdx.x].non_finite = block_nf;
    }
}

__global__ void c3_gpu_argmax_final_kernel(const C3GpuArgmaxPartial* __restrict__ partials,
                                           int* __restrict__ out, int* __restrict__ nf_out,
                                           int n_partials) {
    __shared__ float s_v[kC3GpuMaxArgmaxBlocks];
    __shared__ int s_i[kC3GpuMaxArgmaxBlocks];
    const int tid = threadIdx.x;
    float best_v = __int_as_float(0xff800000);
    int best_i = -1;
    if (tid < n_partials) {
        best_v = partials[tid].v;
        best_i = partials[tid].i;
    }
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();
    if (tid == 0) {
        int nf = 0;  // the row's non-finite OR, from the partials (every logit was read)
        for (int p = 0; p < n_partials; ++p) {
            nf |= partials[p].non_finite;
            if (p > 0 && c3_gpu_argmax_better(s_v[p], s_i[p], best_v, best_i)) {
                best_v = s_v[p];
                best_i = s_i[p];
            }
        }
        // A NaN logit never wins a comparison (as in the CPU scan); the degenerate
        // nothing-won case answers token 0, the CPU's answer for an empty best.  The flag
        // is what lets the host refuse the whole row (the CPU road's non_finite_logits).
        out[0] = best_i < 0 ? 0 : best_i;
        if (nf_out != nullptr) *nf_out = nf;
    }
}

// The greedy tail's launcher: the partial pass over the whole row, then the final reduce.
// *nf_out (nullable) takes the row's non-finite OR - the F5 flag the tail readback copies
// beside the token, so the host can refuse the row like the CPU road does.
cudaError_t c3_gpu_launch_argmax(const float* logits, int n, C3GpuArgmaxPartial* partials,
                                 int n_blocks, int* out, int* nf_out, cudaStream_t stream) {
    if (logits == nullptr || partials == nullptr || out == nullptr || n <= 0 || n_blocks <= 0 ||
        n_blocks > kC3GpuMaxArgmaxBlocks)
        return cudaErrorInvalidValue;
    c3_gpu_argmax_partial_kernel<<<dim3((unsigned)n_blocks), dim3(256), 0, stream>>>(logits, partials, n);
    C3_GPU_CUDA_CHECK(cudaGetLastError());
    c3_gpu_argmax_final_kernel<<<dim3(1), dim3((unsigned)n_blocks), 0, stream>>>(
        partials, out, nf_out, n_blocks);
    return cudaGetLastError();
}

// ---- the sampled decode (temperature / top-k / top-p on the card) ----
//
// The card answers a sampled step from the lm_head row d_logits_ already holds and
// copies back 4 bytes (the greedy readback's slot): a global max, an exact global
// exp-sum that also collects the candidates past the cutoff, then one block sorts the
// candidates and draws.  A distribution the scratch cannot answer exactly (more than
// kC3SampleMaxCand candidates, or a nucleus reaching past the cutoff) writes -1 and the
// caller re-asks the exact host sampler with the same draw.  Mirror of
// c3_gpu_sample_token (gpu/c3_gpu_sampling.hpp): same knobs, same branch order, same
// tie rules - the GPU path differs from the host's floats only where a parallel reduce
// does, and never where that could move the pick (the guard sends those to the host).

// K1b: the exp-sum's anchor - the row max, reduced from the argmax partials' values (the
// same shape the greedy final kernel runs, keeping the float).
__global__ void c3_gpu_sample_max_final_kernel(const C3GpuArgmaxPartial* __restrict__ partials,
                                               C3GpuSampleState* __restrict__ state,
                                               int* __restrict__ nf_out, int n_partials) {
    __shared__ float s_v[kC3GpuMaxArgmaxBlocks];
    const int tid = threadIdx.x;
    float best = __int_as_float(0xff800000);  // -inf
    if (tid < n_partials) best = partials[tid].v;
    s_v[tid] = best;
    __syncthreads();
    if (tid == 0) {
        int nf = 0;  // the row's non-finite OR, from the partials (every logit was read)
        for (int p = 0; p < n_partials; ++p) {
            nf |= partials[p].non_finite;
            if (p > 0 && s_v[p] > best) best = s_v[p];
        }
        state->zmax = best;
        if (nf_out != nullptr) *nf_out = nf;
    }
}

// K2: the exact global exp-sum and the candidate collect.  131072 / (128*256) = 4
// elements per thread; each block reduces its exp terms in double and atomicAdds once,
// while the threads whose exp term passed the cutoff claim a candidate slot.  The count
// keeps growing past the cap even where the store is dropped - the pick kernel reads a
// count above kC3SampleMaxCand as the clean overflow flag.
__global__ void c3_gpu_sample_sum_kernel(const float* __restrict__ logits,
                                         C3GpuSampleState* __restrict__ state,
                                         C3GpuSampleCand* __restrict__ cand, float inv_t, int n) {
    __shared__ double s_sum[8];  // 256 threads = 8 warps
    const int tid = threadIdx.x;
    const float zmax = state->zmax;
    double sum = 0.0;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        const float s = (logits[i] - zmax) * inv_t;
        const double e = static_cast<double>(expf(s));
        sum += e;
        if (s > kC3SampleLogitCutoff) {
            const int slot = atomicAdd(&state->count, 1);
            if (slot < kC3SampleMaxCand) cand[slot] = C3GpuSampleCand{static_cast<float>(e), i};
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        double b = lane < 8 ? s_sum[lane] : 0.0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) b += __shfl_down_sync(0xffu, b, off);
        if (lane == 0) atomicAdd(&state->sum, b);
    }
}

// K3: one block sorts the candidates and draws.  Shared memory holds up to
// kC3SampleMaxCand pairs (8 KiB); 256 threads run the bitonic network, thread 0 runs the
// cutoffs and the draw (sequential cum, the host sampler's shape).
__global__ void c3_gpu_sample_pick_kernel(C3GpuSampleState* __restrict__ state,
                                          C3GpuSampleCand* __restrict__ cand, float top_p,
                                          int top_k, float u, int* __restrict__ out) {
    __shared__ C3GpuSampleCand s_cand[kC3SampleMaxCand];
    __shared__ int s_count;
    __shared__ double s_sum;
    __shared__ double s_cum[8];
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_count = state->count;
        s_sum = state->sum;
    }
    __syncthreads();
    const int count = s_count;
    const double sum_exp = s_sum;
    if (count <= 0 || count > kC3SampleMaxCand) {
        // Nothing passed the filter, or the overflow the sum kernel flagged: only the
        // exact host sampler can answer this row.
        if (tid == 0) *out = -1;
        return;
    }
    int padded = 1;
    while (padded < count) padded <<= 1;
    for (int i = tid; i < padded; i += blockDim.x) {
        s_cand[i] = i < count ? cand[i] : C3GpuSampleCand{-1.0f, INT_MAX};  // pads sort last
    }
    __syncthreads();
    // In-place bitonic sort, descending by p, ties to the lower id - a total order, so
    // the sum kernel's atomic collection order cannot move the answer (and the lower-id
    // tie rule is what the host sampler's argmax/fallback contract keeps).
    for (int k = 2; k <= padded; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            __syncthreads();
            for (int i = tid; i < padded; i += blockDim.x) {
                const int l = i ^ j;
                if (l > i) {
                    const C3GpuSampleCand a = s_cand[i];
                    const C3GpuSampleCand b = s_cand[l];
                    const bool a_first = a.p > b.p || (a.p == b.p && a.id < b.id);
                    const bool desc = (i & k) == 0;  // flipped directions: the array ends descending
                    if (a_first != desc) {
                        s_cand[i] = b;
                        s_cand[l] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    // Normalize (the host sampler divides by the same (float) sum) and reduce the
    // all-candidate mass the guard reads.
    double local = 0.0;
    for (int i = tid; i < count; i += blockDim.x) {
        const float pj = s_cand[i].p / static_cast<float>(sum_exp);
        s_cand[i].p = pj;
        local += pj;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xffffffffu, local, off);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_cum[warp] = local;
    __syncthreads();
    if (tid != 0) return;
    double cand_cum = 0.0;
    for (int w = 0; w < 8; ++w) cand_cum += s_cum[w];
    // top-k, then top-p (the crossing token kept, at least one) - the CPU branch order.
    int kept = (top_k > 0 && count < top_k) ? count : (top_k > 0 ? top_k : count);
    bool crossed = false;
    if (top_p < 1.0f) {
        double cum = 0.0;
        int i = 0;
        for (; i < kept; ++i) {
            cum += s_cand[i].p;
            if (cum >= static_cast<double>(top_p)) {
                ++i;
                crossed = true;
                break;
            }
        }
        kept = kept < i ? kept : (i > 0 ? i : 1);
    }
    // The correctness guard: the nucleus reaches past the collected candidates (or the
    // no-cutoff path would draw over a tail the cutoff dropped) - only the exact host
    // sampler can answer, so the caller is sent the sentinel.
    const bool guard = (top_p < 1.0f && !crossed && (top_k <= 0 || count < top_k)) ||
                       (top_p >= 1.0f && top_k <= 0 && cand_cum < 1.0 - 1e-3);
    if (guard) {
        *out = -1;
        return;
    }
    if (top_p >= 1.0f && top_k <= 0) {
        // The host sampler's no-cutoff road walks the FULL-vocab CDF in token-id order
        // with the raw draw - not the sorted order this block holds - so the pick is
        // replicated here in id order: re-sort by id (pads, INT_MAX, land last), then
        // accumulate.  The sub-cutoff tail the id walk skips only shifts a boundary by
        // its own mass, which the guard above held under 1e-3 (realistically ~1e-6), so
        // a draw lands in that sliver with that probability - the parity rows keep
        // margins far above it.  The float-dust tail of the host's walk answers the
        // row max, which the prob sort left at the head.
        const int argmax_id = s_cand[0].id;
        for (int k = 2; k <= padded; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                __syncthreads();
                for (int i = tid; i < padded; i += blockDim.x) {
                    const int l = i ^ j;
                    if (l > i) {
                        const C3GpuSampleCand a = s_cand[i];
                        const C3GpuSampleCand b = s_cand[l];
                        const bool a_first = a.id < b.id;
                        const bool desc = (i & k) == 0;
                        if (a_first != desc) {
                            s_cand[i] = b;
                            s_cand[l] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        double acc = 0.0;
        int pick = argmax_id;
        for (int k = 0; k < count; ++k) {
            acc += s_cand[k].p;
            if (u < acc) {
                pick = s_cand[k].id;
                break;
            }
        }
        *out = pick;
        return;
    }
    double kept_sum = 0.0;
    for (int i = 0; i < kept; ++i) kept_sum += s_cand[i].p;
    const double target = static_cast<double>(u) * kept_sum;
    double acc = 0.0;
    int pick = s_cand[kept - 1].id;
    for (int i = 0; i < kept; ++i) {
        acc += s_cand[i].p;
        if (target < acc) {
            pick = s_cand[i].id;
            break;
        }
    }
    *out = pick;
}

// The three sampled-decode kernels in stream order: the state's reset (one 16-byte
// memset), the row max off the argmax partial kernel, the exp-sum + candidate collect,
// then the sort + draw.  The parity test drives this exact production entry on synthetic
// rows; decode_step_sample_gpu wraps it after the trunk.
cudaError_t c3_gpu_run_sample_kernels(const float* logits, int n, const C3SampleParams& p, float u,
                                      C3GpuArgmaxPartial* partials, int n_blocks,
                                      C3GpuSampleState* state, C3GpuSampleCand* cand, int* out,
                                      int* nf_out, cudaStream_t stream) {
    if (logits == nullptr || partials == nullptr || state == nullptr || cand == nullptr ||
        out == nullptr || stream == nullptr || n <= 0 || n_blocks <= 0 ||
        n_blocks > kC3GpuMaxArgmaxBlocks)
        return cudaErrorInvalidValue;
    if (p.temperature <= 0.0f) return cudaErrorInvalidValue;  // greedy never takes this road
    C3_GPU_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(C3GpuSampleState), stream));
    c3_gpu_argmax_partial_kernel<<<dim3((unsigned)n_blocks), dim3(256), 0, stream>>>(logits, partials, n);
    C3_GPU_CUDA_CHECK(cudaGetLastError());
    c3_gpu_sample_max_final_kernel<<<dim3(1), dim3((unsigned)n_blocks), 0, stream>>>(partials, state,
                                                                                     nf_out,
                                                                                     n_blocks);
    C3_GPU_CUDA_CHECK(cudaGetLastError());
    c3_gpu_sample_sum_kernel<<<dim3(kC3SampleBlocks), dim3(256), 0, stream>>>(
        logits, state, cand, 1.0f / p.temperature, n);
    C3_GPU_CUDA_CHECK(cudaGetLastError());
    c3_gpu_sample_pick_kernel<<<dim3(1), dim3(256), 0, stream>>>(state, cand, p.top_p, p.top_k, u,
                                                                 out);
    return cudaGetLastError();
}

// ---- the chunked prefill's kernels ----

// The chunk's embedding rows: x[t][d] = f32(embed[tokens[t]][d]) - the step's bf16->f32
// row conversion, token-indexed.  Same rounding, so a chunk token's residual stream starts
// where the step's would.
__global__ void c3_gpu_embed_gather_kernel(const __nv_bfloat16* __restrict__ embed,
                                           const int* __restrict__ tokens, float* __restrict__ x,
                                           int d_model, int n_tokens) {
    const int stride = gridDim.x * blockDim.x;
    const int total = n_tokens * d_model;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int t = i / d_model;
        x[i] = __bfloat162float(embed[(size_t)tokens[t] * (size_t)d_model + (size_t)(i - t * d_model)]);
    }
}

// The pre-norm RMSNorm over a whole chunk: one token per block, the step kernel's body
// and reduce order per token (the launch's block size is the step kernel's 256).
__global__ void c3_gpu_rmsnorm_batch_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                            float* __restrict__ out, int n, float eps) {
    __shared__ float warp_red[32];
    __shared__ float inv_rms;
    const size_t row = (size_t)blockIdx.x * (size_t)n;  // this block's token
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sq += x[row + i] * x[row + i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_red[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        const int warps = ((int)blockDim.x + 31) >> 5;
        for (int wi = 0; wi < warps; ++wi) total += warp_red[wi];
        inv_rms = 1.0f / sqrtf(total / (float)n + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[row + i] = w[i] * (x[row + i] * inv_rms);
}

// The Mamba-2 causal conv over the whole chunk: one thread per xBC channel, the 3-deep
// sliding window in registers.  The decode kernel's acc formula, tap order and silu are
// per token exactly; the state shifts in registers and lands in the slot's state once,
// after the last token.
__global__ void c3_gpu_conv_chunk_kernel(const float* __restrict__ conv_weight,
                                         const float* __restrict__ conv_bias,
                                         const float* __restrict__ ip, float* __restrict__ conv_out,
                                         float* __restrict__ conv_state, int n_tokens) {
    using D = C3Mamba2Dims;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D::kXBC) return;
    const float* taps = conv_weight + (size_t)c * D::kDConv;
    float* state = conv_state + (size_t)c * (D::kDConv - 1);
    float s0 = state[0], s1 = state[1], s2 = state[2];
    for (int t = 0; t < n_tokens; ++t) {
        const float x_new = ip[(size_t)t * (size_t)D::kInProjRows + (size_t)D::kDInner + (size_t)c];
        const float acc =
            conv_bias[c] + taps[0] * s0 + taps[1] * s1 + taps[2] * s2 + taps[3] * x_new;
        conv_out[(size_t)t * (size_t)D::kXBC + (size_t)c] = acc / (1.0f + expf(-acc));  // silu
        s0 = s1;
        s1 = s2;
        s2 = x_new;
    }
    state[0] = s0;
    state[1] = s1;
    state[2] = s2;
}

// dt/softplus/decay for every token of the chunk: the decode kernel's per-head math, one
// block per token.  The dt_raw rows live inside the chunk's in_proj output (the row's tail
// after z and xBC), so the kernel indexes ip with the row stride.
__global__ void c3_gpu_dt_decay_batch_kernel(const float* __restrict__ ip,
                                             const float* __restrict__ dt_bias,
                                             const float* __restrict__ a_log, float* __restrict__ dt_out,
                                             float* __restrict__ decay, int n_tokens) {
    using D = C3Mamba2Dims;
    const int t = blockIdx.x;
    const int h = threadIdx.x;
    if (t >= n_tokens || h >= D::kDt) return;
    const float d = ip[(size_t)t * (size_t)D::kInProjRows + (size_t)D::kDInner + (size_t)D::kXBC +
                       (size_t)h] +
                    dt_bias[h];
    const float softplus = d > 20.0f ? d : log1pf(expf(d));
    dt_out[(size_t)t * (size_t)D::kDt + (size_t)h] = softplus;
    decay[(size_t)t * (size_t)D::kDt + (size_t)h] = expf(softplus * (-expf(a_log[h])));
}

// The SSM recurrence over the whole chunk: one block per (head, dim) pair, one lane per
// state element (kDState = 128 lanes, the state element in a register for the whole
// chunk).  The elementwise state update is the decode kernel's formula and order exactly;
// only the y dot's reduce differs (block tree, not the decode kernel's serial loop) - the
// one tolerance-level piece of the recurrence, and the state (what the parity check gates
// tightest) is untouched by it.  The warp partials are double-buffered by token parity, so
// one __syncthreads per token orders them: the next token fills the other buffer, and the
// one after that cannot reach this buffer before the reader passed the intervening
// barriers - the partials, their order and the y sum stay the previous kernel's bitwise.
// The final state lands after the last token.
__global__ void c3_gpu_ssm_chunk_kernel(const float* __restrict__ conv_out,
                                        const float* __restrict__ dt, const float* __restrict__ decay,
                                        const float* __restrict__ d_skip, float* __restrict__ y,
                                        float* __restrict__ ssm_state, int n_tokens) {
    using D = C3Mamba2Dims;
    __shared__ float warp_red[2][D::kDState / 32];  // the 4 warps' dot partials, by token parity
    const int idx = blockIdx.x;                  // head * head_dim + dim
    const int s = threadIdx.x;                   // this lane's state element
    const int h = idx / D::kHeadDim;
    const int g = h / (D::kNHeads / D::kNGroups);
    float st = ssm_state[(size_t)idx * (size_t)D::kDState + (size_t)s];
    for (int t = 0; t < n_tokens; ++t) {
        const size_t co = (size_t)t * (size_t)D::kXBC;
        const float* b = conv_out + co + (size_t)D::kDInner + (size_t)g * (size_t)D::kDState;
        const float* c = conv_out + co + (size_t)D::kDInner + (size_t)D::kBC +
                         (size_t)g * (size_t)D::kDState;
        const float dec = decay[(size_t)t * (size_t)D::kDt + (size_t)h];
        const float dt_h = dt[(size_t)t * (size_t)D::kDt + (size_t)h];
        const float x = conv_out[co + (size_t)idx];
        st = dec * st + dt_h * b[s] * x;
        float p = c[s] * st;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffffu, p, off);
        if ((s & 31) == 0) warp_red[t & 1][s >> 5] = p;
        __syncthreads();
        if (s == 0) {
            float total = 0.0f;
#pragma unroll
            for (int wi = 0; wi < D::kDState / 32; ++wi) total += warp_red[t & 1][wi];
            y[(size_t)t * (size_t)D::kDInner + (size_t)idx] = total + d_skip[h] * x;
        }
        // no second barrier: token t + 1 writes the other buffer, and token t + 2's write to
        // this one waits behind the two barriers its reader passes in between
    }
    ssm_state[(size_t)idx * (size_t)D::kDState + (size_t)s] = st;
}

// The gated RMSNorm over the whole chunk: one (token, norm group) per block, the decode
// kernel's body and reduce order per group.  z is the chunk in_proj output's z half (the
// row's first kDInner elements, the row stride is kInProjRows).
__global__ void c3_gpu_gated_norm_batch_kernel(const float* __restrict__ ip,
                                               const float* __restrict__ norm_weight,
                                               float* __restrict__ y, float eps, int n_tokens) {
    using D = C3Mamba2Dims;
    __shared__ float warp_sums[D::kNormGroup / 32];
    const int t = blockIdx.y;
    if (t >= n_tokens) return;
    const int col = blockIdx.x * D::kNormGroup + threadIdx.x;  // within the row
    const size_t yr = (size_t)t * (size_t)D::kDInner + (size_t)col;
    const float zi = ip[(size_t)t * (size_t)D::kInProjRows + (size_t)col];
    const float gated = y[yr] * (zi / (1.0f + expf(-zi)));  // y * silu(z)

    float sq = gated * gated;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float p = (threadIdx.x < D::kNormGroup / 32) ? warp_sums[threadIdx.x] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffffu, p, off);
        if (threadIdx.x == 0) {
            const float ms = p / static_cast<float>(D::kNormGroup);
            warp_sums[0] = rsqrtf(ms + eps);
        }
    }
    __syncthreads();
    y[yr] = gated * warp_sums[0] * norm_weight[col];
}

// Appends the whole chunk's K and V to the slot's BF16 planes - the step's append at
// pos + t for every token t, one launch instead of n_tokens.
__global__ void c3_gpu_kv_append_chunk_kernel(__nv_bfloat16* __restrict__ cache, int slot, int layer,
                                              int pos, int capacity, const float* __restrict__ k,
                                              const float* __restrict__ v, int n_tokens) {
    using A = C3AttnDims;
    const int stride = gridDim.x * blockDim.x;
    const int total = n_tokens * A::kKVPerTokenPerLayer;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int t = i / A::kKVPerTokenPerLayer;
        const int rest = i - t * A::kKVPerTokenPerLayer;
        const int kv = rest / (A::kNKVHeads * A::kHeadDim);
        const int r2 = rest - kv * (A::kNKVHeads * A::kHeadDim);
        const int head = r2 / A::kHeadDim;
        const int d = r2 - head * A::kHeadDim;
        const float val = kv == 0 ? k[(size_t)t * (size_t)A::kKVDim + (size_t)r2]
                                  : v[(size_t)t * (size_t)A::kKVDim + (size_t)r2];
        const size_t base = c3_attn_kv_plane_base(slot, layer, kv, head, A::kNLayers, A::kNKVHeads,
                                                  capacity, A::kHeadDim);
        cache[base + (size_t)(pos + t) * (size_t)A::kHeadDim + (size_t)d] = __float2bfloat16(val);
    }
}

// The chunked prefill attention (GQA-shared, KV-tiled, Q-tiled): one block per (KV head,
// kQTile consecutive chunk tokens), 16 warps (512 threads) = all 16 Q heads of the KV group,
// each lane holding 4 elements of head_dim=128 in registers.  Each warp carries its kQTile
// query rows' q vectors and online-softmax accumulators entirely in registers - the row
// loops unroll, so the per-row arrays index with immediate offsets and stay out of local
// memory.  Tiles of 16 KV positions load cooperatively into shared memory once for the whole
// block (the 16 Q heads AND all kQTile query rows score them there), so the KV prefix is
// read from global VRAM kQTile times fewer times than the one-token-per-block shape this
// replaces, whose 512 per-chunk blocks each re-read the whole [0..pos+t] prefix (the
// long-context prefill drift: ~49 GiB of redundant KV reads per 512-token chunk at 16K
// context).  Zero extra VRAM: the same two shared tiles, no scratch.
//
// The causal cut is applied by range, not by masked scores: row r (token t_base + r) walks
// only [0, pos + t_base + r + 1), so every row's processed KV stream - values and op order -
// is exactly the one-token-per-block kernel's, and the outputs match it bit for bit.  Rows
// past the chunk's end (n_tokens % kQTile's leftover) load no q, score nothing, write
// nothing.
template <int kQTile>
__global__ void c3_gpu_attn_prefill_tiled_kernel(const __nv_bfloat16* __restrict__ cache,
                                                 const float* __restrict__ q,
                                                 float* __restrict__ out, int capacity, int pos,
                                                 int slot, int layer, float scale, int n_tokens) {
    using A = C3AttnDims;
    constexpr int kTile = 16;
    __shared__ __nv_bfloat16 s_k[kTile][A::kHeadDim];
    __shared__ __nv_bfloat16 s_v[kTile][A::kHeadDim];

    const int kvh = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * kQTile;
    if (t_base >= n_tokens) return;  // the grid is ceil-divided, so this never fires

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..15 = Q head offset within this KV group
    const int lane = tid & 31;   // 0..31 = 4 elements per lane (lane + 0/32/64/96)
    const int h = kvh * A::kQPerKV + warp;

    int rows = n_tokens - t_base;  // the block's query rows that exist (> 0 by the grid)
    if (rows > kQTile) rows = kQTile;

    float qv[kQTile][4];
#pragma unroll
    for (int r = 0; r < kQTile; ++r) {
        if (r < rows) {
            const float* qh =
                q + (size_t)(t_base + r) * (size_t)A::kQDim + (size_t)h * (size_t)A::kHeadDim;
            qv[r][0] = qh[lane];
            qv[r][1] = qh[lane + 32];
            qv[r][2] = qh[lane + 64];
            qv[r][3] = qh[lane + 96];
        }
    }

    const size_t k_base = c3_attn_kv_plane_base(slot, layer, 0, kvh, A::kNLayers, A::kNKVHeads,
                                                capacity, A::kHeadDim);
    const size_t v_base = c3_attn_kv_plane_base(slot, layer, 1, kvh, A::kNLayers, A::kNKVHeads,
                                                capacity, A::kHeadDim);

    const float neg_inf = __int_as_float(0xff800000);
    float m[kQTile], l[kQTile], acc[kQTile][4];
#pragma unroll
    for (int r = 0; r < kQTile; ++r) {
        m[r] = neg_inf;
        l[r] = 0.0f;
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
        acc[r][2] = 0.0f;
        acc[r][3] = 0.0f;
    }

    // The block's tiles cover the group's largest visible prefix (the last active row's);
    // row r's own scoring stops at its causal cut pos + t_base + r + 1.
    const int kv_end = pos + t_base + rows;
    for (int tile_start = 0; tile_start < kv_end; tile_start += kTile) {
        const int tile_len = (tile_start + kTile <= kv_end) ? kTile : (kv_end - tile_start);
        const int elems = tile_len * A::kHeadDim;
        for (int i = tid; i < elems; i += 512) {
            const int tk = i / A::kHeadDim;
            const int d = i - tk * A::kHeadDim;
            const size_t off = (size_t)(tile_start + tk) * (size_t)A::kHeadDim + (size_t)d;
            s_k[tk][d] = cache[k_base + off];
            s_v[tk][d] = cache[v_base + off];
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < kQTile; ++r) {
            if (r >= rows) continue;
            const int row_end = pos + t_base + r + 1;  // row r sees kv < row_end
            const int kv_stop =
                (tile_start + tile_len <= row_end) ? tile_len : (row_end - tile_start);
            if (kv_stop <= 0) continue;  // this whole tile is past row r's cut
            float mr = m[r], lr = l[r];
            float a0 = acc[r][0], a1 = acc[r][1], a2 = acc[r][2], a3 = acc[r][3];
            for (int tk = 0; tk < kv_stop; ++tk) {
                float prod = qv[r][0] * __bfloat162float(s_k[tk][lane]) +
                             qv[r][1] * __bfloat162float(s_k[tk][lane + 32]) +
                             qv[r][2] * __bfloat162float(s_k[tk][lane + 64]) +
                             qv[r][3] * __bfloat162float(s_k[tk][lane + 96]);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    prod += __shfl_down_sync(0xffffffffu, prod, off);
                const float s = __shfl_sync(0xffffffffu, prod, 0) * scale;
                const float m_new = fmaxf(mr, s);
                const float corr = expf(mr - m_new);
                const float p = expf(s - m_new);
                lr = lr * corr + p;
                mr = m_new;
                a0 = a0 * corr + p * __bfloat162float(s_v[tk][lane]);
                a1 = a1 * corr + p * __bfloat162float(s_v[tk][lane + 32]);
                a2 = a2 * corr + p * __bfloat162float(s_v[tk][lane + 64]);
                a3 = a3 * corr + p * __bfloat162float(s_v[tk][lane + 96]);
            }
            m[r] = mr;
            l[r] = lr;
            acc[r][0] = a0;
            acc[r][1] = a1;
            acc[r][2] = a2;
            acc[r][3] = a3;
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < kQTile; ++r) {
        if (r >= rows) continue;
        const float inv_l = 1.0f / l[r];
        float* oh = out + (size_t)(t_base + r) * (size_t)A::kQDim + (size_t)h * (size_t)A::kHeadDim;
        oh[lane] = acc[r][0] * inv_l;
        oh[lane + 32] = acc[r][1] * inv_l;
        oh[lane + 64] = acc[r][2] * inv_l;
        oh[lane + 96] = acc[r][3] * inv_l;
    }
}

// The shipped query-tile height.  4 is the default (zero spill by register budget, a 4x KV
// read cut); 8 ships only if its ptxas report is also spill-free AND it measures faster on
// the card.  Both heights compile (both launch helpers below are live code, so both
// instantiations exist and the register report covers both); a flip is this one constant.
inline constexpr int kC3GpuAttnPrefillBr = 4;

namespace {

// One tile height's launch (the grid: one block per (KV head, kQTile-token query tile)).
template <int kQTile>
cudaError_t c3_gpu_launch_attn_prefill_br(const __nv_bfloat16* cache, const float* q, float* out,
                                          int capacity, int pos, int slot, int layer, float scale,
                                          int n_tokens, cudaStream_t stream) {
    const dim3 grid((unsigned)C3AttnDims::kNKVHeads,
                    (unsigned)((n_tokens + kQTile - 1) / kQTile));
    c3_gpu_attn_prefill_tiled_kernel<kQTile>
        <<<grid, dim3((unsigned)(C3AttnDims::kQPerKV * 32)), 0, stream>>>(
            cache, q, out, capacity, pos, slot, layer, scale, n_tokens);
    return cudaGetLastError();
}

}  // namespace

// The chunked prefill's attention launcher (declared in the hpp: the parity test drives it
// on a synthetic cache, the way the sampled decode's parity test drives its entry).
cudaError_t c3_gpu_launch_attn_prefill(const __nv_bfloat16* cache, const float* q, float* out,
                                       int capacity, int pos, int slot, int layer, float scale,
                                       int n_tokens, cudaStream_t stream) {
    if (cache == nullptr || q == nullptr || out == nullptr || capacity <= 0 || n_tokens <= 0)
        return cudaErrorInvalidValue;
    if (slot < 0 || layer < 0 || layer >= C3AttnDims::kNLayers) return cudaErrorInvalidValue;
    if (pos < 0 || pos + n_tokens > capacity) return cudaErrorInvalidValue;
    if (kC3GpuAttnPrefillBr == 8)
        return c3_gpu_launch_attn_prefill_br<8>(cache, q, out, capacity, pos, slot, layer, scale,
                                                n_tokens, stream);
    return c3_gpu_launch_attn_prefill_br<4>(cache, q, out, capacity, pos, slot, layer, scale,
                                            n_tokens, stream);
}

// ---- the quantized twins (kKvQ: 1 = Q8 int8 rows, 2 = FP8 E4M3FN rows) ----
//
// The attention kernels' per-element decode: the storage code times the row scale.  Callers
// pass 1.0f and fold the row scale into the score / accumulator instead (one multiply per
// token) - the scale is uniform across the row's 128 elements.
template <int kKvQ>
__device__ __forceinline__ float c3_kvq_decode_byte(uint8_t b, float s) {
    if (kKvQ == 2) return s * c3_kvq_e4m3_decode(b);
    return s * static_cast<float>(static_cast<int8_t>(b));
}
//
// The same tile schedule as the bf16 kernel - one block per (KV head, kQTile-token query
// tile), the same causal cut by range, the same online-softmax op order - over the split
// data/scale planes: the tiles load 16 uint8 K/V rows (4 KiB of shared memory, half the
// bf16 shape) plus their 16 fp16 row scales, and the dequant folds into the scoring (the K
// scale multiplies the score once per token, the V scale the accumulated elements), so the
// only per-element cost over bf16 is the byte's decode instead of the bf16 convert.
template <int kQTile, int kKvQ>
__global__ void c3_gpu_kv_attn_prefill_q_kernel(const uint8_t* __restrict__ data,
                                                const uint16_t* __restrict__ scales,
                                                const float* __restrict__ q, float* __restrict__ out,
                                                int capacity, int pos, int slot, int layer,
                                                float scale, int n_tokens) {
    using A = C3AttnDims;
    constexpr int kTile = 16;
    __shared__ uint8_t s_k[kTile][A::kHeadDim];
    __shared__ uint8_t s_v[kTile][A::kHeadDim];
    __shared__ uint16_t s_ks[kTile];
    __shared__ uint16_t s_vs[kTile];

    const int kvh = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * kQTile;
    if (t_base >= n_tokens) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = kvh * A::kQPerKV + warp;

    int rows = n_tokens - t_base;
    if (rows > kQTile) rows = kQTile;

    float qv[kQTile][4];
#pragma unroll
    for (int r = 0; r < kQTile; ++r) {
        if (r < rows) {
            const float* qh =
                q + (size_t)(t_base + r) * (size_t)A::kQDim + (size_t)h * (size_t)A::kHeadDim;
            qv[r][0] = qh[lane];
            qv[r][1] = qh[lane + 32];
            qv[r][2] = qh[lane + 64];
            qv[r][3] = qh[lane + 96];
        }
    }

    const size_t k_base = c3_kvq_data_plane_base(slot, layer, 0, kvh, capacity);
    const size_t v_base = c3_kvq_data_plane_base(slot, layer, 1, kvh, capacity);
    const size_t ks_base = c3_kvq_scale_plane_base(slot, layer, 0, kvh, capacity);
    const size_t vs_base = c3_kvq_scale_plane_base(slot, layer, 1, kvh, capacity);

    const float neg_inf = __int_as_float(0xff800000);
    float m[kQTile], l[kQTile], acc[kQTile][4];
#pragma unroll
    for (int r = 0; r < kQTile; ++r) {
        m[r] = neg_inf;
        l[r] = 0.0f;
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
        acc[r][2] = 0.0f;
        acc[r][3] = 0.0f;
    }

    const int kv_end = pos + t_base + rows;
    for (int tile_start = 0; tile_start < kv_end; tile_start += kTile) {
        const int tile_len = (tile_start + kTile <= kv_end) ? kTile : (kv_end - tile_start);
        const int elems = tile_len * A::kHeadDim;
        for (int i = tid; i < elems; i += 512) {
            const int tk = i / A::kHeadDim;
            const int d = i - tk * A::kHeadDim;
            const size_t off = (size_t)(tile_start + tk) * (size_t)A::kHeadDim + (size_t)d;
            s_k[tk][d] = data[k_base + off];
            s_v[tk][d] = data[v_base + off];
        }
        if (tid < tile_len) {
            s_ks[tid] = scales[ks_base + tile_start + tid];
            s_vs[tid] = scales[vs_base + tile_start + tid];
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < kQTile; ++r) {
            if (r >= rows) continue;
            const int row_end = pos + t_base + r + 1;
            const int kv_stop =
                (tile_start + tile_len <= row_end) ? tile_len : (row_end - tile_start);
            if (kv_stop <= 0) continue;
            float mr = m[r], lr = l[r];
            float a0 = acc[r][0], a1 = acc[r][1], a2 = acc[r][2], a3 = acc[r][3];
            for (int tk = 0; tk < kv_stop; ++tk) {
                const float ksc = c3_kvq_scale_f32(s_ks[tk]) * scale;
                float prod = qv[r][0] * c3_kvq_decode_byte<kKvQ>(s_k[tk][lane], 1.0f) +
                             qv[r][1] * c3_kvq_decode_byte<kKvQ>(s_k[tk][lane + 32], 1.0f) +
                             qv[r][2] * c3_kvq_decode_byte<kKvQ>(s_k[tk][lane + 64], 1.0f) +
                             qv[r][3] * c3_kvq_decode_byte<kKvQ>(s_k[tk][lane + 96], 1.0f);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    prod += __shfl_down_sync(0xffffffffu, prod, off);
                // The row's scale is uniform across its 128 elements, so it folds out of the
                // int-dot: the score is the dot of the raw codes times (row scale x softmax).
                const float s = __shfl_sync(0xffffffffu, prod, 0) * ksc;
                const float m_new = fmaxf(mr, s);
                const float corr = expf(mr - m_new);
                const float p = expf(s - m_new);
                lr = lr * corr + p;
                mr = m_new;
                const float vs = c3_kvq_scale_f32(s_vs[tk]);
                const float pv = p * vs;
                a0 = a0 * corr + pv * c3_kvq_decode_byte<kKvQ>(s_v[tk][lane], 1.0f);
                a1 = a1 * corr + pv * c3_kvq_decode_byte<kKvQ>(s_v[tk][lane + 32], 1.0f);
                a2 = a2 * corr + pv * c3_kvq_decode_byte<kKvQ>(s_v[tk][lane + 64], 1.0f);
                a3 = a3 * corr + pv * c3_kvq_decode_byte<kKvQ>(s_v[tk][lane + 96], 1.0f);
            }
            m[r] = mr;
            l[r] = lr;
            acc[r][0] = a0;
            acc[r][1] = a1;
            acc[r][2] = a2;
            acc[r][3] = a3;
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < kQTile; ++r) {
        if (r >= rows) continue;
        const float inv_l = 1.0f / l[r];
        float* oh = out + (size_t)(t_base + r) * (size_t)A::kQDim + (size_t)h * (size_t)A::kHeadDim;
        oh[lane] = acc[r][0] * inv_l;
        oh[lane + 32] = acc[r][1] * inv_l;
        oh[lane + 64] = acc[r][2] * inv_l;
        oh[lane + 96] = acc[r][3] * inv_l;
    }
}

namespace {

// One tile height's quantized launch (the bf16 launcher's grid, over the split planes).
template <int kQTile>
cudaError_t c3_gpu_launch_attn_prefill_q_br(const uint8_t* data, const uint16_t* scales,
                                            const float* q, float* out, int capacity, int pos,
                                            int slot, int layer, float scale, int n_tokens,
                                            C3KvDtype dtype, cudaStream_t stream) {
    const dim3 grid((unsigned)C3AttnDims::kNKVHeads,
                    (unsigned)((n_tokens + kQTile - 1) / kQTile));
    if (dtype == C3KvDtype::FP8)
        c3_gpu_kv_attn_prefill_q_kernel<kQTile, 2>
            <<<grid, dim3((unsigned)(C3AttnDims::kQPerKV * 32)), 0, stream>>>(
                data, scales, q, out, capacity, pos, slot, layer, scale, n_tokens);
    else
        c3_gpu_kv_attn_prefill_q_kernel<kQTile, 1>
            <<<grid, dim3((unsigned)(C3AttnDims::kQPerKV * 32)), 0, stream>>>(
                data, scales, q, out, capacity, pos, slot, layer, scale, n_tokens);
    return cudaGetLastError();
}

}  // namespace

// The quantized prefill attention launcher (declared in the hpp: the parity test drives it
// the way it drives the bf16 entry).
cudaError_t c3_gpu_launch_attn_prefill_q(const uint8_t* data, const uint16_t* scales,
                                         const float* q, float* out, int capacity, int pos,
                                         int slot, int layer, float scale, int n_tokens,
                                         C3KvDtype dtype, cudaStream_t stream) {
    if (data == nullptr || scales == nullptr || q == nullptr || out == nullptr || capacity <= 0 ||
        n_tokens <= 0)
        return cudaErrorInvalidValue;
    if (slot < 0 || layer < 0 || layer >= C3AttnDims::kNLayers) return cudaErrorInvalidValue;
    if (pos < 0 || pos + n_tokens > capacity) return cudaErrorInvalidValue;
    if (kC3GpuAttnPrefillBr == 8)
        return c3_gpu_launch_attn_prefill_q_br<8>(data, scales, q, out, capacity, pos, slot, layer,
                                                  scale, n_tokens, dtype, stream);
    return c3_gpu_launch_attn_prefill_q_br<4>(data, scales, q, out, capacity, pos, slot, layer,
                                              scale, n_tokens, dtype, stream);
}

// FlashDecoding Split-K GQA decode attention (for cache_pos > 256):
// Pass 1: grid (kNKVHeads=2, n_splits), block 512 (16 warps = all 16 Q heads of the KV head).
// Each block reads 1/n_splits of the KV prefix in 16-token shared-memory tiles ONCE for all 16
// Q heads and writes (acc[0..127], m, l) into `partials` (reusing d_attn_heads_chunk_).
template <typename Step>
__global__ void c3_gpu_attn_decode_split_kernel(const __nv_bfloat16* __restrict__ cache,
                                                const float* __restrict__ q,
                                                float* __restrict__ partials, int capacity,
                                                Step step, int slot, int layer, float scale) {
    using A = C3AttnDims;
    constexpr int kTile = 16;
    __shared__ __nv_bfloat16 s_k[kTile][A::kHeadDim];
    __shared__ __nv_bfloat16 s_v[kTile][A::kHeadDim];
    const int cache_pos = step.cache_pos();
    const int n_splits = step.n_splits();

    const int kvh = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = kvh * A::kQPerKV + warp;

    const int per_split = (cache_pos + n_splits - 1) / n_splits;
    const int start = sp * per_split;
    const int end = (start + per_split < cache_pos) ? (start + per_split) : cache_pos;

    float* p_out = partials + ((size_t)sp * (size_t)A::kNHeads + (size_t)h) *
                                  (size_t)(A::kHeadDim + 2);
    const float neg_inf = __int_as_float(0xff800000);
    if (start >= end) {
        p_out[lane] = 0.0f;
        p_out[lane + 32] = 0.0f;
        p_out[lane + 64] = 0.0f;
        p_out[lane + 96] = 0.0f;
        if (lane == 0) {
            p_out[A::kHeadDim] = neg_inf;
            p_out[A::kHeadDim + 1] = 0.0f;
        }
        return;
    }

    const float* qh = q + (size_t)h * (size_t)A::kHeadDim;
    const float q0 = qh[lane];
    const float q1 = qh[lane + 32];
    const float q2 = qh[lane + 64];
    const float q3 = qh[lane + 96];

    const size_t k_base = c3_attn_kv_plane_base(slot, layer, 0, kvh, A::kNLayers, A::kNKVHeads,
                                                capacity, A::kHeadDim);
    const size_t v_base = c3_attn_kv_plane_base(slot, layer, 1, kvh, A::kNLayers, A::kNKVHeads,
                                                capacity, A::kHeadDim);

    float m = neg_inf;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int tile_start = start; tile_start < end; tile_start += kTile) {
        const int tile_len = (tile_start + kTile <= end) ? kTile : (end - tile_start);
        const int elems = tile_len * A::kHeadDim;
        for (int i = tid; i < elems; i += 512) {
            const int tk = i / A::kHeadDim;
            const int d = i - tk * A::kHeadDim;
            const size_t off = (size_t)(tile_start + tk) * (size_t)A::kHeadDim + (size_t)d;
            s_k[tk][d] = cache[k_base + off];
            s_v[tk][d] = cache[v_base + off];
        }
        __syncthreads();

        for (int tk = 0; tk < tile_len; ++tk) {
            float prod = q0 * __bfloat162float(s_k[tk][lane]) +
                         q1 * __bfloat162float(s_k[tk][lane + 32]) +
                         q2 * __bfloat162float(s_k[tk][lane + 64]) +
                         q3 * __bfloat162float(s_k[tk][lane + 96]);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffffu, prod, off);
            const float s = __shfl_sync(0xffffffffu, prod, 0) * scale;
            const float m_new = fmaxf(m, s);
            const float corr = expf(m - m_new);
            const float p = expf(s - m_new);
            l = l * corr + p;
            m = m_new;
            a0 = a0 * corr + p * __bfloat162float(s_v[tk][lane]);
            a1 = a1 * corr + p * __bfloat162float(s_v[tk][lane + 32]);
            a2 = a2 * corr + p * __bfloat162float(s_v[tk][lane + 64]);
            a3 = a3 * corr + p * __bfloat162float(s_v[tk][lane + 96]);
        }
        __syncthreads();
    }

    p_out[lane] = a0;
    p_out[lane + 32] = a1;
    p_out[lane + 64] = a2;
    p_out[lane + 96] = a3;
    if (lane == 0) {
        p_out[A::kHeadDim] = m;
        p_out[A::kHeadDim + 1] = l;
    }
}

// Pass 2: grid (kNHeads=32), block (kHeadDim=128) - merges the n_splits online-softmax states.
template <typename Step>
__global__ void c3_gpu_attn_decode_reduce_kernel(const float* __restrict__ partials,
                                                 float* __restrict__ out, Step step) {
    using A = C3AttnDims;
    const int n_splits = step.n_splits();
    const int h = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    const size_t stride = (size_t)A::kNHeads * (size_t)(A::kHeadDim + 2);
    const size_t h_off = (size_t)h * (size_t)(A::kHeadDim + 2);

    float m_max = __int_as_float(0xff800000);
    for (int sp = 0; sp < n_splits; ++sp) {
        const float* p = partials + (size_t)sp * stride + h_off;
        if (p[A::kHeadDim + 1] > 0.0f) m_max = fmaxf(m_max, p[A::kHeadDim]);
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float* p = partials + (size_t)sp * stride + h_off;
        const float l_sp = p[A::kHeadDim + 1];
        if (l_sp > 0.0f) {
            const float w = expf(p[A::kHeadDim] - m_max);
            l_sum += l_sp * w;
            acc += p[d] * w;
        }
    }
    out[(size_t)h * (size_t)A::kHeadDim + (size_t)d] = acc / l_sum;
}

// The quantized split-K twin: the same grid and online-softmax over the split data/scale
// planes, the row scales folded into the score (K) and the accumulator (V) - one multiply
// per token, the per-element decode replacing the bf16 convert.
template <int kKvQ, typename Step>
__global__ void c3_gpu_kv_attn_decode_split_q_kernel(const uint8_t* __restrict__ data,
                                                     const uint16_t* __restrict__ scales,
                                                     const float* __restrict__ q,
                                                     float* __restrict__ partials, int capacity,
                                                     Step step, int slot, int layer, float scale) {
    using A = C3AttnDims;
    constexpr int kTile = 16;
    __shared__ uint8_t s_k[kTile][A::kHeadDim];
    __shared__ uint8_t s_v[kTile][A::kHeadDim];
    __shared__ uint16_t s_ks[kTile];
    __shared__ uint16_t s_vs[kTile];
    const int cache_pos = step.cache_pos();
    const int n_splits = step.n_splits();

    const int kvh = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = kvh * A::kQPerKV + warp;

    const int per_split = (cache_pos + n_splits - 1) / n_splits;
    const int start = sp * per_split;
    const int end = (start + per_split < cache_pos) ? (start + per_split) : cache_pos;

    float* p_out = partials + ((size_t)sp * (size_t)A::kNHeads + (size_t)h) *
                                  (size_t)(A::kHeadDim + 2);
    const float neg_inf = __int_as_float(0xff800000);
    if (start >= end) {
        p_out[lane] = 0.0f;
        p_out[lane + 32] = 0.0f;
        p_out[lane + 64] = 0.0f;
        p_out[lane + 96] = 0.0f;
        if (lane == 0) {
            p_out[A::kHeadDim] = neg_inf;
            p_out[A::kHeadDim + 1] = 0.0f;
        }
        return;
    }

    const float* qh = q + (size_t)h * (size_t)A::kHeadDim;
    const float q0 = qh[lane];
    const float q1 = qh[lane + 32];
    const float q2 = qh[lane + 64];
    const float q3 = qh[lane + 96];

    const size_t k_base = c3_kvq_data_plane_base(slot, layer, 0, kvh, capacity);
    const size_t v_base = c3_kvq_data_plane_base(slot, layer, 1, kvh, capacity);
    const size_t ks_base = c3_kvq_scale_plane_base(slot, layer, 0, kvh, capacity);
    const size_t vs_base = c3_kvq_scale_plane_base(slot, layer, 1, kvh, capacity);

    float m = neg_inf;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int tile_start = start; tile_start < end; tile_start += kTile) {
        const int tile_len = (tile_start + kTile <= end) ? kTile : (end - tile_start);
        const int elems = tile_len * A::kHeadDim;
        for (int i = tid; i < elems; i += 512) {
            const int tk = i / A::kHeadDim;
            const int d = i - tk * A::kHeadDim;
            const size_t off = (size_t)(tile_start + tk) * (size_t)A::kHeadDim + (size_t)d;
            s_k[tk][d] = data[k_base + off];
            s_v[tk][d] = data[v_base + off];
        }
        if (tid < tile_len) {
            s_ks[tid] = scales[ks_base + tile_start + tid];
            s_vs[tid] = scales[vs_base + tile_start + tid];
        }
        __syncthreads();

        for (int tk = 0; tk < tile_len; ++tk) {
            const float ksc = c3_kvq_scale_f32(s_ks[tk]) * scale;
            float prod = q0 * c3_kvq_decode_byte<kKvQ>(s_k[tk][lane], 1.0f) +
                         q1 * c3_kvq_decode_byte<kKvQ>(s_k[tk][lane + 32], 1.0f) +
                         q2 * c3_kvq_decode_byte<kKvQ>(s_k[tk][lane + 64], 1.0f) +
                         q3 * c3_kvq_decode_byte<kKvQ>(s_k[tk][lane + 96], 1.0f);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffffu, prod, off);
            const float s = __shfl_sync(0xffffffffu, prod, 0) * ksc;
            const float m_new = fmaxf(m, s);
            const float corr = expf(m - m_new);
            const float p = expf(s - m_new);
            l = l * corr + p;
            m = m_new;
            const float pv = p * c3_kvq_scale_f32(s_vs[tk]);
            a0 = a0 * corr + pv * c3_kvq_decode_byte<kKvQ>(s_v[tk][lane], 1.0f);
            a1 = a1 * corr + pv * c3_kvq_decode_byte<kKvQ>(s_v[tk][lane + 32], 1.0f);
            a2 = a2 * corr + pv * c3_kvq_decode_byte<kKvQ>(s_v[tk][lane + 64], 1.0f);
            a3 = a3 * corr + pv * c3_kvq_decode_byte<kKvQ>(s_v[tk][lane + 96], 1.0f);
        }
        __syncthreads();
    }

    p_out[lane] = a0;
    p_out[lane + 32] = a1;
    p_out[lane + 64] = a2;
    p_out[lane + 96] = a3;
    if (lane == 0) {
        p_out[A::kHeadDim] = m;
        p_out[A::kHeadDim + 1] = l;
    }
}

// The quantized small-decode twin (the c3_attn_decode_kernel shape, cache_pos <= 256): one
// block per Q head, 128 threads, the whole visible prefix in one walk - the per-token scales
// fold the same way as the split kernel's.
template <int kKvQ, typename Step>
__global__ void c3_gpu_kv_attn_decode_small_q_kernel(const uint8_t* __restrict__ data,
                                                     const uint16_t* __restrict__ scales,
                                                     const float* __restrict__ q,
                                                     float* __restrict__ out, int capacity,
                                                     Step step, int slot, int layer,
                                                     float scale) {
    using A = C3AttnDims;
    __shared__ float warp_red[A::kHeadDim / 32];  // the 4 warps' dot partials
    __shared__ float bcast[3];                    // corr, p, and the V row's scale
    const int cache_pos = step.cache_pos();

    const int h = static_cast<int>(blockIdx.x);   // one block per Q head
    const int kvh = h / A::kQPerKV;               // GQA 16:1: the Q head's shared K/V
    const int d = static_cast<int>(threadIdx.x);  // this lane's element of head_dim
    const float* qh = q + static_cast<size_t>(h) * A::kHeadDim;
    const size_t k_base = c3_kvq_data_plane_base(slot, layer, 0, kvh, capacity);
    const size_t v_base = c3_kvq_data_plane_base(slot, layer, 1, kvh, capacity);
    const size_t ks_base = c3_kvq_scale_plane_base(slot, layer, 0, kvh, capacity);
    const size_t vs_base = c3_kvq_scale_plane_base(slot, layer, 1, kvh, capacity);

    const float neg_inf = __int_as_float(0xff800000);
    float m = neg_inf;
    float l = 0.0f;
    float acc = 0.0f;  // this lane's element of the head's accumulator

    for (int t = 0; t < cache_pos; ++t) {
        const uint8_t* kt = data + k_base + static_cast<size_t>(t) * A::kHeadDim;
        float prod = qh[d] * c3_kvq_decode_byte<kKvQ>(kt[d], 1.0f);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffffu, prod, off);
        if ((d & 31) == 0) warp_red[d >> 5] = prod;
        __syncthreads();
        if (d == 0) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < A::kHeadDim / 32; ++w) s += warp_red[w];
            s *= c3_kvq_scale_f32(scales[ks_base + t]) * scale;
            const float m_new = fmaxf(m, s);
            const float corr = expf(m - m_new);
            const float p = expf(s - m_new);
            l = l * corr + p;
            m = m_new;
            bcast[0] = corr;
            bcast[1] = p;
            bcast[2] = c3_kvq_scale_f32(scales[vs_base + t]);
        }
        __syncthreads();
        const uint8_t* vt = data + v_base + static_cast<size_t>(t) * A::kHeadDim;
        acc = acc * bcast[0] + (bcast[1] * bcast[2]) * c3_kvq_decode_byte<kKvQ>(vt[d], 1.0f);
    }

    __syncthreads();  // every lane's last read of bcast is done before thread 0 reuses it
    if (d == 0) bcast[0] = 1.0f / l;
    __syncthreads();
    out[static_cast<size_t>(h) * A::kHeadDim + d] = acc * bcast[0];
}

// The quantized decode's launchers (declared in the hpp: the parity test drives them the way
// it drives the prefill entries).  The split-K one is the decode path's entry at cache_pos
// > 256: pass 1 writes the per-split online-softmax states, pass 2 (the bf16 reduce, the
// cache never enters it) merges them.  The small one is the below-256 walk.
cudaError_t c3_gpu_launch_kv_attn_decode_split_q(const uint8_t* data, const uint16_t* scales,
                                                 const float* q, float* partials, float* out,
                                                 int capacity, int cache_pos, int slot, int layer,
                                                 float scale, int n_splits, C3KvDtype dtype,
                                                 cudaStream_t stream) {
    if (data == nullptr || scales == nullptr || q == nullptr || partials == nullptr ||
        out == nullptr || capacity <= 0 || cache_pos <= 0 || cache_pos > capacity ||
        n_splits <= 0)
        return cudaErrorInvalidValue;
    if (slot < 0 || layer < 0 || layer >= C3AttnDims::kNLayers) return cudaErrorInvalidValue;
    C3StepArg st;
    st.cache_pos_v = cache_pos;
    st.n_splits_v = n_splits;
    if (dtype == C3KvDtype::FP8)
        c3_gpu_kv_attn_decode_split_q_kernel<2>
            <<<dim3((unsigned)C3AttnDims::kNKVHeads, (unsigned)n_splits),
                dim3((unsigned)(C3AttnDims::kQPerKV * 32)), 0, stream>>>(
                data, scales, q, partials, capacity, st, slot, layer, scale);
    else
        c3_gpu_kv_attn_decode_split_q_kernel<1>
            <<<dim3((unsigned)C3AttnDims::kNKVHeads, (unsigned)n_splits),
                dim3((unsigned)(C3AttnDims::kQPerKV * 32)), 0, stream>>>(
                data, scales, q, partials, capacity, st, slot, layer, scale);
    C3_GPU_CUDA_CHECK(cudaGetLastError());
    C3StepArg rs;
    rs.n_splits_v = n_splits;
    c3_gpu_attn_decode_reduce_kernel<C3StepArg><<<dim3((unsigned)C3AttnDims::kNHeads),
                                                 dim3((unsigned)C3AttnDims::kHeadDim), 0, stream>>>(
        partials, out, rs);
    return cudaGetLastError();
}

// The graphs road's twin: the split kernel captures ONCE with the max grid (32 splits -
// the kernel reads n_splits from the device scalar block and the splits past it exit
// through the same start >= end path, whose empty partials the reduce never reads), so
// the captured reduction is the direct road's, bit for bit.
cudaError_t c3_gpu_launch_kv_attn_decode_split_q_dev(const uint8_t* data, const uint16_t* scales,
                                                     const float* q, float* partials, float* out,
                                                     int capacity, int slot, int layer, float scale,
                                                     C3KvDtype dtype, cudaStream_t stream,
                                                     const int* cache_pos_dev,
                                                     const int* n_splits_dev) {
    if (data == nullptr || scales == nullptr || q == nullptr || partials == nullptr ||
        out == nullptr || capacity <= 0 || cache_pos_dev == nullptr || n_splits_dev == nullptr)
        return cudaErrorInvalidValue;
    if (slot < 0 || layer < 0 || layer >= C3AttnDims::kNLayers) return cudaErrorInvalidValue;
    C3StepDev st;
    st.cache_pos_p = cache_pos_dev;
    st.n_splits_p = n_splits_dev;
    if (dtype == C3KvDtype::FP8)
        c3_gpu_kv_attn_decode_split_q_kernel<2>
            <<<dim3((unsigned)C3AttnDims::kNKVHeads, 32),
                dim3((unsigned)(C3AttnDims::kQPerKV * 32)), 0, stream>>>(
                data, scales, q, partials, capacity, st, slot, layer, scale);
    else
        c3_gpu_kv_attn_decode_split_q_kernel<1>
            <<<dim3((unsigned)C3AttnDims::kNKVHeads, 32),
                dim3((unsigned)(C3AttnDims::kQPerKV * 32)), 0, stream>>>(
                data, scales, q, partials, capacity, st, slot, layer, scale);
    C3_GPU_CUDA_CHECK(cudaGetLastError());
    C3StepDev rs;
    rs.n_splits_p = n_splits_dev;
    c3_gpu_attn_decode_reduce_kernel<C3StepDev><<<dim3((unsigned)C3AttnDims::kNHeads),
                                                 dim3((unsigned)C3AttnDims::kHeadDim), 0, stream>>>(
        partials, out, rs);
    return cudaGetLastError();
}

cudaError_t c3_gpu_launch_kv_attn_decode_small_q(const uint8_t* data, const uint16_t* scales,
                                                 const float* q, float* out, int capacity,
                                                 int cache_pos, int slot, int layer, float scale,
                                                 C3KvDtype dtype, cudaStream_t stream) {
    if (data == nullptr || scales == nullptr || q == nullptr || out == nullptr || capacity <= 0 ||
        cache_pos <= 0 || cache_pos > capacity)
        return cudaErrorInvalidValue;
    if (slot < 0 || layer < 0 || layer >= C3AttnDims::kNLayers) return cudaErrorInvalidValue;
    C3StepArg st;
    st.cache_pos_v = cache_pos;
    if (dtype == C3KvDtype::FP8)
        c3_gpu_kv_attn_decode_small_q_kernel<2>
            <<<dim3((unsigned)C3AttnDims::kNHeads), dim3((unsigned)C3AttnDims::kHeadDim), 0,
                stream>>>(data, scales, q, out, capacity, st, slot, layer, scale);
    else
        c3_gpu_kv_attn_decode_small_q_kernel<1>
            <<<dim3((unsigned)C3AttnDims::kNHeads), dim3((unsigned)C3AttnDims::kHeadDim), 0,
                stream>>>(data, scales, q, out, capacity, st, slot, layer, scale);
    return cudaGetLastError();
}

// The graphs road's twin: cache_pos loads from the device scalar block.
cudaError_t c3_gpu_launch_kv_attn_decode_small_q_dev(const uint8_t* data, const uint16_t* scales,
                                                     const float* q, float* out, int capacity,
                                                     int slot, int layer, float scale,
                                                     C3KvDtype dtype, cudaStream_t stream,
                                                     const int* cache_pos_dev) {
    if (data == nullptr || scales == nullptr || q == nullptr || out == nullptr || capacity <= 0 ||
        cache_pos_dev == nullptr)
        return cudaErrorInvalidValue;
    if (slot < 0 || layer < 0 || layer >= C3AttnDims::kNLayers) return cudaErrorInvalidValue;
    C3StepDev st;
    st.cache_pos_p = cache_pos_dev;
    if (dtype == C3KvDtype::FP8)
        c3_gpu_kv_attn_decode_small_q_kernel<2>
            <<<dim3((unsigned)C3AttnDims::kNHeads), dim3((unsigned)C3AttnDims::kHeadDim), 0,
                stream>>>(data, scales, q, out, capacity, st, slot, layer, scale);
    else
        c3_gpu_kv_attn_decode_small_q_kernel<1>
            <<<dim3((unsigned)C3AttnDims::kNHeads), dim3((unsigned)C3AttnDims::kHeadDim), 0,
                stream>>>(data, scales, q, out, capacity, st, slot, layer, scale);
    return cudaGetLastError();
}

// Gathers the chunk tokens' BF16 x_norm rows into the perm's order - the grouped expert
// GEMM's B matrix, one contiguous row range per expert group.
__global__ void c3_gpu_moe_gather_rows_kernel(const __nv_bfloat16* __restrict__ x,
                                              const int* __restrict__ perm,
                                              __nv_bfloat16* __restrict__ xg, int cols, int top_k,
                                              int n_rows) {
    const int stride = gridDim.x * blockDim.x;
    const long long total = (long long)n_rows * (long long)cols;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int p = (int)(i / cols);
        const int c = (int)(i - (long long)p * cols);
        xg[i] = x[(size_t)(perm[p] / top_k) * (size_t)cols + (size_t)c];
    }
}

// The prefill hybrid's FP32 gather (see its launcher above the BF16 one).
__global__ void c3_gpu_moe_gather_rows_f32_kernel(const float* __restrict__ x,
                                                  const int* __restrict__ perm,
                                                  float* __restrict__ xg, int cols, int top_k,
                                                  int n_rows) {
    const int stride = gridDim.x * blockDim.x;
    const long long total = (long long)n_rows * (long long)cols;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int p = (int)(i / cols);
        const int c = (int)(i - (long long)p * cols);
        xg[i] = x[(size_t)(perm[p] / top_k) * (size_t)cols + (size_t)c];
    }
}

// The MoE block's combination over the whole chunk, the step kernel's accumulation order
// per token (the routed rows weighted and summed left to right in selection order, then
// the shared expert's output).  The routed rows live in the flat obuf in the perm's order;
// perm_inv brings each (token, k) slot's row back.
__global__ void c3_gpu_moe_combine_batch_kernel(const float* __restrict__ obuf,
                                                const float* __restrict__ shared_out,
                                                const float* __restrict__ w,
                                                const int* __restrict__ perm_inv,
                                                float* __restrict__ out, int d_model, int top_k,
                                                int n_tokens) {
    const int t = blockIdx.y;
    if (t >= n_tokens) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d_model) return;
    const float* wt = w + (size_t)t * (size_t)top_k;
    const int* pi = perm_inv + (size_t)t * (size_t)top_k;
    float acc = wt[0] * obuf[(size_t)pi[0] * (size_t)d_model + (size_t)i];
    for (int k = 1; k < top_k; ++k)
        acc += wt[k] * obuf[(size_t)pi[k] * (size_t)d_model + (size_t)i];
    out[(size_t)t * (size_t)d_model + (size_t)i] = acc + shared_out[(size_t)t * (size_t)d_model + (size_t)i];
}

// ---- C3GpuConfig ----

// cascade3_default() is inline in c3_gpu_engine.hpp.


// ---- C3GpuBlas: every call binds its stream first ----

cublasStatus_t C3GpuBlas::gemv_bf16(const __nv_bfloat16* w, const __nv_bfloat16* x, float* y,
                                    int rows, int cols, cudaStream_t stream) const {
    if (handle == nullptr || w == nullptr || x == nullptr || y == nullptr || rows <= 0 || cols <= 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return CUBLAS_STATUS_MAPPING_ERROR;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // The row-major W[rows x cols] read as the column-major [cols x rows]: C = W_cm^T x,
    // one GemmEx, BF16 x BF16 with FP32 accumulate into the FP32 y.
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, 1, cols, &alpha, (const void*)w,
                        CUDA_R_16BF, cols, (const void*)x, CUDA_R_16BF, cols, &beta, (void*)y,
                        CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t C3GpuBlas::gemv_f32(const float* w, const float* x, float* y, int rows, int cols,
                                   cudaStream_t stream) const {
    if (handle == nullptr || w == nullptr || x == nullptr || y == nullptr || rows <= 0 || cols <= 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return CUBLAS_STATUS_MAPPING_ERROR;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // Same mapping, FP32 weights: y = W_cm^T x through cublasSgemv.
    return cublasSgemv(handle, CUBLAS_OP_T, cols, rows, &alpha, w, cols, x, 1, &beta, y, 1);
}

cublasStatus_t C3GpuBlas::gemm_bf16(const __nv_bfloat16* w, const __nv_bfloat16* x, float* y,
                                    int rows, int cols, int n_tokens, cudaStream_t stream) const {
    if (handle == nullptr || w == nullptr || x == nullptr || y == nullptr || rows <= 0 ||
        cols <= 0 || n_tokens <= 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return CUBLAS_STATUS_MAPPING_ERROR;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // gemv_bf16 with the token count where the 1 was: the row-major W[rows x cols] and the
    // row-major X[n x cols] read column-major ([cols x rows] and [cols x n], both ld =
    // cols), so C = W_cm^T X_cm is the row-major [n x rows] Y - one GemmEx per chunk,
    // BF16 x BF16 with FP32 accumulate into the FP32 y.
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n_tokens, cols, &alpha,
                        (const void*)w, CUDA_R_16BF, cols, (const void*)x, CUDA_R_16BF, cols,
                        &beta, (void*)y, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT);
}

// ---- C3GpuEngine ----

cudaError_t C3GpuEngine::alloc_dev_(void** dst, size_t bytes) {
    if (bytes == 0) {
        *dst = nullptr;
        return cudaSuccess;
    }
    if (test_fail_alloc_mask_ != 0) {  // test-only: fail the masked call numbers (1-based)
        const unsigned call = ++test_fail_alloc_call_;
        if (call <= 32 && (test_fail_alloc_mask_ & (1u << (call - 1)))) {
            void* p = nullptr;  // a real impossible alloc: plants the sticky last-error
            test_fail_planted_rc_ = cudaMalloc(&p, (size_t)-1);
            test_fail_planted_peek_ = cudaPeekAtLastError();
            ++test_fail_planted_count_;
            return cudaErrorMemoryAllocation;
        }
    }
    const cudaError_t rc = cudaMalloc(dst, bytes);
    if (rc == cudaSuccess) vram_bytes_ += bytes;
    return rc;
}

// The growth path's inverse of alloc_dev_: frees a tracked allocation so vram_bytes_ keeps
// meaning across a tier swap (the destroy path frees everything untracked, as before).
void C3GpuEngine::free_dev_(void** dst, size_t bytes) {
    if (*dst == nullptr) return;
    cudaFree(*dst);
    *dst = nullptr;
    vram_bytes_ -= bytes;
}

// alloc_dev_ plus the sticky last-error consumed on failure: the error is this call's own
// and its code is returned to the caller, who handles it (every caller in the growth
// checks rc).  Without the consume the NEXT healthy launch reports it - the launch
// helpers end in return cudaGetLastError(), so an old error rides (the recovery review's
// leftover-error findings).
cudaError_t C3GpuEngine::alloc_dev_clean_(void** dst, size_t bytes) {
    const cudaError_t rc = alloc_dev_(dst, bytes);
    if (rc != cudaSuccess) cudaGetLastError();
    return rc;
}

cudaError_t C3GpuEngine::init(const C3GpuConfig& cfg, int resident_expert_slots,
                              cudaStream_t setup_stream, std::string& err) {
    destroy();
    err.clear();
    if (setup_stream == nullptr) {
        err = "c3 gpu engine: init needs the caller's stream (the pools are zeroed on it)";
        return cudaErrorInvalidValue;
    }
    if (cfg.n_slots <= 0 || cfg.kv_capacity <= 0 || cfg.block_kinds.empty()) {
        err = "c3 gpu engine: the config needs n_slots >= 1, kv_capacity >= 1 and a block order";
        return cudaErrorInvalidValue;
    }
    if (resident_expert_slots < 0) {
        err = "c3 gpu engine: resident_expert_slots is negative";
        return cudaErrorInvalidValue;
    }
    cfg_ = cfg;
    n_blocks_ = (int)cfg_.block_kinds.size();
    for (const BlockKind k : cfg_.block_kinds) {
        if (k == BlockKind::MAMBA2) ++n_mamba_;
        else if (k == BlockKind::ATTENTION) ++n_attn_;
        else ++n_moe_;
    }
    total_experts_ = n_moe_ * kExpertsPerBlock();
    expert_bytes_ = c3_gpu_routed_expert_bytes_of(cfg_.expert_dtype, C3AttnDims::kDModel,
                                                  C3MoeDims::kMoeIntermediate);
    // One slot's up matrix in bytes; the down matrix starts here in the slot (BF16:
    // moe_intermediate * d_model * 2, Q4G32: the packed up rows).
    expert_up_bytes_ = cfg_.expert_dtype == C3GpuExpertDtype::Q4G32
                           ? static_cast<size_t>(quant::c3_q4g32_expert_up_bytes(
                                 C3AttnDims::kDModel, C3MoeDims::kMoeIntermediate))
                           : static_cast<size_t>(C3AttnDims::kDModel) *
                                 static_cast<size_t>(C3MoeDims::kMoeIntermediate) * 2u;
    resident_slots_ = resident_expert_slots;
    const int argmax_grid = (kC3GpuVocab + 255) / 256;
    argmax_blocks_ = argmax_grid < kC3GpuMaxArgmaxBlocks ? argmax_grid : kC3GpuMaxArgmaxBlocks;
    lru_.reset(resident_slots_, total_experts_);
    kv_pos_.assign((size_t)cfg_.n_slots, 0);
    // The KV tier: the ladder's first rung when elastic (the 16K tier, or the ceiling when
    // that is smaller), the whole ceiling when static - today's shape.  The caller's
    // resident_expert_slots was sized against THIS tier's KV bytes (c3_main's
    // compute_resident_slots), so the pool and the first allocation agree.
    kv_tier_ = (int)plan::kv_initial_tier(cfg_.elastic_kv, cfg_.kv_capacity);
    kv_rate_ = c3_kv_bytes_per_token(cfg_.kv_dtype);
    // The decode-side CPU-miss MoE's activation: one static decision, every input known
    // here (the plan's resident slots, the storage dtype, the env var, the pool depth).
    // Dormant engines keep today's decode path byte for byte (no threads, no staging, no
    // counters); an active one starts its workers at the end of init (the pinned staging
    // allocates beside the other pinned stages below).
    const C3CpuExpertsEnv cpu_env = c3_parse_cpu_experts_env(std::getenv("STRATA_CPU_EXPERTS"));
    cpu_miss_active_ = c3_cpu_miss_active(cpu_env, resident_slots_, total_experts_,
                                          cfg_.expert_dtype, lru_.capacity());
    cpu_miss_threads_ = 0;
    miss_count_.clear();

    // The prefill chunk's cap: the caller's validated ask (the serve's --prefill-chunk,
    // 512 by default; the caller's pool sizing subtracted the same ask's scratch bytes),
    // clamped to the largest the engine accepts.
    max_chunk_ = cfg_.prefill_chunk_tokens;
    if (max_chunk_ < 1) max_chunk_ = plan::kC3PrefillChunkDefault;
    if (max_chunk_ > kC3GpuPrefillMaxTokens) max_chunk_ = kC3GpuPrefillMaxTokens;
    if (max_chunk_ < 1) max_chunk_ = 1;

    using D = C3Mamba2Dims;
    using A = C3AttnDims;
    using E = C3MoeDims;
    const size_t d_model = (size_t)A::kDModel;
    const size_t slots = (size_t)cfg_.n_slots;

    // The step scratch and the slot pools; on the first failure the engine is destroyed
    // again and the error comes back.
    const auto alloc_all = [&]() -> cudaError_t {
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_x_, d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_x_norm_, d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_m_out_, d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_shared_, d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_x_bf16_, d_model * 2u));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_vec_bf16_, (size_t)A::kQDim * 2u));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_ip_, kC3Mamba2DeviceScratchFloats * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_attn_q_, (size_t)A::kQDim * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_attn_heads_, (size_t)A::kQDim * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_attn_k_, (size_t)A::kKVDim * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_attn_v_, (size_t)A::kKVDim * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_gate_logits_, (size_t)E::kNExperts * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_gate_scores_, (size_t)E::kNExperts * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_expert_ids_, (size_t)E::kTopK * sizeof(int)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_expert_weights_, (size_t)E::kTopK * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_obuf_, (size_t)E::kTopK * d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_h_, (size_t)E::kSharedIntermediate * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_h_bf16_, (size_t)E::kSharedIntermediate * 2u));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_logits_, (size_t)kC3GpuVocab * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_argmax_partials_,
                                     (size_t)argmax_blocks_ * sizeof(C3GpuArgmaxPartial)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_argmax_out_, sizeof(int)));
        // The F5 flag's device slot: the final kernels overwrite it every step (no memset
        // needed), the tail readback copies it beside the token.
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_logits_nonfinite_, sizeof(int)));
        // The sampled decode's scratch: one 16-byte state struct (sum / count / zmax - a
        // step resets it with one memset) and the candidate pairs past the cutoff.
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_sample_state_, sizeof(C3GpuSampleState)));
        C3_GPU_CUDA_CHECK(
            alloc_dev_((void**)&d_sample_cand_, (size_t)kC3SampleMaxCand * sizeof(C3GpuSampleCand)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_mamba_conv_,
                                     slots * (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot *
                                         sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_mamba_ssm_,
                                     slots * (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot *
                                         sizeof(float)));
        if (cfg_.kv_dtype == C3KvDtype::BF16) {
            C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_kv_,
                                         slots * (size_t)A::kNLayers * 2u * (size_t)A::kNKVHeads *
                                             (size_t)kv_tier_ * (size_t)A::kHeadDim * 2u));
        } else {
            C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_kvq_data_, c3_kvq_data_bytes(cfg_.n_slots, kv_tier_)));
            C3_GPU_CUDA_CHECK(
                alloc_dev_((void**)&d_kvq_scale_, c3_kvq_scale_bytes(cfg_.n_slots, kv_tier_)));
        }
        if (resident_slots_ > 0)
            C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_expert_pool_,
                                         (size_t)resident_slots_ * expert_bytes_));
        // The chunked prefill's scratch, sized for max_chunk_ tokens (the per-token
        // accounting is plan::kC3PrefillChunkScratchPerToken's comment).
        const size_t mc = (size_t)max_chunk_;
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_tok_chunk_, mc * sizeof(int)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_x_chunk_, mc * d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_x_norm_chunk_, mc * d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_x_bf16_chunk_, mc * d_model * 2u));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_ip_chunk_,
                                     mc * (size_t)D::kInProjRows * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_conv_out_chunk_,
                                     mc * (size_t)D::kXBC * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_dt_chunk_, mc * (size_t)D::kDt * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_decay_chunk_, mc * (size_t)D::kDt * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_y_chunk_, mc * (size_t)D::kDInner * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_vec_bf16_chunk_, mc * (size_t)A::kQDim * 2u));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_m_out_chunk_, mc * d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_attn_q_chunk_,
                                     mc * (size_t)A::kQDim * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_attn_k_chunk_,
                                     mc * (size_t)A::kKVDim * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_attn_v_chunk_,
                                     mc * (size_t)A::kKVDim * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_attn_heads_chunk_,
                                     mc * (size_t)A::kQDim * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_gate_logits_chunk_,
                                     mc * (size_t)E::kNExperts * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_gate_scores_chunk_,
                                     mc * (size_t)E::kNExperts * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_expert_ids_chunk_,
                                     mc * (size_t)E::kTopK * sizeof(int)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_expert_weights_chunk_,
                                     mc * (size_t)E::kTopK * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_obuf_chunk_,
                                     mc * (size_t)E::kTopK * d_model * sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_h_chunk_,
                                     mc * (size_t)E::kTopK * (size_t)E::kMoeIntermediate *
                                         sizeof(float)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_h_bf16_chunk_,
                                     mc * (size_t)E::kTopK * (size_t)E::kMoeIntermediate * 2u));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_xg_chunk_,
                                     mc * (size_t)E::kTopK * d_model * 2u));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_perm_chunk_,
                                     mc * (size_t)E::kTopK * sizeof(int)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_perm_inv_chunk_,
                                     mc * (size_t)E::kTopK * sizeof(int)));
        C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_shared_chunk_, mc * d_model * sizeof(float)));
        if (total_experts_ > 0) {
            C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_prefill_scratch_[0], expert_bytes_));
            C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_prefill_scratch_[1], expert_bytes_));
            if (cfg_.expert_dtype == C3GpuExpertDtype::Q4G32) {
                C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_dequant_up_,
                                             (size_t)E::kMoeIntermediate * d_model * 2u));
                C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_moe_dequant_down_,
                                             d_model * (size_t)E::kMoeIntermediate * 2u));
            }
        }
        return cudaSuccess;
    };
    const cudaError_t alloc_rc = alloc_all();
    if (alloc_rc != cudaSuccess) {
        err = std::string("c3 gpu engine: a device allocation failed: ") +
              cudaGetErrorString(alloc_rc);
        destroy();
        return alloc_rc;
    }

    // The pinned side: the readback stage and the expert backing store (the plan's
    // "pinned host RAM"; the engine pins every expert, so an eviction never writes back).
    // The stage holds the routing ids [0, kTopK), the token at kTopK and the F5 flag at
    // kTopK + 1.
    const cudaError_t stage_rc = cudaHostAlloc((void**)&h_stage_,
                                               sizeof(int) * (size_t)(E::kTopK + 2),
                                               cudaHostAllocDefault);
    if (stage_rc != cudaSuccess) {
        err = std::string("c3 gpu engine: pinning the readback stage failed: ") +
              cudaGetErrorString(stage_rc);
        destroy();
        return stage_rc;
    }
    std::memset(h_stage_, 0, sizeof(int) * (size_t)(E::kTopK + 2));  // no flag before a first step
    pinned_bytes_ += sizeof(int) * (size_t)(E::kTopK + 2);
    // The chunk's pinned stage: the H2D token ids, then (per MoE block) the D2H'd routing
    // ids, the two H2D'd permutation halves, and the prefill hybrid's light-perm tail.
    const size_t stage_chunk_ints = (size_t)max_chunk_ * (size_t)(1 + 4 * E::kTopK);
    const cudaError_t chunk_stage_rc =
        cudaHostAlloc((void**)&h_stage_chunk_, stage_chunk_ints * sizeof(int), cudaHostAllocDefault);
    if (chunk_stage_rc != cudaSuccess) {
        err = std::string("c3 gpu engine: pinning the chunk stage failed: ") +
              cudaGetErrorString(chunk_stage_rc);
        destroy();
        return chunk_stage_rc;
    }
    pinned_bytes_ += stage_chunk_ints * sizeof(int);
    // The sampled path's pinned logits stage: one lm_head row (kC3GpuVocab floats), read
    // back once per generated token when a request samples on the host.  Greedy never
    // touches it.
    const cudaError_t logits_rc = cudaHostAlloc((void**)&h_logits_,
                                                sizeof(float) * (size_t)kC3GpuVocab,
                                                cudaHostAllocDefault);
    if (logits_rc != cudaSuccess) {
        err = std::string("c3 gpu engine: pinning the logits stage failed: ") +
              cudaGetErrorString(logits_rc);
        destroy();
        return logits_rc;
    }
    pinned_bytes_ += sizeof(float) * (size_t)kC3GpuVocab;
    if (total_experts_ > 0) {
        const size_t store_bytes = c3_gpu_pinned_expert_store_bytes(
            total_experts_, A::kDModel, E::kMoeIntermediate, cfg_.expert_dtype);
        const cudaError_t store_rc = cudaHostAlloc((void**)&h_expert_store_, store_bytes,
                                                   cudaHostAllocDefault);
        if (store_rc != cudaSuccess) {
            err = "c3 gpu engine: pinning the expert store (" + std::to_string(store_bytes) +
                  " bytes) failed: " + cudaGetErrorString(store_rc);
            destroy();
            return store_rc;
        }
        pinned_bytes_ += store_bytes;
    }
    // The CPU-miss pool's pinned staging (one decoded x_norm row + one output row per
    // top-k slot, ~75 kB): init-allocated only when the mode is active, so a dormant
    // engine pays nothing.  Zero extra VRAM either way.  miss_count_ is plain host RAM.
    if (cpu_miss_active_) {
        const cudaError_t xn_rc = cudaHostAlloc((void**)&h_x_norm_,
                                                (size_t)A::kDModel * sizeof(float),
                                                cudaHostAllocDefault);
        if (xn_rc != cudaSuccess) {
            err = std::string("c3 gpu engine: pinning the cpu-miss x_norm stage failed: ") +
                  cudaGetErrorString(xn_rc);
            destroy();
            return xn_rc;
        }
        pinned_bytes_ += (size_t)A::kDModel * sizeof(float);
        const cudaError_t out_rc =
            cudaHostAlloc((void**)&h_cpu_moe_out_,
                          (size_t)E::kTopK * (size_t)A::kDModel * sizeof(float),
                          cudaHostAllocDefault);
        if (out_rc != cudaSuccess) {
            err = std::string("c3 gpu engine: pinning the cpu-moe out stage failed: ") +
                  cudaGetErrorString(out_rc);
            destroy();
            return out_rc;
        }
        pinned_bytes_ += (size_t)E::kTopK * (size_t)A::kDModel * sizeof(float);
        miss_count_.assign((size_t)total_experts_, 0);
        cpu_miss_threads_ = cpu_env.mode == C3CpuExpertsMode::Fixed
                                ? cpu_env.threads
                                : c3_cpu_miss_default_threads();
        cpu_pool_.start(cpu_miss_threads_);
    }

    // The prefill-side hybrid's staging (the chunked prefill's low-count cold experts, one
    // job per (token, expert) pair): the same pool as decode, so it only exists when the
    // decode CPU-miss mode is active and the STRATA_CPU_PREFILL_MAX_TOKENS threshold is
    // > 0.  cpu_prefill_rows_ is the staging's row bound min(max_chunk * top_k,
    // n_experts * threshold) - exact, since a layer has at most one group per expert gid
    // and a light group is at most threshold slots - so ~2.75 MB per buffer at the
    // defaults, reused across layers, and a dormant engine still pays nothing.
    cpu_prefill_max_tokens_ =
        c3_parse_cpu_prefill_max_env(std::getenv("STRATA_CPU_PREFILL_MAX_TOKENS"));
    if (cpu_miss_active_ && cpu_prefill_max_tokens_ > 0) {
        size_t rows = (size_t)max_chunk_ * (size_t)E::kTopK;
        const size_t expert_bound = (size_t)E::kNExperts * (size_t)cpu_prefill_max_tokens_;
        if (expert_bound < rows) rows = expert_bound;
        cpu_prefill_rows_ = (int)rows;
        const size_t row_bytes = d_model * sizeof(float);
        const cudaError_t pxn_rc = cudaHostAlloc((void**)&h_cpu_prefill_xn_, rows * row_bytes,
                                                 cudaHostAllocDefault);
        if (pxn_rc != cudaSuccess) {
            err = std::string("c3 gpu engine: pinning the prefill cpu-miss x stage failed: ") +
                  cudaGetErrorString(pxn_rc);
            destroy();
            return pxn_rc;
        }
        pinned_bytes_ += rows * row_bytes;
        const cudaError_t pout_rc = cudaHostAlloc((void**)&h_cpu_prefill_out_, rows * row_bytes,
                                                  cudaHostAllocDefault);
        if (pout_rc != cudaSuccess) {
            err = std::string("c3 gpu engine: pinning the prefill cpu-miss out stage failed: ") +
                  cudaGetErrorString(pout_rc);
            destroy();
            return pout_rc;
        }
        pinned_bytes_ += rows * row_bytes;
        const cudaError_t xg_rc = alloc_dev_((void**)&d_moe_xg_cpu_, rows * row_bytes);
        if (xg_rc != cudaSuccess) {
            err = std::string("c3 gpu engine: allocating the prefill cpu-miss gather stage failed: ") +
                  cudaGetErrorString(xg_rc);
            destroy();
            return xg_rc;
        }
        const cudaError_t lp_rc = alloc_dev_((void**)&d_moe_light_perm_, rows * sizeof(int));
        if (lp_rc != cudaSuccess) {
            err = std::string("c3 gpu engine: allocating the prefill light-perm stage failed: ") +
                  cudaGetErrorString(lp_rc);
            destroy();
            return lp_rc;
        }
        const cudaError_t ev_rc = cudaEventCreate(&ev_cpu_xn_);
        if (ev_rc != cudaSuccess) {
            err = std::string("c3 gpu engine: creating the prefill cpu-miss event failed: ") +
                  cudaGetErrorString(ev_rc);
            destroy();
            return ev_rc;
        }
    }

    // A fresh slot's Mamba-2 states are all zeros (the KV planes are not zeroed:
    // attention reads only the written prefix).  Setup runs on the caller's stream.
    C3_GPU_CUDA_CHECK(cudaMemsetAsync(
        d_mamba_conv_, 0, slots * (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot * sizeof(float),
        setup_stream));
    C3_GPU_CUDA_CHECK(cudaMemsetAsync(
        d_mamba_ssm_, 0, slots * (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot * sizeof(float),
        setup_stream));

    if (cublasCreate(&blas_.handle) != CUBLAS_STATUS_SUCCESS) {
        err = "c3 gpu engine: cublasCreate failed";
        destroy();
        return cudaErrorUnknown;
    }
    // The scalars (alpha, beta) are host pointers; the stream is bound per call.
    if (cublasSetPointerMode(blas_.handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) {
        err = "c3 gpu engine: cublasSetPointerMode failed";
        destroy();
        return cudaErrorUnknown;
    }

    // ---- the decode CUDA Graphs (STRATA_C3_CUDA_GRAPHS, c3_graphs_env_enabled) ----
    //
    // The env's verdict; graphs_live_ flips off at the first capture failure (fail open:
    // the direct road serves the rest of the engine's life).  The cuBLAS workspace is
    // pre-set so a capture cannot trip a cuBLAS-internal allocation (stream capture may
    // not allocate) - and restored to the handle's default if the graphs fall back, so
    // the direct road keeps today's algorithm choices.
    graphs_wanted_ = c3_graphs_env_enabled(std::getenv("STRATA_C3_CUDA_GRAPHS"));
    graphs_live_ = graphs_wanted_;
    // The segment plan, from the block pattern once: segment seg runs blocks
    // [seg_first_block_[seg], seg_moe_block_[seg]] and closes with the seg-th MoE's
    // pre-part (its routing sync ends the segment; the next segment opens with that MoE's
    // combine).  The per-block mixer indexes let the walker restart mid-trunk with today's
    // exact m_i/a_i values.
    seg_first_block_.assign((size_t)n_moe_, 0);
    seg_moe_block_.assign((size_t)n_moe_, 0);
    blk_m_idx_.assign((size_t)n_blocks_, -1);
    blk_a_idx_.assign((size_t)n_blocks_, -1);
    {
        int m_i = 0, a_i = 0, e_i = 0;
        for (int bi = 0; bi < n_blocks_; ++bi) {
            switch (cfg_.block_kinds[(size_t)bi]) {
            case BlockKind::MAMBA2:
                blk_m_idx_[(size_t)bi] = (int16_t)m_i++;
                break;
            case BlockKind::ATTENTION:
                blk_a_idx_[(size_t)bi] = (int16_t)a_i++;
                break;
            default:
                if (e_i < n_moe_) {
                    seg_first_block_[(size_t)e_i] = e_i == 0 ? 0 : seg_moe_block_[(size_t)e_i - 1] + 1;
                    seg_moe_block_[(size_t)e_i] = bi;
                }
                ++e_i;
                break;
            }
        }
    }
    // The per-token scalars: one 16-byte device block + its pinned twin.
    C3_GPU_CUDA_CHECK(alloc_dev_((void**)&d_step_scalars_, sizeof(C3StepScalars)));
    const cudaError_t scal_stage_rc =
        cudaHostAlloc((void**)&h_step_stage_, sizeof(C3StepScalars), cudaHostAllocDefault);
    if (scal_stage_rc != cudaSuccess) {
        err = "c3 gpu engine: the graphs scalar stage alloc failed";
        destroy();
        return scal_stage_rc;
    }
    pinned_bytes_ += sizeof(C3StepScalars);
    // The per-slot exec table (two variants per segment) and the capture workspace.
    const size_t graph_entries = (size_t)cfg_.n_slots * (size_t)n_moe_ * 2u;
    seg_exec_ = new cudaGraphExec_t[graph_entries]{};
    seg_live_ = new uint8_t[graph_entries]();
    cublas_ws_bytes_ = 4u * 1024u * 1024u;
    C3_GPU_CUDA_CHECK(alloc_dev_(&cublas_ws_, cublas_ws_bytes_));
    if (cublasSetWorkspace(blas_.handle, cublas_ws_, cublas_ws_bytes_) != CUBLAS_STATUS_SUCCESS) {
        err = "c3 gpu engine: cublasSetWorkspace failed";
        destroy();
        return cudaErrorUnknown;
    }
    if (cudaStreamCreateWithFlags(&h2d_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_copy_done_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_copy_done_[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_comp_done_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_comp_done_[1], cudaEventDisableTiming) != cudaSuccess) {
        err = "c3 gpu engine: creating async H2D stream/events failed";
        destroy();
        return cudaErrorUnknown;
    }
    inited_ = true;
    return cudaSuccess;
}

void C3GpuEngine::destroy() {
    // The captured graphs reference the engine's buffers and the cuBLAS handle - drop
    // them (and their tables) before any of that goes.
    invalidate_graphs_();
    if (seg_exec_ != nullptr) {
        delete[] seg_exec_;
        seg_exec_ = nullptr;
    }
    if (seg_live_ != nullptr) {
        delete[] seg_live_;
        seg_live_ = nullptr;
    }
    if (d_step_scalars_ != nullptr) {
        cudaFree(d_step_scalars_);
        d_step_scalars_ = nullptr;
    }
    if (h_step_stage_ != nullptr) {
        cudaFreeHost(h_step_stage_);
        h_step_stage_ = nullptr;
    }
    if (cublas_ws_ != nullptr) {
        cudaFree(cublas_ws_);
        cublas_ws_ = nullptr;
        cublas_ws_bytes_ = 0;
    }
    graphs_wanted_ = false;
    graphs_live_ = false;
    seg_first_block_.clear();
    seg_moe_block_.clear();
    blk_m_idx_.clear();
    blk_a_idx_.clear();
    // The CPU-miss workers join first (pure CPU state, never a dispatch in flight here:
    // wait() completes inside decode_step before it returns, and init/destroy run between
    // steps).  A pool never started stays dormant forever.
    cpu_pool_.start(0);
    if (h2d_stream_ != nullptr) {
        cudaStreamDestroy(h2d_stream_);
        h2d_stream_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (ev_copy_done_[i] != nullptr) {
            cudaEventDestroy(ev_copy_done_[i]);
            ev_copy_done_[i] = nullptr;
        }
        if (ev_comp_done_[i] != nullptr) {
            cudaEventDestroy(ev_comp_done_[i]);
            ev_comp_done_[i] = nullptr;
        }
    }
    if (ev_cpu_xn_ != nullptr) {
        cudaEventDestroy(ev_cpu_xn_);
        ev_cpu_xn_ = nullptr;
    }
    if (blas_.handle != nullptr) {
        cublasDestroy(blas_.handle);
        blas_.handle = nullptr;
    }
    void* dev_ptrs[] = {d_x_,          d_x_norm_,  d_m_out_,       d_moe_shared_, d_x_bf16_,
                        d_vec_bf16_,   d_ip_,      d_attn_q_,      d_attn_heads_, d_attn_k_,
                        d_attn_v_,     d_gate_logits_, d_gate_scores_, d_expert_ids_,
                        d_expert_weights_, d_moe_obuf_,    d_moe_h_,      d_moe_h_bf16_,
                        d_logits_,     (void*)d_argmax_partials_, d_argmax_out_,
                        (void*)d_logits_nonfinite_, d_mamba_conv_,
                        (void*)d_sample_state_, (void*)d_sample_cand_,
                        d_mamba_ssm_,  (void*)d_kv_, (void*)d_kvq_data_, (void*)d_kvq_scale_,
                        (void*)d_expert_pool_,
                        (void*)d_tok_chunk_, (void*)d_x_chunk_, (void*)d_x_norm_chunk_,
                        (void*)d_x_bf16_chunk_, (void*)d_ip_chunk_, (void*)d_conv_out_chunk_,
                        (void*)d_dt_chunk_, (void*)d_decay_chunk_, (void*)d_y_chunk_,
                        (void*)d_vec_bf16_chunk_, (void*)d_m_out_chunk_, (void*)d_attn_q_chunk_,
                        (void*)d_attn_k_chunk_, (void*)d_attn_v_chunk_, (void*)d_attn_heads_chunk_,
                        (void*)d_gate_logits_chunk_, (void*)d_gate_scores_chunk_,
                        (void*)d_expert_ids_chunk_, (void*)d_expert_weights_chunk_,
                        (void*)d_moe_obuf_chunk_, (void*)d_moe_h_chunk_, (void*)d_moe_h_bf16_chunk_,
                        (void*)d_moe_xg_chunk_, (void*)d_moe_perm_chunk_,
                        (void*)d_moe_perm_inv_chunk_, (void*)d_moe_shared_chunk_,
                        (void*)d_prefill_scratch_[0], (void*)d_prefill_scratch_[1],
                        (void*)d_moe_dequant_up_, (void*)d_moe_dequant_down_,
                        (void*)d_moe_xg_cpu_, (void*)d_moe_light_perm_};
    for (void* p : dev_ptrs)
        if (p != nullptr) cudaFree(p);
    d_x_ = nullptr;
    d_x_norm_ = nullptr;
    d_m_out_ = nullptr;
    d_moe_shared_ = nullptr;
    d_x_bf16_ = nullptr;
    d_vec_bf16_ = nullptr;
    d_ip_ = nullptr;
    d_attn_q_ = nullptr;
    d_attn_heads_ = nullptr;
    d_attn_k_ = nullptr;
    d_attn_v_ = nullptr;
    d_gate_logits_ = nullptr;
    d_gate_scores_ = nullptr;
    d_expert_ids_ = nullptr;
    d_expert_weights_ = nullptr;
    d_moe_obuf_ = nullptr;
    d_moe_h_ = nullptr;
    d_moe_h_bf16_ = nullptr;
    d_logits_ = nullptr;
    d_argmax_partials_ = nullptr;
    d_argmax_out_ = nullptr;
    d_logits_nonfinite_ = nullptr;
    d_sample_state_ = nullptr;
    d_sample_cand_ = nullptr;
    d_mamba_conv_ = nullptr;
    d_mamba_ssm_ = nullptr;
    d_kv_ = nullptr;
    d_kvq_data_ = nullptr;
    d_kvq_scale_ = nullptr;
    kv_tier_ = 0;
    kv_rate_ = 0;
    d_expert_pool_ = nullptr;
    d_tok_chunk_ = nullptr;
    d_x_chunk_ = nullptr;
    d_x_norm_chunk_ = nullptr;
    d_x_bf16_chunk_ = nullptr;
    d_ip_chunk_ = nullptr;
    d_conv_out_chunk_ = nullptr;
    d_dt_chunk_ = nullptr;
    d_decay_chunk_ = nullptr;
    d_y_chunk_ = nullptr;
    d_vec_bf16_chunk_ = nullptr;
    d_m_out_chunk_ = nullptr;
    d_attn_q_chunk_ = nullptr;
    d_attn_k_chunk_ = nullptr;
    d_attn_v_chunk_ = nullptr;
    d_attn_heads_chunk_ = nullptr;
    d_gate_logits_chunk_ = nullptr;
    d_gate_scores_chunk_ = nullptr;
    d_expert_ids_chunk_ = nullptr;
    d_expert_weights_chunk_ = nullptr;
    d_moe_obuf_chunk_ = nullptr;
    d_moe_h_chunk_ = nullptr;
    d_moe_h_bf16_chunk_ = nullptr;
    d_moe_xg_chunk_ = nullptr;
    d_moe_perm_chunk_ = nullptr;
    d_moe_perm_inv_chunk_ = nullptr;
    d_moe_shared_chunk_ = nullptr;
    d_prefill_scratch_[0] = nullptr;
    d_prefill_scratch_[1] = nullptr;
    d_moe_dequant_up_ = nullptr;
    d_moe_dequant_down_ = nullptr;
    d_moe_xg_cpu_ = nullptr;
    d_moe_light_perm_ = nullptr;
    if (h_stage_ != nullptr) {
        cudaFreeHost(h_stage_);
        h_stage_ = nullptr;
    }
    if (h_stage_chunk_ != nullptr) {
        cudaFreeHost(h_stage_chunk_);
        h_stage_chunk_ = nullptr;
    }
    if (h_logits_ != nullptr) {
        cudaFreeHost(h_logits_);
        h_logits_ = nullptr;
    }
    if (h_expert_store_ != nullptr) {
        cudaFreeHost(h_expert_store_);
        h_expert_store_ = nullptr;
    }
    if (h_x_norm_ != nullptr) {
        cudaFreeHost(h_x_norm_);
        h_x_norm_ = nullptr;
    }
    if (h_cpu_moe_out_ != nullptr) {
        cudaFreeHost(h_cpu_moe_out_);
        h_cpu_moe_out_ = nullptr;
    }
    if (h_cpu_prefill_xn_ != nullptr) {
        cudaFreeHost(h_cpu_prefill_xn_);
        h_cpu_prefill_xn_ = nullptr;
    }
    if (h_cpu_prefill_out_ != nullptr) {
        cudaFreeHost(h_cpu_prefill_out_);
        h_cpu_prefill_out_ = nullptr;
    }
    vram_bytes_ = 0;
    pinned_bytes_ = 0;
    n_blocks_ = 0;
    n_mamba_ = 0;
    n_attn_ = 0;
    n_moe_ = 0;
    total_experts_ = 0;
    resident_slots_ = 0;
    argmax_blocks_ = 0;
    max_chunk_ = 0;
    expert_bytes_ = 0;
    expert_up_bytes_ = 0;
    kv_pos_.clear();
    weights_ = C3GpuTrunkDeviceWeights{};
    lru_.reset(0, 0);
    perf_ = C3GpuPerfStats{};
    miss_count_.clear();
    cpu_miss_active_ = false;
    cpu_miss_threads_ = 0;
    cpu_prefill_max_tokens_ = 0;
    cpu_prefill_rows_ = 0;
    inited_ = false;
}

uint8_t* C3GpuEngine::pinned_expert_bytes(int gid) {
    if (!inited_ || gid < 0 || gid >= total_experts_) return nullptr;
    return h_expert_store_ + (size_t)gid * expert_bytes_;
}

const uint8_t* C3GpuEngine::pinned_expert_bytes(int gid) const {
    if (!inited_ || gid < 0 || gid >= total_experts_) return nullptr;
    return h_expert_store_ + (size_t)gid * expert_bytes_;
}

cudaError_t C3GpuEngine::preload_expert_vram(int gid, cudaStream_t stream) {
    if (!inited_ || stream == nullptr) return cudaErrorInvalidValue;
    if (gid < 0 || gid >= total_experts_) return cudaErrorInvalidValue;
    if (resident_slots_ == 0) return cudaErrorInvalidValue;  // no pool to land in
    const C3GpuExpertLru::Acquired acq = lru_.acquire(gid);
    if (acq.slot < 0) return cudaErrorInvalidValue;  // every slot pinned
    if (acq.hit) {
        ++perf_.expert_hits;
        return cudaSuccess;
    }
    ++perf_.expert_misses;
    perf_.h2d_bytes += expert_bytes_;
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(d_expert_pool_ + (size_t)acq.slot * expert_bytes_,
                                      h_expert_store_ + (size_t)gid * expert_bytes_, expert_bytes_,
                                      cudaMemcpyHostToDevice, stream));
    return cudaStreamSynchronize(stream);
}

void C3GpuEngine::reset_expert_cache(cudaStream_t stream) {
    if (!inited_) return;
    // No copy may still be on its way when the places are given out again.  The results do not
    // matter: the step has failed already, and a lost card fails every later call as well.
    if (stream != nullptr) cudaStreamSynchronize(stream);
    if (h2d_stream_ != nullptr) cudaStreamSynchronize(h2d_stream_);
    lru_.reset(resident_slots_, total_experts_);
}

cudaError_t C3GpuEngine::reset_slot(int slot, cudaStream_t stream) {
    using D = C3Mamba2Dims;
    if (!inited_ || stream == nullptr) return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    const size_t base = (size_t)slot * (size_t)n_mamba_;
    C3_GPU_CUDA_CHECK(cudaMemsetAsync(
        d_mamba_conv_ + base * (size_t)D::kConvStatePerSlot, 0,
        (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot * sizeof(float), stream));
    C3_GPU_CUDA_CHECK(cudaMemsetAsync(
        d_mamba_ssm_ + base * (size_t)D::kSsmStatePerSlot, 0,
        (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot * sizeof(float), stream));
    kv_pos_[(size_t)slot] = 0;
    return cudaSuccess;
}

cudaError_t C3GpuEngine::save_slot_states(int slot, float* dst_conv, float* dst_ssm,
                                          cudaStream_t stream) {
    using D = C3Mamba2Dims;
    if (!inited_ || stream == nullptr || dst_conv == nullptr || dst_ssm == nullptr)
        return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    const size_t base = (size_t)slot * (size_t)n_mamba_;
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
        dst_conv, d_mamba_conv_ + base * (size_t)D::kConvStatePerSlot,
        (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
        dst_ssm, d_mamba_ssm_ + base * (size_t)D::kSsmStatePerSlot,
        (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
    return cudaStreamSynchronize(stream);
}

cudaError_t C3GpuEngine::restore_slot_states(int slot, const float* src_conv, const float* src_ssm,
                                             cudaStream_t stream) {
    using D = C3Mamba2Dims;
    if (!inited_ || stream == nullptr || src_conv == nullptr || src_ssm == nullptr)
        return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    const size_t base = (size_t)slot * (size_t)n_mamba_;
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
        d_mamba_conv_ + base * (size_t)D::kConvStatePerSlot, src_conv,
        (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
        d_mamba_ssm_ + base * (size_t)D::kSsmStatePerSlot, src_ssm,
        (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot * sizeof(float),
        cudaMemcpyDeviceToDevice, stream));
    return cudaStreamSynchronize(stream);
}

void C3GpuEngine::set_kv_pos(int slot, int pos) {
    if (slot < 0 || slot >= cfg_.n_slots || pos < 0) return;
    kv_pos_[(size_t)slot] = pos;
}

// ---- the host-RAM conversation snapshot's copy halves (c3_host_snap_cache.hpp's callers) ----
//
// The same per-slot ranges save_slot_states/restore_slot_states move between the pools and the
// ring's device pairs, with the host kinds: D2H on save, H2D on restore, the stream
// synchronized before the call returns.  The KV half moves only the planes' written prefix
// [0, kv_pos) - the only bytes any request has written, never the full capacity - plane by
// plane into c3_host_snap_cache.hpp's chunk order (the host buffer is 24 chunks of
// kv_pos x kHeadDim BF16 elements, capacity-independent).

cudaError_t C3GpuEngine::save_slot_states_host(int slot, float* dst_conv_host,
                                               float* dst_ssm_host, cudaStream_t stream) {
    using D = C3Mamba2Dims;
    if (!inited_ || stream == nullptr || dst_conv_host == nullptr || dst_ssm_host == nullptr)
        return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    const size_t base = (size_t)slot * (size_t)n_mamba_;
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
        dst_conv_host, d_mamba_conv_ + base * (size_t)D::kConvStatePerSlot,
        (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
        dst_ssm_host, d_mamba_ssm_ + base * (size_t)D::kSsmStatePerSlot,
        (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    return cudaStreamSynchronize(stream);
}

cudaError_t C3GpuEngine::restore_slot_states_host(int slot, const float* src_conv_host,
                                                  const float* src_ssm_host,
                                                  cudaStream_t stream) {
    using D = C3Mamba2Dims;
    if (!inited_ || stream == nullptr || src_conv_host == nullptr || src_ssm_host == nullptr)
        return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    const size_t base = (size_t)slot * (size_t)n_mamba_;
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
        d_mamba_conv_ + base * (size_t)D::kConvStatePerSlot, src_conv_host,
        (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot * sizeof(float),
        cudaMemcpyHostToDevice, stream));
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
        d_mamba_ssm_ + base * (size_t)D::kSsmStatePerSlot, src_ssm_host,
        (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot * sizeof(float),
        cudaMemcpyHostToDevice, stream));
    return cudaStreamSynchronize(stream);
}

// ---- the elastic KV tier ladder ----
//
// The gate every KV-writing entry point runs first (decode_step's one token, prefill_chunk's
// whole chunk, restore_slot_kv_prefix's adopted prefix): the slot's kv_pos + need must fit
// the ALLOCATED tier.  Past the tier (and below the ceiling) the rung grows - the one VRAM
// dance this engine does at runtime:
//   1. allocate the new tier's buffers WHILE the old ones and the pool are all still live -
//      the only step that can fail, and nothing is lost when it does (the request errors,
//      serving continues at the old tier);
//   2. copy every slot's written prefix plane-by-plane into the new buffers on the caller's
//      stream (the snapshot cache's exact chunk walk) and synchronize - the gate runs at
//      the START of a step, while the stream may still hold the previous step's kernels (a
//      no-logits prefill_chunk returns without a synchronize and the model's last block is
//      an expert block), so the fallback's pool free synchronizes both streams first;
//   3. evict every pool resident (a relabel: the pinned store keeps every expert's bytes),
//      then free the old pool and the old KV buffers;
//   4. reallocate the pool at the slot count the freed VRAM affords - the old pool minus the
//      tier delta the KV growth paid - and reset the LRU; the hot experts re-stream on
//      demand through the ordinary miss path;
//   5. swap the pointers and log the rung.
// A growth costs the prefix copy plus a cold pool, once per rung crossing.
cudaError_t C3GpuEngine::ensure_kv_capacity_(int slot, int need, cudaStream_t stream) {
    using A = C3AttnDims;
    growth_note_.clear();  // the note describes the ONE failed growth; cleared before the
                           // early returns, so an old note cannot ride a later error
    const int pos = kv_pos_[(size_t)slot];
    if (pos + need <= kv_tier_) return cudaSuccess;                   // the tier holds
    if (pos + need > cfg_.kv_capacity) return cudaErrorInvalidValue;  // the slot is full
    if (!cfg_.elastic_kv) return cudaErrorInvalidValue;  // unreachable: a static tier is the ceiling
    const int old_tier = kv_tier_;
    int new_tier = (int)plan::kv_next_tier(old_tier, cfg_.kv_capacity);
    while (pos + need > new_tier &&
           new_tier < (int)plan::kv_next_tier(new_tier, cfg_.kv_capacity))
        new_tier = (int)plan::kv_next_tier(new_tier, cfg_.kv_capacity);

    const size_t slots = (size_t)cfg_.n_slots;
    const size_t old_bf16_bytes = slots * (size_t)A::kNLayers * 2u * (size_t)A::kNKVHeads *
                                  (size_t)old_tier * (size_t)A::kHeadDim * 2u;
    const size_t old_data_bytes = c3_kvq_data_bytes(cfg_.n_slots, old_tier);
    const size_t old_scale_bytes = c3_kvq_scale_bytes(cfg_.n_slots, old_tier);

    // The growth gate's one-line measurement: what the step asks and what the card has free
    // at the attempt - the numbers the OOM error line and the release fallback carry.
    size_t free_at_gate = 0, total_at_gate = 0;
    const cudaError_t info_rc = cudaMemGetInfo(&free_at_gate, &total_at_gate);
    size_t ask_bytes = 0;
    if (cfg_.kv_dtype == C3KvDtype::BF16) {
        ask_bytes = slots * (size_t)A::kNLayers * 2u * (size_t)A::kNKVHeads * (size_t)new_tier *
                    (size_t)A::kHeadDim * 2u;
    } else {
        ask_bytes = c3_kvq_data_bytes(cfg_.n_slots, new_tier) +
                    c3_kvq_scale_bytes(cfg_.n_slots, new_tier);
    }
    std::fprintf(stderr,
                 "[c3] kv tier %d -> %d: the step asks %.2f MiB, card free %.2f of %.2f MiB%s\n",
                 old_tier, new_tier, (double)ask_bytes / (1024.0 * 1024.0),
                 info_rc == cudaSuccess ? (double)free_at_gate / (1024.0 * 1024.0) : 0.0,
                 info_rc == cudaSuccess ? (double)total_at_gate / (1024.0 * 1024.0) : 0.0,
                 info_rc == cudaSuccess ? "" : " (cudaMemGetInfo failed)");

    // 1. The new buffers, while everything old is still live.  On a memory-allocation
    //    failure the expert pool gives way first - the trigger is the failed allocation
    //    itself, never precomputed arithmetic - and the alloc is retried once; a second
    //    failure rebuilds the pool at its old size (the pinned store holds every expert's
    //    bytes; the slots refill on demand) and the request errors with the note.  The
    //    failed cudaMalloc also leaves a sticky CUDA last-error: consumed after the retry
    //    and on every failure exit, or the NEXT request dies on the stale error instantly
    //    (the field's "retry 3 s later failed at once").
    __nv_bfloat16* new_bf16 = nullptr;
    uint8_t* new_data = nullptr;
    uint16_t* new_scale = nullptr;
    size_t new_bf16_bytes = 0, new_data_bytes = 0, new_scale_bytes = 0;
    if (cfg_.kv_dtype == C3KvDtype::BF16) {
        new_bf16_bytes = ask_bytes;
    } else {
        new_data_bytes = c3_kvq_data_bytes(cfg_.n_slots, new_tier);
        new_scale_bytes = c3_kvq_scale_bytes(cfg_.n_slots, new_tier);
    }
    const auto alloc_new_buffers = [&]() -> cudaError_t {
        if (cfg_.kv_dtype == C3KvDtype::BF16)
            return alloc_dev_clean_((void**)&new_bf16, new_bf16_bytes);
        const cudaError_t rd = alloc_dev_clean_((void**)&new_data, new_data_bytes);
        if (rd != cudaSuccess) return rd;
        const cudaError_t rs = alloc_dev_clean_((void**)&new_scale, new_scale_bytes);
        if (rs != cudaSuccess) free_dev_((void**)&new_data, new_data_bytes);
        return rs;
    };
    const auto unwind_new_buffers = [&]() {
        if (new_bf16 != nullptr) free_dev_((void**)&new_bf16, new_bf16_bytes);
        if (new_data != nullptr) free_dev_((void**)&new_data, new_data_bytes);
        if (new_scale != nullptr) free_dev_((void**)&new_scale, new_scale_bytes);
        new_bf16 = nullptr;
        new_data = nullptr;
        new_scale = nullptr;
    };
    // The pre-release pool shape: the rebuild's target and the note's numbers.
    const int pool_before = resident_slots_;
    const size_t pool_before_bytes = (size_t)pool_before * expert_bytes_;
    const auto rebuild_pool = [&]() {
        size_t rebuilt = pool_before_bytes / expert_bytes_;
        while (rebuilt > 0 &&
               alloc_dev_clean_((void**)&d_expert_pool_, rebuilt * expert_bytes_) != cudaSuccess)
            --rebuilt;
        lru_.reset((int)rebuilt, total_experts_);
        resident_slots_ = (int)rebuilt;
        std::fprintf(stderr,
                     "[c3] kv tier %d -> %d: the growth failed; the pool is back at %zu slots "
                     "(was %d), serving continues at tier %d\n",
                     old_tier, new_tier, rebuilt, pool_before, old_tier);
    };
    cudaError_t alloc_rc = alloc_new_buffers();
    bool pool_freed_early = false;
    if (alloc_rc == cudaErrorMemoryAllocation && pool_before > 0) {
        // The pool gives way (the relabel step 3 does, earlier); the alloc is retried once.
        // The free must wait first: the gate runs at the START of a step, and the previous
        // step's kernels can still be reading the pool - a no-logits prefill_chunk returns
        // without a synchronize and the model's last block is an expert block - and a miss
        // fill can still be copying into the pool on h2d_stream_.  (From reading the code
        // and NVIDIA's cudaFree reference: the caller must ensure all accesses to the
        // pointer have completed; for cudaMalloc memory cudaFree only may synchronize.)
        const plan::C3KvGrowthPlan gp =
            plan::plan_kv_growth(ask_bytes, free_at_gate, expert_bytes_, pool_before);
        cudaError_t settle = cudaStreamSynchronize(stream);
        if (settle == cudaSuccess && h2d_stream_ != nullptr)
            settle = cudaStreamSynchronize(h2d_stream_);
        if (settle != cudaSuccess) {
            cudaGetLastError();  // the synchronize's error: returned to the caller
                                 // (looked at) - every exit reads what it leaves
            return settle;  // the request errors; the pool stays, serving continues
        }
        lru_.reset(0, total_experts_);
        free_dev_((void**)&d_expert_pool_, pool_before_bytes);
        resident_slots_ = 0;
        pool_freed_early = true;
        alloc_rc = alloc_new_buffers();
        std::fprintf(stderr,
                     "[c3] kv tier %d -> %d: the step asked %.2f MiB with %.2f MiB free - the "
                     "expert pool released %d slots (%.2f GiB; the plan said %d cover the %.2f "
                     "MiB deficit) and the alloc was retried: %s\n",
                     old_tier, new_tier, (double)ask_bytes / (1024.0 * 1024.0),
                     (double)free_at_gate / (1024.0 * 1024.0), pool_before,
                     (double)pool_before_bytes / (1024.0 * 1024.0 * 1024.0),
                     gp.slots_to_release, (double)gp.deficit_bytes / (1024.0 * 1024.0),
                     alloc_rc == cudaSuccess ? "fits now" : cudaGetErrorString(alloc_rc));
    }
    if (alloc_rc != cudaSuccess) {
        unwind_new_buffers();
        if (pool_freed_early) rebuild_pool();
        char buf[256];
        if (pool_before > 0)
            std::snprintf(buf, sizeof buf,
                          "KV tier %d->%d needs %.0f MiB free, card has %.0f MiB; released %d "
                          "pool slots (%.2f GiB) and retried, still short; prompt reached %d "
                          "tokens; lower --ctx (%lld) or free VRAM and retry",
                          old_tier, new_tier, (double)ask_bytes / (1024.0 * 1024.0),
                          (double)free_at_gate / (1024.0 * 1024.0), pool_before,
                          (double)pool_before_bytes / (1024.0 * 1024.0 * 1024.0), pos,
                          (long long)cfg_.kv_capacity);
        else
            std::snprintf(buf, sizeof buf,
                          "KV tier %d->%d needs %.0f MiB free, card has %.0f MiB; no expert "
                          "pool to release (0 slots), still short; prompt reached "
                          "%d tokens; lower --ctx (%lld) or free VRAM and retry",
                          old_tier, new_tier, (double)ask_bytes / (1024.0 * 1024.0),
                          (double)free_at_gate / (1024.0 * 1024.0), pos,
                          (long long)cfg_.kv_capacity);
        growth_note_ = buf;
        return alloc_rc;
    }

    // 2. The written prefixes move plane-by-plane (24 per slot; the quantized cache adds
    //    each plane's scale region), D2D on the caller's stream, then one synchronize.
    cudaError_t copy_rc = run_copy_walk_(stream, old_tier, new_tier, new_bf16, new_data,
                                         new_scale);
    if (copy_rc != cudaSuccess) {  // the same way out as the failed synchronize below
        // The walk can fail at copy 40 while copies 1-39 still run on the stream; the
        // frees must wait for them, or the pool rebuild can take the same memory back
        // while those copies still write into it (the pool-release rule).  The
        // synchronize's own result does not matter: the request already fails with
        // copy_rc.
        cudaStreamSynchronize(stream);
        unwind_new_buffers();
        if (pool_freed_early) rebuild_pool();
        cudaGetLastError();  // the copy's own error: returned to the caller (looked at)
        return copy_rc;
    }
    const cudaError_t sync_rc = cudaStreamSynchronize(stream);
    if (sync_rc != cudaSuccess) {  // unwind the new buffers; the old state is untouched
        unwind_new_buffers();
        if (pool_freed_early) rebuild_pool();
        cudaGetLastError();  // the synchronize's error: returned to the caller (looked at)
        return sync_rc;
    }

    // 3. The pool gives way (a relabel - the pinned store holds every expert's bytes), then
    //    the old KV buffers - skipped when the OOM fallback already released the pool.
    const size_t old_pool_bytes =
        pool_freed_early ? pool_before_bytes : (size_t)resident_slots_ * expert_bytes_;
    if (!pool_freed_early) {
        lru_.reset(0, total_experts_);
        free_dev_((void**)&d_expert_pool_, old_pool_bytes);
        resident_slots_ = 0;
    }
    if (cfg_.kv_dtype == C3KvDtype::BF16) {
        free_dev_((void**)&d_kv_, old_bf16_bytes);
    } else {
        free_dev_((void**)&d_kvq_data_, old_data_bytes);
        free_dev_((void**)&d_kvq_scale_, old_scale_bytes);
    }

    // 4. The pool's new slot count: the old count minus the tier delta the KV growth paid
    //    (the arithmetic the frees guarantee; no measurement, so the operator's reserve
    //    slack stays untouched).  A shrinking retry lands the pool; zero slots leaves the
    //    routed-expert misses to the ordinary failure path, and the log says so.
    const size_t tier_delta = (size_t)(new_tier - old_tier) * kv_rate_ * slots;
    size_t pool_slots = old_pool_bytes > tier_delta ? (old_pool_bytes - tier_delta) / expert_bytes_ : 0;
    if (pool_slots > (size_t)total_experts_) pool_slots = (size_t)total_experts_;
    while (pool_slots > 0 &&
           alloc_dev_clean_((void**)&d_expert_pool_, pool_slots * expert_bytes_) != cudaSuccess)
        --pool_slots;
    lru_.reset((int)pool_slots, total_experts_);
    resident_slots_ = (int)pool_slots;

    // 5. The swap and the log line.
    if (cfg_.kv_dtype == C3KvDtype::BF16) {
        d_kv_ = new_bf16;
    } else {
        d_kvq_data_ = new_data;
        d_kvq_scale_ = new_scale;
    }
    kv_tier_ = new_tier;
    // The captured graphs hold the old KV pointers and the old tier as a kernel argument -
    // the next step recaptures lazily (the tail's slot-independent set included).
    invalidate_graphs_();
    std::fprintf(stderr,
                 "[c3] kv tier %d -> %d (kv %.2f GiB, pool %d slots, hot experts re-stream on "
                 "demand%s)\n",
                 old_tier, new_tier,
                 (double)((size_t)new_tier * kv_rate_ * slots) / (1024.0 * 1024.0 * 1024.0),
                 (int)pool_slots,
                 pool_freed_early ? "; the pool was released early to fit the step" : "");
    return cudaSuccess;
}

// The growth's step 2: the written prefixes move plane-by-plane (24 per slot; the
// quantized cache adds each plane's scale region), D2D on the caller's stream.  The
// test-only hook may fail the first memcpy instead (the planted way).  The caller takes
// the shared unwind/rebuild exit on any failure.
cudaError_t C3GpuEngine::run_copy_walk_(cudaStream_t stream, int old_tier, int new_tier,
                                        __nv_bfloat16* new_bf16, uint8_t* new_data,
                                        uint16_t* new_scale) {
    using A = C3AttnDims;
    if (test_fail_prefix_copy_) {  // test-only: fail the prefix copy once (the planted way)
        test_fail_prefix_copy_ = false;
        void* p = nullptr;
        test_fail_planted_rc_ = cudaMalloc(&p, (size_t)-1);
        test_fail_planted_peek_ = cudaPeekAtLastError();
        ++test_fail_planted_count_;
        return cudaErrorMemoryAllocation;
    }
    for (int s = 0; s < cfg_.n_slots; ++s) {
        const int written = kv_pos_[(size_t)s];
        if (written <= 0) continue;
        for (int layer = 0; layer < A::kNLayers; ++layer)
            for (int kv = 0; kv < 2; ++kv)
                for (int head = 0; head < A::kNKVHeads; ++head) {
                    if (cfg_.kv_dtype == C3KvDtype::BF16) {
                        const size_t old_base =
                            c3_attn_kv_plane_base(s, layer, kv, head, A::kNLayers, A::kNKVHeads,
                                                  old_tier, A::kHeadDim);
                        const size_t new_base =
                            c3_attn_kv_plane_base(s, layer, kv, head, A::kNLayers, A::kNKVHeads,
                                                  new_tier, A::kHeadDim);
                        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                            new_bf16 + new_base, d_kv_ + old_base,
                            (size_t)written * (size_t)A::kHeadDim * 2u, cudaMemcpyDeviceToDevice,
                            stream));
                    } else {
                        const size_t old_d =
                            c3_kvq_data_plane_base(s, layer, kv, head, old_tier);
                        const size_t new_d =
                            c3_kvq_data_plane_base(s, layer, kv, head, new_tier);
                        const size_t old_s =
                            c3_kvq_scale_plane_base(s, layer, kv, head, old_tier);
                        const size_t new_s =
                            c3_kvq_scale_plane_base(s, layer, kv, head, new_tier);
                        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                            new_data + new_d, d_kvq_data_ + old_d,
                            (size_t)written * (size_t)A::kHeadDim, cudaMemcpyDeviceToDevice,
                            stream));
                        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                            new_scale + new_s, d_kvq_scale_ + old_s, (size_t)written * 2u,
                            cudaMemcpyDeviceToDevice, stream));
                    }
                }
    }
    return cudaSuccess;
}

cudaError_t C3GpuEngine::save_slot_kv_prefix(int slot, void* dst_host, int kv_pos,
                                             cudaStream_t stream) {
    using A = C3AttnDims;
    if (!inited_ || stream == nullptr || dst_host == nullptr) return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    if (kv_pos < 0 || kv_pos > cfg_.kv_capacity) return cudaErrorInvalidValue;
    if (kv_pos == 0) return cudaSuccess;
    uint8_t* dst = static_cast<uint8_t*>(dst_host);
    // One plane's chunk: the ACTIVE dtype's per-token plane bytes (bf16 256, quant 130 = the
    // 128-byte data row then the 2-byte scale row), addressed at the ACTIVE tier.
    const size_t chunk = c3_host_snap_plane_chunk_bytes(kv_pos, cfg_.kv_dtype);
    for (int layer = 0; layer < A::kNLayers; ++layer)
        for (int kv = 0; kv < 2; ++kv)
            for (int head = 0; head < A::kNKVHeads; ++head) {
                const size_t chunk_off = c3_host_snap_chunk_index(layer, kv, head) * chunk;
                if (cfg_.kv_dtype == C3KvDtype::BF16) {
                    const size_t src_elem =
                        c3_attn_kv_plane_base(slot, layer, kv, head, A::kNLayers, A::kNKVHeads,
                                              kv_tier_, A::kHeadDim);
                    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                        dst + chunk_off, d_kv_ + src_elem, chunk, cudaMemcpyDeviceToHost, stream));
                } else {
                    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                        dst + chunk_off,
                        d_kvq_data_ + c3_kvq_data_plane_base(slot, layer, kv, head, kv_tier_),
                        (size_t)kv_pos * (size_t)A::kHeadDim, cudaMemcpyDeviceToHost, stream));
                    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                        dst + chunk_off + (size_t)kv_pos * (size_t)A::kHeadDim,
                        d_kvq_scale_ + c3_kvq_scale_plane_base(slot, layer, kv, head, kv_tier_),
                        (size_t)kv_pos * 2u, cudaMemcpyDeviceToHost, stream));
                }
            }
    return cudaStreamSynchronize(stream);
}

cudaError_t C3GpuEngine::restore_slot_kv_prefix(int slot, const void* src_host, int kv_pos,
                                                cudaStream_t stream, int src_pos) {
    using A = C3AttnDims;
    if (src_pos == 0) src_pos = kv_pos;
    if (!inited_ || stream == nullptr || src_host == nullptr) return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    if (kv_pos < 0 || kv_pos > cfg_.kv_capacity || src_pos < kv_pos) return cudaErrorInvalidValue;
    if (kv_pos == 0) return cudaSuccess;
    // An adopted prefix longer than the allocated tier grows first (the need is the prefix's
    // reach past the slot's current position; a rewind restore needs no growth at all).
    if (kv_pos > kv_tier_)
        C3_GPU_CUDA_CHECK(ensure_kv_capacity_(slot, kv_pos - kv_pos_[(size_t)slot], stream));
    // The test hook's planted failure (the F4 tests' red): the KV walk fails at its first
    // plane copy, after the Mamba-2 halves have landed - the half-restored shape.
    if (test_fail_restore_kv_copy_) {
        test_fail_restore_kv_copy_ = false;
        // a real failing call: it returns invalid value and leaves it as the last error
        return cudaMemcpyAsync(nullptr, nullptr, 16, cudaMemcpyHostToDevice, stream);
    }
    const uint8_t* src = static_cast<const uint8_t*>(src_host);
    // The chunks lie src_pos tokens apart (the copy's own length); the head of each is read.
    const size_t chunk = c3_host_snap_plane_chunk_bytes(src_pos, cfg_.kv_dtype);
    const size_t head_bytes = c3_host_snap_plane_chunk_bytes(kv_pos, cfg_.kv_dtype);
    for (int layer = 0; layer < A::kNLayers; ++layer)
        for (int kv = 0; kv < 2; ++kv)
            for (int head = 0; head < A::kNKVHeads; ++head) {
                const size_t chunk_off = c3_host_snap_chunk_index(layer, kv, head) * chunk;
                if (cfg_.kv_dtype == C3KvDtype::BF16) {
                    const size_t dst_elem =
                        c3_attn_kv_plane_base(slot, layer, kv, head, A::kNLayers, A::kNKVHeads,
                                              kv_tier_, A::kHeadDim);
                    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(d_kv_ + dst_elem, src + chunk_off, head_bytes,
                                                      cudaMemcpyHostToDevice, stream));
                } else {
                    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                        d_kvq_data_ + c3_kvq_data_plane_base(slot, layer, kv, head, kv_tier_),
                        src + chunk_off, (size_t)kv_pos * (size_t)A::kHeadDim,
                        cudaMemcpyHostToDevice, stream));
                    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                        d_kvq_scale_ + c3_kvq_scale_plane_base(slot, layer, kv, head, kv_tier_),
                        src + chunk_off + (size_t)src_pos * (size_t)A::kHeadDim,
                        (size_t)kv_pos * 2u, cudaMemcpyHostToDevice, stream));
                }
            }
    return cudaStreamSynchronize(stream);
}

// The host-snapshot restore's all-or-nothing shape (F4).  The plain two-step restore
// (restore_slot_states_host, then restore_slot_kv_prefix) can fail between its halves: the
// Mamba-2 halves land, the KV copy fails, and the caller's full prefill from position 0
// would build on the snapshot's Mamba-2 state - silently wrong output for the whole
// request.  This wrapper re-zeroes the Mamba-2 pools on every failure way out (exactly
// what reset_slot leaves), keeps kv_pos untouched (0 in the caller's flow, where the reset
// already ran), and reports which road the caller may take:
//   0  - the snapshot restored (the Mamba-2 halves, the KV prefix [0, kv_pos), kv_pos set);
//   -1 - the restore failed but the slot is back at the reset state: the caller's full
//        prefill from position 0 is safe (the failure text rides *first_err);
//   >0 - the re-zero itself failed with this CUDA error: the slot is neither the snapshot
//        nor the reset state, and the caller must fail the request and mark the slot dirty.
// A fatal first error ends the engine at the caller's check before any of this matters.
int C3GpuEngine::restore_host_snap_slot(int slot, const float* src_conv_host,
                                        const float* src_ssm_host, const void* src_kv_host,
                                        int kv_pos, cudaStream_t stream, cudaError_t* first_err,
                                        int src_pos) {
    cudaError_t rc = restore_slot_states_host(slot, src_conv_host, src_ssm_host, stream);
    if (rc == cudaSuccess) {
        rc = restore_slot_kv_prefix(slot, src_kv_host, kv_pos, stream, src_pos);
        if (rc == cudaSuccess) {
            set_kv_pos(slot, kv_pos);
            return 0;
        }
    }
    if (first_err != nullptr) *first_err = rc;
    // The failed call left its error as the thread's last one, and the next kernel launch ends
    // in cudaGetLastError(): without this the full prefill would fail on the old error.
    cudaGetLastError();
    const cudaError_t rz = reset_slot(slot, stream);
    return rz == cudaSuccess ? -1 : static_cast<int>(rz);
}

// Joins the CPU-miss workers on every way out of run_expert_section_'s overlap road.
// The dispatch hands the workers a job array on that function's stack; a C3_GPU_CUDA_CHECK
// failure between start_async and the join must not return while the workers still read
// the array and write their outputs - the guard waits in its destructor on every early
// return.  The buffers the workers touch: the job array (stack - the guard is declared
// AFTER it, so it is destroyed first and a reorder cannot silently bring the fault back),
// h_expert_store_ (the pinned store, job->expert), h_x_norm_ (the pinned x_norm row) and
// h_cpu_moe_out_ (the output rows) - engine members, alive longer than any call.
struct C3CpuMissJoin {
    C3CpuMoePool* pool = nullptr;
    bool armed = false;
    ~C3CpuMissJoin() {
        if (armed && pool != nullptr) pool->wait();
    }
};

// ---- the decode CUDA Graphs' methods (STRATA_C3_CUDA_GRAPHS) ----
//
// One decode step's trunk, cut at its MoE routing syncs, is 23 static stretches (segments)
// plus a tail.  A segment's launches never depend on which token the step carries or where
// its KV position sits - the four per-token scalars ride the device block the kernels read
// (C3StepScalars) - so each segment captures once per (slot, attention variant) and
// replays with one cudaGraphLaunch per token.  The syncs, the host's expert-cache decisions
// and the miss pipeline stay between the launches: the graphs road's stream order is the
// direct road's, byte for byte, only the enqueue count collapses (~300 launches -> ~25).

// The expert section one routing sync hands to the host: the LRU seat, the miss copies on
// h2d_stream_ behind their events, the hits' and the shared expert's runs, the CPU-miss
// dispatch.  Moved verbatim out of the old MOE case (the direct road's behavior, e_i ->
// the explicit moe_idx) - this is what stays OUTSIDE the graphs, every step, both roads.
cudaError_t C3GpuEngine::run_expert_section_(int slot, int moe_idx, cudaStream_t stream) {
    using D = C3Mamba2Dims;
    using A = C3AttnDims;
    using E = C3MoeDims;
    (void)slot;
    const int d_model = A::kDModel;
    const C3GpuMoeDeviceBlock& eb = weights_.moe[moe_idx];

    // One expert's up/relu2/down chain, into its own combine row (the original k -
    // reordering the runs below changes no bits, only when each row is written).
    auto run_expert_k = [&](const uint8_t* slot_base, int k) -> cudaError_t {
        if (cfg_.expert_dtype == C3GpuExpertDtype::Q4G32) {
            // The pack's Q4G32 bytes run through the warp-per-row quant GEMV: the
            // packed rows are the only weight traffic (no dequant scratch, no cuBLAS),
            // and the FP32 vectors go straight in - no BF16 staging for the routed
            // path.  The slot splits at the up matrix's bytes, the same up-then-down
            // order the pinned store holds.
            C3_GPU_CUDA_CHECK(quant::c3_q4g32_cuda_gemv(slot_base, d_x_norm_, d_moe_h_, d_model,
                                                        E::kMoeIntermediate, stream));
            C3_GPU_CUDA_CHECK(c3_moe_cuda_squ_relu(d_moe_h_, E::kMoeIntermediate, stream));
            C3_GPU_CUDA_CHECK(quant::c3_q4g32_cuda_gemv(
                slot_base + expert_up_bytes_, d_moe_h_,
                d_moe_obuf_ + (size_t)k * (size_t)d_model, E::kMoeIntermediate, d_model,
                stream));
        } else {
            const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(slot_base);
            const __nv_bfloat16* down = reinterpret_cast<const __nv_bfloat16*>(
                slot_base + (size_t)E::kMoeIntermediate * (size_t)d_model * 2u);
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemv_bf16(
                up, d_x_bf16_, d_moe_h_, E::kMoeIntermediate, d_model, stream)));
            C3_GPU_CUDA_CHECK(c3_gpu_launch_squ_relu_bf16(d_moe_h_, d_moe_h_bf16_,
                                                          E::kMoeIntermediate, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(down, d_moe_h_bf16_,
                                d_moe_obuf_ + (size_t)k * (size_t)d_model, d_model,
                                E::kMoeIntermediate, stream)));
        }
        return cudaSuccess;
    };
    // The shared expert: always on, no routing weight.
    auto run_shared_expert = [&]() -> cudaError_t {
        C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemv_bf16(
            eb.shared_up, d_x_bf16_, d_moe_h_, E::kSharedIntermediate, d_model, stream)));
        C3_GPU_CUDA_CHECK(c3_gpu_launch_squ_relu_bf16(d_moe_h_, d_moe_h_bf16_,
                                                      E::kSharedIntermediate, stream));
        C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemv_bf16(
            eb.shared_down, d_moe_h_bf16_, d_moe_shared_, d_model, E::kSharedIntermediate,
            stream)));
        return cudaSuccess;
    };
    if (lru_.capacity() < E::kTopK) {
        // A pool shallower than the token's top-k cannot seat this step's experts
        // apart: the old inline path, each miss copying on the caller's stream right
        // before its pair, so the stream order serializes every reseat behind the
        // reads it replaces.
        for (int k = 0; k < E::kTopK; ++k) {
            const int gid = expert_gid(moe_idx, h_stage_[k]);
            const C3GpuExpertLru::Acquired acq = lru_.acquire(gid);
            if (acq.slot < 0) return cudaErrorInvalidValue;  // every slot pinned: a caller bug
            uint8_t* slot_base = d_expert_pool_ + (size_t)acq.slot * expert_bytes_;
            if (acq.hit) {
                ++perf_.expert_hits;
            } else {
                ++perf_.expert_misses;
                perf_.h2d_bytes += expert_bytes_;
                C3_GPU_CUDA_CHECK(cudaMemcpyAsync(slot_base,
                                                  h_expert_store_ + (size_t)gid * expert_bytes_,
                                                  expert_bytes_, cudaMemcpyHostToDevice, stream));
            }
            C3_GPU_CUDA_CHECK(run_expert_k(slot_base, k));
        }
        C3_GPU_CUDA_CHECK(run_shared_expert());
    } else {
        // The overlap: pin this token's hits and every in-flight miss slot while the
        // pass seats the GPU-path misses up front (a pool at least top-k deep always
        // has a slot for each), then run the hits and the shared expert while
        // h2d_stream_ fetches, and run each miss only behind its own copy's event.
        // Every miss keeps its original combine row, so the combine is unchanged.
        // CPU-miss mode splits the token's absent experts three ways: a resident
        // expert is a hit, its first three consecutive misses run on the worker
        // pool (no LRU eviction, no 5.35 MiB PCIe copy), and a fourth consecutive
        // miss promotes through the seat-and-copy path below - one-off misses never
        // thrash PCIe, a shifted hot set still lands in VRAM.  The pool never
        // touches the LRU: this thread stays the cache's only writer.
        int gids[E::kTopK];
        int hit_slot[E::kTopK];
        int miss_k[E::kTopK];
        int miss_slot[E::kTopK];
        int cpu_miss_k[E::kTopK];
        C3CpuExpertJob cpu_jobs[E::kTopK];
        C3CpuMissJoin cpu_miss_join;  // after cpu_jobs: destroyed first, joins the workers
        int n_miss = 0, n_cpu = 0, n_pooled = 0, fail_m = -1;
        for (int k = 0; k < E::kTopK; ++k) {
            gids[k] = expert_gid(moe_idx, h_stage_[k]);
            hit_slot[k] = -1;
            if (lru_.slot_of(gids[k]) >= 0) {
                const C3GpuExpertLru::Acquired acq = lru_.acquire(gids[k]);
                hit_slot[k] = acq.slot;
                lru_.pin(gids[k]);  // a miss's seat must not take this token's hits
                ++perf_.expert_hits;
                if (cpu_miss_active_) miss_count_[gids[k]] = 0;
            } else if (cpu_miss_active_ &&
                       ++miss_count_[gids[k]] < kC3CpuMissPromoteThreshold) {
                // The pool computes this expert from the pinned store against the
                // piggybacked x_norm row; the routing-weight multiply stays with the
                // combine kernel below, like every GPU row's.
                cpu_miss_k[n_cpu] = k;
                cpu_jobs[n_cpu].expert =
                    h_expert_store_ + (size_t)gids[k] * expert_bytes_;
                cpu_jobs[n_cpu].out = h_cpu_moe_out_ + (size_t)k * (size_t)d_model;
                ++n_cpu;
                ++perf_.expert_misses;
                ++perf_.cpu_expert_runs;
            } else {
                if (cpu_miss_active_) miss_count_[gids[k]] = 0;
                miss_k[n_miss++] = k;
            }
        }
        // The CPU misses start before any GPU enqueue: the workers crunch the
        // pinned store while the main thread builds the stream below, and wait()
        // only runs at the block's end, after all of it.
        if (n_cpu > 0) {
            cpu_pool_.start_async(cpu_jobs, n_cpu, h_x_norm_, d_model,
                                  E::kMoeIntermediate,
                                  quant::c3_q4g32_row_bytes(d_model));
            cpu_miss_join.pool = &cpu_pool_;
            cpu_miss_join.armed = true;  // every early return from here joins the workers
        }
        for (int m = 0; m < n_miss; ++m) {
            const int k = miss_k[m];
            const C3GpuExpertLru::Acquired acq = lru_.acquire(gids[k]);
            if (acq.slot < 0) {
                fail_m = m;  // unreachable at capacity >= kTopK; a caller bug's shape
                break;
            }
            miss_slot[m] = acq.slot;
            lru_.pin_slot(acq.slot);  // a later miss's seat must not relabel it mid-copy
            ++perf_.expert_misses;
            perf_.h2d_bytes += expert_bytes_;
            n_pooled = m + 1;
        }
        for (int k = 0; k < E::kTopK; ++k)
            if (hit_slot[k] >= 0) lru_.unpin(gids[k]);
        for (int m = 0; m < n_pooled; ++m) lru_.unpin_slot(miss_slot[m]);
        if (fail_m >= 0) return cudaErrorInvalidValue;  // every slot pinned: a caller bug
        // The first two miss copies start now, so PCIe runs under the compute below.
        for (int m = 0; m < n_miss && m < 2; ++m) {
            if (test_fail_miss_copy_ && m == 0) {
                // The test hook's planted failure (the recovery tests' style): the site
                // returns before its copy - exactly the early return the join guard
                // must survive.  A plain invalid-value keeps the context alive.
                test_fail_miss_copy_ = false;
                return cudaErrorInvalidValue;
            }
            C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                d_expert_pool_ + (size_t)miss_slot[m] * expert_bytes_,
                h_expert_store_ + (size_t)gids[miss_k[m]] * expert_bytes_,
                expert_bytes_, cudaMemcpyHostToDevice, h2d_stream_));
            C3_GPU_CUDA_CHECK(cudaEventRecord(ev_copy_done_[m & 1], h2d_stream_));
        }
        // The resident hits need no copy.  The Q4G32 experts run as TWO batched
        // launches (all hits' up projections with the squ_relu pass fused into the
        // up kernel's store, then all hits' down projections straight into their
        // original combine rows - same lane math, same bits as the per-expert
        // chain), into the prefill-only d_moe_h_chunk_ scratch: dead during decode,
        // and its max_chunk_ * kTopK * kMoeIntermediate floats are always at least
        // the n_hits rows the up pass writes.  The BF16 experts keep the per-k
        // chain (their up GEMV is cuBLAS).
        int hit_k[E::kTopK];
        int n_hits = 0;
        for (int k = 0; k < E::kTopK; ++k)
            if (hit_slot[k] >= 0) hit_k[n_hits++] = k;
        if (cfg_.expert_dtype == C3GpuExpertDtype::Q4G32 && n_hits > 0) {
            quant::C3Q4BatchedPtrs up_ptrs{};     // the tail past n_hits is never read
            quant::C3Q4BatchedPtrs down_ptrs{};
            for (int h = 0; h < n_hits; ++h) {
                const uint8_t* slot_base =
                    d_expert_pool_ + (size_t)hit_slot[hit_k[h]] * expert_bytes_;
                up_ptrs.ptr[h] = slot_base;       // the up matrix starts the slot
                up_ptrs.row_idx[h] = h;           // the activation row the down pass reads
                down_ptrs.ptr[h] = slot_base + expert_up_bytes_;
                down_ptrs.row_idx[h] = hit_k[h];  // the original combine row
            }
            C3_GPU_CUDA_CHECK(quant::c3_q4g32_cuda_gemv_batched(
                up_ptrs, d_x_norm_, 0, d_moe_h_chunk_, (size_t)E::kMoeIntermediate,
                d_model, E::kMoeIntermediate, n_hits, true, stream));
            C3_GPU_CUDA_CHECK(quant::c3_q4g32_cuda_gemv_batched(
                down_ptrs, d_moe_h_chunk_, (size_t)E::kMoeIntermediate, d_moe_obuf_,
                (size_t)d_model, E::kMoeIntermediate, d_model, n_hits, false, stream));
        } else {
            for (int h = 0; h < n_hits; ++h)
                C3_GPU_CUDA_CHECK(run_expert_k(
                    d_expert_pool_ + (size_t)hit_slot[hit_k[h]] * expert_bytes_, hit_k[h]));
        }
        // ... and the shared expert rides along while h2d_stream_ fetches.
        C3_GPU_CUDA_CHECK(run_shared_expert());
        // Each miss waits its own copy (the same-parity record for m + 2 is only
        // enqueued after this wait, which is what keeps each wait on its own copy).
        for (int m = 0; m < n_miss; ++m) {
            const int k = miss_k[m];
            C3_GPU_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_copy_done_[m & 1], 0));
            C3_GPU_CUDA_CHECK(run_expert_k(
                d_expert_pool_ + (size_t)miss_slot[m] * expert_bytes_, k));
            if (m + 2 < n_miss) {
                C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                    d_expert_pool_ + (size_t)miss_slot[m + 2] * expert_bytes_,
                    h_expert_store_ + (size_t)gids[miss_k[m + 2]] * expert_bytes_,
                    expert_bytes_, cudaMemcpyHostToDevice, h2d_stream_));
                C3_GPU_CUDA_CHECK(cudaEventRecord(ev_copy_done_[m & 1], h2d_stream_));
            }
        }
        // The CPU misses' rows land last: wait() joins the workers (their outputs are
        // complete), then one 10.75 kB pinned -> obuf copy per slot feeds its combine
        // row.  Nothing else writes d_moe_obuf_ this block, so the combine sees the
        // whole token's six rows exactly as the all-GPU path built them.
        if (n_cpu > 0) {
            cpu_pool_.wait();
            cpu_miss_join.armed = false;  // joined: the destructor below has nothing to do
            for (int c = 0; c < n_cpu; ++c) {
                const int k = cpu_miss_k[c];
                C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                    d_moe_obuf_ + (size_t)k * (size_t)d_model,
                    h_cpu_moe_out_ + (size_t)k * (size_t)d_model,
                    d_model * sizeof(float), cudaMemcpyHostToDevice, stream));
            }
        }
    }
    return cudaSuccess;
}

// The walker: today's exact launch sequence for one segment, with the kernels' _dev twins
// reading d_step_scalars_ when scal is non-null (a captured graph cannot take per-token
// kernel arguments).  Segment 0 opens with the embedding; every later segment opens with
// the previous MoE's combine (the first launch after that block's sync); every segment
// closes with its MoE's pre-part, whose D2H ids copy is the sync point the caller owns.
cudaError_t C3GpuEngine::enqueue_segment_(int slot, int seg, int pos, int token,
                                          const C3StepScalars* scal, cudaStream_t stream) {
    using D = C3Mamba2Dims;
    using A = C3AttnDims;
    using E = C3MoeDims;
    const int d_model = A::kDModel;
    if (seg == 0) {
        // The token's embedding row (BF16) becomes the residual stream (FP32).  The graphs
        // road gathers it from the device scalar block (c3_gpu_embed_gather_kernel reads
        // token ids from memory); BF16 -> FP32 is elementwise exact, so the row's bits
        // equal the direct road's bf16_to_f32 copy of the same weights.
        if (scal != nullptr)
            C3_GPU_CUDA_CHECK(c3_gpu_launch_embed_gather(weights_.embed, &scal->tok_id, d_x_,
                                                         d_model, 1, stream));
        else
            C3_GPU_CUDA_CHECK(c3_gpu_launch_bf16_to_f32(
                weights_.embed + (size_t)token * (size_t)d_model, d_x_, d_model, stream));
        // The parity block capture's point 0: the trunk's input row (the embedding).
        if (blk_cap_ != nullptr && scal == nullptr)
            C3_GPU_CUDA_CHECK(capture_block_rows_(0, d_x_, stream));
    } else {
        C3_GPU_CUDA_CHECK(c3_gpu_launch_moe_combine(d_moe_obuf_, d_moe_shared_,
                                                    d_expert_weights_, d_m_out_, d_model,
                                                    E::kTopK, stream));
    }
    for (int bi = seg_first_block_[(size_t)seg]; bi <= seg_moe_block_[(size_t)seg]; ++bi) {
        const BlockKind kind = cfg_.block_kinds[(size_t)bi];
        const float* norm_w = weights_.block_norms + (size_t)bi * (size_t)d_model;
        // The fused pre-norm: every block after the first folds its predecessor's residual
        // add (d_m_out_) in, and the kernel writes both norm outputs - the FP32 d_x_norm_
        // the Q4G32 routed GEMVs read, the BF16 d_x_bf16_ the cuBLAS projections read - so
        // the per-branch f32_to_bf16 staging launches below are gone.  d_x_ keeps the
        // updated stream in place (debug_read_hidden's contract).
        C3_GPU_CUDA_CHECK(c3_gpu_launch_rmsnorm_dual(
            d_x_, bi == 0 ? nullptr : d_m_out_, norm_w, d_x_norm_, d_x_bf16_, d_model,
            C3Mamba2Dims::kRmsEps, stream));
        // The parity block capture: after block bi >= 1's fused pre-norm, d_x_ holds the
        // residual stream after block bi - 1's output (the fold's in-place write).
        if (blk_cap_ != nullptr && scal == nullptr && bi >= 1)
            C3_GPU_CUDA_CHECK(capture_block_rows_(bi, d_x_, stream));
        switch (kind) {
        case BlockKind::MAMBA2: {
            const int m_i = blk_m_idx_[(size_t)bi];
            const C3GpuMambaDeviceBlock& mb = weights_.mamba[m_i];
            float* ip = d_ip_;                       // [10304]: z | xBC | dt
            float* conv_out = ip + D::kInProjRows;   // [6144]: x | B | C
            float* dt = conv_out + D::kXBC;          // [64]
            float* decay = dt + D::kDt;              // [64]
            float* y = decay + D::kDt;               // [4096]
            float* conv_state = conv_state_(slot, m_i);
            float* ssm_state = ssm_state_(slot, m_i);
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(mb.in_proj, d_x_bf16_, ip, D::kInProjRows, d_model, stream)));
            c3_mamba2_conv_decode_kernel<<<dim3((unsigned)((D::kXBC + 255) / 256)), dim3(256), 0, stream>>>(
                mb.conv_weight, mb.conv_bias, ip + D::kDInner, conv_out, conv_state);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            c3_mamba2_dt_decay_kernel<<<dim3(1), dim3((unsigned)D::kDt), 0, stream>>>(
                ip + D::kDInner + D::kXBC, mb.dt_bias, mb.a_log, dt, decay);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            C3_GPU_CUDA_CHECK(
                c3_mamba2_ssm_decode_launch(conv_out, dt, decay, mb.d_skip, y, ssm_state, stream));
            c3_mamba2_gated_norm_kernel<<<dim3((unsigned)(D::kDInner / D::kNormGroup)),
                                          dim3((unsigned)D::kNormGroup), 0, stream>>>(
                ip, mb.norm_weight, y, d_vec_bf16_, D::kRmsEps);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(mb.out_proj, d_vec_bf16_, d_m_out_, d_model, D::kDInner, stream)));
            break;
        }
        case BlockKind::ATTENTION: {
            const int a_i = blk_a_idx_[(size_t)bi];
            const C3GpuAttnDeviceBlock& ab = weights_.attn[a_i];
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(ab.wq, d_x_bf16_, d_attn_q_, A::kQDim, d_model, stream)));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(ab.wk, d_x_bf16_, d_attn_k_, A::kKVDim, d_model, stream)));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(ab.wv, d_x_bf16_, d_attn_v_, A::kKVDim, d_model, stream)));
            const int layer = a_i;
            const bool kv_q = cfg_.kv_dtype != C3KvDtype::BF16;
            if (kv_q) {  // the quantized planes: the per-row Q8/FP8 append
                if (scal != nullptr)
                    C3_GPU_CUDA_CHECK(c3_gpu_launch_kv_append_q_dev(
                        d_kvq_data_, d_kvq_scale_, slot, layer, kv_tier_, &scal->pos,
                        d_attn_k_, d_attn_v_, cfg_.kv_dtype, stream));
                else
                    C3_GPU_CUDA_CHECK(c3_gpu_launch_kv_append_q(
                        d_kvq_data_, d_kvq_scale_, slot, layer, pos, kv_tier_, d_attn_k_,
                        d_attn_v_, cfg_.kv_dtype, stream));
            } else {
                if (scal != nullptr)
                    C3_GPU_CUDA_CHECK(c3_gpu_launch_kv_append_dev(d_kv_, slot, layer, kv_tier_,
                                                                  &scal->pos, d_attn_k_, d_attn_v_,
                                                                  stream));
                else
                    C3_GPU_CUDA_CHECK(c3_gpu_launch_kv_append(d_kv_, slot, layer, pos, kv_tier_,
                                                              d_attn_k_, d_attn_v_, stream));
            }
            const int cache_pos = pos + 1;  // the kernel attends to [0, cache_pos): the token sees itself
            if (cache_pos > 256 && max_chunk_ >= 64) {
                int n_splits = (cache_pos + 127) / 128;
                if (n_splits > 32) n_splits = 32;
                if (kv_q) {
                    if (scal != nullptr)
                        C3_GPU_CUDA_CHECK(c3_gpu_launch_kv_attn_decode_split_q_dev(
                            d_kvq_data_, d_kvq_scale_, d_attn_q_, d_attn_heads_chunk_,
                            d_attn_heads_, kv_tier_, slot, layer, c3_attn_softmax_scale(),
                            cfg_.kv_dtype, stream, &scal->cache_pos, &scal->n_splits));
                    else
                        C3_GPU_CUDA_CHECK(c3_gpu_launch_kv_attn_decode_split_q(
                            d_kvq_data_, d_kvq_scale_, d_attn_q_, d_attn_heads_chunk_,
                            d_attn_heads_, kv_tier_, cache_pos, slot, layer,
                            c3_attn_softmax_scale(), n_splits, cfg_.kv_dtype, stream));
                } else if (scal != nullptr) {
                    // The max split grid: the kernel reads n_splits (the direct road's
                    // exact value) from the device block and the splits past it exit
                    // through the same start >= end path, whose empty partials the reduce
                    // never reads - the captured reduction is the direct road's, bit for
                    // bit, and the segment captures once for every cache_pos past 256.
                    C3StepDev st;
                    st.cache_pos_p = &scal->cache_pos;
                    st.n_splits_p = &scal->n_splits;
                    c3_gpu_attn_decode_split_kernel<C3StepDev><<<
                        dim3((unsigned)A::kNKVHeads, 32),
                        dim3((unsigned)(A::kQPerKV * 32)), 0, stream>>>(
                        d_kv_, d_attn_q_, d_attn_heads_chunk_, kv_tier_, st, slot, layer,
                        c3_attn_softmax_scale());
                    C3_GPU_CUDA_CHECK(cudaGetLastError());
                    C3StepDev rs;
                    rs.n_splits_p = &scal->n_splits;
                    c3_gpu_attn_decode_reduce_kernel<C3StepDev><<<
                        dim3((unsigned)A::kNHeads), dim3((unsigned)A::kHeadDim), 0, stream>>>(
                        d_attn_heads_chunk_, d_attn_heads_, rs);
                    C3_GPU_CUDA_CHECK(cudaGetLastError());
                } else {
                    C3StepArg st;
                    st.cache_pos_v = cache_pos;
                    st.n_splits_v = n_splits;
                    c3_gpu_attn_decode_split_kernel<C3StepArg><<<
                        dim3((unsigned)A::kNKVHeads, (unsigned)n_splits),
                        dim3((unsigned)(A::kQPerKV * 32)), 0, stream>>>(
                        d_kv_, d_attn_q_, d_attn_heads_chunk_, kv_tier_, st, slot, layer,
                        c3_attn_softmax_scale());
                    C3_GPU_CUDA_CHECK(cudaGetLastError());
                    C3StepArg rs;
                    rs.n_splits_v = n_splits;
                    c3_gpu_attn_decode_reduce_kernel<C3StepArg><<<
                        dim3((unsigned)A::kNHeads), dim3((unsigned)A::kHeadDim), 0, stream>>>(
                        d_attn_heads_chunk_, d_attn_heads_, rs);
                    C3_GPU_CUDA_CHECK(cudaGetLastError());
                }
            } else if (kv_q) {
                if (scal != nullptr)
                    C3_GPU_CUDA_CHECK(c3_gpu_launch_kv_attn_decode_small_q_dev(
                        d_kvq_data_, d_kvq_scale_, d_attn_q_, d_attn_heads_, kv_tier_, slot,
                        layer, c3_attn_softmax_scale(), cfg_.kv_dtype, stream,
                        &scal->cache_pos));
                else
                    C3_GPU_CUDA_CHECK(c3_gpu_launch_kv_attn_decode_small_q(
                        d_kvq_data_, d_kvq_scale_, d_attn_q_, d_attn_heads_, kv_tier_, cache_pos,
                        slot, layer, c3_attn_softmax_scale(), cfg_.kv_dtype, stream));
            } else {
                C3AttnDecodeArgs aa;
                aa.cache = d_kv_;
                aa.dtype = C3KVDType::BF16;
                aa.q = d_attn_q_;
                aa.out = d_attn_heads_;
                aa.slot = slot;
                aa.layer = layer;
                aa.cache_pos = cache_pos;
                aa.capacity = kv_tier_;
                if (scal != nullptr)
                    C3_GPU_CUDA_CHECK(c3_attn_decode_launch_dev(aa, &scal->cache_pos, stream));
                else
                    C3_GPU_CUDA_CHECK(c3_attn_decode_launch(aa, stream));
            }
            C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_attn_heads_, d_vec_bf16_, A::kQDim, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(ab.wo, d_vec_bf16_, d_m_out_, d_model, A::kQDim, stream)));
            break;
        }
        case BlockKind::MOE: {
            // The segment's closing MoE (the seg-th, 0-based): its pre-part only - the
            // routing sync and the expert section are the caller's, the combine opens the
            // NEXT segment (or the tail).
            const int e_i = seg;
            const C3GpuMoeDeviceBlock& eb = weights_.moe[e_i];
            if (eb.e_score_correction_bias == nullptr) return cudaErrorInvalidValue;
            // CPU-miss mode piggybacks this block's pre-norm row back before the gate runs:
            // the copy is stream-ordered ahead of the h_stage_ readback's sync below, so it
            // costs no extra sync - and it carries the same FP32 d_x_norm_ the CUDA Q4G32
            // GEMV would read, which is what keeps a CPU-run expert's rows in the GPU
            // rows' parity class.
            if (cpu_miss_active_)
                C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_x_norm_, d_x_norm_, d_model * sizeof(float),
                                                  cudaMemcpyDeviceToHost, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
                blas_.gemv_bf16(eb.gate, d_x_bf16_, d_gate_logits_, E::kNExperts, d_model, stream)));
            C3_GPU_CUDA_CHECK(c3_gpu_launch_sigmoid(d_gate_logits_, d_gate_scores_, E::kNExperts, stream));
            c3_moe_route_topk_kernel<<<dim3(1), dim3((unsigned)E::kNExperts), 0, stream>>>(
                d_gate_scores_, eb.e_score_correction_bias, d_expert_ids_, d_expert_weights_,
                E::kNExperts, E::kTopK, E::kRoutedScale, 1);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            // The ids come back (the step's one sync per MoE block) so the engine can
            // drive the expert cache; the routing weights stay on the card.  The route
            // kernel's chosen mask makes the six ids distinct, so each (k, gid) pair below
            // is its expert's only claim this step.
            C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_stage_, d_expert_ids_,
                                              sizeof(int) * (size_t)E::kTopK, cudaMemcpyDeviceToHost,
                                              stream));
            break;
        }
        }
        // The block's residual add is folded into the NEXT block's pre-norm (see the loop
        // top), not launched here.
    }
    return cudaSuccess;
}

// The tail piece (all static - both roads launch the same kernels; the graphs road wraps
// them in one graph): the last MoE's combine, then the mode's close.  tail_idx: 0 = no
// logits (the standalone residual add), 1 = the greedy argmax + its 4-byte readback, 2 =
// the host-logits row staging, 3 = sampled (final norm + lm_head only - the three sampler
// kernels take per-token params/u and launch uncaptured right after, before the sync).
cudaError_t C3GpuEngine::enqueue_tail_(int tail_idx, cudaStream_t stream) {
    using A = C3AttnDims;
    using E = C3MoeDims;
    const int d_model = A::kDModel;
    C3_GPU_CUDA_CHECK(c3_gpu_launch_moe_combine(d_moe_obuf_, d_moe_shared_, d_expert_weights_,
                                                d_m_out_, d_model, E::kTopK, stream));
    if (tail_idx == 0) {
        // No final norm to fold the last block's residual add into: keep the standalone
        // add so d_x_ still leaves the step holding the full pre-final-norm residual
        // stream (debug_read_hidden's contract, and the next step's embedding write
        // overwrite it regardless).
        C3_GPU_CUDA_CHECK(c3_gpu_launch_residual_add(d_x_, d_m_out_, d_model, stream));
        // The parity block capture's point 52: the residual stream after the last block.
        C3_GPU_CUDA_CHECK(capture_block_rows_(52, d_x_, stream));
        return cudaSuccess;
    }
    // The final norm_f folds the last block's residual add in (the trunk no longer runs
    // it) and writes the BF16 mirror the lm_head GEMV reads, in the same pass.
    C3_GPU_CUDA_CHECK(c3_gpu_launch_rmsnorm_dual(d_x_, d_m_out_, weights_.final_norm, d_x_norm_,
                                                 d_x_bf16_, d_model, C3Mamba2Dims::kRmsEps, stream));
    // The parity block capture's point 52: d_x_ holds the folded residual stream.
    C3_GPU_CUDA_CHECK(capture_block_rows_(52, d_x_, stream));
    C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
        blas_.gemv_bf16(weights_.lm_head, d_x_bf16_, d_logits_, kC3GpuVocab, d_model, stream)));
    if (tail_idx == 2) {
        // The sampled path: the whole row comes back (512 KiB into the pinned stage), the
        // argmax kernels are skipped - the caller reads host_logits() and samples on the
        // host (temperature / top_k / top_p / seed, gpu/c3_gpu_sampling.hpp).  *out_token
        // carries no pick here.  (The F5 flag is scanned on the host after the sync -
        // no argmax kernels ran on this road.)
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_logits_, d_logits_,
                                          sizeof(float) * (size_t)kC3GpuVocab,
                                          cudaMemcpyDeviceToHost, stream));
        return cudaSuccess;
    }
    if (tail_idx == 1) {
        C3_GPU_CUDA_CHECK(c3_gpu_launch_argmax(d_logits_, kC3GpuVocab, d_argmax_partials_,
                                               argmax_blocks_, d_argmax_out_,
                                               d_logits_nonfinite_, stream));
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_stage_ + E::kTopK, d_argmax_out_, sizeof(int),
                                          cudaMemcpyDeviceToHost, stream));
        // The F5 flag rides the same sync (one more 4-byte copy, no new synchronize).
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_stage_ + E::kTopK + 1, d_logits_nonfinite_,
                                          sizeof(int), cudaMemcpyDeviceToHost, stream));
        return cudaSuccess;
    }
    return cudaSuccess;  // 3 = SampleGpu: the sampler kernels stay outside the graph
}

// Replays one segment's captured exec, capturing the walker's enqueues on first use (the
// capture records without executing; the graph launch that follows executes the step, so
// state advances exactly once).  The per-slot table is flat [slot][seg][variant].
cudaError_t C3GpuEngine::launch_segment_graph_(int slot, int seg, int variant, int pos, int token,
                                               cudaStream_t stream) {
    const size_t flat = ((size_t)slot * (size_t)n_moe_ + (size_t)seg) * 2u + (size_t)variant;
    if (seg_live_[flat]) {
        ++perf_.graph_launches;
        return cudaGraphLaunch(seg_exec_[flat], stream);
    }
    cudaError_t rc = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (rc != cudaSuccess) return rc;
    cudaGraph_t graph = nullptr;
    const cudaError_t walk_rc =
        enqueue_segment_(slot, seg, pos, token, d_step_scalars_, stream);
    const cudaError_t end_rc = cudaStreamEndCapture(stream, &graph);  // leaves capture mode either way
    if (walk_rc != cudaSuccess || end_rc != cudaSuccess) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        return walk_rc != cudaSuccess ? walk_rc : end_rc;
    }
    cudaGraphExec_t exec = nullptr;
    rc = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (rc != cudaSuccess) return rc;
    seg_exec_[flat] = exec;
    seg_live_[flat] = 1;
    ++perf_.graph_launches;
    rc = cudaGraphLaunch(exec, stream);
    if (rc != cudaSuccess) {
        // the launch failed - the segment did not run; the caller re-runs it directly
        seg_exec_[flat] = nullptr;
        seg_live_[flat] = 0;
        cudaGraphExecDestroy(exec);
    }
    return rc;
}

// The tail's twin: one exec per tail_idx, slot-independent (global scratch only), so a
// capture survives slot switches and serves every slot.
cudaError_t C3GpuEngine::launch_tail_graph_(int tail_idx, cudaStream_t stream) {
    if (tail_exec_[tail_idx] != nullptr) {
        ++perf_.graph_launches;
        return cudaGraphLaunch(tail_exec_[tail_idx], stream);
    }
    cudaError_t rc = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (rc != cudaSuccess) return rc;
    cudaGraph_t graph = nullptr;
    const cudaError_t walk_rc = enqueue_tail_(tail_idx, stream);
    const cudaError_t end_rc = cudaStreamEndCapture(stream, &graph);
    if (walk_rc != cudaSuccess || end_rc != cudaSuccess) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        return walk_rc != cudaSuccess ? walk_rc : end_rc;
    }
    cudaGraphExec_t exec = nullptr;
    rc = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (rc != cudaSuccess) return rc;
    tail_exec_[tail_idx] = exec;
    ++perf_.graph_launches;
    rc = cudaGraphLaunch(exec, stream);
    if (rc != cudaSuccess) {
        tail_exec_[tail_idx] = nullptr;
        cudaGraphExecDestroy(exec);
    }
    return rc;
}

// Drops every captured exec - the KV tier growth's pointer swap and any capture failure
// call this; the next step recaptures lazily (the tail's slot-independent set included,
// it is cheaper to drop everything than to track which pointers went stale).
void C3GpuEngine::invalidate_graphs_() {
    if (seg_exec_ != nullptr) {
        const size_t n = (size_t)cfg_.n_slots * (size_t)n_moe_ * 2u;
        for (size_t i = 0; i < n; ++i) {
            if (seg_exec_[i] != nullptr) {
                cudaGraphExecDestroy(seg_exec_[i]);
                seg_exec_[i] = nullptr;
            }
        }
        std::memset(seg_live_, 0, n);
    }
    for (int i = 0; i < 4; ++i) {
        if (tail_exec_[i] != nullptr) {
            cudaGraphExecDestroy(tail_exec_[i]);
            tail_exec_[i] = nullptr;
        }
    }
}

// The fail-open road: log once, drop the captures, restore the handle's direct-road
// workspace (an explicit workspace could in principle shift a cuBLAS algorithm choice -
// the fallback must be today's configuration), and let the caller finish the step with
// the direct launches.  graphs_live_ stays off for the engine's lifetime.
void C3GpuEngine::graphs_fail_(cudaError_t rc) {
    if (graphs_live_) {
        std::fprintf(stderr,
                     "[c3] graphs: capture failed (%s) - decode continues on the direct "
                     "road (STRATA_C3_CUDA_GRAPHS=0 skips the attempt)\n",
                     cudaGetErrorString(rc));
        graphs_live_ = false;
        if (cublas_ws_ != nullptr)
            cublasSetWorkspace(blas_.handle, nullptr, 0);
    }
    // The capture failure's error is sticky until someone reads it, and the direct re-run
    // this fail-open exists for must start clean.  Read what is pending: when it is not
    // the rc just logged, log it too - then it is an error that was looked at.
    const cudaError_t pending = cudaGetLastError();
    if (pending != cudaSuccess && pending != rc)
        std::fprintf(stderr, "[c3] graphs: the capture also left %s pending\n",
                     cudaGetErrorString(pending));
    invalidate_graphs_();
}

cudaError_t C3GpuEngine::decode_step_impl_(int slot, int token, int* out_token, cudaStream_t stream,
                                           bool need_logits, C3DecodeTail tail,
                                           const C3SampleParams* params, float u) {
    using D = C3Mamba2Dims;
    using A = C3AttnDims;
    using E = C3MoeDims;
    if (!inited_ || stream == nullptr || out_token == nullptr) return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    if (token < 0 || token >= kC3GpuVocab) return cudaErrorInvalidValue;
    // The tier gate: grows the KV tier when the slot is about to pass it (elastic), or
    // errors when the slot is full past the ceiling (the today shape's check).
    C3_GPU_CUDA_CHECK(ensure_kv_capacity_(slot, 1, stream));
    if (weights_.embed == nullptr || weights_.block_norms == nullptr ||
        weights_.final_norm == nullptr || weights_.lm_head == nullptr)
        return cudaErrorInvalidValue;
    if ((n_mamba_ > 0 && weights_.mamba == nullptr) || (n_attn_ > 0 && weights_.attn == nullptr) ||
        (n_moe_ > 0 && weights_.moe == nullptr))
        return cudaErrorInvalidValue;

    const int pos = kv_pos_[(size_t)slot];

    // The graphs road: one tiny H2D moves the step's four per-token scalars (the token's
    // embed row, the KV position, the attention branch's split count) into the block the
    // captured kernels read - a captured kernel argument is frozen at capture, a loaded
    // value is not, so nothing about a step recaptures a graph as kv_pos advances.  A
    // tier growth above already dropped any stale captures (its pointer swap).
    const int cache_pos = pos + 1;
    if (graphs_live_) {
        h_step_stage_->tok_id = token;
        h_step_stage_->pos = pos;
        h_step_stage_->cache_pos = cache_pos;
        h_step_stage_->n_splits = 0;
        if (cache_pos > 256 && max_chunk_ >= 64) {
            int ns = (cache_pos + 127) / 128;
            if (ns > 32) ns = 32;
            h_step_stage_->n_splits = ns;
        }
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(d_step_scalars_, h_step_stage_, sizeof(C3StepScalars),
                                          cudaMemcpyHostToDevice, stream));
    }

    // The trunk: one graph launch (or the direct walker) per segment, then the step's one
    // sync per MoE block, then the expert section - the stream order is the direct road's
    // in both cases; only the enqueue count collapses (~300 launches -> ~25 graph
    // launches plus the dynamic expert work between them).
    for (int seg = 0; seg < n_moe_; ++seg) {
        if (graphs_live_) {
            const int variant = h_step_stage_->n_splits > 0 ? 1 : 0;
            const cudaError_t grc = launch_segment_graph_(slot, seg, variant, pos, token, stream);
            if (grc != cudaSuccess) {
                // Fail open: log once, drop the captures, finish this segment (and the
                // step) on the direct road; graphs_live_ stays off for the engine's life.
                graphs_fail_(grc);
                C3_GPU_CUDA_CHECK(enqueue_segment_(slot, seg, pos, token, nullptr, stream));
            }
        } else {
            C3_GPU_CUDA_CHECK(enqueue_segment_(slot, seg, pos, token, nullptr, stream));
        }
        // The ids come back (the step's one sync per MoE block) so the engine can drive
        // the expert cache; the routing weights stay on the card.  (The graphs road's D2H
        // ids copy is its segment graph's last node - the same sync, one launch earlier.)
        C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
        C3_GPU_CUDA_CHECK(run_expert_section_(slot, seg, stream));
    }

    // The tail (the mode's close; tail_idx 0 = no logits, 1 = the greedy argmax, 2 = the
    // host-logits row, 3 = the on-card sampled decode - the sampler kernels launch
    // uncaptured in both roads, their params/u move every token).
    const int tail_idx = !need_logits ? 0
                         : (tail == C3DecodeTail::Argmax ? 1
                            : (tail == C3DecodeTail::LogitsHost ? 2 : 3));
    if (graphs_live_) {
        const cudaError_t grc = launch_tail_graph_(tail_idx, stream);
        if (grc != cudaSuccess) {
            graphs_fail_(grc);
            C3_GPU_CUDA_CHECK(enqueue_tail_(tail_idx, stream));
        }
    } else {
        C3_GPU_CUDA_CHECK(enqueue_tail_(tail_idx, stream));
    }
    if (tail_idx == 0) {
        // No readback on this road: d_x_ leaves the step holding the full pre-final-norm
        // residual stream (debug_read_hidden's contract).  No logits this step: clear the
        // F5 flag so no stale flag can survive into the caller's check.
        *out_token = 0;
        h_stage_[E::kTopK + 1] = 0;
        kv_pos_[(size_t)slot] = pos + 1;
        return cudaSuccess;
    }
    if (tail_idx == 3) {
        // The on-card sampled decode: three small kernels answer from d_logits_ and 4
        // bytes come back (the greedy readback's slot).  A -1 means the card's candidate
        // set could not answer exactly (an overflow past kC3SampleMaxCand, or a nucleus
        // reaching past the cutoff) - the row is then staged into h_logits_ and the
        // caller samples exactly on the host with the SAME draw u.
        C3_GPU_CUDA_CHECK(c3_gpu_run_sample_kernels(d_logits_, kC3GpuVocab, *params, u,
                                                    d_argmax_partials_, argmax_blocks_,
                                                    d_sample_state_, d_sample_cand_, d_argmax_out_,
                                                    d_logits_nonfinite_, stream));
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_stage_ + E::kTopK, d_argmax_out_, sizeof(int),
                                          cudaMemcpyDeviceToHost, stream));
        // The F5 flag rides the same sync (one more 4-byte copy, no new synchronize).
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_stage_ + E::kTopK + 1, d_logits_nonfinite_,
                                          sizeof(int), cudaMemcpyDeviceToHost, stream));
        C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
        *out_token = h_stage_[E::kTopK];
        if (*out_token < 0) {
            C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_logits_, d_logits_,
                                              sizeof(float) * (size_t)kC3GpuVocab,
                                              cudaMemcpyDeviceToHost, stream));
            C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        kv_pos_[(size_t)slot] = pos + 1;
        return cudaSuccess;
    }
    C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (tail_idx == 2) {
        // The sampled path: the caller reads host_logits() and samples on the host
        // (temperature / top_k / top_p / seed, gpu/c3_gpu_sampling.hpp); *out_token
        // carries no pick here.  The F5 flag: no argmax kernels ran on this road, so the
        // staged row is scanned on the host (it is already here; no new synchronize).
        int nf = 0;
        for (int i = 0; i < kC3GpuVocab; ++i)
            if (!isfinite(h_logits_[i])) {
                nf = 1;
                break;
            }
        h_stage_[E::kTopK + 1] = nf;
        *out_token = 0;
        kv_pos_[(size_t)slot] = pos + 1;
        return cudaSuccess;
    }
    *out_token = h_stage_[E::kTopK];
    kv_pos_[(size_t)slot] = pos + 1;
    return cudaSuccess;
}
cudaError_t C3GpuEngine::decode_step(int slot, int token, int* out_token, cudaStream_t stream,
                                     bool need_logits, bool want_logits_host) {
    return decode_step_impl_(slot, token, out_token, stream, need_logits,
                             want_logits_host ? C3DecodeTail::LogitsHost : C3DecodeTail::Argmax,
                             nullptr, 0.0f);
}

cudaError_t C3GpuEngine::decode_step_sample_gpu(int slot, int token, const C3SampleParams& params,
                                                float u, int* out_token, cudaStream_t stream) {
    if (params.temperature <= 0.0f) return cudaErrorInvalidValue;  // greedy rides decode_step
    return decode_step_impl_(slot, token, out_token, stream, true, C3DecodeTail::SampleGpu,
                             &params, u);
}

// ---- the chunked prefill ----

// What one prefill_chunk(slot, tokens[0..n-1], ...) enqueues, in order, all on the caller's
// stream:
//
//   the chunk's embedding rows gather into d_x_chunk_ (one kernel), then every block runs
//   over the WHOLE chunk before the next block: pre-norm (one launch, one token per
//   block), then
//
//     MAMBA2  in_proj as one GEMM (the chunk's rows in, [n x kInProjRows] out), the causal
//             conv over the chunk (one launch, the sliding window in registers), dt/decay
//             (one launch), the SSM recurrence (one launch, one state element per lane),
//             the gated norm (one launch), out_proj as one GEMM;
//     ATTENTION  q/k/v as three GEMMs, the chunk's K/V appended in one launch (token t at
//             pos + t), the chunked attention (one launch; token t attends [0, pos+t+1)),
//             wo as one GEMM;
//     MOE     gate as one GEMM, sigmoid, the routing top-k over all n tokens (the
//             sibling kernel's n_tokens form), ONE readback of the ids, then the host
//             buckets the chunk's (token, k) slots by expert gid and every needed expert
//             streams once and runs all its tokens (BF16: a gather plus two GEMMs per
//             group; Q4G32: the warp-per-row GEMV per token while the expert is
//             resident), the shared expert as one GEMM pair, the combine per token;
//
//   and the residual add runs over the whole chunk after each block.
//
// The recurrence kernels keep decode_step's math and causal order per token (the conv and
// the gated norm and the attention are element-for-element the step's; the SSM's state
// update is, and only its y dot reduces in a different order; every GEMM's FP32 reduce
// order differs from the GEMV's, the engine's standing cuBLAS tolerance).  With
// need_logits the tail is decode_step's own lines on the chunk's last token, whose
// residual stream first moves into d_x_ - where the debug read and a following decode
// step find it.  With sample params (a sampled request's prompt: the whole prompt prefills
// in chunks and the on-card sampler answers the first token from the last token's lm_head
// row, no trailing single-token decode_step) the tail runs decode_step_sample_gpu's
// sampled lines instead of the argmax; a -1 stages the row into h_logits_ and the caller
// samples exactly on the host with the same u.
cudaError_t C3GpuEngine::prefill_chunk(int slot, const int* tokens, int n_tokens,
                                       int* out_last_token, bool need_logits, cudaStream_t stream,
                                       const C3SampleParams* sample, float u) {
    using D = C3Mamba2Dims;
    using A = C3AttnDims;
    using E = C3MoeDims;
    if (!inited_ || stream == nullptr) return cudaErrorInvalidValue;
    // The F5 flag belongs to this chunk from here on: one without logits (or one that fails)
    // must not report the last step's row.
    h_stage_[E::kTopK + 1] = 0;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    if (tokens == nullptr || n_tokens <= 0 || n_tokens > max_chunk_) return cudaErrorInvalidValue;
    if (need_logits && out_last_token == nullptr) return cudaErrorInvalidValue;
    if (sample != nullptr && (sample->temperature <= 0.0f || out_last_token == nullptr))
        return cudaErrorInvalidValue;
    for (int i = 0; i < n_tokens; ++i)
        if (tokens[i] < 0 || tokens[i] >= kC3GpuVocab) return cudaErrorInvalidValue;
    if (kv_pos_[(size_t)slot] + n_tokens > cfg_.kv_capacity) return cudaErrorInvalidValue;
    // The tier gate first: the whole chunk must fit the ALLOCATED tier - it grows when the
    // chunk would pass it, and errors when the chunk would pass the ceiling (the today
    // shape's check, now inside the gate).
    C3_GPU_CUDA_CHECK(ensure_kv_capacity_(slot, n_tokens, stream));
    if (weights_.embed == nullptr || weights_.block_norms == nullptr ||
        weights_.final_norm == nullptr || weights_.lm_head == nullptr)
        return cudaErrorInvalidValue;
    if ((n_mamba_ > 0 && weights_.mamba == nullptr) || (n_attn_ > 0 && weights_.attn == nullptr) ||
        (n_moe_ > 0 && weights_.moe == nullptr))
        return cudaErrorInvalidValue;

    const int d_model = A::kDModel;
    const int C = n_tokens;
    const int pos = kv_pos_[(size_t)slot];
    const size_t mc = (size_t)max_chunk_;

    // The chunk's pinned stage: the token ids ride it into d_tok_chunk_ (the host list is
    // pageable; the plain memcpy keeps the H2D async), and the MoE blocks' halves follow.
    int* h_toks = h_stage_chunk_;
    int* h_ids = h_toks + mc;                              // the D2H'd top-k ids [C][top_k]
    int* h_perm = h_ids + mc * (size_t)E::kTopK;           // perm[p] = t*top_k + k
    int* h_perm_inv = h_perm + mc * (size_t)E::kTopK;      // perm_inv[t*top_k + k] = p
    int* h_light_perm = h_perm_inv + mc * (size_t)E::kTopK;  // the light slots' compacted perm
    std::memcpy(h_toks, tokens, sizeof(int) * (size_t)C);
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(d_tok_chunk_, h_toks, sizeof(int) * (size_t)C,
                                      cudaMemcpyHostToDevice, stream));
    C3_GPU_CUDA_CHECK(c3_gpu_launch_embed_gather(weights_.embed, d_tok_chunk_, d_x_chunk_, d_model,
                                                 C, stream));
    // The parity block capture's point 0: the trunk's input rows (the chunk's embeddings).
    C3_GPU_CUDA_CHECK(capture_block_rows_(0, d_x_chunk_, stream));

    // The host-side routing scratch: one MoE block's buckets, cleared per block.
    std::vector<int> group_of;    // (t, k) slot -> group index
    std::vector<int> group_gid;   // group -> gid
    std::vector<int> group_count; // group -> its slot count
    std::vector<int> group_start; // group -> its perm range's start (n_groups + 1 entries)
    std::vector<int> group_cursor;
    std::unordered_map<int, int> gid_to_group;
    std::vector<int> light_perm;          // the light slots' flat (t*top_k + k) ids, perm order
    std::vector<int> light_row;           // each light slot's obuf perm row
    std::vector<C3CpuExpertJob> jobs_scratch;  // the prefill hybrid's per-layer dispatch
    group_of.reserve((size_t)C * (size_t)E::kTopK);
    gid_to_group.reserve((size_t)E::kNExperts);

    int m_i = 0, a_i = 0, e_i = 0;
    for (int bi = 0; bi < n_blocks_; ++bi) {
        const BlockKind kind = cfg_.block_kinds[(size_t)bi];
        const float* norm_w = weights_.block_norms + (size_t)bi * (size_t)d_model;
        C3_GPU_CUDA_CHECK(c3_gpu_launch_rmsnorm_batch(d_x_chunk_, norm_w, d_x_norm_chunk_, d_model,
                                                      C3Mamba2Dims::kRmsEps, C, stream));
        switch (kind) {
        case BlockKind::MAMBA2: {
            const C3GpuMambaDeviceBlock& mb = weights_.mamba[m_i++];
            C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_x_norm_chunk_, d_x_bf16_chunk_,
                                                        C * d_model, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(mb.in_proj, d_x_bf16_chunk_,
                                                               d_ip_chunk_, D::kInProjRows, d_model,
                                                               C, stream)));
            c3_gpu_conv_chunk_kernel<<<dim3((unsigned)((D::kXBC + 255) / 256)), dim3(256), 0, stream>>>(
                mb.conv_weight, mb.conv_bias, d_ip_chunk_, d_conv_out_chunk_,
                conv_state_(slot, m_i - 1), C);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            c3_gpu_dt_decay_batch_kernel<<<dim3((unsigned)C), dim3((unsigned)D::kDt), 0, stream>>>(
                d_ip_chunk_, mb.dt_bias, mb.a_log, d_dt_chunk_, d_decay_chunk_, C);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            c3_gpu_ssm_chunk_kernel<<<dim3((unsigned)D::kDInner), dim3((unsigned)D::kDState), 0, stream>>>(
                d_conv_out_chunk_, d_dt_chunk_, d_decay_chunk_, mb.d_skip, d_y_chunk_,
                ssm_state_(slot, m_i - 1), C);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            c3_gpu_gated_norm_batch_kernel<<<dim3((unsigned)(D::kDInner / D::kNormGroup), (unsigned)C),
                                             dim3((unsigned)D::kNormGroup), 0, stream>>>(
                d_ip_chunk_, mb.norm_weight, d_y_chunk_, D::kRmsEps, C);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_y_chunk_, d_vec_bf16_chunk_,
                                                        C * D::kDInner, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(mb.out_proj, d_vec_bf16_chunk_,
                                                               d_m_out_chunk_, d_model, D::kDInner,
                                                               C, stream)));
            break;
        }
        case BlockKind::ATTENTION: {
            const C3GpuAttnDeviceBlock& ab = weights_.attn[a_i++];
            C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_x_norm_chunk_, d_x_bf16_chunk_,
                                                        C * d_model, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(ab.wq, d_x_bf16_chunk_,
                                                               d_attn_q_chunk_, A::kQDim, d_model,
                                                               C, stream)));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(ab.wk, d_x_bf16_chunk_,
                                                               d_attn_k_chunk_, A::kKVDim, d_model,
                                                               C, stream)));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(ab.wv, d_x_bf16_chunk_,
                                                               d_attn_v_chunk_, A::kKVDim, d_model,
                                                               C, stream)));
            if (cfg_.kv_dtype != C3KvDtype::BF16)  // the quantized planes: the per-row Q8/FP8 append
                C3_GPU_CUDA_CHECK(c3_gpu_launch_kv_append_chunk_q(
                    d_kvq_data_, d_kvq_scale_, slot, a_i - 1, pos, kv_tier_, d_attn_k_chunk_,
                    d_attn_v_chunk_, C, cfg_.kv_dtype, stream));
            else
                C3_GPU_CUDA_CHECK(c3_gpu_launch_kv_append_chunk(d_kv_, slot, a_i - 1, pos,
                                                                kv_tier_, d_attn_k_chunk_,
                                                                d_attn_v_chunk_, C, stream));
            if (cfg_.kv_dtype != C3KvDtype::BF16)
                C3_GPU_CUDA_CHECK(c3_gpu_launch_attn_prefill_q(
                    d_kvq_data_, d_kvq_scale_, d_attn_q_chunk_, d_attn_heads_chunk_, kv_tier_,
                    pos, slot, a_i - 1, c3_attn_softmax_scale(), C, cfg_.kv_dtype, stream));
            else
                C3_GPU_CUDA_CHECK(c3_gpu_launch_attn_prefill(d_kv_, d_attn_q_chunk_,
                                                             d_attn_heads_chunk_, kv_tier_,
                                                             pos, slot, a_i - 1,
                                                             c3_attn_softmax_scale(), C, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_attn_heads_chunk_, d_vec_bf16_chunk_,
                                                        C * A::kQDim, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(ab.wo, d_vec_bf16_chunk_,
                                                               d_m_out_chunk_, d_model, A::kQDim,
                                                               C, stream)));
            break;
        }
        case BlockKind::MOE: {
            const C3GpuMoeDeviceBlock& eb = weights_.moe[e_i++];
            if (eb.e_score_correction_bias == nullptr) return cudaErrorInvalidValue;
            C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_x_norm_chunk_, d_x_bf16_chunk_,
                                                        C * d_model, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(eb.gate, d_x_bf16_chunk_,
                                                               d_gate_logits_chunk_, E::kNExperts,
                                                               d_model, C, stream)));
            C3_GPU_CUDA_CHECK(c3_gpu_launch_sigmoid(d_gate_logits_chunk_, d_gate_scores_chunk_,
                                                    C * E::kNExperts, stream));
            const int topk_grid = (C + 127) / 128;
            c3_moe_route_topk_kernel<<<dim3((unsigned)topk_grid), dim3(128), 0, stream>>>(
                d_gate_scores_chunk_, eb.e_score_correction_bias, d_expert_ids_chunk_,
                d_expert_weights_chunk_, E::kNExperts, E::kTopK, E::kRoutedScale, C);
            C3_GPU_CUDA_CHECK(cudaGetLastError());
            // The chunk's ids come back in one readback (this block's one sync); the
            // routing weights stay on the card.
            C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_ids, d_expert_ids_chunk_,
                                              sizeof(int) * (size_t)C * (size_t)E::kTopK,
                                              cudaMemcpyDeviceToHost, stream));
            C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
            // The parity block capture's routing ids for this MoE block (host-side; the
            // readback above already synchronized).
            if (blk_cap_ != nullptr && blk_cap_->route_ids != nullptr)
                std::memcpy(blk_cap_->route_ids +
                                static_cast<size_t>(e_i - 1) * static_cast<size_t>(C) *
                                    static_cast<size_t>(E::kTopK),
                            h_ids,
                            sizeof(int) * static_cast<size_t>(C) * static_cast<size_t>(E::kTopK));

            // Bucket the chunk's (token, k) slots by expert gid, first-seen gid order,
            // tokens in order inside a group.  perm[p] = t*top_k + k is the flat obuf row
            // the slot's output lands in (the perm order groups the rows for the gather
            // and the GEMMs); perm_inv brings the row back for the combine.
            group_of.clear();
            group_gid.clear();
            group_count.clear();
            gid_to_group.clear();
            group_of.assign((size_t)C * (size_t)E::kTopK, 0);
            for (int t = 0; t < C; ++t)
                for (int k = 0; k < E::kTopK; ++k) {
                    const int gid = expert_gid(e_i - 1, h_ids[(size_t)t * (size_t)E::kTopK + (size_t)k]);
                    int g;
                    const auto it = gid_to_group.find(gid);
                    if (it == gid_to_group.end()) {
                        g = (int)group_gid.size();
                        gid_to_group.emplace(gid, g);
                        group_gid.push_back(gid);
                        group_count.push_back(0);
                    } else {
                        g = it->second;
                    }
                    ++group_count[(size_t)g];
                    group_of[(size_t)t * (size_t)E::kTopK + (size_t)k] = g;
                }
            const int n_groups = (int)group_gid.size();
            group_start.assign((size_t)n_groups + 1, 0);
            for (int g = 0; g < n_groups; ++g)
                group_start[(size_t)g + 1] = group_start[(size_t)g] + group_count[(size_t)g];
            group_cursor.assign(group_start.begin(), group_start.end() - 1);
            for (int t = 0; t < C; ++t)
                for (int k = 0; k < E::kTopK; ++k) {
                    const int slot_tk = t * E::kTopK + k;
                    const int p = group_cursor[(size_t)group_of[(size_t)slot_tk]]++;
                    h_perm[p] = slot_tk;
                    h_perm_inv[slot_tk] = p;
                }
            C3_GPU_CUDA_CHECK(cudaMemcpyAsync(d_moe_perm_chunk_, h_perm,
                                              sizeof(int) * (size_t)C * (size_t)E::kTopK,
                                              cudaMemcpyHostToDevice, stream));
            C3_GPU_CUDA_CHECK(cudaMemcpyAsync(d_moe_perm_inv_chunk_, h_perm_inv,
                                              sizeof(int) * (size_t)C * (size_t)E::kTopK,
                                              cudaMemcpyHostToDevice, stream));

            // Gather x_norm (BF16) in perm order for both BF16 and Q4G32 Tensor Core GEMMs.
            C3_GPU_CUDA_CHECK(c3_gpu_launch_moe_gather_rows(d_x_bf16_chunk_, d_moe_perm_chunk_,
                                                            d_moe_xg_chunk_, d_model, E::kTopK,
                                                            C * E::kTopK, stream));
            if (resident_slots_ <= 0) return cudaErrorInvalidValue;

            // Scan-resistant scheduling:
            //   1. Resident hits and empty-slot fills run directly in the VRAM pool (the
            //      pool fills once over the first chunks; never evicting resident experts
            //      during a prefill scan, which eliminates Belady/cyclic LRU thrashing).
            //   2. The empty-slot fill is balanced per MoE layer while the pool is not yet
            //      full: each layer seats its own hottest routed groups (group_count desc,
            //      ties by group index) up to a fair quota (capacity / n_moe, +1 on the
            //      first capacity % n_moe layers), so Turn 1 starts with every layer's hot
            //      set resident instead of the first-seen layers holding every slot.
            //   3. Cold misses beyond the quota stream through the 2-slot double-buffered
            //      d_prefill_scratch_[0..1] on h2d_stream_, overlapping PCIe H2D with Tensor Core
            //      compute (starting with cold_groups[0..1] prefetched while hits compute!).
            std::vector<int> res_groups;
            std::vector<int> cold_groups;
            res_groups.reserve((size_t)n_groups);
            cold_groups.reserve((size_t)n_groups);
            int free_slots = lru_.capacity() - lru_.resident_count();
            // The warm fill: admit the layer's hottest non-resident groups first, up to
            // what is left of the layer's quota.  The count is over the layer's whole
            // expert range, so explicit preloads and earlier chunks' fills count too; a
            // layer past its quota (or a full pool) admits nothing.  Everything not
            // admitted stays cold and never evicts a resident expert.
            std::vector<uint8_t> admit((size_t)n_groups, 0);
            if (free_slots > 0) {
                const int moe_layer = e_i - 1;
                const int n_moe = n_moe_ > 0 ? n_moe_ : 1;
                int layer_left =
                    std::max(1, lru_.capacity() / n_moe) +
                    (moe_layer < lru_.capacity() % n_moe ? 1 : 0);
                for (int j = 0; j < E::kNExperts; ++j)
                    if (lru_.resident(expert_gid(moe_layer, j))) --layer_left;
                if (layer_left > 0) {
                    std::vector<std::pair<int, int>> cand;  // (-count, g): ascending sort = hottest first
                    cand.reserve((size_t)n_groups);
                    for (int g = 0; g < n_groups; ++g)
                        if (lru_.slot_of(group_gid[(size_t)g]) < 0)
                            cand.emplace_back(-group_count[(size_t)g], g);
                    std::sort(cand.begin(), cand.end());
                    for (const auto& c : cand) {
                        if (layer_left <= 0 || free_slots <= 0) break;
                        admit[(size_t)c.second] = 1;
                        --layer_left;
                        --free_slots;
                    }
                }
            }
            for (int g = 0; g < n_groups; ++g) {
                const int gid = group_gid[(size_t)g];
                if (lru_.slot_of(gid) >= 0 || admit[(size_t)g]) {
                    res_groups.push_back(g);
                } else {
                    cold_groups.push_back(g);
                }
            }

            // The prefill-side hybrid: split the cold groups by token count.  A light
            // group (1..cpu_prefill_max_tokens_ tokens) runs on the CPU pool against the
            // pinned store while the GPU streams and computes the heavy ones; a light
            // group never touches the LRU (no eviction, no admission, no promote
            // counters) - which experts sit where stays the all-GPU path's decision.
            const bool cpu_prefill = cpu_miss_active_ && cpu_prefill_max_tokens_ > 0;
            std::vector<int> heavy_groups;
            std::vector<int> light_groups;
            heavy_groups.reserve(cold_groups.size());
            size_t light_slots = 0;
            for (const int g : cold_groups) {
                if (cpu_prefill && group_count[(size_t)g] <= cpu_prefill_max_tokens_) {
                    light_groups.push_back(g);
                    light_slots += (size_t)group_count[(size_t)g];
                } else {
                    heavy_groups.push_back(g);
                }
            }
            if (light_slots > (size_t)cpu_prefill_rows_) {
                // Unreachable at the init bound (at most one group per expert gid, at
                // most `threshold` slots each); degrade to all-streaming rather than
                // overrun the staging.
                heavy_groups = cold_groups;
                light_groups.clear();
                light_slots = 0;
            }
            for (const int g : light_groups) {
                ++perf_.expert_misses;
                perf_.cpu_expert_runs += group_count[(size_t)g];
            }
            // The light slots' x_norm rows: one tiny gather + one D2H per layer (the same
            // FP32 rows the count==1 GPU GEMV path reads), with the completion event
            // recorded between the D2H and the GPU work below - the host's later
            // cudaEventSynchronize waits only for this copy while the GPU keeps running.
            if (!light_groups.empty()) {
                light_perm.clear();
                light_row.clear();
                light_perm.reserve(light_slots);
                light_row.reserve(light_slots);
                for (const int g : light_groups) {
                    const int g0 = group_start[(size_t)g];
                    for (int p = g0; p < g0 + group_count[(size_t)g]; ++p) {
                        light_perm.push_back(h_perm[p]);
                        light_row.push_back(p);
                    }
                }
                const int n_light = (int)light_perm.size();
                std::memcpy(h_light_perm, light_perm.data(), sizeof(int) * (size_t)n_light);
                C3_GPU_CUDA_CHECK(cudaMemcpyAsync(d_moe_light_perm_, h_light_perm,
                                                  sizeof(int) * (size_t)n_light,
                                                  cudaMemcpyHostToDevice, stream));
                C3_GPU_CUDA_CHECK(c3_gpu_launch_moe_gather_rows_f32(
                    d_x_norm_chunk_, d_moe_light_perm_, d_moe_xg_cpu_, d_model, E::kTopK,
                    n_light, stream));
                C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                    h_cpu_prefill_xn_, d_moe_xg_cpu_,
                    (size_t)n_light * (size_t)d_model * sizeof(float),
                    cudaMemcpyDeviceToHost, stream));
                C3_GPU_CUDA_CHECK(cudaEventRecord(ev_cpu_xn_, stream));
            }

            auto run_expert_group = [&](const uint8_t* weight_base, int g0, int n_g,
                                        cudaEvent_t src_free_ev) -> cudaError_t {
                if (cfg_.expert_dtype == C3GpuExpertDtype::Q4G32) {
                    if (n_g >= 2) {
                        C3_GPU_CUDA_CHECK(quant::c3_q4g32_cuda_dequant_bf16(
                            weight_base, d_moe_dequant_up_, d_model, E::kMoeIntermediate, stream));
                        C3_GPU_CUDA_CHECK(quant::c3_q4g32_cuda_dequant_bf16(
                            weight_base + expert_up_bytes_, d_moe_dequant_down_,
                            E::kMoeIntermediate, d_model, stream));
                        // weight_base is no longer read after dequant: let h2d_stream_ reuse the
                        // scratch buffer immediately while Tensor Cores crunch the GEMMs.
                        if (src_free_ev != nullptr)
                            C3_GPU_CUDA_CHECK(cudaEventRecord(src_free_ev, stream));
                        C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(
                            d_moe_dequant_up_, d_moe_xg_chunk_ + (size_t)g0 * (size_t)d_model,
                            d_moe_h_chunk_ + (size_t)g0 * (size_t)E::kMoeIntermediate,
                            E::kMoeIntermediate, d_model, n_g, stream)));
                        C3_GPU_CUDA_CHECK(c3_moe_cuda_squ_relu(
                            d_moe_h_chunk_ + (size_t)g0 * (size_t)E::kMoeIntermediate,
                            n_g * E::kMoeIntermediate, stream));
                        C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(
                            d_moe_h_chunk_ + (size_t)g0 * (size_t)E::kMoeIntermediate,
                            d_moe_h_bf16_chunk_ + (size_t)g0 * (size_t)E::kMoeIntermediate,
                            n_g * E::kMoeIntermediate, stream));
                        C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(
                            d_moe_dequant_down_,
                            d_moe_h_bf16_chunk_ + (size_t)g0 * (size_t)E::kMoeIntermediate,
                            d_moe_obuf_chunk_ + (size_t)g0 * (size_t)d_model, d_model,
                            E::kMoeIntermediate, n_g, stream)));
                    } else {
                        const int t = h_perm[g0] / E::kTopK;
                        C3_GPU_CUDA_CHECK(quant::c3_q4g32_cuda_gemv(
                            weight_base, d_x_norm_chunk_ + (size_t)t * (size_t)d_model,
                            d_moe_h_chunk_, d_model, E::kMoeIntermediate, stream));
                        C3_GPU_CUDA_CHECK(
                            c3_moe_cuda_squ_relu(d_moe_h_chunk_, E::kMoeIntermediate, stream));
                        C3_GPU_CUDA_CHECK(quant::c3_q4g32_cuda_gemv(
                            weight_base + expert_up_bytes_, d_moe_h_chunk_,
                            d_moe_obuf_chunk_ + (size_t)g0 * (size_t)d_model,
                            E::kMoeIntermediate, d_model, stream));
                        if (src_free_ev != nullptr)
                            C3_GPU_CUDA_CHECK(cudaEventRecord(src_free_ev, stream));
                    }
                } else {
                    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(weight_base);
                    const __nv_bfloat16* down = reinterpret_cast<const __nv_bfloat16*>(
                        weight_base + (size_t)E::kMoeIntermediate * (size_t)d_model * 2u);
                    C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(
                        up, d_moe_xg_chunk_ + (size_t)g0 * (size_t)d_model,
                        d_moe_h_chunk_ + (size_t)g0 * (size_t)E::kMoeIntermediate,
                        E::kMoeIntermediate, d_model, n_g, stream)));
                    C3_GPU_CUDA_CHECK(c3_moe_cuda_squ_relu(
                        d_moe_h_chunk_ + (size_t)g0 * (size_t)E::kMoeIntermediate,
                        n_g * E::kMoeIntermediate, stream));
                    C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(
                        d_moe_h_chunk_ + (size_t)g0 * (size_t)E::kMoeIntermediate,
                        d_moe_h_bf16_chunk_ + (size_t)g0 * (size_t)E::kMoeIntermediate,
                        n_g * E::kMoeIntermediate, stream));
                    C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(
                        down, d_moe_h_bf16_chunk_ + (size_t)g0 * (size_t)E::kMoeIntermediate,
                        d_moe_obuf_chunk_ + (size_t)g0 * (size_t)d_model, d_model,
                        E::kMoeIntermediate, n_g, stream)));
                    if (src_free_ev != nullptr)
                        C3_GPU_CUDA_CHECK(cudaEventRecord(src_free_ev, stream));
                }
                return cudaSuccess;
            };

            // Kick off async H2D prefetch of the first up to 2 heavy cold experts right away
            // so PCIe runs in parallel with all resident experts below.
            const size_t n_cold = heavy_groups.size();
            for (size_t k = 0; k < n_cold && k < 2; ++k) {
                const int gid = group_gid[(size_t)heavy_groups[k]];
                ++perf_.expert_misses;
                perf_.h2d_bytes += expert_bytes_;
                C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                    d_prefill_scratch_[k], h_expert_store_ + (size_t)gid * expert_bytes_,
                    expert_bytes_, cudaMemcpyHostToDevice, h2d_stream_));
                C3_GPU_CUDA_CHECK(cudaEventRecord(ev_copy_done_[k], h2d_stream_));
            }

            // 1. Resident hits (and empty-slot fills on the first chunk).
            for (const int g : res_groups) {
                const int g0 = group_start[(size_t)g];
                const int n_g = group_count[(size_t)g];
                const int gid = group_gid[(size_t)g];
                const C3GpuExpertLru::Acquired acq = lru_.acquire(gid);
                if (acq.slot < 0) return cudaErrorInvalidValue;
                uint8_t* slot_base = d_expert_pool_ + (size_t)acq.slot * expert_bytes_;
                if (acq.hit) {
                    ++perf_.expert_hits;
                } else {
                    ++perf_.expert_misses;
                    perf_.h2d_bytes += expert_bytes_;
                    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                        slot_base, h_expert_store_ + (size_t)gid * expert_bytes_,
                        expert_bytes_, cudaMemcpyHostToDevice, stream));
                }
                C3_GPU_CUDA_CHECK(run_expert_group(slot_base, g0, n_g, nullptr));
            }

            // 2. Heavy cold misses via ping-pong double-buffered scratch (zero pool
            //    eviction) - the light ones the CPU pool took never reach this loop.
            for (size_t m = 0; m < n_cold; ++m) {
                const size_t buf = m & 1u;
                const int g = heavy_groups[m];
                const int g0 = group_start[(size_t)g];
                const int n_g = group_count[(size_t)g];
                C3_GPU_CUDA_CHECK(cudaStreamWaitEvent(stream, ev_copy_done_[buf], 0));
                C3_GPU_CUDA_CHECK(run_expert_group(d_prefill_scratch_[buf], g0, n_g, ev_comp_done_[buf]));
                if (m + 2 < n_cold) {
                    const int next_gid = group_gid[(size_t)heavy_groups[m + 2]];
                    ++perf_.expert_misses;
                    perf_.h2d_bytes += expert_bytes_;
                    C3_GPU_CUDA_CHECK(cudaStreamWaitEvent(h2d_stream_, ev_comp_done_[buf], 0));
                    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                        d_prefill_scratch_[buf], h_expert_store_ + (size_t)next_gid * expert_bytes_,
                        expert_bytes_, cudaMemcpyHostToDevice, h2d_stream_));
                    C3_GPU_CUDA_CHECK(cudaEventRecord(ev_copy_done_[buf], h2d_stream_));
                }
            }
            // The shared expert: always on, no routing weight, one GEMM pair over the
            // chunk (its h rides d_moe_h_chunk_'s head, dead by the time it runs).
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(
                eb.shared_up, d_x_bf16_chunk_, d_moe_h_chunk_, E::kSharedIntermediate, d_model,
                C, stream)));
            C3_GPU_CUDA_CHECK(c3_moe_cuda_squ_relu(d_moe_h_chunk_, C * E::kSharedIntermediate, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_moe_h_chunk_, d_moe_h_bf16_chunk_,
                                                        C * E::kSharedIntermediate, stream));
            C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemm_bf16(
                eb.shared_down, d_moe_h_bf16_chunk_, d_moe_shared_chunk_, d_model,
                E::kSharedIntermediate, C, stream)));
            // The light slots' rows land last: the staged x rows are ready (ev_cpu_xn_ -
            // the host sync below waits only for the tiny D2H while the GPU has been
            // running everything enqueued above), so the pool crunches them against the
            // pinned store now, wait() joins it, and one 10.75 kB pinned -> obuf copy per
            // slot feeds its combine row.  Nothing else writes those perm rows this
            // block, so the combine sees the whole chunk's rows exactly as the all-GPU
            // path built them.
            if (!light_groups.empty()) {
                C3_GPU_CUDA_CHECK(cudaEventSynchronize(ev_cpu_xn_));
                jobs_scratch.clear();
                jobs_scratch.reserve(light_perm.size());
                for (size_t c = 0; c < light_perm.size(); ++c) {
                    const int slot_tk = light_perm[(size_t)c];
                    const int gid = expert_gid(e_i - 1, h_ids[(size_t)slot_tk]);
                    C3CpuExpertJob job;
                    job.expert = h_expert_store_ + (size_t)gid * expert_bytes_;
                    job.out = h_cpu_prefill_out_ + (size_t)c * (size_t)d_model;
                    job.x = h_cpu_prefill_xn_ + (size_t)c * (size_t)d_model;
                    jobs_scratch.push_back(job);
                }
                cpu_pool_.start_async(jobs_scratch.data(), (int)jobs_scratch.size(),
                                      h_cpu_prefill_xn_, d_model, E::kMoeIntermediate,
                                      quant::c3_q4g32_row_bytes(d_model));
                cpu_pool_.wait();
                for (size_t c = 0; c < light_perm.size(); ++c) {
                    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
                        d_moe_obuf_chunk_ + (size_t)light_row[(size_t)c] * (size_t)d_model,
                        h_cpu_prefill_out_ + (size_t)c * (size_t)d_model,
                        (size_t)d_model * sizeof(float), cudaMemcpyHostToDevice, stream));
                }
            }
            C3_GPU_CUDA_CHECK(c3_gpu_launch_moe_combine_batch(
                d_moe_obuf_chunk_, d_moe_shared_chunk_, d_expert_weights_chunk_,
                d_moe_perm_inv_chunk_, d_m_out_chunk_, d_model, E::kTopK, C, stream));
            break;
        }
        }
        C3_GPU_CUDA_CHECK(c3_gpu_launch_residual_add(d_x_chunk_, d_m_out_chunk_, C * d_model, stream));
        // The parity block capture's point 1 + bi: the residual stream after block bi.
        C3_GPU_CUDA_CHECK(capture_block_rows_(1 + bi, d_x_chunk_, stream));
    }

    kv_pos_[(size_t)slot] = pos + C;

    if (!need_logits) return cudaSuccess;

    // The tail on the chunk's last token, decode_step's own lines: the residual stream's
    // last row moves into d_x_ first, then the final norm_f and the lm_head GEMV; the
    // greedy argmax or the on-card sampled decode brings the chunk to a close.
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(d_x_, d_x_chunk_ + (size_t)(C - 1) * (size_t)d_model,
                                      sizeof(float) * (size_t)d_model, cudaMemcpyDeviceToDevice,
                                      stream));
    C3_GPU_CUDA_CHECK(
        c3_gpu_launch_rmsnorm(d_x_, weights_.final_norm, d_x_norm_, d_model, C3Mamba2Dims::kRmsEps, stream));
    C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_x_norm_, d_x_bf16_, d_model, stream));
    C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(
        blas_.gemv_bf16(weights_.lm_head, d_x_bf16_, d_logits_, kC3GpuVocab, d_model, stream)));
    if (sample != nullptr) {
        // The sampled tail on the chunk's last token (decode_step's SampleGpu lines): three
        // small kernels answer from d_logits_ and 4 bytes come back (the greedy readback's
        // slot).  A -1 means the card's candidate set could not answer exactly (an overflow
        // past kC3SampleMaxCand, or a nucleus reaching past the cutoff) - the row is then
        // staged into h_logits_ and the caller samples exactly on the host with the SAME
        // draw u, keeping the splitmix64 progression at one draw per step.
        C3_GPU_CUDA_CHECK(c3_gpu_run_sample_kernels(d_logits_, kC3GpuVocab, *sample, u,
                                                    d_argmax_partials_, argmax_blocks_,
                                                    d_sample_state_, d_sample_cand_, d_argmax_out_,
                                                    d_logits_nonfinite_, stream));
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_stage_ + E::kTopK, d_argmax_out_, sizeof(int),
                                          cudaMemcpyDeviceToHost, stream));
        // The F5 flag rides the same sync (one more 4-byte copy, no new synchronize).
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_stage_ + E::kTopK + 1, d_logits_nonfinite_,
                                          sizeof(int), cudaMemcpyDeviceToHost, stream));
        C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
        *out_last_token = h_stage_[E::kTopK];
        if (*out_last_token < 0) {
            C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_logits_, d_logits_,
                                              sizeof(float) * (size_t)kC3GpuVocab,
                                              cudaMemcpyDeviceToHost, stream));
            C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        return cudaSuccess;
    }
    C3_GPU_CUDA_CHECK(c3_gpu_launch_argmax(d_logits_, kC3GpuVocab, d_argmax_partials_, argmax_blocks_,
                                           d_argmax_out_, d_logits_nonfinite_, stream));
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_stage_ + E::kTopK, d_argmax_out_, sizeof(int),
                                      cudaMemcpyDeviceToHost, stream));
    // The F5 flag rides the same sync (one more 4-byte copy, no new synchronize).
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(h_stage_ + E::kTopK + 1, d_logits_nonfinite_, sizeof(int),
                                      cudaMemcpyDeviceToHost, stream));
    C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
    *out_last_token = h_stage_[E::kTopK];
    return cudaSuccess;
}

// The --path-parity mode's chunked-prefill readout (the parity check's machinery, not part
// of the serving path): the trunk pass is prefill_chunk's own road over the chunk, then the
// decode-shaped tail runs on EVERY position - the position's residual row moves into d_x_,
// the final norm / bf16 convert / lm_head GEMV run as prefill_chunk's tail lines do, and the
// full row is copied D2H into the caller's pinned out_rows.  One sync at the end.  No argmax
// kernels - the caller reads the rows host-side (c3_path_parity.hpp) and compares them
// against the decode path's staged rows.
cudaError_t C3GpuEngine::prefill_chunk_rows(int slot, const int* tokens, int n_tokens,
                                            float* out_rows, cudaStream_t stream) {
    using A = C3AttnDims;
    if (!inited_ || stream == nullptr || out_rows == nullptr) return cudaErrorInvalidValue;
    C3_GPU_CUDA_CHECK(prefill_chunk(slot, tokens, n_tokens, nullptr, false, stream));
    const int d_model = A::kDModel;
    for (int j = 0; j < n_tokens; ++j) {
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(d_x_, d_x_chunk_ + (size_t)j * (size_t)d_model,
                                          sizeof(float) * (size_t)d_model,
                                          cudaMemcpyDeviceToDevice, stream));
        C3_GPU_CUDA_CHECK(
            c3_gpu_launch_rmsnorm(d_x_, weights_.final_norm, d_x_norm_, d_model,
                                  C3Mamba2Dims::kRmsEps, stream));
        C3_GPU_CUDA_CHECK(c3_gpu_launch_f32_to_bf16(d_x_norm_, d_x_bf16_, d_model, stream));
        C3_GPU_CUDA_CHECK(c3_gpu_cublas_rc(blas_.gemv_bf16(weights_.lm_head, d_x_bf16_,
                                                           d_logits_, kC3GpuVocab, d_model,
                                                           stream)));
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(out_rows + (size_t)j * (size_t)kC3GpuVocab, d_logits_,
                                          sizeof(float) * (size_t)kC3GpuVocab,
                                          cudaMemcpyDeviceToHost, stream));
    }
    C3_GPU_CUDA_CHECK(cudaStreamSynchronize(stream));
    return cudaSuccess;
}

// ---- the parity check's debug readbacks (not part of the serving path) ----

cudaError_t C3GpuEngine::debug_read_hidden(int slot, float* host, cudaStream_t stream) {
    if (!inited_ || stream == nullptr || host == nullptr) return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(host, d_x_, sizeof(float) * (size_t)C3AttnDims::kDModel,
                                      cudaMemcpyDeviceToHost, stream));
    return cudaStreamSynchronize(stream);
}

cudaError_t C3GpuEngine::debug_read_states(int slot, float* conv_host, float* ssm_host,
                                           cudaStream_t stream) {
    using D = C3Mamba2Dims;
    if (!inited_ || stream == nullptr) return cudaErrorInvalidValue;
    if (slot < 0 || slot >= cfg_.n_slots) return cudaErrorInvalidValue;
    if (conv_host != nullptr)
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
            conv_host, conv_state_(slot, 0),
            (size_t)n_mamba_ * (size_t)D::kConvStatePerSlot * sizeof(float),
            cudaMemcpyDeviceToHost, stream));
    if (ssm_host != nullptr)
        C3_GPU_CUDA_CHECK(cudaMemcpyAsync(
            ssm_host, ssm_state_(slot, 0),
            (size_t)n_mamba_ * (size_t)D::kSsmStatePerSlot * sizeof(float),
            cudaMemcpyDeviceToHost, stream));
    return cudaStreamSynchronize(stream);
}

// The parity block capture's one copy: rows_per_point rows of d_model floats from dev_src
// into the caller's buffer at (point_base + point).  Stream-ordered like every readback;
// the armed call's own sync makes the host bytes ready.  Not part of the serving path:
// blk_cap_ is null unless the parity dump mode armed it.
cudaError_t C3GpuEngine::capture_block_rows_(int point, const float* dev_src,
                                             cudaStream_t stream) {
    if (blk_cap_ == nullptr) return cudaSuccess;
    C3BlockCapture& c = *blk_cap_;
    const size_t d = static_cast<size_t>(C3AttnDims::kDModel);
    float* dst = c.rows + static_cast<size_t>(c.point_base + point) *
                               static_cast<size_t>(c.rows_per_point) * d;
    C3_GPU_CUDA_CHECK(cudaMemcpyAsync(dst, dev_src,
                                      static_cast<size_t>(c.rows_per_point) * d * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream));
    if (point + 1 > c.captured_points) c.captured_points = point + 1;
    return cudaSuccess;
}

}  // namespace strata::cascade3::gpu
