// engine/src/cascade3/gpu/c3_gpu_attn_prefill_cuda_test.cu - the chunked prefill attention's
// on-card parity check.  The Q-tiled production kernel (c3_gpu_launch_attn_prefill, the exact
// entry prefill_chunk wraps) must answer what the pre-tiling kernel answers from the same
// synthetic cache and queries.  Per query row, the tiled kernel walks the same visible KV
// prefix [0, pos + t + 1) in the same order with the same ops (the causal cut is applied by
// range, not by masked scores), so the match is expected exact; 1e-4 is the acceptance line.
// No timing here: this is a correctness check, the benchmark loops live on the hardware that
// owns them.
//
//   cmake -S engine/src/cascade3/gpu -B build-c3-gpu && cmake --build build-c3-gpu -j
//   ctest --test-dir build-c3-gpu            # runs on a card; skips cleanly without one

#include "c3_gpu_engine.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

using namespace strata::cascade3;
using namespace strata::cascade3::gpu;

// The pre-tiling kernel, frozen verbatim as the parity reference: one block per (KV head,
// chunk token), the shape whose 512 per-chunk blocks each re-read the whole causal prefix -
// the traffic the tiled kernel divides by kC3GpuAttnPrefillBr.  Its math is what "same
// online softmax" means, per query row, forever.
__global__ void c3_attn_prefill_ref_kernel(const __nv_bfloat16* __restrict__ cache,
                                           const float* __restrict__ q, float* __restrict__ out,
                                           int capacity, int pos, int slot, int layer, float scale,
                                           int n_tokens) {
    using A = C3AttnDims;
    constexpr int kTile = 16;
    __shared__ __nv_bfloat16 s_k[kTile][A::kHeadDim];
    __shared__ __nv_bfloat16 s_v[kTile][A::kHeadDim];

    const int kvh = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tokens) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..15 = Q head offset within this KV group
    const int lane = tid & 31;   // 0..31 = 4 elements per lane (lane + 0/32/64/96)
    const int h = kvh * A::kQPerKV + warp;
    const int cache_pos = pos + t + 1;  // token t sees [0, cache_pos): itself included

    const float* qh = q + (size_t)t * (size_t)A::kQDim + (size_t)h * (size_t)A::kHeadDim;
    const float q0 = qh[lane];
    const float q1 = qh[lane + 32];
    const float q2 = qh[lane + 64];
    const float q3 = qh[lane + 96];

    const size_t k_base = c3_attn_kv_plane_base(slot, layer, 0, kvh, A::kNLayers, A::kNKVHeads,
                                                capacity, A::kHeadDim);
    const size_t v_base = c3_attn_kv_plane_base(slot, layer, 1, kvh, A::kNLayers, A::kNKVHeads,
                                                capacity, A::kHeadDim);

    const float neg_inf = __int_as_float(0xff800000);
    float m = neg_inf;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int tile_start = 0; tile_start < cache_pos; tile_start += kTile) {
        const int tile_len = (tile_start + kTile <= cache_pos) ? kTile : (cache_pos - tile_start);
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

    const float inv_l = 1.0f / l;
    float* oh = out + (size_t)t * (size_t)A::kQDim + (size_t)h * (size_t)A::kHeadDim;
    oh[lane] = a0 * inv_l;
    oh[lane + 32] = a1 * inv_l;
    oh[lane + 64] = a2 * inv_l;
    oh[lane + 96] = a3 * inv_l;
}

int g_checks = 0;
int g_failures = 0;
cudaStream_t g_stream = nullptr;  // the test's own stream (the engine has no default stream)

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// The test's deterministic fill: splitmix64's stream narrowed to [-2, 2).  The cache stores
// BF16 through the header's own RNE helper (the production rounding); the queries stay FP32.
float next_val(uint64_t& rng) {
    return static_cast<float>(4.0 * c3_gpu_draw01(rng) - 2.0);
}

// One case: both kernels over the same cache/Q/state, the tiled one through the production
// launcher.  Returns the pair's max abs diff (or -1 if a launch/transfer failed).
double run_case(const std::vector<uint16_t>& h_cache, const std::vector<float>& h_q,
                __nv_bfloat16* d_cache, float* d_q, float* d_out_tiled, float* d_out_ref,
                int capacity, int pos, int slot, int layer, int n_tokens) {
    const size_t q_elems = (size_t)n_tokens * (size_t)C3AttnDims::kQDim;
    const size_t cache_bytes = h_cache.size() * sizeof(uint16_t);
    if (cudaMemcpyAsync(d_cache, h_cache.data(), cache_bytes, cudaMemcpyHostToDevice, g_stream) !=
        cudaSuccess)
        return -1.0;
    if (cudaMemcpyAsync(d_q, h_q.data(), sizeof(float) * q_elems, cudaMemcpyHostToDevice,
                        g_stream) != cudaSuccess)
        return -1.0;
    const cudaError_t rc = c3_gpu_launch_attn_prefill(d_cache, d_q, d_out_tiled, capacity, pos,
                                                      slot, layer, c3_attn_softmax_scale(),
                                                      n_tokens, g_stream);
    if (rc != cudaSuccess) return -1.0;
    const dim3 ref_grid((unsigned)C3AttnDims::kNKVHeads, (unsigned)n_tokens);
    c3_attn_prefill_ref_kernel<<<ref_grid, dim3((unsigned)(C3AttnDims::kQPerKV * 32)), 0,
                                 g_stream>>>(d_cache, d_q, d_out_ref, capacity, pos, slot, layer,
                                             c3_attn_softmax_scale(), n_tokens);
    if (cudaGetLastError() != cudaSuccess) return -1.0;
    std::vector<float> tiled(q_elems);
    std::vector<float> ref(q_elems);
    if (cudaMemcpyAsync(tiled.data(), d_out_tiled, sizeof(float) * q_elems, cudaMemcpyDeviceToHost,
                        g_stream) != cudaSuccess ||
        cudaMemcpyAsync(ref.data(), d_out_ref, sizeof(float) * q_elems, cudaMemcpyDeviceToHost,
                        g_stream) != cudaSuccess ||
        cudaStreamSynchronize(g_stream) != cudaSuccess)
        return -1.0;
    double max_diff = 0.0;
    for (size_t i = 0; i < q_elems; ++i) {
        const double diff = std::fabs(static_cast<double>(tiled[i]) - static_cast<double>(ref[i]));
        if (diff > max_diff) max_diff = diff;
    }
    return max_diff;
}

}  // namespace

int main() {
    int dev = 0;
    const cudaError_t dev_rc = cudaGetDeviceCount(&dev);
    if (dev_rc != cudaSuccess || dev == 0) {
        std::printf("c3_gpu_attn_prefill_cuda_test: no CUDA device (%s), skipped\n",
                    cudaGetErrorString(dev_rc));
        return 0;
    }
    std::printf("c3_gpu_attn_prefill_cuda_test: parity of the Q-tiled prefill kernel vs the "
                "pre-tiling one\n");
    if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: the test stream creation failed\n");
        return 1;
    }

    using A = C3AttnDims;
    // One slot's full BF16 cache extent (6 layers x K|V x 2 KV heads), big enough for the
    // longest case: pos 16384 + a 512-token chunk.
    const int capacity = 17408;
    const size_t cache_elems =
        (size_t)A::kNLayers * 2u * (size_t)A::kNKVHeads * (size_t)capacity * (size_t)A::kHeadDim;
    const int max_tokens = 512;
    const size_t q_elems = (size_t)max_tokens * (size_t)A::kQDim;

    std::vector<uint16_t> h_cache(cache_elems);
    uint64_t rng = c3_gpu_splitmix_seed(0x5354524154ull);  // 'STRATA'
    for (size_t i = 0; i < cache_elems; ++i) h_cache[i] = c3_f32_to_bf16_rne(next_val(rng));
    std::vector<float> h_q(q_elems);
    for (size_t i = 0; i < q_elems; ++i) h_q[i] = next_val(rng);

    __nv_bfloat16* d_cache = nullptr;
    float* d_q = nullptr;
    float* d_out_tiled = nullptr;
    float* d_out_ref = nullptr;
    if (cudaMalloc((void**)&d_cache, cache_elems * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc((void**)&d_q, sizeof(float) * q_elems) != cudaSuccess ||
        cudaMalloc((void**)&d_out_tiled, sizeof(float) * q_elems) != cudaSuccess ||
        cudaMalloc((void**)&d_out_ref, sizeof(float) * q_elems) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: the device allocations failed\n");
        return 1;
    }

    // The cases: fresh context, a tile-misaligned prefix, the decode boundary, a long prefix,
    // and the long-context shape the drift was measured at - each with full, tail and tiny
    // chunk sizes (n_tokens % Br != 0 lands in the tail group; n_tokens 1 is all tail).
    double global_max = 0.0;
    int worst_pos = -1, worst_tokens = -1;
    for (const int pos : {0, 63, 256, 4096, 16384}) {
        for (const int n_tokens : {1, 4, 5, 7, 8, 128, 511, 512}) {
            const double diff =
                run_case(h_cache, h_q, d_cache, d_q, d_out_tiled, d_out_ref, capacity, pos, 0, 0,
                         n_tokens);
            char what[128];
            std::snprintf(what, sizeof(what), "tiled == pre-tiling kernel (pos %d, n_tokens %d)",
                          pos, n_tokens);
            check(diff >= 0.0, "the case's launches and transfers run cleanly");
            if (diff < 0.0) continue;
            std::printf("  pos %5d, n_tokens %3d: max abs diff %.3g\n", pos, n_tokens, diff);
            check(diff <= 1e-4, what);
            if (diff > global_max) {
                global_max = diff;
                worst_pos = pos;
                worst_tokens = n_tokens;
            }
        }
    }
    check(global_max <= 1e-4, "every case within 1e-4 of the pre-tiling kernel");

    // The launcher's shape guards (no card work in them).
    check(c3_gpu_launch_attn_prefill(d_cache, d_q, d_out_tiled, capacity, 0, 0, 0,
                                     c3_attn_softmax_scale(), 0, g_stream) ==
              cudaErrorInvalidValue,
          "n_tokens 0 is refused at the entry");
    check(c3_gpu_launch_attn_prefill(d_cache, d_q, d_out_tiled, capacity, capacity, 0, 0,
                                     c3_attn_softmax_scale(), 1, g_stream) ==
              cudaErrorInvalidValue,
          "a chunk past the cache's capacity is refused at the entry");

    cudaFree(d_cache);
    cudaFree(d_q);
    cudaFree(d_out_tiled);
    cudaFree(d_out_ref);
    cudaStreamDestroy(g_stream);
    if (g_failures != 0) {
        std::fprintf(stderr,
                     "c3_gpu_attn_prefill_cuda_test: %d check(s), %d failure(s) (worst diff %.3g "
                     "at pos %d, n_tokens %d)\n",
                     g_checks, g_failures, global_max, worst_pos, worst_tokens);
        return 1;
    }
    std::printf("c3_gpu_attn_prefill_cuda_test: %d check(s) - all checks passed (worst diff "
                "%.3g at pos %d, n_tokens %d)\n",
                g_checks, global_max, worst_pos, worst_tokens);
    return 0;
}
