// engine/src/cascade3/gpu/c3_gpu_cublas_drift_test.cu - the --prefill-parity conv gate's
// drift probe.  The chunked prefill's in_proj is one cublasGemmEx over the whole chunk
// (gemm_bf16, n tokens) while the sequential decode path runs the same weights as n
// GEMV-shaped GemmEx calls (gemv_bf16, n = 1).  Both are BF16 x BF16 with FP32 accumulate,
// but cuBLAS picks a different kernel for the two shapes and the FP32 accumulation order
// differs - on some arch/toolkit pairs by enough to move the conv-state pool cos below the
// parity gate's 0.999 (sm_89 / CUDA 13.0.2: the PR-#131 validation's conv cos 0.99808
// while argmax, hidden, ssm and the 8-token greedy continuation all matched).  This test
// measures that drift alone: one round per Mamba-2 layer count (the config pattern's
// num_mamba), one in_proj-shaped BF16 weight matrix and 16 unit-scale token rows each,
// then the xBC columns of the last 3 tokens - a round's worth, channel-major with the
// token innermost, is exactly one layer's conv state (6144 channels x 3) - compared
// gemm(n=16) vs per-token gemv(n=1), the two production call shapes.
//
// Report-only: no threshold is asserted (the measured table is the evidence a parity-gate
// change cites; a failing threshold here would flake with every cuBLAS update).  The
// magnitudes are representative, not the pack's exact weights: unit-RMS activations, and
// in_proj weights at std 0.02 (a typical trained trunk scale).
//
//   cmake -S engine/src/cascade3/gpu -B build-c3-gpu && cmake --build build-c3-gpu -j
//   ctest --test-dir build-c3-gpu            # runs on a card; skips cleanly without one

#include "c3_gpu_engine.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::cascade3;
using strata::cascade3::gpu::C3GpuBlas;

using D = C3Mamba2Dims;
using A = C3AttnDims;

constexpr int kTokens = 16;  // --prefill-parity 16's single chunk (the serve's 512-token default chunk > 16)
constexpr int kTail = 3;     // the conv state's words per channel (kDConv - 1)
constexpr int kCols = A::kDModel;  // the in_proj input's width
constexpr int kTop = 8;      // the printed top offenders per run

struct RowStat {
    double max_abs = 0.0, mean_abs = 0.0, cos = 1.0;
};
RowStat measure(const float* a, const float* b, size_t n) {
    RowStat s;
    double sum_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        const double ad = d < 0 ? -d : d;
        if (ad > s.max_abs) s.max_abs = ad;
        sum_abs += ad;
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    s.mean_abs = sum_abs / static_cast<double>(n);
    s.cos = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
    return s;
}

// The gemm buffer's last-3-token xBC in the conv state's own layout: element (c, w) =
// channel c's x_new for token n - 3 + w (y has all kTokens rows, row t at t * kInProjRows).
void tail_from_rows(const float* y, int t0, std::vector<float>& tail) {
    for (int c = 0; c < D::kXBC; ++c)
        for (int w = 0; w < kTail; ++w)
            tail[static_cast<size_t>(c) * kTail + w] =
                y[static_cast<size_t>(t0 + w) * D::kInProjRows + D::kDInner + c];
}

struct Offender {
    double d = 0.0;
    int layer = 0, channel = 0, w = 0;
};

}  // namespace

int main() {
    int dev = 0;
    const cudaError_t dev_rc = cudaGetDeviceCount(&dev);
    if (dev_rc != cudaSuccess || dev == 0) {
        std::printf("c3_gpu_cublas_drift_test: no CUDA device (%s), skipped\n",
                    cudaGetErrorString(dev_rc));
        return 0;
    }

    std::vector<BlockSpec> blocks;
    int num_mamba = 0, num_attn = 0, num_moe = 0;
    std::string perr;
    if (!parse_c3_pattern(DEFAULT_PATTERN, blocks, num_mamba, num_attn, num_moe, perr)) {
        std::fprintf(stderr, "FAIL: the config pattern did not parse: %s\n", perr.c_str());
        return 1;
    }

    C3GpuBlas blas;
    if (cublasCreate(&blas.handle) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL: cublasCreate\n");
        return 1;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: the test stream creation failed\n");
        return 1;
    }

    const size_t rows = static_cast<size_t>(D::kInProjRows);
    __nv_bfloat16* d_w = nullptr;
    __nv_bfloat16* d_x = nullptr;
    float* d_y16 = nullptr;
    float* d_y1 = nullptr;
    if (cudaMalloc(&d_w, rows * kCols * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_x, static_cast<size_t>(kTokens) * kCols * sizeof(__nv_bfloat16)) !=
            cudaSuccess ||
        cudaMalloc(&d_y16, static_cast<size_t>(kTokens) * rows * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y1, rows * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: the device buffers\n");
        return 1;
    }

    std::vector<uint16_t> w_bits(rows * kCols), x_bits(static_cast<size_t>(kTokens) * kCols);
    std::vector<float> y16(static_cast<size_t>(kTokens) * rows), y1(rows);
    std::vector<float> tail_seq(static_cast<size_t>(D::kXBC) * kTail),
        tail_gemm(static_cast<size_t>(D::kXBC) * kTail);
    std::vector<float> pool_seq, pool_gemm;
    pool_seq.reserve(static_cast<size_t>(num_mamba) * tail_seq.size());
    pool_gemm.reserve(pool_seq.capacity());

    // One deterministic draw stream: every rerun of the binary on the same arch prints the
    // same table (the drift is a property of the kernel pair, not of this run's dice).
    std::mt19937 rng(0x5EEDC3C3ull);
    std::normal_distribution<float> w_dist(0.0f, 0.02f), x_dist(0.0f, 1.0f);

    std::printf("c3_gpu_cublas_drift_test: gemm_bf16(n=%d) vs gemv_bf16(n=1) on in_proj "
                "[%d x %d], last-%d-token xBC (layer count %d)\n",
                kTokens, D::kInProjRows, kCols, kTail, num_mamba);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
        std::printf("c3_gpu_cublas_drift_test: device %s (sm_%d%d), CUDART %d.%d\n", prop.name,
                    prop.major, prop.minor, CUDART_VERSION / 1000, (CUDART_VERSION % 1000) / 10);

    Offender top[kTop];
    int n_top = 0;
    auto note_offender = [&](double d, int layer, int channel, int w) {
        if (n_top == kTop && d <= top[kTop - 1].d) return;
        int pos = n_top < kTop ? n_top : kTop - 1;
        while (pos > 0 && top[pos - 1].d < d) {
            top[pos] = top[pos - 1];
            --pos;
        }
        top[pos] = {d, layer, channel, w};
        if (n_top < kTop) ++n_top;
    };

    double worst_cos = 1.0;
    int worst_layer = -1;
    for (int l = 0; l < num_mamba; ++l) {
        for (size_t i = 0; i < w_bits.size(); ++i)
            w_bits[i] = static_cast<uint16_t>(c3_f32_to_bf16_rne(w_dist(rng)));
        for (size_t i = 0; i < x_bits.size(); ++i)
            x_bits[i] = static_cast<uint16_t>(c3_f32_to_bf16_rne(x_dist(rng)));

        if (cudaMemcpyAsync(d_w, w_bits.data(), w_bits.size() * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess ||
            cudaMemcpyAsync(d_x, x_bits.data(), x_bits.size() * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the weight upload (layer %d)\n", l);
            return 1;
        }

        // The chunked path's call: one GemmEx, n = kTokens.
        if (blas.gemm_bf16(d_w, d_x, d_y16, D::kInProjRows, kCols, kTokens, stream) !=
                CUBLAS_STATUS_SUCCESS ||
            cudaStreamSynchronize(stream) != cudaSuccess ||
            cudaMemcpyAsync(y16.data(), d_y16, y16.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the gemm_bf16 call (layer %d)\n", l);
            return 1;
        }
        // The decode path's call shape: one GemmEx per token, n = 1.  The conv state only
        // holds the last 3 tokens' xBC, so only those three tokens run; each gemv's single
        // row lands in y1 and its xBC slice fills tail_seq's (c, w) slot before the next
        // call overwrites the buffer.
        for (int w = 0; w < kTail; ++w) {
            const int t = kTokens - kTail + w;
            if (blas.gemv_bf16(d_w, d_x + static_cast<size_t>(t) * kCols, d_y1, D::kInProjRows,
                               kCols, stream) != CUBLAS_STATUS_SUCCESS ||
                cudaStreamSynchronize(stream) != cudaSuccess ||
                cudaMemcpyAsync(y1.data(), d_y1, y1.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
                std::fprintf(stderr, "FAIL: the gemv_bf16 call (layer %d token %d)\n", l, t);
                return 1;
            }
            for (int c = 0; c < D::kXBC; ++c)
                tail_seq[static_cast<size_t>(c) * kTail + w] = y1[D::kDInner + c];
        }

        tail_from_rows(y16.data(), kTokens - kTail, tail_gemm);
        const RowStat s = measure(tail_seq.data(), tail_gemm.data(), tail_seq.size());
        std::printf("c3_gpu_cublas_drift_test: l%2d  cos %.9f  max_abs %.4g  mean_abs %.4g\n", l,
                    s.cos, s.max_abs, s.mean_abs);
        if (s.cos < worst_cos) {
            worst_cos = s.cos;
            worst_layer = l;
        }
        for (int c = 0; c < D::kXBC; ++c)
            for (int w = 0; w < kTail; ++w) {
                const size_t i = static_cast<size_t>(c) * kTail + w;
                note_offender(std::fabs(static_cast<double>(tail_seq[i]) -
                                        static_cast<double>(tail_gemm[i])),
                              l, c, w);
            }
        pool_seq.insert(pool_seq.end(), tail_seq.begin(), tail_seq.end());
        pool_gemm.insert(pool_gemm.end(), tail_gemm.begin(), tail_gemm.end());
    }

    const RowStat pool = measure(pool_seq.data(), pool_gemm.data(), pool_seq.size());
    std::printf("c3_gpu_cublas_drift_test: pool (%d layers x %d)  cos %.9f  max_abs %.4g  "
                "mean_abs %.4g\n",
                num_mamba, static_cast<int>(tail_seq.size()), pool.cos, pool.max_abs, pool.mean_abs);
    if (worst_layer >= 0)
        std::printf("c3_gpu_cublas_drift_test: worst layer l%d  cos %.9f\n", worst_layer, worst_cos);
    std::printf("c3_gpu_cublas_drift_test: top-%d (ch, w) offenders:\n", kTop);
    for (int k = 0; k < n_top; ++k) {
        const size_t off = static_cast<size_t>(top[k].channel) * kTail + top[k].w;
        std::printf("c3_gpu_cublas_drift_test:   l%2d ch%5d w%d  seq %.9g  gemm %.9g\n",
                    top[k].layer, top[k].channel, top[k].w, pool_seq[off], pool_gemm[off]);
    }

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y16);
    cudaFree(d_y1);
    cudaStreamDestroy(stream);
    cublasDestroy(blas.handle);
    std::printf("c3_gpu_cublas_drift_test: done (report-only, no threshold asserted)\n");
    return 0;
}
