// engine/src/cascade3/gpu/c3_gpu_moe_batch_cuda_test.cu - the batched multi-expert Q4G32
// decode's parity check.  The batched GEMV (c3_q4g32_cuda_gemv_batched, the decode's
// resident-hits launch) must answer the single-expert kernel's own bits - same lane math,
// same fold order, so the same floats - and land each expert's down rows at exactly the
// combine row its row_idx names, so the MoE combine's selection order survives the
// batching.  apply_relu2 must fold the squ_relu pass into the up store bit for bit.  No
// timing here: a correctness check, the benchmark loops live on the hardware that owns
// them.
//
//   cmake -S engine/src/cascade3/gpu -B build-c3-gpu && cmake --build build-c3-gpu -j
//   ctest --test-dir build-c3-gpu            # runs on a card; skips cleanly without one

#include "../quant/c3_q4g32_cuda.cuh"
#include "c3_gpu_engine.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

using namespace strata::cascade3;
using namespace strata::cascade3::gpu;
using namespace strata::cascade3::quant;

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

// A fixed LCG so every run packs the same weights.
unsigned lcg_state = 0x12345678u;
float rand_pm1() {  // [-1, 1)
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) / (float)(1u << 23) * 2.0f - 1.0f;
}

constexpr int kDModel = C3AttnDims::kDModel;             // 2688: the up pass's cols
constexpr int kMoeIntermediate = C3MoeDims::kMoeIntermediate;  // 1856: the down pass's cols
constexpr int kTopK = C3MoeDims::kTopK;                  // 6

// One expert's slot bytes: the up matrix [kMoeIntermediate x kDModel] rows, then the down
// matrix [kDModel x kMoeIntermediate] rows - the engine's slot_base + expert_up_bytes_
// split, the layout the pinned store holds.
size_t up_row_bytes = 0;
size_t down_row_bytes = 0;
size_t up_bytes = 0;

void pack_expert(std::vector<uint8_t>& slot, float up_scale, float down_scale) {
    std::vector<float> w(kDModel > kMoeIntermediate ? (size_t)kDModel : (size_t)kMoeIntermediate);
    uint8_t* up = slot.data();
    for (int r = 0; r < kMoeIntermediate; ++r) {
        for (int c = 0; c < kDModel; ++c) w[(size_t)c] = rand_pm1() * up_scale;
        c3_q4g32_pack_row(w.data(), kDModel, up + (size_t)r * up_row_bytes);
    }
    uint8_t* down = slot.data() + up_bytes;
    for (int r = 0; r < kDModel; ++r) {
        for (int c = 0; c < kMoeIntermediate; ++c) w[(size_t)c] = rand_pm1() * down_scale;
        c3_q4g32_pack_row(w.data(), kMoeIntermediate, down + (size_t)r * down_row_bytes);
    }
}

}  // namespace

int main() {
    int dev = 0;
    const cudaError_t dev_rc = cudaGetDeviceCount(&dev);
    if (dev_rc != cudaSuccess || dev == 0) {
        std::printf("c3_gpu_moe_batch_cuda_test: no CUDA device (%s), skipped\n",
                    cudaGetErrorString(dev_rc));
        return 0;
    }
    std::printf("c3_gpu_moe_batch_cuda_test: the batched Q4G32 decode vs the single-expert kernel\n");
    if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: the test stream creation failed\n");
        return 1;
    }

    up_row_bytes = c3_q4g32_row_bytes(kDModel);
    down_row_bytes = c3_q4g32_row_bytes(kMoeIntermediate);
    up_bytes = (size_t)kMoeIntermediate * up_row_bytes;

    // kTopK experts' slots on the host, one device copy each.
    std::vector<std::vector<uint8_t>> slots;
    for (int e = 0; e < kTopK; ++e) {
        slots.emplace_back(up_bytes + (size_t)kDModel * down_row_bytes);
        pack_expert(slots.back(), 0.05f, 0.05f);
    }
    uint8_t* d_slots[kTopK] = {};
    for (int e = 0; e < kTopK; ++e) {
        if (cudaMalloc((void**)&d_slots[e], slots[e].size()) != cudaSuccess ||
            cudaMemcpyAsync(d_slots[e], slots[e].data(), slots[e].size(),
                            cudaMemcpyHostToDevice, g_stream) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the expert slots' H2D failed\n");
            return 1;
        }
    }

    // The shared up input (the decode's d_x_norm_) and per-hit down inputs.
    std::vector<float> x_up((size_t)kDModel);
    for (int i = 0; i < kDModel; ++i) x_up[(size_t)i] = rand_pm1();
    std::vector<float> x_down((size_t)kTopK * kMoeIntermediate);
    for (float& v : x_down) v = rand_pm1() * 3.0f;  // negatives exercise relu2's zeroing

    // All setup copies ride the test's stream; one sync makes them visible to the kernels
    // below (a non-blocking stream does not synchronize with the legacy default stream).
    float* d_x_up = nullptr;
    float* d_x_down = nullptr;
    float* d_single_up = nullptr;    // [kTopK * kMoeIntermediate] the single kernel's answers
    float* d_batch_up = nullptr;     // [kTopK * kMoeIntermediate] the batched up's answers
    float* d_single_down = nullptr;  // [kTopK * kDModel], expert e's rows at e * kDModel
    float* d_batch_down = nullptr;   // [kTopK * kDModel], rows at row_idx[e] * kDModel
    const size_t up_out = (size_t)kTopK * kMoeIntermediate * sizeof(float);
    const size_t down_out = (size_t)kTopK * kDModel * sizeof(float);
    if (cudaMalloc((void**)&d_x_up, x_up.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&d_x_down, x_down.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**)&d_single_up, up_out) != cudaSuccess ||
        cudaMalloc((void**)&d_batch_up, up_out) != cudaSuccess ||
        cudaMalloc((void**)&d_single_down, down_out) != cudaSuccess ||
        cudaMalloc((void**)&d_batch_down, down_out) != cudaSuccess ||
        cudaMemcpyAsync(d_x_up, x_up.data(), x_up.size() * sizeof(float),
                        cudaMemcpyHostToDevice, g_stream) != cudaSuccess ||
        cudaMemcpyAsync(d_x_down, x_down.data(), x_down.size() * sizeof(float),
                        cudaMemcpyHostToDevice, g_stream) != cudaSuccess ||
        cudaStreamSynchronize(g_stream) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: the test buffers' alloc/H2D failed\n");
        return 1;
    }

    // The combine-row permutation the down pass must honor: expert e's rows land at
    // perm[e] * kDModel, not at e * kDModel.
    const int perm[kTopK] = {5, 0, 3, 1, 4, 2};

    for (int n_hits = 1; n_hits <= kTopK; ++n_hits) {
        C3Q4BatchedPtrs up_ptrs{};
        C3Q4BatchedPtrs down_ptrs{};
        for (int h = 0; h < n_hits; ++h) {
            up_ptrs.ptr[h] = d_slots[h];
            up_ptrs.row_idx[h] = h;
            down_ptrs.ptr[h] = d_slots[h] + up_bytes;
            down_ptrs.row_idx[h] = perm[h];
        }
        // The single kernel's answers, one launch per hit.
        for (int h = 0; h < n_hits; ++h) {
            if (c3_q4g32_cuda_gemv(d_slots[h], d_x_up, d_single_up + (size_t)h * kMoeIntermediate,
                                   kDModel, kMoeIntermediate, g_stream) != cudaSuccess ||
                c3_q4g32_cuda_gemv(d_slots[h] + up_bytes,
                                   d_x_down + (size_t)h * kMoeIntermediate,
                                   d_single_down + (size_t)h * kDModel, kMoeIntermediate, kDModel,
                                   g_stream) != cudaSuccess) {
                std::fprintf(stderr, "FAIL: the single-expert launch failed (n_hits %d)\n", n_hits);
                return 1;
            }
        }
        // The batched launches: up with relu2 OFF first (the bitwise gate), then the
        // relu2-ON shape the decode runs; down into the permuted combine rows.  The down
        // buffer starts zeroed so the untouched combine rows read as untouched.
        if (cudaMemsetAsync(d_batch_down, 0, down_out, g_stream) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the down buffer's memset failed (n_hits %d)\n", n_hits);
            return 1;
        }
        if (c3_q4g32_cuda_gemv_batched(up_ptrs, d_x_up, 0, d_batch_up,
                                       (size_t)kMoeIntermediate, kDModel, kMoeIntermediate,
                                       n_hits, false, g_stream) != cudaSuccess ||
            c3_q4g32_cuda_gemv_batched(down_ptrs, d_x_down, (size_t)kMoeIntermediate, d_batch_down,
                                       (size_t)kDModel, kMoeIntermediate, kDModel, n_hits, false,
                                       g_stream) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the batched launch failed (n_hits %d)\n", n_hits);
            return 1;
        }
        // All kernel results come back only after the stream syncs (the legacy-stream
        // cudaMemcpy below does not order against a non-blocking stream).
        if (cudaStreamSynchronize(g_stream) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the result sync failed (n_hits %d)\n", n_hits);
            return 1;
        }
        std::vector<float> h_single_up((size_t)n_hits * kMoeIntermediate);
        std::vector<float> h_batch_up((size_t)n_hits * kMoeIntermediate);
        std::vector<float> h_single_down((size_t)n_hits * kDModel);
        std::vector<float> h_batch_down((size_t)kTopK * kDModel);  // full: rows land at perm[h]
        if (cudaMemcpy(h_single_up.data(), d_single_up, h_single_up.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_batch_up.data(), d_batch_up, h_batch_up.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_single_down.data(), d_single_down,
                       h_single_down.size() * sizeof(float), cudaMemcpyDeviceToHost) !=
                cudaSuccess ||
            cudaMemcpy(h_batch_down.data(), d_batch_down, h_batch_down.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the D2H readbacks failed (n_hits %d)\n", n_hits);
            return 1;
        }
        bool up_same = true, down_same = true, down_rows = true;
        for (int h = 0; h < n_hits; ++h) {
            for (int i = 0; i < kMoeIntermediate; ++i) {
                const size_t j = (size_t)h * kMoeIntermediate + (size_t)i;
                if (h_single_up[j] != h_batch_up[j]) up_same = false;
            }
            for (int i = 0; i < kDModel; ++i) {
                const size_t js = (size_t)h * kDModel + (size_t)i;
                const size_t jb = (size_t)perm[h] * kDModel + (size_t)i;
                if (h_single_down[js] != h_batch_down[jb]) down_same = false;
            }
            // Nothing but the permuted rows may move: a foreign combine row stays zero.
            for (int k = 0; k < kTopK; ++k) {
                bool is_mine = false;
                for (int h2 = 0; h2 < n_hits; ++h2)
                    if (perm[h2] == k) is_mine = true;
                if (is_mine) continue;
                for (int i = 0; i < kDModel; ++i)
                    if (h_batch_down[(size_t)k * kDModel + (size_t)i] != 0.0f) down_rows = false;
            }
        }
        char what[128];
        std::snprintf(what, sizeof(what), "n_hits %d: the batched up equals the single kernel's bits",
                      n_hits);
        check(up_same, what);
        std::snprintf(what, sizeof(what),
                      "n_hits %d: the batched down equals the single kernel's bits at row_idx rows",
                      n_hits);
        check(down_same, what);
        std::snprintf(what, sizeof(what), "n_hits %d: no foreign combine row was written", n_hits);
        check(down_rows, what);

        // The relu2 fold: the decode's shape (apply_relu2 = true) must equal relu2 of the
        // no-relu batched answer, bit for bit.
        if (c3_q4g32_cuda_gemv_batched(up_ptrs, d_x_up, 0, d_batch_up, (size_t)kMoeIntermediate,
                                       kDModel, kMoeIntermediate, n_hits, true, g_stream) !=
            cudaSuccess) {
            std::fprintf(stderr, "FAIL: the relu2 batched launch failed (n_hits %d)\n", n_hits);
            return 1;
        }
        if (cudaStreamSynchronize(g_stream) != cudaSuccess ||
            cudaMemcpy(h_batch_up.data(), d_batch_up, h_batch_up.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the relu2 readback failed (n_hits %d)\n", n_hits);
            return 1;
        }
        bool relu_same = true;
        for (int h = 0; h < n_hits; ++h) {
            for (int i = 0; i < kMoeIntermediate; ++i) {
                const size_t j = (size_t)h * kMoeIntermediate + (size_t)i;
                const float v = h_single_up[j];
                const float r = v > 0.0f ? v * v : 0.0f;
                if (h_batch_up[j] != r) relu_same = false;
            }
        }
        std::snprintf(what, sizeof(what), "n_hits %d: the fused relu2 equals the pass's own bits",
                      n_hits);
        check(relu_same, what);

        // A CPU spot check (tolerance, not bits: the CPU dot's sum order differs from the
        // warp's fold) on hit 0's first row keeps the family honest about the math itself.
        {
            const float cpu = c3_q4g32_dot_row_fp32(slots[0].data(), x_up.data(), kDModel);
            const float gpu = h_single_up[0];
            std::snprintf(what, sizeof(what),
                          "n_hits %d: the up dot matches the CPU reference within tolerance "
                          "(cpu %.6f gpu %.6f)",
                          n_hits, cpu, gpu);
            check(std::fabs(gpu - cpu) <= 1e-3f * (1.0f + std::fabs(cpu)), what);
        }
    }

    // The launcher's refusals: a null packed base, an out-of-range n_hits.
    {
        C3Q4BatchedPtrs bad{};
        bad.ptr[0] = nullptr;
        bad.row_idx[0] = 0;
        check(c3_q4g32_cuda_gemv_batched(bad, d_x_up, 0, d_batch_up, (size_t)kMoeIntermediate,
                                         kDModel, kMoeIntermediate, 1, false,
                                         g_stream) == cudaErrorInvalidValue,
              "a null packed base is refused");
        C3Q4BatchedPtrs okp{};
        okp.ptr[0] = d_slots[0];
        okp.row_idx[0] = 0;
        check(c3_q4g32_cuda_gemv_batched(okp, d_x_up, 0, d_batch_up, (size_t)kMoeIntermediate,
                                         kDModel, kMoeIntermediate, 0, false,
                                         g_stream) == cudaErrorInvalidValue,
              "n_hits 0 is refused");
        check(c3_q4g32_cuda_gemv_batched(okp, d_x_up, 0, d_batch_up, (size_t)kMoeIntermediate,
                                         kDModel, kMoeIntermediate, kC3Q4BatchMax + 1, false,
                                         g_stream) == cudaErrorInvalidValue,
              "n_hits past the bundle's bound is refused");
    }

    // Code -8 with positive and negative scales, on hand-packed rows, the three Q4G32 CUDA
    // entry points against the CPU on the same bytes.  The searched packs (--q4-search) hold
    // both; every product here is an exact dyadic (a small int times a power of two), so
    // every sum is order-exact and the checks are bitwise, not tolerances.
    {
        const int cols = 64, rows = 2;
        const float scales[2][2] = {{0.5f, -0.25f}, {1.0f, -2.0f}};
        const int qc[32] = {-8, 7,  -7, 1,  0, -1, 3,  -3, -8, -8, 2,  -2, 5, -5, 6, -6,
                            4,  -4, 7,  -8, -1, 1,  0,  0,  -8, 7,  -7, -8, 3, -3, 6, -6};
        const size_t rb = c3_q4g32_row_bytes(cols);
        std::vector<uint8_t> packed((size_t)rows * rb, 0);
        for (int r = 0; r < rows; ++r)
            for (int g = 0; g < 2; ++g) {
                uint8_t* grp = packed.data() + (size_t)r * rb + (size_t)g * kC3Q4GroupBytes;
                const uint16_t sb = c3_fp16_pack(scales[r][g]);
                grp[0] = (uint8_t)(sb & 0xFFu);
                grp[1] = (uint8_t)(sb >> 8);
                for (int k = 0; k < kC3Q4NibbleBytes; ++k)
                    grp[2 + k] =
                        (uint8_t)(((unsigned)qc[2 * k] & 0xFu) | (((unsigned)qc[2 * k + 1] & 0xFu) << 4));
            }
        std::vector<float> x((size_t)cols, 0.0f);
        x[0] = 2.0f;
        x[8] = -1.0f;
        x[24] = 0.5f;                               // group 0's codes on x: sum = -12
        for (int i = 0; i < 8; ++i) x[32 + (size_t)i] = 1.0f;  // group 1's: sum = -8
        const float want_dot[2] = {-12.0f * 0.5f + -8.0f * -0.25f,   // -4.0
                                   -12.0f * 1.0f + -8.0f * -2.0f};   // 4.0

        uint8_t* d_p8 = nullptr;
        float* d_x8 = nullptr;
        float* d_out8 = nullptr;
        __nv_bfloat16* d_dq8 = nullptr;
        const size_t dq_elems = (size_t)rows * (size_t)cols;
        check(cudaMalloc((void**)&d_p8, packed.size()) == cudaSuccess &&
                  cudaMalloc((void**)&d_x8, x.size() * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**)&d_out8, (size_t)rows * sizeof(float)) == cudaSuccess &&
                  cudaMalloc((void**)&d_dq8, dq_elems * sizeof(__nv_bfloat16)) == cudaSuccess,
              "the -8 case's device buffers allocate");
        if (d_p8 != nullptr) {
            check(cudaMemcpyAsync(d_p8, packed.data(), packed.size(), cudaMemcpyHostToDevice,
                                  g_stream) == cudaSuccess &&
                      cudaMemcpyAsync(d_x8, x.data(), x.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, g_stream) == cudaSuccess,
                  "the -8 case's copies go up");

            // the GEMV, row by row, against the CPU reference on the same bytes
            check(c3_q4g32_cuda_gemv(d_p8, d_x8, d_out8, cols, rows, g_stream) == cudaSuccess,
                  "the -8 rows' GEMV launches");
            std::vector<float> h_out((size_t)rows, -999.0f);
            check(cudaMemcpyAsync(h_out.data(), d_out8, h_out.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, g_stream) == cudaSuccess,
                  "the -8 GEMV's result comes back");
            check(cudaStreamSynchronize(g_stream) == cudaSuccess, "the -8 GEMV syncs");
            for (int r = 0; r < rows; ++r) {
                char what[160];
                const float cpu = c3_q4g32_dot_row_fp32(packed.data() + (size_t)r * rb,
                                                        x.data(), cols);
                std::snprintf(what, sizeof(what),
                              "the -8 row %d dots bitwise to the CPU (%.6f vs %.6f, want %.6f)",
                              r, (double)h_out[(size_t)r], (double)cpu, (double)want_dot[r]);
                check(h_out[(size_t)r] == cpu && h_out[(size_t)r] == want_dot[r], what);
            }

            // the batched decode: two hits, one row each, row_idx[h] = h (the API scatters
            // hit h's rows to out_base + row_idx[h]*out_stride), must answer the GEMV's bits
            C3Q4BatchedPtrs p8{};
            p8.ptr[0] = d_p8;
            p8.ptr[1] = d_p8 + rb;
            p8.row_idx[0] = 0;
            p8.row_idx[1] = 1;
            std::vector<float> h_b(2, -999.0f);
            float* d_b = nullptr;
            check(cudaMalloc((void**)&d_b, h_b.size() * sizeof(float)) == cudaSuccess &&
                      c3_q4g32_cuda_gemv_batched(p8, d_x8, 0, d_b, 1, cols, 1, 2, false,
                                                 g_stream) == cudaSuccess,
                  "the -8 batched decode launches");
            check(cudaMemcpyAsync(h_b.data(), d_b, h_b.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, g_stream) == cudaSuccess &&
                      cudaStreamSynchronize(g_stream) == cudaSuccess,
                  "the -8 batched result comes back");
            for (int h = 0; h < 2; ++h) {
                char what[128];
                std::snprintf(what, sizeof(what), "the -8 batched hit %d is the GEMV's bits", h);
                check(h_b[(size_t)h] == h_out[(size_t)h], what);
            }
            cudaFree(d_b);

            // the BF16 dequant against the CPU dequant of the same bytes
            check(c3_q4g32_cuda_dequant_bf16(d_p8, d_dq8, cols, rows, g_stream) == cudaSuccess,
                  "the -8 rows' BF16 dequant launches");
            std::vector<__nv_bfloat16> h_dq(dq_elems);
            check(cudaMemcpyAsync(h_dq.data(), d_dq8, dq_elems * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost, g_stream) == cudaSuccess &&
                      cudaStreamSynchronize(g_stream) == cudaSuccess,
                  "the -8 dequant comes back");
            std::vector<float> cpu_dq(dq_elems);
            for (int r = 0; r < rows; ++r)
                c3_q4g32_dequant_row(packed.data() + (size_t)r * rb, cols,
                                     cpu_dq.data() + (size_t)r * cols);
            long bad = 0;
            for (size_t i = 0; i < dq_elems; ++i)
                if ((float)h_dq[i] != cpu_dq[i]) ++bad;
            check(bad == 0, "the -8 rows' BF16 dequant equals the CPU's element for element");
        }
        if (d_p8) cudaFree(d_p8);
        if (d_x8) cudaFree(d_x8);
        if (d_out8) cudaFree(d_out8);
        if (d_dq8) cudaFree(d_dq8);
    }

    for (int e = 0; e < kTopK; ++e) cudaFree(d_slots[e]);
    cudaFree(d_x_up);
    cudaFree(d_x_down);
    cudaFree(d_single_up);
    cudaFree(d_batch_up);
    cudaFree(d_single_down);
    cudaFree(d_batch_down);
    cudaStreamDestroy(g_stream);

    std::printf("c3_gpu_moe_batch_cuda_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
