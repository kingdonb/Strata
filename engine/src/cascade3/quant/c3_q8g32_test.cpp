// engine/src/cascade3/quant/c3_q8g32_test.cpp - standalone CPU unit tests for Cascade-3
// Q8G32 (v2 trunk + lm_head quantization format).  No GPU, no toolkit, no downloads.
#include "c3_q8g32.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace strata::cascade3::quant;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

uint64_t next_u64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rand_normal_approx(uint64_t& s, float sigma) {
    float sum = 0.0f;
    for (int i = 0; i < 6; ++i) {
        sum += static_cast<float>(next_u64(s) & 0xFFFFu) * (1.0f / 65535.0f);
    }
    return (sum - 3.0f) * sigma;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_format_constants() {
    check(kC3Q4DtypeQ8G32 == 3, "dtype tag is 3 (distinct from FP32=0, BF16=1, Q4G32=2)");
    check(kC3Q8GroupSize == 32, "group size is 32");
    check(kC3Q8GroupBytes == 34, "group bytes is 34 (2B FP16 scale + 32B int8)");
    check(std::fabs(kC3Q8BitsPerWeight - 8.5f) < 1e-6f, "bits per weight is 8.50");
    check(c3_q8g32_cols_ok(2688), "Cascade-3 d_model 2688 ok");
    check(c3_q8g32_cols_ok(1856), "Cascade-3 moe_inter 1856 ok");
    check(!c3_q8g32_cols_ok(0) && !c3_q8g32_cols_ok(33) && !c3_q8g32_cols_ok(-32),
          "invalid cols rejected");
    check(c3_q8g32_row_bytes(2688) == static_cast<size_t>(2688 / 32) * 34,
          "row_bytes(2688) exact");
    check(c3_q8g32_tensor_bytes(4, 2688) == 4u * c3_q8g32_row_bytes(2688),
          "tensor_bytes(4, 2688) exact");
}

void test_zero_and_edge_rows() {
    const int cols = 64;
    std::vector<float> zero(cols, 0.0f), dq(cols, 1.0f), x(cols, 1.0f);
    std::vector<uint8_t> packed(c3_q8g32_row_bytes(cols), 0xAA);
    c3_q8g32_pack_row(zero.data(), cols, packed.data());
    c3_q8g32_dequant_row(packed.data(), cols, dq.data());
    bool all_zero = true;
    for (float v : dq) if (v != 0.0f) all_zero = false;
    check(all_zero, "all-zero row round-trips identically to zero");
    check(c3_q8g32_dot_row_fp32(packed.data(), x.data(), cols) == 0.0f,
          "all-zero row dot is zero");

    // Verify reader handles -128 as -128 * scale cleanly.
    std::vector<uint8_t> neg128(c3_q8g32_row_bytes(32), 0);
    const uint16_t one = c3_fp16_pack(1.0f);
    neg128[0] = static_cast<uint8_t>(one & 0xFFu);
    neg128[1] = static_cast<uint8_t>((one >> 8) & 0xFFu);
    neg128[2] = static_cast<uint8_t>(static_cast<int8_t>(-128));
    std::vector<float> dq32(32, 0.0f);
    c3_q8g32_dequant_row(neg128.data(), 32, dq32.data());
    check(dq32[0] == -128.0f, "reader decodes int8 -128 as -128 * scale");
}

void test_roundtrip_and_gemv_parity() {
    uint64_t rng = 0xC30832ULL;
    const int shapes[][2] = {
        {1, 2688},
        {3, 2688},
        {5, 1856},
        {7, 2688},
        {16, 4096},
    };
    for (const auto& sh : shapes) {
        const int rows = sh[0];
        const int cols = sh[1];
        const size_t rb = c3_q8g32_row_bytes(cols);
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        std::vector<float> x(cols);
        std::vector<uint8_t> packed(static_cast<size_t>(rows) * rb);
        std::vector<float> dq(w.size());
        std::vector<float> out_scalar(rows), out_cpu(rows);

        for (float& v : w) v = rand_normal_approx(rng, 0.05f);
        for (float& v : x) v = rand_normal_approx(rng, 1.0f);

        for (int r = 0; r < rows; ++r) {
            c3_q8g32_pack_row(w.data() + static_cast<size_t>(r) * cols, cols,
                              packed.data() + static_cast<size_t>(r) * rb);
            c3_q8g32_dequant_row(packed.data() + static_cast<size_t>(r) * rb, cols,
                                 dq.data() + static_cast<size_t>(r) * cols);
            out_scalar[r] = c3_q8g32_dot_row_fp32(
                packed.data() + static_cast<size_t>(r) * rb, x.data(), cols);
        }

        const double cos = cosine_sim(w, dq);
        check(cos > 0.99995, "Q8G32 round-trip cosine similarity > 0.99995");

        c3_q8g32_gemv_rows_cpu(packed.data(), x.data(), cols, rows, out_cpu.data());
        float max_diff = 0.0f;
        for (int r = 0; r < rows; ++r) {
            const float d = std::fabs(out_cpu[r] - out_scalar[r]);
            if (d > max_diff) max_diff = d;
        }
        check(max_diff < 1e-4f, "gemv_rows_cpu matches scalar canon within 1e-4");
    }
}

void test_vram_savings_math() {
    // Cascade-3 BF16 trunk + lm_head = 4.09 GiB (~2.19B BF16 weights).
    constexpr double kBf16Bytes = 4.09 * 1024.0 * 1024.0 * 1024.0;
    constexpr double kQ8Bytes = kBf16Bytes * (8.5 / 16.0);
    constexpr double kSavedGiB = (kBf16Bytes - kQ8Bytes) / (1024.0 * 1024.0 * 1024.0);
    check(kSavedGiB > 1.90 && kSavedGiB < 1.95, "Q8G32 frees ~1.92 GiB VRAM on Cascade-3 trunk");
}

}  // namespace

int main() {
    test_format_constants();
    test_zero_and_edge_rows();
    test_roundtrip_and_gemv_parity();
    test_vram_savings_math();
    std::printf("c3_q8g32_test: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
