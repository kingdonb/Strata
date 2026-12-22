// engine/src/cascade3/quant/c3_kv_quant_test.cpp - standalone CPU test for the KV cache's
// quantized storage formats (c3_kv_quant.hpp). Needs no GPU, no model, no downloads:
//   g++ -O2 -std=c++20 -Wall -Wextra c3_kv_quant_test.cpp -o c3_kv_quant_test && ./c3_kv_quant_test
// (the sibling CMakeLists.txt builds and registers the same binary as c3_kv_quant_test).
//
// What it checks:
//   1. the byte geometry: 6,144 / 3,120 / 3,120 B per token across the 24 planes; the plane
//      chunk strides (256 / 130 / 130); the device-region sizes and the plane bases
//      (c3_attn_kv_plane_base with the row length as head_dim);
//   2. FP8 E4M3FN decode: all 256 bit patterns against an independent ldexp oracle, NaN by
//      isnan, and the exact +-0 / +-448 / subnormal / smallest-normal landmarks;
//   3. FP8 encode(decode(b)) == b for every one of the 256 patterns (signs and the two NaN
//      slots included);
//   4. FP8 encode = round-to-nearest-even with saturation: hand-pinned cases (the 2^-10
//      half-step tie to 0, the just-above neighbour to 0x01, the 480 NaN-slot and the >=512
//      saturations to 448, the 464 midpoint tie to the even 448, NaN in, sign kept);
//   5. FP8 quality: 200k random f32 in the representable range land within half a grid step
//      of their decoded value (relative <= 1/16 for normals, absolute <= 2^-10 below 2^-6);
//   6. Q8 rows: the all-zero row keeps a scale of 1 and zero codes; the extreme element of a
//      random row lands on +-127; every dequanted element sits within max|row| / 254;
//   7. row round-trip quality on Gaussian rows: Q8 cosine > 0.999, FP8 cosine > 0.995, and
//      the scale bits survive the encode->decode walk unchanged.
#include "c3_kv_quant.hpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <string>
#include <vector>

using namespace strata::cascade3;

static int g_failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  %-86s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

// The decode oracle: the format's definition, independently evaluated with ldexp in double.
static double e4m3_oracle(int byte) {
    const double sign = (byte & 0x80) ? -1.0 : 1.0;
    const int e = (byte >> 3) & 0xF;
    const int m = byte & 0x7;
    if (e == 15 && m == 7) return std::nan("");
    if (e == 0) return sign * std::ldexp(static_cast<double>(m), -9);
    return sign * std::ldexp(static_cast<double>(8 + m), e - 10);
}

static bool test_geometry() {
    std::printf("c3_kv_quant_test: the byte geometry and the plane bases\n");
    check(c3_kv_bytes_per_token(C3KvDtype::BF16) == 6144, "bf16: 6144 B/token (the plan's constant)");
    check(c3_kv_bytes_per_token(C3KvDtype::Q8) == 3120, "q8: 24 planes x 130 B = 3120 B/token");
    check(c3_kv_bytes_per_token(C3KvDtype::FP8) == 3120, "fp8: the same 130 B per plane-token");
    check(kC3KvPlanesPerSlot == 24, "24 planes per slot (6 layers x 2 K/V x 2 heads)");
    check(c3_kv_plane_chunk_bytes_per_token(C3KvDtype::BF16) == 256, "bf16 plane chunk: 256 B/token");
    check(c3_kv_plane_chunk_bytes_per_token(C3KvDtype::Q8) == 130, "q8 plane chunk: 128 data + 2 scale");
    check(c3_kv_plane_chunk_bytes_per_token(C3KvDtype::FP8) == 130, "fp8 plane chunk: the same 130");
    check(c3_kvq_data_bytes(2, 65536) == (size_t)2 * 24 * 65536 * 128, "q8 data region: slots x planes x cap x 128");
    check(c3_kvq_scale_bytes(2, 65536) == (size_t)2 * 24 * 65536 * 2, "q8 scale region: slots x planes x cap x 2");
    // The plane bases restate c3_attn_kv_plane_base with the row length as head_dim.
    bool bases_ok = true;
    for (int slot = 0; slot < 2; ++slot)
        for (int layer = 0; layer < 2; ++layer)
            for (int kv = 0; kv < 2; ++kv)
                for (int head = 0; head < 2; ++head) {
                    bases_ok &= c3_kvq_data_plane_base(slot, layer, kv, head, 777) ==
                                c3_attn_kv_plane_base(slot, layer, kv, head, C3AttnDims::kNLayers,
                                                      C3AttnDims::kNKVHeads, 777, C3AttnDims::kHeadDim);
                    bases_ok &= c3_kvq_scale_plane_base(slot, layer, kv, head, 777) ==
                                c3_attn_kv_plane_base(slot, layer, kv, head, C3AttnDims::kNLayers,
                                                      C3AttnDims::kNKVHeads, 777, 1);
                }
    check(bases_ok, "data/scale plane bases match the plane-base formula (byte / u16 units)");
    check(c3_kvq_data_plane_base(1, 0, 0, 0, 10) == (size_t)24 * 10 * 128,
          "slot 1's first data plane starts after slot 0's 24 planes");
    return g_failures == 0;
}

static bool test_e4m3_decode() {
    std::printf("c3_kv_quant_test: FP8 E4M3FN decode (the 256 patterns vs the ldexp oracle)\n");
    bool all = true;
    for (int b = 0; b < 256; ++b) {
        const float v = c3_kvq_e4m3_decode(static_cast<uint8_t>(b));
        const double oracle = e4m3_oracle(b);
        if (b == 0x7F || b == 0xFF) {
            all &= std::isnan(v);
        } else {
            all &= !std::isnan(v) && static_cast<double>(v) == oracle;
        }
    }
    check(all, "every pattern decodes exactly (NaN patterns excepted)");
    check(c3_kvq_e4m3_decode(0x00) == 0.0f && c3_kvq_e4m3_decode(0x80) == -0.0f, "+-0 decode");
    check(c3_kvq_e4m3_decode(0x7E) == 448.0f && c3_kvq_e4m3_decode(0xFE) == -448.0f,
          "the largest finite magnitude +-448");
    check(c3_kvq_e4m3_decode(0x01) == std::ldexp(1.0f, -9) && c3_kvq_e4m3_decode(0x07) == std::ldexp(7.0f, -9),
          "the subnormal grid m x 2^-9");
    check(c3_kvq_e4m3_decode(0x08) == std::ldexp(1.0f, -6), "the smallest normal 2^-6");
    return g_failures == 0;
}

static bool test_e4m3_encode_identity() {
    std::printf("c3_kv_quant_test: FP8 encode(decode(b)) == b over all 256 patterns\n");
    bool all = true;
    for (int b = 0; b < 256; ++b) {
        const uint8_t back = c3_kvq_e4m3_encode(c3_kvq_e4m3_decode(static_cast<uint8_t>(b)));
        if (back != static_cast<uint8_t>(b)) all = false;
    }
    check(all, "encode o decode is the identity (round-trip through exact decode)");
    return g_failures == 0;
}

static bool test_e4m3_encode_rne() {
    std::printf("c3_kv_quant_test: FP8 encode round-to-nearest-even + saturation (hand-pinned)\n");
    check(c3_kvq_e4m3_encode(0.0f) == 0x00 && c3_kvq_e4m3_encode(-0.0f) == 0x80, "+-0 encode (sign kept)");
    check(c3_kvq_e4m3_encode(std::ldexp(1.0f, -10)) == 0x00,
          "the 2^-10 half-step tie rounds to 0 (ties to even)");
    check(c3_kvq_e4m3_encode(std::nextafter(std::ldexp(1.0f, -10), 1.0f)) == 0x01,
          "just above the 2^-10 tie lands on the smallest subnormal");
    check(c3_kvq_e4m3_encode(std::ldexp(1.0f, -6)) == 0x08, "2^-6 encodes to the smallest normal");
    check(c3_kvq_e4m3_encode(448.0f) == 0x7E && c3_kvq_e4m3_encode(-448.0f) == 0xFE, "+-448 stay finite");
    check(c3_kvq_e4m3_encode(464.0f) == 0x7E, "the 464 midpoint (448/480) ties to the even 448");
    check(c3_kvq_e4m3_encode(465.0f) == 0x7E && c3_kvq_e4m3_encode(480.0f) == 0x7E,
          "above the tie and the 480 NaN-slot value saturate to 448 (never NaN)");
    check(c3_kvq_e4m3_encode(512.0f) == 0x7E && c3_kvq_e4m3_encode(1e30f) == 0x7E &&
              c3_kvq_e4m3_encode(-512.0f) == 0xFE,
          ">= 512 saturates to +-448");
    check(c3_kvq_e4m3_encode(std::nanf("")) == 0x7F && c3_kvq_e4m3_encode(-std::nanf("")) == 0xFF,
          "NaN encodes to the sign-kept 0x7F/0xFF slot");
    check(c3_kvq_e4m3_encode(3.0f) == 0x44, "3.0 -> 0x44 (e=8, m=4)");
    check(c3_kvq_e4m3_encode(1.0f) == 0x38, "1.0 -> 0x38 (e=7, m=0)");
    return g_failures == 0;
}

static bool test_e4m3_quality() {
    std::printf("c3_kv_quant_test: FP8 encode quality over 200k random floats\n");
    std::mt19937 rng(20261222);
    std::uniform_real_distribution<float> magnitude(std::ldexp(1.0f, -30), 1024.0f);
    std::uniform_real_distribution<float> sign01(0.0f, 1.0f);
    bool ok = true;
    for (int i = 0; i < 200000 && ok; ++i) {
        const float v = magnitude(rng) * (sign01(rng) < 0.5f ? -1.0f : 1.0f);
        const float d = c3_kvq_e4m3_decode(c3_kvq_e4m3_encode(v));
        const float err = std::fabs(v - d);
        const float av = std::fabs(v);
        if (av > 448.0f) {
            ok &= std::fabs(d) == 448.0f;  // beyond the top: saturates to +-448 (by design)
        } else if (av >= std::ldexp(1.0f, -6)) {
            ok &= err <= av / 16.0f;  // half a 3-bit-mantissa ulp
        } else {
            ok &= err <= std::ldexp(1.0f, -10);  // half the 2^-9 subnormal step
        }
        ok &= std::fabs(d) <= 448.0f;
    }
    check(ok, "every encode lands within half a grid step of its value, inside +-448");
    return g_failures == 0;
}

static bool test_rows() {
    std::printf("c3_kv_quant_test: the per-row encode/decode helpers\n");
    // The all-zero row: scale 1 (bits of 1.0), all codes 0.
    {
        std::vector<float> zero(128, 0.0f);
        std::vector<uint8_t> q(128, 0xAA);
        uint16_t sb = 0;
        c3_kvq_quant_row(C3KvDtype::Q8, zero.data(), 128, q.data(), &sb);
        check(sb == c3_kvq_scale_bits(1.0f) && q == std::vector<uint8_t>(128, 0),
              "the all-zero row: scale 1, zero codes");
    }
    // Random Gaussian rows: the extreme element pins the scale; every element within half a
    // code step; the round-trip cosine clears the acceptance line.
    std::mt19937 rng(77);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    bool q8_ok = true, fp8_ok = true, cos_q8 = true, cos_fp8 = true;
    for (int trial = 0; trial < 256; ++trial) {
        std::vector<float> row(128);
        for (float& x : row) x = gauss(rng) * (trial % 2 ? 0.01f : 8.0f);
        float mx = 0.0f;
        for (const float x : row) mx = std::fmax(mx, std::fabs(x));

        for (int which = 0; which < 2; ++which) {
            const C3KvDtype d = which == 0 ? C3KvDtype::Q8 : C3KvDtype::FP8;
            std::vector<uint8_t> q(128);
            uint16_t sb = 0;
            c3_kvq_quant_row(d, row.data(), 128, q.data(), &sb);
            // The scale bits decode to max/qmax (fp16-rounded).
            const float s = c3_kvq_scale_f32(sb);
            const float want = c3_kvq_row_scale_f(d, mx);
            const float rel = std::fabs(s - want) / want;
            bool& ok = which == 0 ? q8_ok : fp8_ok;
            ok &= rel <= 0.001f;  // one fp16 rounding step
            double dot = 0, na = 0, nb = 0;
            for (int i = 0; i < 128; ++i) {
                const float dec = c3_kvq_dequant_elem(d, q[i], sb);
                const float err = std::fabs(row[(size_t)i] - dec);
                if (which == 0) {
                    ok &= err <= mx / 254.0f + 1e-6f;  // half a code step
                    ok &= std::fabs(static_cast<int8_t>(q[i])) <= kC3KvQ8QMax;
                } else {
                    ok &= std::fabs(dec) <= 448.0f * s + 1e-9f;
                }
                dot += static_cast<double>(row[(size_t)i]) * dec;
                na += static_cast<double>(row[(size_t)i]) * row[(size_t)i];
                nb += static_cast<double>(dec) * dec;
            }
            const double cosine = dot / (std::sqrt(na) * std::sqrt(nb));
            (which == 0 ? cos_q8 : cos_fp8) &= cosine > (which == 0 ? 0.999 : 0.995);
            // The largest-magnitude element of a Q8 row pins a maximal code.
            if (which == 0) {
                int imax = 0;
                for (int i = 1; i < 128; ++i)
                    if (std::fabs(row[(size_t)i]) > std::fabs(row[(size_t)imax])) imax = i;
                ok &= std::fabs(static_cast<int>(static_cast<int8_t>(q[(size_t)imax]))) >= 126;
            }
        }
    }
    check(q8_ok, "q8 rows: the fp16-rounded scale matches max/127, codes in [-127, 127]");
    check(fp8_ok, "fp8 rows: the fp16-rounded scale matches max/448, values inside +-448 scale");
    check(cos_q8, "q8 round-trip cosine > 0.999 on 256 Gaussian rows");
    check(cos_fp8, "fp8 round-trip cosine > 0.995 on 256 Gaussian rows");
    return g_failures == 0;
}

int main() {
    std::printf("c3_kv_quant_test: the KV cache's quantized storage formats\n");
    bool ok = true;
    ok &= test_geometry();
    ok &= test_e4m3_decode();
    ok &= test_e4m3_encode_identity();
    ok &= test_e4m3_encode_rne();
    ok &= test_e4m3_quality();
    ok &= test_rows();
    if (g_failures == 0 && ok) {
        std::printf("c3_kv_quant_test: all checks passed\n");
        return 0;
    }
    std::printf("c3_kv_quant_test: %d check(s) FAILED\n", g_failures);
    return 1;
}
