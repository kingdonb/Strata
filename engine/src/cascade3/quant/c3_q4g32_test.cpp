// engine/src/cascade3/quant/c3_q4g32_test.cpp - standalone CPU test for the Cascade-3 Q4G32
// format and math (c3_q4g32.hpp). Needs no GPU, no model, no downloads:
//   g++ -O2 -std=c++20 -Wall -Wextra c3_q4g32_test.cpp -o c3_q4g32_test && ./c3_q4g32_test
// (the sibling CMakeLists.txt builds and registers the same binary as c3_q4g32_test).
//
// What it checks:
//   1. FP16 decode: all 65536 bit patterns against an independent ldexp oracle (exact
//      doubles), NaN patterns by isnan;
//   2. FP16 re-pack: pack(unpack(h)) == h for every pattern (the NaN path keeps payloads);
//   3. FP16 pack = round-to-nearest-even: for every adjacent finite half pair, the exact f32
//      midpoint (built in double, where it and its +-1-ulp float neighbours are exact) packs
//      to the even-sided pattern, the below-mid neighbour to the lower, the above-mid one to
//      the higher; plus a table of hand-pinned cases (zero, -zero, the 2^-25 zero boundary,
//      the 2^-14 subnormal edge, 2049's tie, the 65520 inf boundary, NaN payloads);
//   4. FP16 pack fuzz: 200k random finite f32 land within half a grid step of the decoded
//      pack, and everything from |v| >= 65520 overflows to +-inf;
//   5. Q4G32 rows: row_bytes over every real Cascade-3 projection width (from c3_config.hpp)
//      and 0 for widths the format does not apply to; the all-zero row packs to a zero scale
//      and zero nibbles; a hand-pinned row pins the byte layout (FP16 scale low byte first,
//      lo = even column, hi = odd column, two's-complement nibbles, -7 -> 0x9);
//   6. Q4G32 quality: random Gaussian rows dequant to cosine > 0.995 on every row (the
//      per-group scale of 32 samples is what buys the margin), every dequanted element sits
//      within half a quantization step of its weight, and the extreme element of a group
//      lands on q = +-7;
//   7. dot_row_fp32: bitwise equal to the f32 column-order fmaf reference over the dequanted
//      row (the documented CPU spec), and within 1e-4 relative of a double oracle;
//   8. the .c3q container: header + entry write/read round-trip with every dtype and a
//      127-byte name, and the strict rejects (bad magic, wrong version, wrong group size,
//      non-zero reserved, truncated table, unknown dtype, pad bytes set, a name without a
//      NUL, a data_bytes that disagrees with the dtype's footprint);
//   9. the AVX2 row-tiled GEMV (c3_q4g32_avx2.hpp): gemv_rows_cpu tracks dot_row_fp32
//      (1e-4 absolute on real-magnitude data, 1e-4 relative on std-normal data), the fused
//      squared-ReLU flag stores squ(raw) bitwise and tracks the scalar chain within the
//      composed bound, the edge rows (all-zero, all-negative, the reserved q = -8 nibble,
//      extreme FP16 scales) behave, the degenerate shapes write nothing, and a row's bits
//      never depend on which 4-row tile it sat in.
//  10. the opt-in scale search (c3_q4g32_search_pack_row, the --q4-search switch): the ratio
//      rounder matches clamp(std::round(x)) at every .5 border, one ulp around it, the clamp
//      edges and on a 400k random-bit sweep (and is roundf itself inside [-9, 9]); the
//      searched group is never worse than today's (the 8-lane measure, both sides) and its
//      bytes change only on a strict improvement, over random, outlier, constant, tie-for-
//      max, FP16-limit-tiny and zero groups; code -8 with positive and negative scales
//      dequants and dots to hand-worked values on the CPU row and the AVX2 dispatcher.
#include "c3_q4g32.hpp"
#include "c3_q4g32_avx2.hpp"

#include "../c3_config.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace strata::cascade3;
using namespace strata::cascade3::quant;

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void check_eq(long long got, long long want, const std::string& what) {
    ++checks;
    if (got != want) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s (got %lld, want %lld)\n", what.c_str(), got, want);
    }
}

void check_msg(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::string hex16(uint16_t b) {
    char buf[8];
    std::snprintf(buf, sizeof buf, "%04X", b);
    return std::string(buf);
}

// Deterministic pseudo-random values (splitmix64; no <random>, so every platform agrees).
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

// Standard normal via Box-Muller on two 53-bit uniforms in (0, 1).
float gaussian(SplitMix64& rng) {
    const double u1 = (static_cast<double>(rng.next() >> 11) + 0.5) / 9007199254740992.0;
    const double u2 = (static_cast<double>(rng.next() >> 11) + 0.5) / 9007199254740992.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(6.283185307179586476925286766559 * u2));
}

// ---- 1 + 2: FP16 decode / re-pack over every bit pattern ----

// The independent oracle: the exact value as a double, built from the format's definition
// (an integer significand scaled by ldexp - no bit assembly shared with c3_fp16_unpack).
double fp16_value_double(uint16_t h) {
    const unsigned s = (h >> 15) & 1u;
    const unsigned e = (h >> 10) & 0x1Fu;
    const unsigned m = h & 0x3FFu;
    double mag;
    if (e == 31u) {
        mag = (m == 0u) ? std::numeric_limits<double>::infinity()
                        : std::numeric_limits<double>::quiet_NaN();
    } else if (e == 0u) {
        mag = std::ldexp(static_cast<double>(m), -24);  // m * 2^-24
    } else {
        mag = std::ldexp(static_cast<double>(m + 1024), static_cast<int>(e) - 25);
    }
    return s ? -mag : mag;
}

void test_fp16_all_patterns() {
    for (uint32_t h = 0; h <= 0xFFFFu; ++h) {
        const uint16_t bits = static_cast<uint16_t>(h);
        const double oracle = fp16_value_double(bits);
        const float got = c3_fp16_unpack(bits);
        if (std::isnan(oracle)) {
            check_msg(std::isnan(got),
                      "unpack keeps a NaN a NaN (pattern " + std::to_string(h) + ")");
        } else {
            // half -> float is exact, so the exact double widening must compare equal
            check_msg(static_cast<double>(got) == oracle,
                      "unpack matches the ldexp oracle (pattern " + std::to_string(h) + ")");
        }
        // half -> float -> half is the identity, NaN payloads included
        const uint16_t back = c3_fp16_pack(got);
        check_msg(back == bits, "pack(unpack(h)) == h (pattern " + std::to_string(h) + ")");
    }
}

// ---- 3: FP16 pack is round-to-nearest-even, exhaustively at every grid boundary ----

void test_fp16_pack_cases() {
    struct Case {
        float v;
        uint16_t want;
        const char* what;
    };
    const Case cases[] = {
        {0.0f, 0x0000, "+0"},
        {-0.0f, 0x8000, "-0"},
        {1.0f, 0x3C00, "1.0"},
        {-2.0f, 0xC000, "-2.0"},
        {0.5f, 0x3800, "0.5"},
        {2049.0f, 0x6800, "2049 (tie -> even mantissa 0)"},
        {6.1035156e-05f, 0x0400, "2^-14 (smallest normal)"},
        {6.0971536e-05f, 0x03FF, "largest half subnormal"},
        {5.9604645e-08f, 0x0001, "2^-24 (smallest half subnormal)"},
        {2.9802322e-08f, 0x0000, "2^-25 (tie -> 0, the even side)"},
        {8.9406967e-08f, 0x0002, "3*2^-25 (tie -> 2^-23, the even side)"},
        {1.5258789e-05f, 0x0100, "2^-16 (half subnormal)"},
        {3.0517578e-05f, 0x0200, "2^-15 (half subnormal)"},
        {65504.0f, 0x7BFF, "65504 (largest finite)"},
        {-65504.0f, 0xFBFF, "-65504"},
        {65520.0f, 0x7C00, "65520 (the inf boundary, even side)"},
        {-65520.0f, 0xFC00, "-65520"},
        {65536.0f, 0x7C00, "65536 overflows"},
        {1e30f, 0x7C00, "1e30 overflows"},
        {-1e30f, 0xFC00, "-1e30 overflows"},
        {std::numeric_limits<float>::infinity(), 0x7C00, "+inf"},
        {-std::numeric_limits<float>::infinity(), 0xFC00, "-inf"},
        {std::numeric_limits<float>::quiet_NaN(), 0x7E00, "quiet NaN"},
    };
    for (const Case& c : cases) {
        const uint16_t got = c3_fp16_pack(c.v);
        check_msg(got == c.want, std::string("pack(") + c.what + ") == 0x" + hex16(c.want) +
                                     ", got 0x" + hex16(got));
    }
    // a NaN keeps its sign and top payload bits (so pack(unpack(h)) stays the identity);
    // a non-quiet NaN stays a NaN instead of collapsing to inf
    check_eq(c3_fp16_pack(c3_fp16_unpack(0x7C01)), 0x7C01, "payload NaN 0x7C01 round-trips");
    check_eq(c3_fp16_pack(c3_fp16_unpack(0x7FFF)), 0x7FFF, "payload NaN 0x7FFF round-trips");
    check_eq(c3_fp16_pack(c3_fp16_unpack(0xFE01)), 0xFE01, "negative payload NaN round-trips");
    check_msg(
        std::isnan(c3_fp16_unpack(c3_fp16_pack(std::numeric_limits<float>::signaling_NaN()))),
        "a non-quiet f32 NaN packs to a NaN");
}

void test_fp16_pack_rne_midpoints() {
    // For every adjacent pair of finite half patterns (both signs; the top pair borders inf
    // and is pinned by the case table above): the f32 exactly halfway between them is exact
    // in double, representable in float, and packs to the even-sided pattern; one float ulp
    // below it packs to the lower pattern, one above to the higher.
    for (uint32_t side = 0; side < 2; ++side) {
        const uint32_t base = side == 0 ? 0x0000u : 0x8000u;
        const uint32_t top = side == 0 ? 0x7BFFu : 0xFBFFu;  // the pair above borders inf
        for (uint32_t h = base; h < top; ++h) {
            const uint16_t lo = static_cast<uint16_t>(h);
            const uint16_t hi = static_cast<uint16_t>(h + 1);
            const double dlo = fp16_value_double(lo);
            const double dhi = fp16_value_double(hi);
            const double mid = (dlo + dhi) * 0.5;  // exact in double (dyadic, 53 bits)
            const float fm = static_cast<float>(mid);
            check_msg(static_cast<double>(fm) == mid,
                      "the midpoint of the pair is an exact float (pattern " +
                          std::to_string(h) + ")");
            const uint16_t want_even = (h & 1u) == 0u ? lo : hi;  // bit 0 = the mantissa LSB
            check_eq(c3_fp16_pack(fm), want_even,
                     "the midpoint packs to the even side (pattern " + std::to_string(h) + ")");
            check_eq(c3_fp16_pack(std::nextafter(fm, static_cast<float>(dlo))), lo,
                     "below the midpoint packs low (pattern " + std::to_string(h) + ")");
            check_eq(c3_fp16_pack(std::nextafter(fm, static_cast<float>(dhi))), hi,
                     "above the midpoint packs high (pattern " + std::to_string(h) + ")");
        }
    }
    // the top pair, both signs: just under the boundary stays finite, at it overflows
    check_eq(c3_fp16_pack(std::nextafter(65520.0f, 0.0f)), 0x7BFF, "just under the inf boundary");
    check_eq(c3_fp16_pack(std::nextafter(-65520.0f, 0.0f)), 0xFBFF, "just under -inf boundary");
}

// ---- 4: FP16 pack fuzz ----

void test_fp16_pack_fuzz() {
    SplitMix64 rng(0xC3C4D1A5ECB0FFEEull);
    for (int i = 0; i < 200000; ++i) {
        // any 32-bit pattern; the finite ones take the distance property, the large ones the
        // overflow rule
        uint32_t bits = static_cast<uint32_t>(rng.next());
        float v;
        std::memcpy(&v, &bits, sizeof v);
        if (!std::isfinite(v)) continue;
        if (std::fabs(v) >= 65520.0f) {
            const uint16_t h = c3_fp16_pack(v);
            check_msg(h == ((bits & 0x80000000u) != 0 ? 0xFC00u : 0x7C00u),
                      "a large finite overflows to inf (iteration " + std::to_string(i) + ")");
            continue;
        }
        const uint16_t h = c3_fp16_pack(v);
        const double w = static_cast<double>(c3_fp16_unpack(h));
        const unsigned field = (h >> 10) & 0x1Fu;
        const double step = field == 0u ? 6.103515625e-05  // 2^-24, the subnormal grid
                                        : std::ldexp(1.0, static_cast<int>(field) - 25);
        // RNE guarantees the packed value is a nearest grid point: within half a step
        check_msg(std::fabs(w - static_cast<double>(v)) <= step * 0.5,
                  "the pack sits within half a grid step (iteration " + std::to_string(i) + ")");
    }
}

// ---- 5: rows ----

void test_row_bytes() {
    C3Config cfg;
    std::string err;
    check(make_default_c3_config(cfg, err), "the default Cascade-3 config parses");
    // every real projection width divides by 32 (this is why G = 32 works at all)
    const int widths[] = {cfg.hidden_size,
                          cfg.moe_intermediate,
                          cfg.shared_expert_intermediate,
                          cfg.mamba_d_inner(),
                          cfg.mamba_conv_dim(),
                          cfg.mamba_in_proj_rows(),
                          cfg.vocab_size,
                          32};
    const long long want[] = {1512, 1044, 2088, 2304, 3456, 5796, 73728, 18};
    for (int i = 0; i < 8; ++i) {
        check_eq(static_cast<long long>(c3_q4g32_row_bytes(widths[i])), want[i],
                 "row_bytes over a real Cascade-3 width");
        check(c3_q4g32_cols_ok(widths[i]), "a real Cascade-3 width satisfies the group format");
        check_eq(widths[i] % 32, 0, "a real Cascade-3 width divides by 32");
    }
    check_eq(c3_q4g32_row_bytes(30), 0, "row_bytes is 0 for a non-multiple of 32");
    check_eq(c3_q4g32_row_bytes(0), 0, "row_bytes is 0 for 0");
    check_eq(c3_q4g32_row_bytes(-64), 0, "row_bytes is 0 for a negative width");
    check(!c3_q4g32_cols_ok(33), "33 does not satisfy the group format");
}

void test_zero_row() {
    float w[64] = {};
    uint8_t packed[2 * 18] = {};
    c3_q4g32_pack_row(w, 64, packed);
    check_eq(packed[0], 0, "a zero row's first scale byte is 0");
    check_eq(packed[1], 0, "a zero row's second scale byte is 0");
    int nonzero = 0;
    for (size_t i = 2; i < sizeof packed; ++i) nonzero += packed[i] != 0;
    check_eq(nonzero, 0, "a zero row packs to zero nibbles");
    float d[64] = {};
    c3_q4g32_dequant_row(packed, 64, d);
    int nonzero_d = 0;
    for (int i = 0; i < 64; ++i) nonzero_d += d[i] != 0.0f;
    check_eq(nonzero_d, 0, "a zero row dequants to zeros");
    const float x[64] = {};
    check(c3_q4g32_dot_row_fp32(packed, x, 64) == 0.0f, "a zero row's dot is 0");
}

void test_hand_pinned_layout() {
    // cols = 32, one group: scale = 3.5 / 7 = 0.5 (FP16 0x3800, exact), the extremes land on
    // q = +-7 and a half-step element on q = -1.  This pins: the scale's low byte first, the
    // lo = even column / hi = odd column nibble order, and the two's-complement encoding.
    float w[32] = {};
    w[0] = 3.5f;   // q = +7 -> lo nibble 0x7
    w[1] = -0.5f;  // q = -1 -> hi nibble 0xF
    w[2] = -3.5f;  // q = -7 -> lo nibble 0x9
    w[3] = 3.5f;   // q = +7 -> hi nibble 0x7
    uint8_t packed[18] = {};
    c3_q4g32_pack_row(w, 32, packed);
    check_eq(packed[0], 0x00, "the scale's low byte comes first (0.5 = 0x3800)");
    check_eq(packed[1], 0x38, "the scale's high byte comes second");
    check_eq(packed[2], 0xF7, "byte 0 = lo(0x7: col 0) | hi(0xF: col 1) << 4");
    check_eq(packed[3], 0x79, "byte 1 = lo(0x9: col 2, -7) | hi(0x7: col 3) << 4");
    int nonzero = 0;
    for (int k = 4; k < 18; ++k) nonzero += packed[k] != 0;
    check_eq(nonzero, 0, "the untouched columns pack to zero nibbles");
    float d[32] = {};
    c3_q4g32_dequant_row(packed, 32, d);
    check(d[0] == 3.5f && d[1] == -0.5f && d[2] == -3.5f && d[3] == 3.5f,
          "the extremes dequant exactly (7 * 0.5 and -1 * 0.5 are exact)");
    int nonzero_d = 0;
    for (int i = 4; i < 32; ++i) nonzero_d += d[i] != 0.0f;
    check_eq(nonzero_d, 0, "the untouched columns dequant to 0");
    float x[32] = {};
    for (int i = 0; i < 32; ++i) x[i] = 1.0f;
    check(c3_q4g32_dot_row_fp32(packed, x, 32) == 3.0f,
          "the pinned row dots to (7 - 1 - 7 + 7) * 0.5 = 3 against all-ones x");
    x[0] = 2.0f;
    check(c3_q4g32_dot_row_fp32(packed, x, 32) == 6.5f,
          "the dot tracks column 0 exactly (14 - 0.5 - 3.5 + 3.5 = 6.5)");
}

void test_extremes() {
    // the group's extreme element must quantize to q = +-7 (scale = max_abs / 7 pins it);
    // the dequant lands within one FP16 scale's relative error of the weight
    SplitMix64 rng(0xC3CE1E57ull);
    for (int row = 0; row < 32; ++row) {
        float w[2688];
        for (int i = 0; i < 2688; ++i) w[i] = gaussian(rng) * 0.01f;  // small background weights
        w[1000] = 0.7f;
        w[2000] = -0.7f;
        uint8_t packed[84 * 18];
        c3_q4g32_pack_row(w, 2688, packed);
        // group 31 (columns 992..1023) holds w[1000] = 0.7: local column 8 -> byte 2 + 4,
        // lo nibble = +7
        const uint8_t b1000 = packed[31 * 18 + 2 + (8 >> 1)];
        check_eq(b1000 & 0xFu, 7u, "the group's positive extreme quantizes to q = +7");
        // group 62 (columns 1984..2015) holds w[2000] = -0.7: local column 16 -> byte 2 + 8,
        // lo nibble = -7 -> 0x9
        const uint8_t b2000 = packed[62 * 18 + 2 + (16 >> 1)];
        check_eq(b2000 & 0xFu, 9u, "the group's negative extreme quantizes to q = -7 (0x9)");
        const float s1000 = c3_fp16_unpack(
            static_cast<uint16_t>(packed[31 * 18] | (packed[31 * 18 + 1] << 8)));
        check_msg(std::fabs(static_cast<double>(s1000) - 0.1) <= 0.001 * 0.1,
                  "the scale sits at max_abs / 7 (0.7 / 7 = 0.1)");
        float d[2688];
        c3_q4g32_dequant_row(packed, 2688, d);
        check_msg(std::fabs(static_cast<double>(d[1000]) - 0.7) <= 0.01 * 0.7,
                  "the extreme dequants to within one FP16 scale of its weight");
        check_msg(std::fabs(static_cast<double>(d[2000]) + 0.7) <= 0.01 * 0.7,
                  "the negative extreme dequants to within one FP16 scale of its weight");
    }
}

// ---- 6: quality ----

void test_gaussian_cos() {
    struct Width {
        int cols;
        int rows;
        uint64_t seed;
    };
    const Width widths[] = {
        {2688, 24, 0xC3A5526880000000ull},
        {1856, 8, 0xC3A5518560000000ull},
        {10304, 4, 0xC3A551030400ull},
    };
    for (const Width& wd : widths) {
        const size_t rb = c3_q4g32_row_bytes(wd.cols);
        std::vector<uint8_t> packed(rb);
        std::vector<float> d(static_cast<size_t>(wd.cols));
        for (int r = 0; r < wd.rows; ++r) {
            SplitMix64 rng(wd.seed + static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ull);
            std::vector<float> w(static_cast<size_t>(wd.cols));
            for (int i = 0; i < wd.cols; ++i) w[static_cast<size_t>(i)] = gaussian(rng);
            c3_q4g32_pack_row(w.data(), wd.cols, packed.data());
            c3_q4g32_dequant_row(packed.data(), wd.cols, d.data());
            double ww = 0.0, dd = 0.0, wdd = 0.0;
            for (int i = 0; i < wd.cols; ++i) {
                ww += static_cast<double>(w[static_cast<size_t>(i)]) *
                      static_cast<double>(w[static_cast<size_t>(i)]);
                dd += static_cast<double>(d[static_cast<size_t>(i)]) *
                      static_cast<double>(d[static_cast<size_t>(i)]);
                wdd += static_cast<double>(w[static_cast<size_t>(i)]) *
                       static_cast<double>(d[static_cast<size_t>(i)]);
            }
            const double cos = wdd / (std::sqrt(ww) * std::sqrt(dd));
            check_msg(cos > 0.995,
                      "Gaussian row cosine > 0.995 (cols " + std::to_string(wd.cols) + ", row " +
                          std::to_string(r) + ": " + std::to_string(cos) + ")");
            // every dequanted element sits within half a quantization step of its weight
            const int gmax = c3_q4g32_group_count(wd.cols);
            for (int g = 0; g < gmax; ++g) {
                const uint8_t* grp = packed.data() + static_cast<size_t>(g) * 18;
                const float s =
                    c3_fp16_unpack(static_cast<uint16_t>(grp[0] | (grp[1] << 8)));
                for (int k = 0; k < 32; ++k) {
                    const size_t c = static_cast<size_t>(g) * 32 + static_cast<size_t>(k);
                    check_msg(std::fabs(static_cast<double>(d[c] - w[c])) <= 0.51 * s,
                              "the dequant sits within half a step (cols " +
                                  std::to_string(wd.cols) + ", row " + std::to_string(r) +
                                  ", col " + std::to_string(g * 32 + k) + ")");
                }
            }
        }
    }
}

// ---- 7: dot parity ----

float dot_reference_f32(const float* d, const float* x, int cols) {
    float acc = 0.0f;
    for (int c = 0; c < cols; ++c) acc = std::fmaf(d[c], x[c], acc);
    return acc;
}

void test_dot_parity() {
    SplitMix64 rng(0xC3075EEDull);
    const int cols = 2688;
    std::vector<uint8_t> packed(c3_q4g32_row_bytes(cols));
    std::vector<float> d(static_cast<size_t>(cols)), x(static_cast<size_t>(cols));
    for (int row = 0; row < 16; ++row) {
        std::vector<float> w(static_cast<size_t>(cols));
        for (int i = 0; i < cols; ++i) {
            w[static_cast<size_t>(i)] = gaussian(rng);
            x[static_cast<size_t>(i)] = gaussian(rng);
        }
        c3_q4g32_pack_row(w.data(), cols, packed.data());
        c3_q4g32_dequant_row(packed.data(), cols, d.data());
        const float got = c3_q4g32_dot_row_fp32(packed.data(), x.data(), cols);
        const float ref = dot_reference_f32(d.data(), x.data(), cols);
        check_msg(got == ref, "dot_row_fp32 is bitwise the f32 column-order reference (row " +
                                  std::to_string(row) + ")");
        double dbl = 0.0;
        for (int c = 0; c < cols; ++c)
            dbl += static_cast<double>(d[static_cast<size_t>(c)]) *
                   static_cast<double>(x[static_cast<size_t>(c)]);
        const double rel =
            dbl != 0.0 ? std::fabs(static_cast<double>(got) - dbl) / std::fabs(dbl) : 0.0;
        check_msg(rel < 1e-4, "dot_row_fp32 tracks the double oracle (row " +
                                  std::to_string(row) + ", rel " + std::to_string(rel) + ")");
    }
    // the documented degenerate shapes return 0 rather than reading
    check(c3_q4g32_dot_row_fp32(nullptr, x.data(), cols) == 0.0f, "a null packed row dots to 0");
    check(c3_q4g32_dot_row_fp32(packed.data(), nullptr, cols) == 0.0f, "a null x dots to 0");
    check(c3_q4g32_dot_row_fp32(packed.data(), x.data(), 33) == 0.0f,
          "a cols the format does not apply to dots to 0");
}

// ---- 7b: the AVX2 row-tiled GEMV (c3_q4g32_avx2.hpp) ----
//
// c3_q4g32_gemv_rows_cpu() is the dispatcher the CPU MoE pool calls: on an AVX2 host it
// runs the target-attributed kernel, everywhere else (ARM64, older x86_64, MSVC) the
// scalar fallback - so every check here runs on any host, through whichever path the
// machine has.  The kernel folds each group's scale after a lane-summed 32-element
// partial dot, a different FP32 addition order than dot_row_fp32's serial chain, so the
// raw-dot parity is a 1e-4 absolute bound on real-magnitude data (the normed activations
// and Q4G32 weights a serving step sees) and a 1e-4 relative bound on std-normal data;
// the fused squared-ReLU flag is bitwise squ(raw) of the same kernel (it applies at the
// same store point with the same rounding) and tracks the scalar chain within the bound
// that magnification gives (|a^2 - b^2| <= |a - b| * (|a| + |b|)).

void test_avx2_gemv_parity() {
    // Realistic serving magnitudes: normed activations ~N(0, 0.05), weights ~N(0, 0.02).
    struct Case {
        int cols;
        int rows;
    };
    const Case cases[] = {{2688, 1856}, {1856, 2688}, {2688, 1}, {2688, 3},
                          {2688, 5},    {2688, 7},    {1856, 2},  {1856, 6},
                          {64, 1},      {64, 3},      {64, 5},    {64, 7},
                          {32, 4}};
    SplitMix64 rng(0x5EEDC3A7ull);
    for (const Case& cs : cases) {
        const int cols = cs.cols;
        const int rows = cs.rows;
        const size_t rb = c3_q4g32_row_bytes(cols);
        std::vector<uint8_t> packed(static_cast<size_t>(rows) * rb, 0);
        std::vector<float> w(static_cast<size_t>(cols));
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < cols; ++i) w[static_cast<size_t>(i)] = 0.02f * gaussian(rng);
            c3_q4g32_pack_row(w.data(), cols, packed.data() + static_cast<size_t>(r) * rb);
        }
        std::vector<float> x(static_cast<size_t>(cols));
        for (int i = 0; i < cols; ++i) x[static_cast<size_t>(i)] = 0.05f * gaussian(rng);
        std::vector<float> raw(static_cast<size_t>(rows), -999.0f);
        std::vector<float> squ(static_cast<size_t>(rows), -999.0f);
        c3_q4g32_gemv_rows_cpu(packed.data(), x.data(), cols, rows, raw.data(), false);
        c3_q4g32_gemv_rows_cpu(packed.data(), x.data(), cols, rows, squ.data(), true);
        float worst_raw = 0.0f;
        float worst_squ_slack = -1e30f;  // <= 0 keeps the composed bound
        int squ_bit_bad = 0;
        for (int r = 0; r < rows; ++r) {
            const size_t ri = static_cast<size_t>(r);
            const float v =
                c3_q4g32_dot_row_fp32(packed.data() + ri * rb, x.data(), cols);
            worst_raw = std::max(worst_raw, std::fabs(raw[ri] - v));
            const float want = raw[ri] > 0.0f ? raw[ri] * raw[ri] : 0.0f;
            if (std::memcmp(&squ[ri], &want, sizeof(float)) != 0) ++squ_bit_bad;
            const float want_squ = v > 0.0f ? v * v : 0.0f;
            const float bound = 1e-4f * (std::fabs(raw[ri]) + std::fabs(v)) + 1e-6f;
            worst_squ_slack = std::max(worst_squ_slack, std::fabs(squ[ri] - want_squ) - bound);
        }
        const std::string tag = " (cols " + std::to_string(cols) + ", rows " +
                                std::to_string(rows) + ")";
        check_msg(worst_raw < 1e-4f,
                  "gemv_rows tracks dot_row_fp32" + tag + " (max_abs_diff " +
                  std::to_string(worst_raw) + ")");
        check_msg(squ_bit_bad == 0, "the fused squ_relu flag stores squ(raw) bitwise" + tag);
        check_msg(worst_squ_slack <= 0.0f,
                  "the fused squ_relu tracks the scalar chain within the composed bound" + tag);
    }

    // std-normal data (the file's other tests' magnitude): parity in the relative form.
    {
        const int cols = 2688;
        const int rows = 4;
        const size_t rb = c3_q4g32_row_bytes(cols);
        std::vector<uint8_t> packed(static_cast<size_t>(rows) * rb, 0);
        std::vector<float> w(static_cast<size_t>(cols));
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < cols; ++i) w[static_cast<size_t>(i)] = gaussian(rng);
            c3_q4g32_pack_row(w.data(), cols, packed.data() + static_cast<size_t>(r) * rb);
        }
        std::vector<float> x(static_cast<size_t>(cols));
        for (int i = 0; i < cols; ++i) x[static_cast<size_t>(i)] = gaussian(rng);
        for (int r = 0; r < rows; ++r) {
            const size_t ri = static_cast<size_t>(r);
            float raw = 0.0f;
            c3_q4g32_gemv_rows_cpu(packed.data() + ri * rb, x.data(), cols, 1, &raw, false);
            const float v = c3_q4g32_dot_row_fp32(packed.data() + ri * rb, x.data(), cols);
            const float bound = 1e-4f * std::max(1.0f, std::fabs(v));
            check_msg(std::fabs(raw - v) < bound,
                      "gemv_rows tracks dot_row_fp32 on std-normal data (row " +
                      std::to_string(r) + ")");
        }
    }

    // Edge rows.
    {
        // An all-zero row (scale 0, nibbles 0): exact 0 raw and squ.
        std::vector<uint8_t> packed(2 * c3_q4g32_row_bytes(64), 0);
        std::vector<float> x(64, 1.0f);
        std::vector<float> out(2, -1.0f);
        c3_q4g32_gemv_rows_cpu(packed.data(), x.data(), 64, 2, out.data(), true);
        check(out[0] == 0.0f && out[1] == 0.0f, "an all-zero row dots (and squ's) to exact 0");
    }
    {
        // Every nibble -7 against positive x: the raw dot is negative, squ stores exact 0.
        std::vector<uint8_t> packed(c3_q4g32_row_bytes(32), 0);
        uint8_t* g = packed.data();
        g[0] = 0x00;
        g[1] = 0x3C;  // scale 1.0
        for (int k = 0; k < 16; ++k) g[2 + k] = 0x99;
        std::vector<float> x(32, 0.5f);
        std::vector<float> out(1, -1.0f);
        c3_q4g32_gemv_rows_cpu(packed.data(), x.data(), 32, 1, out.data(), true);
        check(out[0] == 0.0f, "an all-negative dot squ's to exact 0");
        c3_q4g32_gemv_rows_cpu(packed.data(), x.data(), 32, 1, out.data(), false);
        check(out[0] == c3_q4g32_dot_row_fp32(packed.data(), x.data(), 32),
              "the raw negative dot matches the scalar spec");
    }
    {
        // The reserved nibble 0 (q = -8, a pack the quantizer never writes) and the
        // extreme FP16 scales: parity in the relative form, squ bitwise squ(raw).
        const uint16_t scales[2] = {0x7BFF /* 65504, the biggest finite half */,
                                    0x0001 /* the smallest subnormal */};
        for (int sc = 0; sc < 2; ++sc) {
            std::vector<uint8_t> packed(c3_q4g32_row_bytes(32), 0);
            uint8_t* g = packed.data();
            g[0] = static_cast<uint8_t>(scales[sc] & 0xFFu);
            g[1] = static_cast<uint8_t>(scales[sc] >> 8);
            for (int k = 0; k < 16; ++k) g[2 + k] = 0x00;
            std::vector<float> x(32, 1.0f);
            float raw = 0.0f;
            float squv = 0.0f;
            c3_q4g32_gemv_rows_cpu(packed.data(), x.data(), 32, 1, &raw, false);
            c3_q4g32_gemv_rows_cpu(packed.data(), x.data(), 32, 1, &squv, true);
            const float v = c3_q4g32_dot_row_fp32(packed.data(), x.data(), 32);
            const double denom = std::fabs(static_cast<double>(v));
            const double rel = denom > 0.0
                                   ? std::fabs(static_cast<double>(raw) - static_cast<double>(v)) /
                                         denom
                                   : 0.0;
            check_msg(rel < 1e-4,
                      "the reserved nibble 0 (q = -8) dots the same in both paths at FP16 "
                      "scale bits " + hex16(scales[sc]));
            const float want = raw > 0.0f ? raw * raw : 0.0f;
            check_msg(std::memcmp(&squv, &want, sizeof(float)) == 0,
                      "extreme-scale squ stays bitwise squ(raw) at FP16 scale bits " +
                      hex16(scales[sc]));
        }
    }
    {
        // The degenerate shapes write nothing.
        std::vector<uint8_t> packed(c3_q4g32_row_bytes(64), 0);
        std::vector<float> x(64, 1.0f);
        float out[2] = {-1.0f, -2.0f};
        c3_q4g32_gemv_rows_cpu(packed.data(), x.data(), 64, 0, out, false);
        check(out[0] == -1.0f && out[1] == -2.0f, "n_rows == 0 writes nothing");
        c3_q4g32_gemv_rows_cpu(nullptr, x.data(), 64, 2, out, false);
        check(out[0] == -1.0f, "a null packed pointer writes nothing");
        c3_q4g32_gemv_rows_cpu(packed.data(), nullptr, 64, 2, out, false);
        check(out[0] == -1.0f, "a null x writes nothing");
        c3_q4g32_gemv_rows_cpu(packed.data(), x.data(), 33, 2, out, false);
        check(out[0] == -1.0f, "a cols the format does not apply to writes nothing");
    }
    {
        // A row's bits never depend on the tile it sat in: 9 rows (two full tiles plus a
        // one-lane tail) batched give the same bits as 9 solo calls, squ flag on and off.
        // This is the property the CPU MoE pool's cross-thread determinism stands on.
        const int cols = 1856;
        const int rows = 9;
        const size_t rb = c3_q4g32_row_bytes(cols);
        std::vector<uint8_t> packed(static_cast<size_t>(rows) * rb, 0);
        std::vector<float> w(static_cast<size_t>(cols));
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < cols; ++i) w[static_cast<size_t>(i)] = 0.02f * gaussian(rng);
            c3_q4g32_pack_row(w.data(), cols, packed.data() + static_cast<size_t>(r) * rb);
        }
        std::vector<float> x(static_cast<size_t>(cols));
        for (int i = 0; i < cols; ++i) x[static_cast<size_t>(i)] = 0.05f * gaussian(rng);
        std::vector<float> batch(static_cast<size_t>(rows), 0.0f);
        std::vector<float> solo(static_cast<size_t>(rows), 0.0f);
        for (int mode = 0; mode < 2; ++mode) {
            c3_q4g32_gemv_rows_cpu(packed.data(), x.data(), cols, rows, batch.data(), mode != 0);
            for (int r = 0; r < rows; ++r)
                c3_q4g32_gemv_rows_cpu(packed.data() + static_cast<size_t>(r) * rb, x.data(),
                                       cols, 1, &solo[static_cast<size_t>(r)], mode != 0);
            check_msg(std::memcmp(batch.data(), solo.data(),
                                  static_cast<size_t>(rows) * sizeof(float)) == 0,
                      "a row's bits do not depend on the tile it sat in (squ flag " +
                      std::to_string(mode) + ")");
        }
    }
}

// ---- 8: the container ----

void test_container_roundtrip() {
    std::vector<uint8_t> bytes;
    std::string err;

    c3_q4g32_pack_header_append(bytes, 3);
    check_eq(static_cast<long long>(bytes.size()), 24, "the header appends 24 bytes");

    C3Q4PackEntry e0;
    e0.name = "backbone.layers.51.mixer.experts.127.down_proj.weight";
    e0.rows = 2;
    e0.cols = 64;
    e0.data_offset = 1000;
    e0.dtype = kC3Q4DtypeQ4G32;
    e0.data_bytes = c3_q4g32_entry_data_bytes(kC3Q4DtypeQ4G32, 2, 64);
    check_eq(static_cast<long long>(e0.data_bytes), 72,
             "a Q4G32 entry's footprint is rows * row_bytes");

    C3Q4PackEntry e1;
    e1.name.assign(127, 'x');  // the longest name the field holds
    e1.rows = 3;
    e1.cols = 32;
    e1.data_offset = 4096;
    e1.data_bytes = c3_q4g32_entry_data_bytes(kC3Q4DtypeFP32, 3, 32);
    check_eq(static_cast<long long>(e1.data_bytes), 384,
             "an FP32 entry's footprint is rows * cols * 4");

    C3Q4PackEntry e2;
    e2.name = "lm_head.weight";
    e2.rows = 1;
    e2.cols = 32;
    e2.data_offset = 8192;
    e2.dtype = kC3Q4DtypeBF16;
    e2.data_bytes = c3_q4g32_entry_data_bytes(kC3Q4DtypeBF16, 1, 32);
    check_eq(static_cast<long long>(e2.data_bytes), 64,
             "a BF16 entry's footprint is rows * cols * 2");

    check(c3_q4g32_pack_entry_append(bytes, e0, err), "entry 0 appends");
    check(c3_q4g32_pack_entry_append(bytes, e1, err), "entry 1 appends");
    check(c3_q4g32_pack_entry_append(bytes, e2, err), "entry 2 appends");
    check_eq(static_cast<long long>(bytes.size()), 24 + 3 * 160,
             "three entries make a 504-byte header + table");

    C3Q4PackHeader h;
    check(c3_q4g32_pack_header_parse(bytes.data(), bytes.size(), h, err), "the header parses");
    check_eq(h.version, 1, "the parsed version is 1");
    check_eq(h.n_tensors, 3, "the parsed tensor count is 3");
    check_eq(h.group_size, 32, "the parsed group size is 32");
    check_eq(std::memcmp(bytes.data(), "C3Q4", 4), 0, "the magic bytes are 'C3Q4'");

    const C3Q4PackEntry* want[3] = {&e0, &e1, &e2};
    for (size_t i = 0; i < 3; ++i) {
        C3Q4PackEntry p;
        check_msg(c3_q4g32_pack_entry_parse(bytes.data(), bytes.size(), i, p, err),
                  "entry " + std::to_string(i) + " parses");
        check_msg(p.name == want[i]->name,
                  "entry " + std::to_string(i) + "'s name round-trips");
        check_eq(p.rows, want[i]->rows, "entry rows round-trip");
        check_eq(p.cols, want[i]->cols, "entry cols round-trip");
        check_eq(static_cast<long long>(p.data_offset),
                 static_cast<long long>(want[i]->data_offset), "entry data_offset round-trips");
        check_eq(static_cast<long long>(p.data_bytes),
                 static_cast<long long>(want[i]->data_bytes), "entry data_bytes round-trips");
        check_eq(p.dtype, want[i]->dtype, "entry dtype round-trips");
    }
}

void test_container_rejects() {
    std::string err;
    std::vector<uint8_t> good;
    c3_q4g32_pack_header_append(good, 1);
    C3Q4PackEntry e;
    e.name = "t";
    e.rows = 1;
    e.cols = 32;
    e.data_offset = 184;
    e.data_bytes = 18;
    e.dtype = kC3Q4DtypeQ4G32;
    check(c3_q4g32_pack_entry_append(good, e, err), "the good entry appends");

    // header rejects
    {
        std::vector<uint8_t> b = good;
        b[0] = 'X';
        C3Q4PackHeader h;
        check(!c3_q4g32_pack_header_parse(b.data(), b.size(), h, err), "a bad magic fails");
        check(err.find("magic") != std::string::npos, "the bad magic says so");
    }
    {
        std::vector<uint8_t> b = good;
        b[4] = 2;  // version
        C3Q4PackHeader h;
        check(!c3_q4g32_pack_header_parse(b.data(), b.size(), h, err), "version 2 fails");
    }
    {
        std::vector<uint8_t> b = good;
        b[12] = 64;  // group_size
        C3Q4PackHeader h;
        check(!c3_q4g32_pack_header_parse(b.data(), b.size(), h, err), "group_size 64 fails");
    }
    {
        std::vector<uint8_t> b = good;
        b[16] = 1;  // reserved
        C3Q4PackHeader h;
        check(!c3_q4g32_pack_header_parse(b.data(), b.size(), h, err),
              "a non-zero reserved fails");
    }
    {
        C3Q4PackHeader h;
        check(!c3_q4g32_pack_header_parse(good.data(), 23, h, err),
              "a truncated header fails");
    }
    // entry rejects
    {
        C3Q4PackEntry p;
        check(!c3_q4g32_pack_entry_parse(good.data(), good.size(), 1, p, err),
              "an out-of-range entry index fails");
    }
    {
        std::vector<uint8_t> b = good;
        b[24 + 152] = 3;  // dtype
        C3Q4PackEntry p;
        check(!c3_q4g32_pack_entry_parse(b.data(), b.size(), 0, p, err), "dtype 3 fails");
    }
    {
        std::vector<uint8_t> b = good;
        for (size_t i = 0; i < 128; ++i) b[24 + i] = 'z';  // no NUL anywhere in the name field
        C3Q4PackEntry p;
        check(!c3_q4g32_pack_entry_parse(b.data(), b.size(), 0, p, err),
              "a name without a NUL fails");
    }
    {
        std::vector<uint8_t> b = good;
        b[24 + 153] = 1;  // pad
        C3Q4PackEntry p;
        check(!c3_q4g32_pack_entry_parse(b.data(), b.size(), 0, p, err), "set pad bytes fail");
    }
    {
        std::vector<uint8_t> b = good;
        b[24 + 144] = 19;  // data_bytes low byte: 19 != 18
        C3Q4PackEntry p;
        check(!c3_q4g32_pack_entry_parse(b.data(), b.size(), 0, p, err),
              "a data_bytes that disagrees with the footprint fails");
    }
    // A footprint that does not fit 64 bits is refused, not wrapped into a match: 2^31 rows of
    // 2^31 FP32 columns are 2^64 bytes, which wraps to the 0 the entry claims; 2^32-1 squared
    // BF16 elements wrap to a count that is not 0, and the entry can claim that just as well.
    {
        std::vector<uint8_t> b = good;
        uint8_t* p = b.data() + 24;
        detail::store_u32_le(p + 128, 0x80000000u);  // rows
        detail::store_u32_le(p + 132, 0x80000000u);  // cols
        detail::store_u64_le(p + 144, 0);            // data_bytes
        p[152] = kC3Q4DtypeFP32;
        C3Q4PackEntry q;
        check(!c3_q4g32_pack_entry_parse(b.data(), b.size(), 0, q, err),
              "an FP32 footprint that wraps to 0 bytes fails");
        check(err.find("overflow") != std::string::npos, "the wrapped footprint says so");
        detail::store_u32_le(p + 128, 0xFFFFFFFFu);
        detail::store_u32_le(p + 132, 0xFFFFFFFFu);
        detail::store_u64_le(p + 144, 0xFFFFFFFC00000002ull);  // (2^32-1)^2 * 2 mod 2^64
        p[152] = kC3Q4DtypeBF16;
        check(!c3_q4g32_pack_entry_parse(b.data(), b.size(), 0, q, err),
              "a BF16 footprint that wraps to a non-zero count fails");
        check(err.find("overflow") != std::string::npos, "and says so too");
        // The largest shape the two 32-bit fields can name in Q4G32 still fits: about 2^63.2
        // bytes.  It parses (a reader's bounds check against its file is what refuses it).
        detail::store_u32_le(p + 132, 0xFFFFFFE0u);
        detail::store_u64_le(p + 144, c3_q4g32_entry_data_bytes(kC3Q4DtypeQ4G32, 0xFFFFFFFFu,
                                                                0xFFFFFFE0u));
        p[152] = kC3Q4DtypeQ4G32;
        check(c3_q4g32_pack_entry_parse(b.data(), b.size(), 0, q, err),
              "the largest Q4G32 shape, which does not wrap, still parses");
    }
    // writer-side rejects
    {
        C3Q4PackEntry long_name;
        long_name.name.assign(128, 'y');
        std::vector<uint8_t> b;
        check(!c3_q4g32_pack_entry_append(b, long_name, err),
              "a 128-byte name fails to append");
        check(b.empty(), "a failed append appends nothing");
    }
    {
        C3Q4PackEntry bad_bytes;
        bad_bytes.name = "t";
        bad_bytes.rows = 1;
        bad_bytes.cols = 32;
        bad_bytes.data_bytes = 17;  // want 18
        bad_bytes.dtype = kC3Q4DtypeQ4G32;
        std::vector<uint8_t> b;
        check(!c3_q4g32_pack_entry_append(b, bad_bytes, err),
              "a wrong data_bytes fails to append");
    }
}

// ---- 10: the opt-in scale search (c3_q4g32_search_pack_row, the --q4-search switch) ----

// The search's code clamp, as an oracle helper: clamped in float first so the int cast stays
// in range for any finite x (clamp(std::round(x)) with no undefined conversion).
int search_code_of(float x) {
    const float r = std::round(x);
    return r <= -8.0f ? -8 : (r >= 7.0f ? 7 : static_cast<int>(r));
}

void test_round_ratio_borders() {
    // c3_q4_round_ratio, clamped to the code range, must equal clamp(std::round(x)) - at the
    // .5 borders (ties away from zero), one ulp either side of every border, at the clamp
    // edges, on large integers and huge magnitudes, and on a random bit-pattern sweep.
    auto code_of = [](float x) {
        const int i = static_cast<int>(c3_q4_round_ratio(x));  // in [-9, 9] for every finite x
        return i < -8 ? -8 : (i > 7 ? 7 : i);
    };
    const float cases[] = {
        0.5f,  -0.5f, 1.5f,  -1.5f, 2.5f,  -2.5f, 3.5f,  -3.5f, 4.5f,  -4.5f,
        5.5f,  -5.5f, 6.5f,  -6.5f, 7.5f,  -7.5f, 8.5f,  -8.5f, 9.0f,  -9.0f,
        0.0f,  -0.0f, 7.0f,  -7.0f, 8.0f,  -8.0f, 10.0f, -10.0f, 1.0e9f, -1.0e9f,
        8388608.0f, -8388608.0f, 16777216.0f, 3.0e38f,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
    };
    for (const float x : cases) {
        const float neighbours[3] = {std::nextafterf(x, 0.0f), x,
                                     std::nextafterf(x, std::numeric_limits<float>::infinity())};
        for (const float y : neighbours) {
            check_msg(code_of(y) == search_code_of(y),
                      "the ratio rounder matches clamp(std::round(x)) at " +
                          std::to_string(static_cast<double>(y)));
        }
    }
    // the double-rounding trap the naive x + 0.5 form fails: 0.5 - 2^-25 and its negation
    check_msg(c3_q4_round_ratio(0.5f - 3.0e-8f) == 0.0f,
              "the largest float below 0.5 rounds down, not up through the add");
    check_msg(c3_q4_round_ratio(-(0.5f - 3.0e-8f)) == -0.0f ||
                  c3_q4_round_ratio(-(0.5f - 3.0e-8f)) == 0.0f,
              "its negation rounds to zero too");
    // no libm, and exact agreement with roundf inside the clamp window
    SplitMix64 rng(0xC3B10C4D5EED1A7Bull);
    int in_window = 0;
    for (int i = 0; i < 400000; ++i) {
        const uint32_t bits = static_cast<uint32_t>(rng.next() >> 32);
        float x;
        std::memcpy(&x, &bits, sizeof x);
        if (x != x) continue;  // NaN bit patterns are outside the rounder's contract
        check_msg(code_of(x) == search_code_of(x),
                  "the ratio rounder matches clamp(std::round(x)) on the sweep");
        const float a = std::fabs(x);
        if (a <= 9.0f) {
            ++in_window;
            check_msg(c3_q4_round_ratio(x) == std::round(x),
                      "inside the window the rounder is roundf itself");
        }
    }
    check_msg(in_window > 100000, "the sweep reached the window often enough to mean it");
}

void test_search_never_worse() {
    // A group's error, from its own 18 bytes, in the search's 8-lane measure - the same
    // definition on both sides of every comparison.
    auto group_err = [](const uint8_t* grp, const float* wg) {
        const float s = c3_fp16_unpack(static_cast<uint16_t>(grp[0] | (grp[1] << 8)));
        int q[32];
        for (int k = 0; k < kC3Q4NibbleBytes; ++k) {
            const uint8_t b = grp[2 + k];
            q[2 * k] = static_cast<int>((b & 0xFu) ^ 8u) - 8;
            q[2 * k + 1] = static_cast<int>((b >> 4) ^ 8u) - 8;
        }
        return c3_q4_err8_lanes(wg, q, s);
    };
    SplitMix64 rng(0x5EED137C3F00Dull);
    long groups = 0, changed = 0;
    auto one_group = [&](const float* wg) {
        uint8_t today[18], searched[18], again[18];
        c3_q4g32_pack_row(wg, 32, today);
        c3_q4g32_search_pack_row(wg, 32, searched);
        c3_q4g32_search_pack_row(wg, 32, again);
        ++groups;
        const double e0 = group_err(today, wg);
        const double e1 = group_err(searched, wg);
        check_msg(e1 <= e0, "the searched group is never worse than today's");
        if (std::memcmp(today, searched, 18) != 0) {
            ++changed;
            check_msg(e1 < e0, "a group whose bytes changed strictly improved");
        }
        check_msg(std::memcmp(searched, again, 18) == 0, "the search is deterministic");
    };
    auto frac = [&rng]() {
        return static_cast<float>(static_cast<double>(rng.next() >> 11) / 9007199254740992.0);
    };
    float wg[32];
    // random groups, three magnitudes
    for (int rep = 0; rep < 512; ++rep) {
        const float amp = rep % 3 == 0 ? 1.0f : (rep % 3 == 1 ? 0.02f : 100.0f);
        for (int i = 0; i < 32; ++i) wg[i] = amp * gaussian(rng);
        one_group(wg);
    }
    // one large outlier (either sign, any position)
    for (int rep = 0; rep < 256; ++rep) {
        for (int i = 0; i < 32; ++i) wg[i] = 0.02f * gaussian(rng);
        wg[rep % 32] = (rep % 2 ? 1.0f : -1.0f) * (10.0f + 100.0f * frac());
        one_group(wg);
    }
    // constant groups, and alternating signs of one magnitude
    for (const float v : {1.0f, -1.0f, 0.02f, -0.02f, 3.5f, -123.0f}) {
        for (int i = 0; i < 32; ++i) wg[i] = v;
        one_group(wg);
    }
    for (int i = 0; i < 32; ++i) wg[i] = (i % 2 ? -1.0f : 1.0f) * 0.5f;
    one_group(wg);
    // ties for the largest weight (both orders, three-way) - never-worse only: a grid step
    // with k below 1 can legitimately win here, so today's scale is not asserted
    for (int rep = 0; rep < 256; ++rep) {
        for (int i = 0; i < 32; ++i) wg[i] = 0.02f * gaussian(rng);
        const float m = 1.0f + frac();
        wg[rep % 32] = m;
        wg[(rep * 7 + 11) % 32] = -m;
        wg[(rep * 13 + 5) % 32] = m;
        one_group(wg);
    }
    // tiny values at and under the FP16 scale's subnormals, and float-subnormal weights
    for (const float amp : {3.0e-8f, 6.0e-8f, 1.2e-7f, 1.0e-9f, 1.0e-30f, 1.0e-40f}) {
        for (int rep = 0; rep < 64; ++rep) {
            for (int i = 0; i < 32; ++i) wg[i] = amp * (2.0f * frac() - 0.5f);
            one_group(wg);
        }
        for (int i = 0; i < 32; ++i) wg[i] = amp;
        one_group(wg);
    }
    // all-zero, and one non-zero weight alone
    for (int i = 0; i < 32; ++i) wg[i] = 0.0f;
    one_group(wg);
    wg[17] = 1.0e-30f;
    one_group(wg);
    wg[17] = 0.035f;
    one_group(wg);
    check_msg(groups >= 1400, "the property sweep ran its groups");
    check_msg(changed > 0, "the search improved at least one group (it is not a no-op)");
    std::printf("c3_q4g32_test: the search changed %ld of %ld groups (never worse held)\n",
                changed, groups);
}

void test_reader_minus8() {
    // Code -8 (nibble 0x8, stored q & 0xF = 8) against positive and negative scales, against
    // hand-worked values.  The old test named "-8" filled zero BYTES in, which decode as
    // q = 0 - these nibbles are 0x8, the real -8.
    const int qc[32] = {-8, 7,  -7, 1,  0, -1, 3,  -3, -8, -8, 2,  -2, 5, -5, 6, -6,
                        4,  -4, 7,  -8, -1, 1,  0,  0,  -8, 7,  -7, -8, 3, -3, 6, -6};
    auto nibbles_of = [](uint8_t* grp, const int* codes) {
        for (int k = 0; k < kC3Q4NibbleBytes; ++k)
            grp[2 + k] = static_cast<uint8_t>((static_cast<unsigned>(codes[2 * k]) & 0xFu) |
                                              ((static_cast<unsigned>(codes[2 * k + 1]) & 0xFu) << 4));
    };
    // one row, two groups: group 0 at +0.5 (bits 0x3800), group 1 at -0.25 (bits 0xB400);
    // group 0's bytes are 0..17, group 1's are 18..35
    std::vector<uint8_t> row(2 * kC3Q4GroupBytes, 0);
    row[0] = 0x00;
    row[1] = 0x38;
    nibbles_of(row.data(), qc);
    row[18] = 0x00;
    row[19] = 0xB4;
    nibbles_of(row.data() + 18, qc);

    float out[64];
    c3_q4g32_dequant_row(row.data(), 64, out);
    for (int i = 0; i < 32; ++i)
        check_msg(out[i] == static_cast<float>(qc[i]) * 0.5f,
                  "dequant with a positive scale, code -8 included");
    for (int i = 0; i < 32; ++i)
        check_msg(out[32 + i] == static_cast<float>(qc[i]) * -0.25f,
                  "dequant with a negative scale, code -8 included");
    check_msg(out[0] == -4.0f && out[1] == 3.5f && out[2] == -3.5f && out[3] == 0.5f,
              "the hand values: -8 x 0.5 = -4, 7 x 0.5 = 3.5");
    check_msg(out[32] == 2.0f && out[33] == -1.75f && out[34] == 1.75f,
              "the hand values: -8 x (-0.25) = 2, 7 x (-0.25) = -1.75");

    // the dot: x = 1 on columns 0..7 and 32..39 - hand sums (-8) x 0.5 = -4 and (-8) x
    // (-0.25) = 2, total -2; then the -8-only pattern x[0] = 2, x[8] = -1, x[24] = 0.5
    std::vector<float> x(64, 0.0f);
    for (int i = 0; i < 8; ++i) {
        x[static_cast<size_t>(i)] = 1.0f;
        x[32 + static_cast<size_t>(i)] = 1.0f;
    }
    check_msg(c3_q4g32_dot_row_fp32(row.data(), x.data(), 64) == -2.0f,
              "the hand dot with -8 codes on both scales: -4 + 2 = -2");
    for (int i = 0; i < 64; ++i) x[static_cast<size_t>(i)] = 0.0f;
    x[0] = 2.0f;
    x[8] = -1.0f;
    x[24] = 0.5f;
    check_msg(c3_q4g32_dot_row_fp32(row.data(), x.data(), 64) == -6.0f,
              "the -8-only hand dot: -8 - (-4) - 2 = -6");

    // the AVX2 row through the dispatcher the CPU MoE pool calls: the dyadic products make
    // every partial sum exact, so the tiled kernel must match the scalar spec bitwise
    std::vector<float> avx(1, -999.0f);
    c3_q4g32_gemv_rows_cpu(row.data(), x.data(), 64, 1, avx.data(), false);
    check_msg(avx[0] == c3_q4g32_dot_row_fp32(row.data(), x.data(), 64),
              "the AVX2 row dots the -8 row exactly (dyadic terms)");
}

}  // namespace

int main() {
    test_fp16_all_patterns();
    test_fp16_pack_cases();
    test_fp16_pack_rne_midpoints();
    test_fp16_pack_fuzz();
    test_row_bytes();
    test_zero_row();
    test_hand_pinned_layout();
    test_extremes();
    test_gaussian_cos();
    test_dot_parity();
    test_avx2_gemv_parity();
    test_round_ratio_borders();
    test_search_never_worse();
    test_reader_minus8();
    test_container_roundtrip();
    test_container_rejects();

    std::printf("c3_q4g32_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
