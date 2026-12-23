// engine/src/cascade3/quant/c3_qg64a_test.cpp - standalone CPU unit tests for Cascade-3's two
// affine group-64 expert formats (Q3G64A, dtype 4, 3.5 bpw; Q2G64A, dtype 5, 2.5 bpw) and their
// .c3q container dtypes.  No GPU, no toolkit, no downloads.
#include "c3_qg64a.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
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

void check_eq(long long got, long long want, const char* msg) {
    ++g_checks;
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s (got %lld, want %lld)\n", msg, got, want);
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

float rand_normal_approx(uint64_t& s, float sigma, float mean) {
    float sum = 0.0f;
    for (int i = 0; i < 6; ++i) {
        sum += static_cast<float>(next_u64(s) & 0xFFFFu) * (1.0f / 65535.0f);
    }
    return (sum - 3.0f) * sigma + mean;
}

// One fp16 ulp at v (>= the 2^-24 subnormal step), for the round-trip error bound.
float ulp16(float v) {
    if (v == 0.0f) return 6.0e-8f;  // 2^-24: the smallest fp16 step
    int e = 0;
    std::frexp(v, &e);
    const float u = std::ldexp(1.0f, e - 11);  // v = m * 2^e, m in [0.5, 1): fp16 ulp = 2^(e-11)
    return u < 6.0e-8f ? 6.0e-8f : u;
}

// The round-trip bound for one element, derived from the group's stored FP16 min/scale and the
// dequantized value: the quantization step (0.5 * scale_d against the fp16 grid), the fp16
// rounding of min (w can sit half an ulp outside min_d), the fp16 rounding of scale (qmax * s_d *
// 2^-11), and one float rounding of the dequant sum (0.5 * ulp of the value itself).
float bound_for(float min_d, float scale_d, int qmax, float dq) {
    return 0.5f * scale_d + 0.5f * ulp16(min_d) +
           static_cast<float>(qmax) * scale_d * (1.0f / 2048.0f) + 0.5f * ulp16(dq);
}

void test_format_constants() {
    check(kC3Q4DtypeQ3G64A == 4, "dtype tag is 4 (distinct from FP32=0, BF16=1, Q4G32=2, Q8G32=3)");
    check(kC3Q4DtypeQ2G64A == 5, "dtype tag is 5");
    check(kC3Q3G64AGroupSize == 64 && kC3Q2G64AGroupSize == 64, "group size is 64 for both");
    check(kC3Q3G64AQMax == 7 && kC3Q2G64AQMax == 3, "qmax is 7 (3-bit) and 3 (2-bit)");
    check(kC3Q3G64AGroupBytes == 28 && kC3Q2G64AGroupBytes == 20, "group bytes are 28 and 20");
    check(kC3Q4Q3GroupBytes == 28 && kC3Q4Q2GroupBytes == 20,
          "the container's group-byte constants agree");
    check(kC3Q3G64ABitsPerWeight == 3.5f && kC3Q2G64ABitsPerWeight == 2.5f,
          "bits per weight are 3.5 and 2.5");
    check(c3_q3g64a_cols_ok(2688) && c3_q3g64a_cols_ok(1856), "Cascade-3 2688 and 1856 ok");
    check(!c3_q3g64a_cols_ok(0) && !c3_q3g64a_cols_ok(32) && !c3_q3g64a_cols_ok(-64),
          "invalid cols rejected");
    check(c3_q2g64a_cols_ok(2688) && c3_q2g64a_cols_ok(1856), "Q2G64A cols ok");
    check_eq(static_cast<long long>(c3_q3g64a_row_bytes(2688)), 42 * 28, "row_bytes(2688) = 1176");
    check_eq(static_cast<long long>(c3_q3g64a_row_bytes(1856)), 29 * 28, "row_bytes(1856) = 812");
    check_eq(static_cast<long long>(c3_q2g64a_row_bytes(2688)), 42 * 20, "row_bytes(2688) = 840");
    check_eq(static_cast<long long>(c3_q2g64a_row_bytes(1856)), 29 * 20, "row_bytes(1856) = 580");
    check_eq(static_cast<long long>(c3_q3g64a_row_bytes(33)), 0, "row_bytes(33) is 0");
}

void test_size_arithmetic() {
    check_eq(static_cast<long long>(c3_q3g64a_expert_up_bytes(2688, 1856)), 2182656,
             "Q3G64A up slot is 2,182,656 B");
    check_eq(static_cast<long long>(c3_q3g64a_expert_bytes(2688, 1856)), 4365312,
             "Q3G64A expert slot is 4,365,312 B");
    check_eq(static_cast<long long>(c3_q3g64a_expert_bytes(2688, 1856)) * 2944LL, 12851478528LL,
             "2,944 Q3G64A experts are 12,851,478,528 B");
    check_eq(static_cast<long long>(c3_q2g64a_expert_up_bytes(2688, 1856)), 1559040,
             "Q2G64A up slot is 1,559,040 B");
    check_eq(static_cast<long long>(c3_q2g64a_expert_bytes(2688, 1856)), 3118080,
             "Q2G64A expert slot is 3,118,080 B");
    check_eq(static_cast<long long>(c3_q2g64a_expert_bytes(2688, 1856)) * 2944LL, 9179627520LL,
             "2,944 Q2G64A experts are 9,179,627,520 B");
    check_eq(static_cast<long long>(c3_q4g32_entry_data_bytes(kC3Q4DtypeQ3G64A, 1856, 2688)),
             2182656, "container footprint Q3G64A (1856, 2688)");
    check_eq(static_cast<long long>(c3_q4g32_entry_data_bytes(kC3Q4DtypeQ3G64A, 2688, 1856)),
             2182656, "container footprint Q3G64A (2688, 1856)");
    check_eq(static_cast<long long>(c3_q4g32_entry_data_bytes(kC3Q4DtypeQ2G64A, 1856, 2688)),
             1559040, "container footprint Q2G64A (1856, 2688)");
    check_eq(static_cast<long long>(c3_q4g32_entry_data_bytes(kC3Q4DtypeQ2G64A, 2688, 1856)),
             1559040, "container footprint Q2G64A (2688, 1856)");
    check_eq(static_cast<long long>(c3_q4g32_entry_data_bytes(kC3Q4DtypeQ3G64A, 2, 33)), 0,
             "a cols % 64 != 0 footprint is 0");
    check_eq(static_cast<long long>(c3_q3g64a_tensor_bytes(2, 64)), 56, "tensor_bytes(2, 64) = 56");
    check_eq(static_cast<long long>(c3_q2g64a_tensor_bytes(2, 64)), 40, "tensor_bytes(2, 64) = 40");
}

// A hand-computed packed group pins the byte layout: FP16 min/scale low byte first, codes LSB-first
// with code k at bits [3k, 3k+3) (Q3) / [2k, 2k+2) (Q2).
void test_bit_patterns() {
    {  // Q3: min 0, max 7 -> scale 1 (all FP16-exact); w = [0, 7, 0.5, 6.5, 0...]
        std::vector<float> w(64, 0.0f);
        w[0] = 0.0f;
        w[1] = 7.0f;
        w[2] = 0.5f;  // lround(0.5) = 1 (half away from zero)
        w[3] = 6.5f;  // lround(6.5) = 7
        std::vector<uint8_t> packed(c3_q3g64a_row_bytes(64), 0xAA);
        c3_q3g64a_pack_row(w.data(), 64, packed.data());
        const uint8_t want[28] = {0x00, 0x00,       // min16 = 0.0, LE
                                  0x00, 0x3C,       // scale16 = 1.0 (0x3C00), LE
                                  0x78, 0x0E};      // codes: q1=7 -> bits 3..5 (0x38), q2=1 ->
                                                    // bit 6 (0x40); q3=7 -> byte1 bits 1..3 (0x0E)
        for (int i = 0; i < 28; ++i) {
            const uint8_t got = packed[static_cast<size_t>(i)];
            const uint8_t exp = i < 6 ? want[i] : 0x00;
            check(got == exp, "Q3G64A crafted row byte matches");
            if (got != exp)
                std::fprintf(stderr, "  byte %d: got %02x want %02x\n", i, got, exp);
        }
        std::vector<float> dq(64, -1.0f);
        c3_q3g64a_dequant_row(packed.data(), 64, dq.data());
        check(dq[0] == 0.0f && dq[1] == 7.0f && dq[2] == 1.0f && dq[3] == 7.0f,
              "Q3G64A crafted row dequantizes to the grid points");
    }
    {  // Q2: min 0, max 3 -> scale 1; w = [0, 3, 1, 2, 0...]
        std::vector<float> w(64, 0.0f);
        w[0] = 0.0f;
        w[1] = 3.0f;
        w[2] = 1.0f;
        w[3] = 2.0f;
        std::vector<uint8_t> packed(c3_q2g64a_row_bytes(64), 0xAA);
        c3_q2g64a_pack_row(w.data(), 64, packed.data());
        const uint8_t want[20] = {0x00, 0x00, 0x00, 0x3C,
                                  0x9C};  // q1=11 -> bits 2..3 (0x0C), q2=01 -> bit 4 (0x10),
                                          // q3=10 -> bit 7 (0x80)
        for (int i = 0; i < 20; ++i) {
            const uint8_t got = packed[static_cast<size_t>(i)];
            const uint8_t exp = i < 5 ? want[i] : 0x00;
            check(got == exp, "Q2G64A crafted row byte matches");
            if (got != exp)
                std::fprintf(stderr, "  byte %d: got %02x want %02x\n", i, got, exp);
        }
    }
    {  // a negative min: min -1, max 6 -> scale 1; the FP16 min keeps its sign, dequant is exact
        // w[2] = 3.5 sits 4.5 steps up -> lround(4.5) = 5 -> dequant 4.0; w[3] = 2.5 at 3.5 -> 4 -> 3.0
        std::vector<float> w(64, 2.5f);
        w[0] = -1.0f;
        w[1] = 6.0f;
        w[2] = 3.5f;
        std::vector<uint8_t> packed(c3_q3g64a_row_bytes(64));
        c3_q3g64a_pack_row(w.data(), 64, packed.data());
        check(packed[0] == 0x00 && packed[1] == 0xBC, "min16 = -1.0 (0xBC00) low byte first");
        check(packed[2] == 0x00 && packed[3] == 0x3C, "scale16 = 1.0");
        std::vector<float> dq(64);
        c3_q3g64a_dequant_row(packed.data(), 64, dq.data());
        check(dq[0] == -1.0f && dq[1] == 6.0f && dq[2] == 4.0f && dq[3] == 3.0f,
              "negative-min row dequantizes to its grid points");
    }
}

void round_trip_and_bound(const std::vector<float>& w, int cols, bool q3, const char* what) {
    const size_t rb = q3 ? c3_q3g64a_row_bytes(cols) : c3_q2g64a_row_bytes(cols);
    std::vector<uint8_t> packed(rb);
    std::vector<float> dq(static_cast<size_t>(cols));
    if (q3) {
        c3_q3g64a_pack_row(w.data(), cols, packed.data());
        c3_q3g64a_dequant_row(packed.data(), cols, dq.data());
    } else {
        c3_q2g64a_pack_row(w.data(), cols, packed.data());
        c3_q2g64a_dequant_row(packed.data(), cols, dq.data());
    }
    const int qmax = q3 ? kC3Q3G64AQMax : kC3Q2G64AQMax;
    const int gb = q3 ? kC3Q3G64AGroupBytes : kC3Q2G64AGroupBytes;
    const int gs = 64;
    int worst_group = -1;
    float worst_excess = 0.0f;
    for (int g = 0; g < cols / gs; ++g) {
        const uint8_t* grp = packed.data() + static_cast<size_t>(g) * gb;
        const float min_d = c3_fp16_unpack(static_cast<uint16_t>(grp[0] | (grp[1] << 8)));
        const float scale_d = c3_fp16_unpack(static_cast<uint16_t>(grp[2] | (grp[3] << 8)));
        for (int k = 0; k < gs; ++k) {
            const size_t i = static_cast<size_t>(g) * gs + static_cast<size_t>(k);
            const float bound = bound_for(min_d, scale_d, qmax, dq[i]);
            const float excess = std::fabs(dq[i] - w[i]) - bound;
            if (excess > worst_excess) {
                worst_excess = excess;
                worst_group = g;
            }
        }
    }
    ++g_checks;
    if (worst_excess > 0.0f) {
        std::fprintf(stderr, "FAIL: %s bound exceeded by %.3e (group %d)\n", what, worst_excess,
                     worst_group);
        ++g_fails;
    }
}

void test_round_trip_and_bound() {
    const int cols = 128;  // two groups
    uint64_t seed = 0xC3B4A11;
    for (int pass = 0; pass < 200; ++pass) {
        const float sigma = std::ldexp(1.0f, (pass % 7) - 3);   // 2^-3 .. 2^3
        const float mean = std::ldexp(1.0f, ((pass / 7) % 5) * 4 - 4);  // 2^-4 .. 2^12
        std::vector<float> w(static_cast<size_t>(cols));
        for (int i = 0; i < cols; ++i) w[static_cast<size_t>(i)] = rand_normal_approx(seed, sigma, mean);
        char what[96];
        std::snprintf(what, sizeof what, "Q3G64A random pass %d (sigma 2^%d, mean 2^%d)", pass,
                      (pass % 7) - 3, ((pass / 7) % 5) * 4 - 4);
        round_trip_and_bound(w, cols, true, what);
        std::snprintf(what, sizeof what, "Q2G64A random pass %d (sigma 2^%d, mean 2^%d)", pass,
                      (pass % 7) - 3, ((pass / 7) % 5) * 4 - 4);
        round_trip_and_bound(w, cols, false, what);
    }
    // adversarial rows
    std::vector<float> zero(static_cast<size_t>(cols), 0.0f);
    round_trip_and_bound(zero, cols, true, "Q3G64A all-zero");
    round_trip_and_bound(zero, cols, false, "Q2G64A all-zero");
    for (const float c : {3.25f, 1000.0f, -1000.0f, 65504.0f, 1.0e-5f}) {
        std::vector<float> eq(static_cast<size_t>(cols), c);
        round_trip_and_bound(eq, cols, true, "Q3G64A all-equal");
        round_trip_and_bound(eq, cols, false, "Q2G64A all-equal");
    }
    {  // an all-equal group dequantizes to exactly its FP16-rounded common value
        std::vector<float> eq(static_cast<size_t>(cols), 3.25f);
        std::vector<uint8_t> packed(c3_q3g64a_row_bytes(cols));
        c3_q3g64a_pack_row(eq.data(), cols, packed.data());
        std::vector<float> dq(static_cast<size_t>(cols));
        c3_q3g64a_dequant_row(packed.data(), cols, dq.data());
        check(dq[0] == 3.25f && dq[65] == 3.25f, "all-equal 3.25 dequantizes exactly (fp16-exact)");
        check(packed[2] == 0x00 && packed[3] == 0x00, "an all-equal group stores scale 0");
        for (int i = 4; i < 28; ++i) check(packed[static_cast<size_t>(i)] == 0x00,
                                           "an all-equal group packs zero codes");
    }
    {  // values that differ only below fp16 resolution collapse to one grid point
        std::vector<float> tight(static_cast<size_t>(cols), 1024.0f);
        for (int i = 0; i < cols; ++i) {
            tight[static_cast<size_t>(i)] += static_cast<float>(i % 8) * 1.0e-4f;  // << ulp16(1024)
        }
        round_trip_and_bound(tight, cols, true, "Q3G64A sub-ulp spread at 1024");
        round_trip_and_bound(tight, cols, false, "Q2G64A sub-ulp spread at 1024");
    }
    {  // the grid itself round-trips bit-exactly: w on the fp16 grid points dequant to themselves
        for (const bool q3 : {true, false}) {
            const int qmax = q3 ? kC3Q3G64AQMax : kC3Q2G64AQMax;
            std::vector<float> w(static_cast<size_t>(cols));
            for (int i = 0; i < cols; ++i) w[static_cast<size_t>(i)] = static_cast<float>(i % (qmax + 1));
            const size_t rb = q3 ? c3_q3g64a_row_bytes(cols) : c3_q2g64a_row_bytes(cols);
            std::vector<uint8_t> packed(rb);
            std::vector<float> dq(static_cast<size_t>(cols));
            if (q3) {
                c3_q3g64a_pack_row(w.data(), cols, packed.data());
                c3_q3g64a_dequant_row(packed.data(), cols, dq.data());
            } else {
                c3_q2g64a_pack_row(w.data(), cols, packed.data());
                c3_q2g64a_dequant_row(packed.data(), cols, dq.data());
            }
            bool exact = true;
            for (int i = 0; i < cols; ++i)
                if (dq[static_cast<size_t>(i)] != w[static_cast<size_t>(i)]) exact = false;
            check(exact, "grid values dequantize bit-exactly (q against the stored fp16 pair)");
        }
    }
}

// The container cases: a mixed pack (FP32 + BF16 + Q4G32 + Q3G64A + Q2G64A) round-trips through the
// affine-expert-aware parse; the strict and Q8G32 parses refuse dtypes 4/5; a dtype-6 poke is
// refused by all three; a v1-only pack parses identically through all three.
void test_container_expert_formats() {
    struct Tensor {
        const char* name;
        uint32_t rows, cols;
        uint8_t dtype;
        std::vector<uint8_t> data;
    };
    std::vector<Tensor> tensors;
    auto add = [&tensors](const char* name, uint32_t rows, uint32_t cols, uint8_t dtype) {
        Tensor t{name, rows, cols, dtype, {}};
        if (dtype == kC3Q4DtypeFP32) t.data.resize(static_cast<size_t>(rows) * cols * 4, 0x01);
        if (dtype == kC3Q4DtypeBF16) t.data.resize(static_cast<size_t>(rows) * cols * 2, 0x02);
        if (dtype == kC3Q4DtypeQ4G32)
            t.data.resize(static_cast<size_t>(rows) * c3_q4g32_row_bytes(static_cast<int>(cols)),
                          0x03);
        tensors.push_back(std::move(t));
    };
    // the two affine tensors carry real packed data so the dequant check has something to bite
    std::vector<float> src64(64);
    for (int i = 0; i < 64; ++i) src64[static_cast<size_t>(i)] = 0.25f * static_cast<float>(i) - 4.0f;
    std::vector<uint8_t> q3data(c3_q3g64a_row_bytes(64));
    c3_q3g64a_pack_row(src64.data(), 64, q3data.data());
    std::vector<uint8_t> q2data(c3_q2g64a_row_bytes(64));
    c3_q2g64a_pack_row(src64.data(), 64, q2data.data());
    tensors.push_back({"q3.c3g64a", 1, 64, kC3Q4DtypeQ3G64A, q3data});
    tensors.push_back({"q2.c2g64a", 1, 64, kC3Q4DtypeQ2G64A, q2data});
    add("a.f32", 2, 2, kC3Q4DtypeFP32);
    add("b.bf16", 2, 2, kC3Q4DtypeBF16);
    add("c.q4g32", 2, 64, kC3Q4DtypeQ4G32);

    std::vector<uint8_t> pack;
    c3_q4g32_pack_header_append(pack, static_cast<uint32_t>(tensors.size()));
    uint64_t off = kC3Q4HeaderBytes + static_cast<uint64_t>(tensors.size()) * kC3Q4EntryBytes;
    std::string err;
    for (Tensor& t : tensors) {
        C3Q4PackEntry e;
        e.name = t.name;
        e.rows = t.rows;
        e.cols = t.cols;
        e.dtype = t.dtype;
        e.data_offset = (off + 15ull) & ~15ull;
        e.data_bytes = t.data.size();
        off = e.data_offset + e.data_bytes;
        check(c3_q4g32_pack_entry_append(pack, e, err), "an affine entry appends");
        if (!err.empty()) std::fprintf(stderr, "  append err: %s\n", err.c_str());
    }
    // lay the data at the entries' offsets
    for (size_t i = 0; i < tensors.size(); ++i) {
        C3Q4PackEntry parsed;
        check(c3_q4g32_pack_entry_parse_expert(pack.data(), pack.size(), i, parsed, err),
              "entry parses back");
        if (pack.size() < parsed.data_offset + parsed.data_bytes)
            pack.resize(parsed.data_offset + parsed.data_bytes, 0);
        std::memcpy(pack.data() + parsed.data_offset, tensors[i].data.data(),
                    tensors[i].data.size());
    }

    // the affine-expert-aware parse reads everything; the affine bytes dequantize to the source
    for (size_t i = 0; i < tensors.size(); ++i) {
        C3Q4PackEntry e;
        check(c3_q4g32_pack_entry_parse_expert(pack.data(), pack.size(), i, e, err),
              "the affine-aware parse reads every entry");
        check(e.name == tensors[i].name && e.rows == tensors[i].rows && e.cols == tensors[i].cols &&
                  e.dtype == tensors[i].dtype && e.data_bytes == tensors[i].data.size(),
              "entry fields round-trip");
    }
    {
        C3Q4PackEntry e;
        size_t q3i = 0;
        for (size_t i = 0; i < tensors.size(); ++i)
            if (tensors[i].dtype == kC3Q4DtypeQ3G64A) q3i = i;
        check(c3_q4g32_pack_entry_parse_expert(pack.data(), pack.size(), q3i, e, err), "q3 entry");
        std::vector<float> dq(64);
        c3_q3g64a_dequant_row(pack.data() + e.data_offset, 64, dq.data());
        float worst = 0.0f;
        for (int i = 0; i < 64; ++i)
            worst = std::max(worst, std::fabs(dq[static_cast<size_t>(i)] - src64[static_cast<size_t>(i)]));
        check(worst <= 0.5f * c3_fp16_unpack(static_cast<uint16_t>(q3data[2] | (q3data[3] << 8))) + 1e-6f,
              "the packed Q3G64A bytes dequantize to the source floats within a step");
    }

    // the strict v1 parse and the Q8G32 parse refuse dtypes 4/5 with the clear line
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (tensors[i].dtype != kC3Q4DtypeQ3G64A && tensors[i].dtype != kC3Q4DtypeQ2G64A) continue;
        C3Q4PackEntry e;
        check(!c3_q4g32_pack_entry_parse(pack.data(), pack.size(), i, e, err),
              "the strict v1 parse refuses the affine entries");
        check(err.find("Q3G64A") == std::string::npos && err.find("Q8G32") == std::string::npos &&
                  err.find(tensors[i].name) != std::string::npos,
              "the strict refusal lists only what it knows");
        check(!c3_q4g32_pack_entry_parse_q8(pack.data(), pack.size(), i, e, err),
              "the Q8G32-aware parse refuses the affine entries");
        check(err.find("3=Q8G32") != std::string::npos && err.find("4=Q3G64A") == std::string::npos,
              "the Q8 refusal stops at dtype 3");
    }

    // a dtype-6 poke is refused by all three parses
    {
        std::vector<uint8_t> poked = pack;
        size_t last = tensors.size() - 1;
        poked[kC3Q4HeaderBytes + last * kC3Q4EntryBytes + 152] = 6;
        C3Q4PackEntry e;
        check(!c3_q4g32_pack_entry_parse(poked.data(), poked.size(), last, e, err),
              "dtype 6 refused by the strict parse");
        check(!c3_q4g32_pack_entry_parse_q8(poked.data(), poked.size(), last, e, err),
              "dtype 6 refused by the Q8 parse");
        check(!c3_q4g32_pack_entry_parse_expert(poked.data(), poked.size(), last, e, err),
              "dtype 6 refused by the affine-aware parse");
        check(err.find("5=Q2G64A") != std::string::npos, "the affine-aware refusal names all six");
    }

    // append refuses an unknown dtype and a wrong footprint
    {
        C3Q4PackEntry e;
        e.name = "x";
        e.rows = 1;
        e.cols = 64;
        e.dtype = 6;
        e.data_bytes = 28;
        check(!c3_q4g32_pack_entry_append(pack, e, err), "append refuses dtype 6");
        e.dtype = kC3Q4DtypeQ3G64A;
        e.cols = 33;
        e.data_bytes = 28;
        check(!c3_q4g32_pack_entry_append(pack, e, err), "append refuses a cols % 64 != 0 entry");
        e.cols = 64;
        e.data_bytes = 27;  // 1 group of 64 is 28 bytes
        check(!c3_q4g32_pack_entry_append(pack, e, err),
              "append refuses a wrong affine footprint");
    }

    // a v1-only pack parses identically through all three parses
    {
        std::vector<uint8_t> v1pack;
        c3_q4g32_pack_header_append(v1pack, 3);
        for (int i = 0; i < 3; ++i) {
            C3Q4PackEntry e;
            e.name = tensors[static_cast<size_t>(i + 2)].name;  // the FP32/BF16/Q4G32 ones
            e.rows = tensors[static_cast<size_t>(i + 2)].rows;
            e.cols = tensors[static_cast<size_t>(i + 2)].cols;
            e.dtype = tensors[static_cast<size_t>(i + 2)].dtype;
            e.data_offset = kC3Q4HeaderBytes + 3 * kC3Q4EntryBytes;
            e.data_bytes = tensors[static_cast<size_t>(i + 2)].data.size();
            check(c3_q4g32_pack_entry_append(v1pack, e, err), "v1 entry appends");
        }
        for (size_t i = 0; i < 3; ++i) {
            C3Q4PackEntry a, b, c;
            check(c3_q4g32_pack_entry_parse(v1pack.data(), v1pack.size(), i, a, err) &&
                      c3_q4g32_pack_entry_parse_q8(v1pack.data(), v1pack.size(), i, b, err) &&
                      c3_q4g32_pack_entry_parse_expert(v1pack.data(), v1pack.size(), i, c, err),
                  "a v1 pack parses through all three parses");
            check(a.dtype == b.dtype && b.dtype == c.dtype, "the three parses agree on the dtype");
        }
    }
}

}  // namespace

int main() {
    test_format_constants();
    test_size_arithmetic();
    test_bit_patterns();
    test_round_trip_and_bound();
    test_container_expert_formats();
    std::printf("c3_qg64a_test: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
