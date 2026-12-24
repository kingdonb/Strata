// engine/src/cascade3/quant/c3_pack_stats_test.cpp - standalone CPU tests for the pack
// statistics reader (c3_pack_stats.hpp, ticket 001128 Part A). No GPU, no toolkit, no
// downloads, no model pack. Every expected value was worked out by hand in the ticket.
//
// When argv[1] is the built c3_pack_stats binary (the standalone quant build passes it, as
// c3_quantize_align_test passes c3_quantize), the test also drives the command line: exit
// codes 0/1/2, the one-line stderr reasons, and a --tsv file that cannot be written.

#include "c3_pack_stats.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

void check_eq(long long got, long long want, const std::string& msg) {
    ++g_checks;
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s (got %lld, want %lld)\n", msg.c_str(), got, want);
        ++g_fails;
    }
}

void check_msg(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_fails;
    }
}

// One walk's records, keyed by name.
void check_near(double got, double want, double tol, const std::string& msg) {
    ++g_checks;
    const double d = got > want ? got - want : want - got;
    if (!(d <= tol)) {
        std::fprintf(stderr, "FAIL: %s (got %.9f, want %.9f, tol %g)\n", msg.c_str(), got, want,
                     tol);
        ++g_fails;
    }
}

// Deterministic pseudo-random values (splitmix64 + Box-Muller, as in c3_q4g32_test.cpp).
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

float gaussian(SplitMix64& rng) {
    const double u1 = (static_cast<double>(rng.next() >> 11) + 0.5) / 9007199254740992.0;
    const double u2 = (static_cast<double>(rng.next() >> 11) + 0.5) / 9007199254740992.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(6.283185307179586476925286766559 * u2));
}

// Counts one in-memory Q4G32 tensor (rows*row_bytes) in one piece.
C3PackStatsRecord count_q4g32(const std::vector<uint8_t>& packed, uint64_t rows, uint64_t cols) {
    C3PackStatsQ4G32 acc;
    acc.begin(rows, cols);
    acc.add_rows(packed.data(), rows);
    C3PackStatsRecord r;
    acc.finish(r);
    return r;
}

C3PackStatsRecord count_bf16(const std::vector<uint8_t>& data, uint64_t rows, uint64_t cols) {
    C3PackStatsBF16 acc;
    acc.begin(rows, cols);
    acc.add_rows(data.data(), rows);
    C3PackStatsRecord r;
    acc.finish(r);
    return r;
}

bool records_equal(const C3PackStatsRecord& a, const C3PackStatsRecord& b, std::string& why) {
    auto u = [&](uint64_t x, uint64_t y, const char* what) {
        if (x != y) {
            why = std::string(what) + " (" + std::to_string(x) + " vs " + std::to_string(y) + ")";
            return false;
        }
        return true;
    };
    auto f = [&](double x, double y, const char* what) {
        if (x != y) {
            char buf[128];
            std::snprintf(buf, sizeof buf, "%s (%.12g vs %.12g)", what, x, y);
            why = buf;
            return false;
        }
        return true;
    };
    return u(a.rows, b.rows, "rows") && u(a.cols, b.cols, "cols") && u(a.weights, b.weights, "weights") &&
           u(a.groups, b.groups, "groups") && u(a.bytes, b.bytes, "bytes") &&
           [&] {
               for (int i = 0; i < 16; ++i)
                   if (!u(a.code[i], b.code[i], "code")) return false;
               return true;
           }() &&
           u(a.zero_weights, b.zero_weights, "zero_weights") &&
           u(a.zero_groups, b.zero_groups, "zero_groups") &&
           u(a.scale0_groups, b.scale0_groups, "scale0_groups") &&
           u(a.badscale_groups, b.badscale_groups, "badscale_groups") &&
           u(a.live_groups, b.live_groups, "live_groups") &&
           u(a.levels_sum, b.levels_sum, "levels_sum") &&
           u(a.few_level_groups, b.few_level_groups, "few_level_groups") &&
           u(a.outlier_groups, b.outlier_groups, "outlier_groups") &&
           u(a.one_sided_groups, b.one_sided_groups, "one_sided_groups") &&
           u(a.zero_rows, b.zero_rows, "zero_rows") && u(a.zero_cols, b.zero_cols, "zero_cols") &&
           f(a.h_code, b.h_code, "h_code") && f(a.log2s_min, b.log2s_min, "log2s_min") &&
           f(a.log2s_max, b.log2s_max, "log2s_max") && f(a.log2s_std, b.log2s_std, "log2s_std") &&
           f(a.var_row, b.var_row, "var_row") && f(a.var_col, b.var_col, "var_col") &&
           f(a.var_resid, b.var_resid, "var_resid") && f(a.h_scale, b.h_scale, "h_scale") &&
           f(a.alloc_gain, b.alloc_gain, "alloc_gain");
}

// Packs one row of floats (cols a multiple of 32).
void pack_row_of(const std::vector<float>& w, std::vector<uint8_t>& out) {
    const size_t base = out.size();
    out.resize(base + c3_q4g32_row_bytes(static_cast<int>(w.size())));
    c3_q4g32_pack_row(w.data(), static_cast<int>(w.size()), out.data() + base);
}

// ---- tests 1-3: single hand-computed groups ----

void test_single_group_pins() {
    {  // test 1: [3.5, -0.5, -3.5, 3.5, 0 x 28] -> scale 0.5, codes {+7 x2, -1, -7, 0 x28}
        std::vector<float> w(32, 0.0f);
        w[0] = 3.5f;
        w[1] = -0.5f;
        w[2] = -3.5f;
        w[3] = 3.5f;
        std::vector<uint8_t> packed;
        pack_row_of(w, packed);
        const C3PackStatsRecord r = count_q4g32(packed, 1, 32);
        check_eq(r.weights, 32, "t1 weights");
        check_eq(r.code[15], 2, "t1 c_p7");   // q = +7 -> index 15
        check_eq(r.code[7], 1, "t1 c_n1");    // q = -1 -> index 7
        check_eq(r.code[1], 1, "t1 c_n7");    // q = -7 -> index 1
        check_eq(r.code[8], 28, "t1 c_0");    // q = 0 -> index 8
        check_eq(static_cast<long long>(r.zero_weights), 28, "t1 zero_weights");
        check_eq(static_cast<long long>(r.live_groups), 1, "t1 live_groups");
        check_eq(static_cast<long long>(r.levels_sum), 4, "t1 levels_sum");
        check_eq(static_cast<long long>(r.few_level_groups), 1, "t1 few_level_groups");
        check_eq(static_cast<long long>(r.outlier_groups), 0, "t1 outlier_groups");
        check_eq(static_cast<long long>(r.one_sided_groups), 0, "t1 one_sided_groups");
        check_eq(static_cast<long long>(r.zero_rows), 0, "t1 zero_rows");
        check_eq(static_cast<long long>(r.zero_cols), 28, "t1 zero_cols");
        check_near(r.h_code, 0.731064, 1e-6, "t1 h_code");
        check_near(r.log2s_min, -1.0, 1e-9, "t1 log2s_min");
        check_near(r.log2s_max, -1.0, 1e-9, "t1 log2s_max");
        // sorted |q| = 7, 7, 7, 1, 0... : the second is 7, above 3, so not an outlier
    }
    {  // test 2: one row of 64 zeros
        std::vector<float> w(64, 0.0f);
        std::vector<uint8_t> packed;
        pack_row_of(w, packed);
        const C3PackStatsRecord r = count_q4g32(packed, 1, 64);
        check_eq(r.code[8], 64, "t2 c_0");
        check_eq(static_cast<long long>(r.zero_groups), 2, "t2 zero_groups");
        check_eq(static_cast<long long>(r.scale0_groups), 2, "t2 scale0_groups");
        check_eq(static_cast<long long>(r.live_groups), 0, "t2 live_groups");
        check_eq(static_cast<long long>(r.zero_rows), 1, "t2 zero_rows");
        check_eq(static_cast<long long>(r.zero_cols), 64, "t2 zero_cols");
        check_near(r.log2s_std, 0.0, 1e-12, "t2 log2s_std");
        check_near(r.var_row, 0.0, 1e-12, "t2 var_row");
        check_near(r.var_col, 0.0, 1e-12, "t2 var_col");
        check_near(r.var_resid, 0.0, 1e-12, "t2 var_resid");
        check_near(r.h_scale, 0.0, 1e-12, "t2 h_scale");
        check_near(r.alloc_gain, 0.0, 1e-12, "t2 alloc_gain");
        check_near(r.h_code, 0.0, 1e-12, "t2 h_code");  // 0 weights -> 0, not NaN
    }
    {  // test 3: [7, 1 x 31]
        std::vector<float> w(32, 1.0f);
        w[0] = 7.0f;
        std::vector<uint8_t> packed;
        pack_row_of(w, packed);
        const C3PackStatsRecord r = count_q4g32(packed, 1, 32);
        check_eq(static_cast<long long>(r.outlier_groups), 1, "t3 outlier_groups");
        check_eq(static_cast<long long>(r.levels_sum), 2, "t3 levels_sum");
        check_eq(static_cast<long long>(r.few_level_groups), 1, "t3 few_level_groups");
        check_eq(static_cast<long long>(r.one_sided_groups), 1, "t3 one_sided_groups");
    }
}

// ---- tests 4-6: hand bytes (scale 0 with nibbles, the 0x8 nibble, a non-finite scale) ----

void test_hand_bytes_pins() {
    auto group_bytes = [](uint16_t scale_le, uint8_t nibble_byte) {
        std::vector<uint8_t> g(kC3Q4GroupBytes, nibble_byte);
        g[0] = static_cast<uint8_t>(scale_le & 0xFFu);
        g[1] = static_cast<uint8_t>(scale_le >> 8);
        return g;
    };
    {  // test 4: scale 0x0000, nibbles all +1: zero by the decoded value
        std::vector<uint8_t> packed = group_bytes(0x0000, 0x11);
        const C3PackStatsRecord r = count_q4g32(packed, 1, 32);
        check_eq(r.code[9], 32, "t4 c_p1");
        check_eq(static_cast<long long>(r.zero_weights), 32, "t4 zero_weights (decoded value)");
        check_eq(static_cast<long long>(r.scale0_groups), 1, "t4 scale0_groups");
        check_eq(static_cast<long long>(r.zero_groups), 1, "t4 zero_groups");
        check_eq(static_cast<long long>(r.live_groups), 0, "t4 live_groups");
    }
    {  // test 5: scale 0x3C00 (1.0), nibbles all 0x8 -> q = -8 (the comment's trap)
        std::vector<uint8_t> packed = group_bytes(0x3C00, 0x88);
        const C3PackStatsRecord r = count_q4g32(packed, 1, 32);
        check_eq(r.code[0], 32, "t5 c_n8");
        check_eq(static_cast<long long>(r.zero_weights), 0, "t5 zero_weights");
        check_eq(static_cast<long long>(r.live_groups), 1, "t5 live_groups");
        check_eq(static_cast<long long>(r.levels_sum), 1, "t5 levels_sum");
        check_eq(static_cast<long long>(r.outlier_groups), 0, "t5 outlier_groups");
        check_near(r.log2s_min, 0.0, 1e-12, "t5 log2s_min");
        check_near(r.log2s_max, 0.0, 1e-12, "t5 log2s_max");
    }
    {  // test 6: scale 0x7C00 (+inf): badscale only
        std::vector<uint8_t> packed = group_bytes(0x7C00, 0x11);
        const C3PackStatsRecord r = count_q4g32(packed, 1, 32);
        check_eq(r.code[9], 32, "t6 c_p1");
        check_eq(static_cast<long long>(r.badscale_groups), 1, "t6 badscale_groups");
        check_eq(static_cast<long long>(r.zero_rows), 0, "t6 zero_rows: a broken scale is not zero");
        check_eq(static_cast<long long>(r.zero_cols), 0, "t6 zero_cols: a broken scale is not zero");
        check_eq(static_cast<long long>(r.live_groups), 0, "t6 live_groups");
        check_eq(static_cast<long long>(r.zero_weights), 0, "t6 zero_weights");
        check_eq(static_cast<long long>(r.zero_groups), 0, "t6 zero_groups");
        check_eq(static_cast<long long>(r.scale0_groups), 0, "t6 scale0_groups");
    }
    {  // no rows: no zero rows or columns to report, and no memory taken for the claimed columns
        const std::vector<uint8_t> none;
        const C3PackStatsRecord q = count_q4g32(none, 0, 64);
        const C3PackStatsRecord b = count_bf16(none, 0, 64);
        check_eq(static_cast<long long>(q.zero_rows), 0, "no rows, Q4G32: zero_rows");
        check_eq(static_cast<long long>(q.zero_cols), 0, "no rows, Q4G32: zero_cols");
        check_eq(static_cast<long long>(b.zero_rows), 0, "no rows, BF16: zero_rows");
        check_eq(static_cast<long long>(b.zero_cols), 0, "no rows, BF16: zero_cols");
    }
}

// ---- test 7: the hand-pinned scale-variance pack ----

void test_scale_variance() {
    // 2 rows x 64 columns; each group is [7s, 0 x 31] with s = 1, 2 in row 0 and 4, 8 in row 1.
    std::vector<uint8_t> packed;
    for (int row = 0; row < 2; ++row) {
        const float s0 = static_cast<float>(1 << (2 * row));
        const float s1 = static_cast<float>(1 << (2 * row + 1));
        std::vector<float> w(64, 0.0f);
        w[0] = 7.0f * s0;
        w[32] = 7.0f * s1;
        pack_row_of(w, packed);
    }
    const C3PackStatsRecord r = count_q4g32(packed, 2, 64);
    check_eq(static_cast<long long>(r.live_groups), 4, "t7 live_groups");
    check_near(r.var_row, 1.0, 1e-6, "t7 var_row");
    check_near(r.var_col, 0.25, 1e-6, "t7 var_col");
    check_near(r.var_resid, 0.0, 1e-6, "t7 var_resid");
    check_near(r.log2s_std, 1.118034, 1e-6, "t7 log2s_std");
    check_near(r.h_scale, 2.0, 1e-6, "t7 h_scale");
    check_near(r.alloc_gain, 0.704695, 1e-6, "t7 alloc_gain");
}

// ---- test 8: 4,096 Gaussian groups, the distribution bands ----

void test_gaussian_bands() {
    const int rows = 128, cols = 1024;
    SplitMix64 rng(1);
    std::vector<uint8_t> packed;
    std::vector<float> row(static_cast<size_t>(cols));
    for (int i = 0; i < rows; ++i) {
        for (int g = 0; g < cols / 32; ++g)
            for (int j = 0; j < 32; ++j)
                row[static_cast<size_t>(g * 32 + j)] = gaussian(rng);
        pack_row_of(row, packed);
    }
    const C3PackStatsRecord r = count_q4g32(packed, rows, cols);
    const double zero_share = static_cast<double>(r.zero_weights) / static_cast<double>(r.weights);
    const double mean_levels = static_cast<double>(r.levels_sum) /
                               static_cast<double>(r.live_groups);
    check_eq(r.code[0], 0, "t8 c_n8 is 0");
    check(zero_share >= 0.125 && zero_share <= 0.140,
          "t8 zero share in [0.125, 0.140]");  // got: see the run log
    check(r.h_code >= 3.60 && r.h_code <= 3.65, "t8 h_code in [3.60, 3.65]");
    check(mean_levels >= 11.5 && mean_levels <= 11.9, "t8 mean levels in [11.5, 11.9]");
    check(r.log2s_std >= 0.24 && r.log2s_std <= 0.30, "t8 log2s_std in [0.24, 0.30]");
    std::fprintf(stderr,
                 "t8 info: zero_share %.6f h_code %.6f mean_levels %.6f log2s_std %.6f\n",
                 zero_share, r.h_code, mean_levels, r.log2s_std);
}

// ---- test 10 (Part B): the unit counters of one hand-worked pair ----

// The pair of the ticket: 32 units x 32 inputs. Up: every row [7, 3 x 31], row 5 times 1/64,
// row 11 times 1/8, row 9 all zero. Down: every row [7, 3 x 31] with columns 5 and 11 set to
// 1 (column 5 may be zeroed for the second walk).
void fill_unit_pair(std::vector<float>& up, std::vector<float>& down, bool zero_col5) {
    up.assign(32 * 32, 3.0f);
    down.assign(32 * 32, 3.0f);
    for (int r = 0; r < 32; ++r) {
        up[static_cast<size_t>(r) * 32] = 7.0f;
        down[static_cast<size_t>(r) * 32] = 7.0f;
        down[static_cast<size_t>(r) * 32 + 5] = 1.0f;
        down[static_cast<size_t>(r) * 32 + 11] = 1.0f;
    }
    for (int c = 0; c < 32; ++c) {
        up[static_cast<size_t>(5) * 32 + c] /= 64.0f;
        up[static_cast<size_t>(11) * 32 + c] /= 8.0f;
    }
    for (int c = 0; c < 32; ++c) up[static_cast<size_t>(9) * 32 + c] = 0.0f;
    if (zero_col5)
        for (int r = 0; r < 32; ++r) down[static_cast<size_t>(r) * 32 + 5] = 0.0f;
}

// Hand values: up_sq is 328 (most rows), 328/4096 (row 5), 5.125 (row 11) and 0 (row 9);
// down_sq is 1568 (col 0), 32 (cols 5 and 11) and 288 (the rest). The strengths are 0 (row 9),
// 0.452990 (row 5), 28.991378 (row 11), 12988 (col 0) and 5566.34 x 28, so the median is
// 5566.34: zero_units 1, dead_units 2, weak_units 3. Row 9 is up's one zero row. With down's
// column 5 zeroed, strength 5 falls to 0: zero_units 2 and one zero column of down.
void test_unit_counters() {
    auto pack_rows = [](const std::vector<float>& m, int cols) {
        std::vector<uint8_t> packed;
        for (size_t base = 0; base < m.size(); base += static_cast<size_t>(cols))
            pack_row_of(std::vector<float>(m.begin() + static_cast<ptrdiff_t>(base),
                                           m.begin() + static_cast<ptrdiff_t>(base + cols)),
                        packed);
        return packed;
    };
    auto bf16_bytes = [](const std::vector<float>& m) {
        std::vector<uint8_t> data;
        for (float v : m) {
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            const uint16_t b = static_cast<uint16_t>(bits >> 16);  // the top half, zeros below
            data.push_back(static_cast<uint8_t>(b & 0xFFu));
            data.push_back(static_cast<uint8_t>(b >> 8));
        }
        return data;
    };
    auto count = [](const std::vector<uint8_t>& data, uint64_t rows, uint64_t cols, uint8_t role,
                    bool bf16) {
        C3PackStatsRecord r;
        if (bf16) {
            C3PackStatsBF16 a;
            a.begin(rows, cols, role);
            a.add_rows(data.data(), rows);
            a.finish(r);
        } else {
            C3PackStatsQ4G32 a;
            a.begin(rows, cols, role);
            a.add_rows(data.data(), rows);
            a.finish(r);
        }
        return r;
    };
    for (const bool zero5 : {false, true}) {
        std::vector<float> up, down;
        fill_unit_pair(up, down, zero5);
        const C3PackStatsRecord upr = count(pack_rows(up, 32), 32, 32, 1, false);
        const C3PackStatsRecord dnr = count(pack_rows(down, 32), 32, 32, 2, false);
        const C3PackStatsUnits u =
            c3_pack_stats_unit_counts(upr.sq, upr.sq_bad, dnr.sq, dnr.sq_bad);
        check_eq(static_cast<long long>(u.units), 32, "t10 units");
        check_eq(static_cast<long long>(u.zero_units), zero5 ? 2 : 1, "t10 zero_units");
        check_eq(static_cast<long long>(u.dead_units), 2, "t10 dead_units");
        check_eq(static_cast<long long>(u.weak_units), 3, "t10 weak_units");
        check_eq(static_cast<long long>(upr.zero_rows), 1, "t10 up zero_rows");
        check_eq(static_cast<long long>(upr.zero_cols), 0, "t10 up zero_cols");
        check_eq(static_cast<long long>(dnr.zero_rows), 0, "t10 down zero_rows");
        check_eq(static_cast<long long>(dnr.zero_cols), zero5 ? 1 : 0, "t10 down zero_cols");
    }
    {  // the same values stored as BF16 under .shared_experts. give the same counts
        std::vector<float> up, down;
        fill_unit_pair(up, down, false);
        const C3PackStatsRecord upr = count(bf16_bytes(up), 32, 32, 1, true);
        const C3PackStatsRecord dnr = count(bf16_bytes(down), 32, 32, 2, true);
        const C3PackStatsUnits u =
            c3_pack_stats_unit_counts(upr.sq, upr.sq_bad, dnr.sq, dnr.sq_bad);
        check_eq(static_cast<long long>(u.units), 32, "t10 bf16 units");
        check_eq(static_cast<long long>(u.zero_units), 1, "t10 bf16 zero_units");
        check_eq(static_cast<long long>(u.dead_units), 2, "t10 bf16 dead_units");
        check_eq(static_cast<long long>(u.weak_units), 3, "t10 bf16 weak_units");
    }
}

// The Part A review, held for Part B: a group whose scale is not finite is not zero. Its
// weights add nothing to the square sums, its unit is flagged (it counts in units only), and
// the median stays finite over the clean units. 64 units x 64 inputs: up row 9 holds a zero
// group and a broken-scale group; down row 3 (32 unit columns wide) holds a broken-scale
// group, so units 0..31 are flagged from the down side. Clean units 32..63: strengths 15744
// x 31 and 36736, med 15744, so zero, dead and weak all stay 0.
void test_units_badscale() {
    auto bad_group = [](std::vector<uint8_t>& out) {
        out.push_back(0x00);
        out.push_back(0x7C);  // scale +inf, low byte first
        for (int i = 0; i < kC3Q4NibbleBytes; ++i) out.push_back(0x11);  // 32 x q = +1
    };
    auto zero_group = [](std::vector<uint8_t>& out) {
        for (int i = 0; i < kC3Q4GroupBytes; ++i) out.push_back(0);
    };
    auto normal_group = [](std::vector<uint8_t>& out) {
        std::vector<float> w(32, 3.0f);
        w[0] = 7.0f;
        pack_row_of(w, out);
    };
    std::vector<uint8_t> up, down;
    for (int r = 0; r < 64; ++r) {
        if (r == 9) {
            zero_group(up);
            bad_group(up);
        } else {
            normal_group(up);
            normal_group(up);
        }
        if (r == 3) {
            bad_group(down);
            normal_group(down);
        } else {
            normal_group(down);
            normal_group(down);
        }
    }
    C3PackStatsQ4G32 au;
    au.begin(64, 64, 1);
    au.add_rows(up.data(), 64);
    C3PackStatsRecord upr;
    au.finish(upr);
    C3PackStatsQ4G32 ad;
    ad.begin(64, 64, 2);
    ad.add_rows(down.data(), 64);
    C3PackStatsRecord dnr;
    ad.finish(dnr);
    check_eq(static_cast<long long>(upr.zero_rows), 0, "badscale: up row 9 is not a zero row");
    check_eq(static_cast<long long>(dnr.zero_rows), 0, "badscale: down row 3 is not a zero row");
    check_eq(static_cast<long long>(upr.zero_cols), 0, "badscale: up zero_cols");
    check_eq(static_cast<long long>(dnr.zero_cols), 0, "badscale: down zero_cols");
    const C3PackStatsUnits u =
        c3_pack_stats_unit_counts(upr.sq, upr.sq_bad, dnr.sq, dnr.sq_bad);
    check_eq(static_cast<long long>(u.units), 64, "badscale units");
    check_eq(static_cast<long long>(u.zero_units), 0,
             "badscale zero_units (the flagged unit is not zero)");
    check_eq(static_cast<long long>(u.dead_units), 0, "badscale dead_units");
    check_eq(static_cast<long long>(u.weak_units), 0, "badscale weak_units");
    {  // the same rule for a BF16 weight that is not finite: one +inf weight in up
        std::vector<uint8_t> bup, bdown;
        for (int r = 0; r < 64; ++r)
            for (int c = 0; c < 64; ++c) {
                const uint16_t b = (r == 0 && c == 0) ? 0x7F80u : 0x3F80u;  // +inf, 1.0
                bup.push_back(static_cast<uint8_t>(b & 0xFFu));
                bup.push_back(static_cast<uint8_t>(b >> 8));
            }
        for (int i = 0; i < 64 * 64; ++i) {
            bdown.push_back(0x80);
            bdown.push_back(0x3F);  // 1.0
        }
        C3PackStatsBF16 a;
        a.begin(64, 64, 1);
        a.add_rows(bup.data(), 64);
        C3PackStatsRecord bu;
        a.finish(bu);
        C3PackStatsBF16 b;
        b.begin(64, 64, 2);
        b.add_rows(bdown.data(), 64);
        C3PackStatsRecord bd;
        b.finish(bd);
        const C3PackStatsUnits u2 =
            c3_pack_stats_unit_counts(bu.sq, bu.sq_bad, bd.sq, bd.sq_bad);
        check_eq(static_cast<long long>(u2.units), 64, "bf16 inf units");
        check_eq(static_cast<long long>(u2.zero_units), 0, "bf16 inf zero_units");
        check_eq(static_cast<long long>(u2.dead_units), 0, "bf16 inf dead_units");
        check_eq(static_cast<long long>(u2.weak_units), 0, "bf16 inf weak_units");
    }
}

// ---- reviewer 1: the accumulator agrees with itself across batch boundaries ----

void test_accumulator_split() {
    const uint64_t rows = 64, cols = 96;
    {  // Q4G32: alternating [7, 0, 3, 0, ...] groups, per-position scales, one all-zero row
        std::vector<uint8_t> packed;
        const float scales[3] = {0.5f, 1.0f, 2.0f};
        for (uint64_t r = 0; r < rows; ++r) {
            std::vector<float> w(static_cast<size_t>(cols), 0.0f);
            if (r == 3) {  // an all-zero row
                pack_row_of(w, packed);
                continue;
            }
            for (int g = 0; g < 3; ++g) {
                for (int j = 0; j < 32; ++j)
                    w[static_cast<size_t>(g * 32 + j)] =
                        (j % 2) == 0 ? scales[g] * (j % 4 == 0 ? 7.0f : 3.0f) : 0.0f;
            }
            pack_row_of(w, packed);
        }
        const C3PackStatsRecord whole = count_q4g32(packed, rows, cols);
        check(whole.zero_cols >= 48, "split q4: the alternating pattern zeroes half the columns");
        check_eq(static_cast<long long>(whole.zero_rows), 1, "split q4 zero_rows");
        const uint64_t row_bytes = c3_q4g32_row_bytes(static_cast<int>(cols));
        for (const uint64_t take : {uint64_t{1}, uint64_t{7}, rows - 8}) {
            C3PackStatsQ4G32 acc;
            acc.begin(rows, cols);
            acc.add_rows(packed.data(), take);
            acc.add_rows(packed.data() + take * row_bytes, rows - take);
            C3PackStatsRecord part;
            acc.finish(part);
            std::string why;
            check_msg(records_equal(whole, part, why),
                      "split q4 " + std::to_string(take) + "+" +
                          std::to_string(rows - take) + ": same record in every field" +
                          (why.empty() ? "" : " (" + why + ")"));
        }
    }
    {  // BF16: odd columns zero, one all-zero row, three distinct patterns
        std::vector<uint8_t> data;
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t c = 0; c < cols; ++c) {
                const uint16_t b = (r == 5 || (c % 2) == 1) ? 0x0000u : ((c % 4) == 0 ? 0x3C00u : 0x4000u);
                data.push_back(static_cast<uint8_t>(b & 0xFFu));
                data.push_back(static_cast<uint8_t>(b >> 8));
            }
        }
        const C3PackStatsRecord whole = count_bf16(data, rows, cols);
        check_eq(static_cast<long long>(whole.zero_cols), 48, "split bf16 zero_cols");
        check_eq(static_cast<long long>(whole.zero_rows), 1, "split bf16 zero_rows");
        check_eq(static_cast<long long>(whole.zero_weights), 3120,
                 "split bf16 zero_weights (63 rows x 48 odd zeros + the all-zero row 96)");
        const uint64_t row_bytes = cols * 2u;
        for (const uint64_t take : {uint64_t{1}, uint64_t{7}, rows - 8}) {
            C3PackStatsBF16 acc;
            acc.begin(rows, cols);
            acc.add_rows(data.data(), take);
            acc.add_rows(data.data() + take * row_bytes, rows - take);
            C3PackStatsRecord part;
            acc.finish(part);
            std::string why;
            check_msg(records_equal(whole, part, why),
                      "split bf16 " + std::to_string(take) + "+" +
                          std::to_string(rows - take) + ": same record in every field" +
                          (why.empty() ? "" : " (" + why + ")"));
        }
    }
}

// Splits a TSV into lines of cells.
std::vector<std::vector<std::string>> tsv_rows(const std::string& text) {
    std::vector<std::vector<std::string>> rows;
    size_t start = 0;
    while (start < text.size()) {
        const size_t nl = text.find('\n', start);
        if (nl == std::string::npos) break;
        const std::string line = text.substr(start, nl - start);
        std::vector<std::string> cells;
        size_t p = 0;
        while (true) {
            const size_t t = line.find('\t', p);
            if (t == std::string::npos) {
                cells.push_back(line.substr(p));
                break;
            }
            cells.push_back(line.substr(p, t - p));
            p = t + 1;
        }
        rows.push_back(std::move(cells));
        start = nl + 1;
    }
    return rows;
}

// ---- reviewer 2: the TSV's shape ----

size_t count_tabs(const std::string& line) {
    size_t n = 0;
    for (char c : line) n += (c == '\t');
    return n;
}

void test_tsv_shape() {
    std::vector<C3PackStatsRecord> rs;
    C3PackStatsRecord a;
    a.name = "backbone.layers.1.mixer.experts.0.up_proj.weight";
    a.kind = "moe_expert_up";
    a.dtype = 2;
    a.tensors = 1;
    a.rows = 2;
    a.cols = 64;
    a.weights = 128;
    a.groups = 4;
    a.bytes = 72;
    a.code[15] = 2;
    a.code[8] = 126;
    a.zero_weights = 126;
    a.live_groups = 4;
    a.levels_sum = 8;
    a.counted_rows = a.counted_codes = true;
    C3PackStatsRecord b = a;
    b.name = "backbone.layers.1.mixer.gate.e_score_correction_bias";
    b.kind = "router_bias";
    b.dtype = 0;
    b.rows = 128;
    b.cols = 1;
    b.weights = 128;
    b.groups = 0;
    b.bytes = 512;
    for (int i = 0; i < 16; ++i) b.code[i] = 0;
    b.zero_weights = 0;
    b.live_groups = 0;
    b.levels_sum = 0;
    b.counted_rows = b.counted_codes = false;
    rs.push_back(a);
    rs.push_back(b);
    const std::string tsv = c3_pack_stats_tsv_text(rs);
    size_t start = 0, lines = 0;
    while (start <= tsv.size()) {
        const size_t nl = tsv.find('\n', start);
        if (nl == std::string::npos) break;
        const std::string line = tsv.substr(start, nl - start);
        ++lines;
        std::string msg = "tsv line " + std::to_string(lines) + " has 50 tabs (51 columns)";
        check_eq(static_cast<long long>(count_tabs(line)), 50, msg);
        start = nl + 1;
    }
    check_eq(static_cast<long long>(lines), 6, "tsv lines: header + 2 tensors + 2 kinds + total");
    // the header's first cells and the level cells
    check(tsv.rfind("level\tname\tkind\tdtype\t", 0) == 0, "tsv header starts level/name/kind/dtype");
    check(tsv.find("\tunpaired\n") != std::string::npos, "tsv header ends with unpaired");
    // the total row (the last line): dtype is "mixed" (2 and 0), rows and cols are 0
    const std::vector<std::vector<std::string>> cells = tsv_rows(tsv);
    check(cells.size() == 6, "tsv_rows splits all six lines");
    if (cells.size() == 6) {
        check(cells.back()[0] == "total" && cells.back()[1] == "total",
              "the last row is the total row");
        check(cells.back()[3] == "mixed", "the total row's dtype is mixed");
        check(cells.back()[5] == "0" && cells.back()[6] == "0",
              "the total row's rows and cols are 0");
        check(cells[3][3] == "2" && cells[4][3] == "0",
              "the kind rows keep their tensors' dtype");
    }
}

// ---- test 9 (+ reviewer 3 and 4): the tiny pack, the gaps, the absurd header ----

struct TestTensor {
    std::string name;
    uint8_t dtype;
    uint64_t rows, cols;
    std::vector<uint8_t> data;
};

// Assembles a pack: the table lists tensors in table_order; the data sits in data_order with
// gap_bytes between slots (and 48-byte gaps prove positions come from data_offset).
std::vector<uint8_t> build_pack(const std::vector<TestTensor>& ts,
                                const std::vector<size_t>& table_order,
                                const std::vector<size_t>& data_order, uint64_t gap_bytes) {
    const size_t n = ts.size();
    std::vector<uint64_t> off(n, 0);
    uint64_t cur = kC3Q4HeaderBytes + n * kC3Q4EntryBytes;
    for (size_t i = 0; i < data_order.size(); ++i) {
        off[data_order[i]] = cur;
        cur += ts[data_order[i]].data.size() + gap_bytes;
    }
    uint64_t end = kC3Q4HeaderBytes + n * kC3Q4EntryBytes;
    for (size_t i = 0; i < n; ++i) end = std::max(end, off[i] + ts[i].data.size());
    std::vector<uint8_t> pack(static_cast<size_t>(end), 0);
    std::vector<uint8_t> head;
    c3_q4g32_pack_header_append(head, static_cast<uint32_t>(n));
    for (size_t i = 0; i < table_order.size(); ++i) {
        const TestTensor& t = ts[table_order[i]];
        C3Q4PackEntry e;
        e.name = t.name;
        e.rows = static_cast<uint32_t>(t.rows);
        e.cols = static_cast<uint32_t>(t.cols);
        e.dtype = t.dtype;
        e.data_offset = off[table_order[i]];
        e.data_bytes = t.data.size();
        std::string err;
        if (!c3_q4g32_pack_entry_append(head, e, err)) {
            std::fprintf(stderr, "FAIL: the test's own entry did not append: %s\n", err.c_str());
            ++g_fails;
        }
    }
    std::memcpy(pack.data(), head.data(), head.size());
    for (size_t i = 0; i < n; ++i)
        std::memcpy(pack.data() + off[i], ts[i].data.data(), ts[i].data.size());
    return pack;
}

std::vector<TestTensor> make_test9_tensors() {
    std::vector<TestTensor> ts;
    {  // the router bias: FP32, flat 128 x 1
        TestTensor t;
        t.name = "backbone.layers.1.mixer.gate.e_score_correction_bias";
        t.dtype = kC3Q4DtypeFP32;
        t.rows = 128;
        t.cols = 1;
        t.data.resize(128 * 4);
        for (int i = 0; i < 128; ++i) {
            const float v = static_cast<float>(i % 7) - 3.0f;
            std::memcpy(t.data.data() + 4 * i, &v, 4);
        }
        ts.push_back(std::move(t));
    }
    // the routed pair and the BF16 shared pair, rows of [7, 3 x 31] (twice per 64-wide row)
    auto q4_data = [] {
        std::vector<uint8_t> d;
        std::vector<float> w(64, 3.0f);
        w[0] = 7.0f;
        w[32] = 7.0f;
        for (int i = 0; i < 64; ++i) pack_row_of(w, d);
        return d;
    };
    auto bf16_data = [] {
        std::vector<uint8_t> d;
        for (int i = 0; i < 64 * 64; ++i) {
            const uint16_t b = (i % 2) == 0 ? 0x3C00u : 0x0000u;  // half zeros, half 1.0
            d.push_back(static_cast<uint8_t>(b & 0xFFu));
            d.push_back(static_cast<uint8_t>(b >> 8));
        }
        return d;
    };
    ts.push_back({"backbone.layers.1.mixer.experts.0.up_proj.weight", kC3Q4DtypeQ4G32, 64, 64,
                  q4_data()});
    ts.push_back({"backbone.layers.1.mixer.experts.0.down_proj.weight", kC3Q4DtypeQ4G32, 64, 64,
                  q4_data()});
    ts.push_back({"backbone.layers.1.mixer.shared_experts.up_proj.weight", kC3Q4DtypeBF16, 64, 64,
                  bf16_data()});
    ts.push_back({"backbone.layers.1.mixer.shared_experts.down_proj.weight", kC3Q4DtypeBF16, 64, 64,
                  bf16_data()});
    return ts;
}

// One walk's records, keyed by name.
std::vector<C3PackStatsRecord> walk_bytes(const std::vector<uint8_t>& pack, std::string& err) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    std::filesystem::create_directories(dir);
    const std::filesystem::path file = dir / "c3_pack_stats_test_pack.c3q";
    {
        std::ofstream f(file, std::ios::binary);
        f.write(reinterpret_cast<const char*>(pack.data()),
                static_cast<std::streamsize>(pack.size()));
    }
    C3PackStatsOptions opt;
    std::vector<C3PackStatsRecord> out;
    if (!c3_pack_stats_read_pack(file.string(), opt, out, err)) {
        std::fprintf(stderr, "walk_bytes: read_pack failed: %s\n", err.c_str());
        out.clear();
    }
    std::error_code ec;
    std::filesystem::remove(file, ec);
    return out;
}

const C3PackStatsRecord* find_by_name(const std::vector<C3PackStatsRecord>& rs,
                                      const char* name) {
    for (const C3PackStatsRecord& r : rs)
        if (r.name == name) return &r;
    return nullptr;
}

void test_pack_walk() {
    const std::vector<TestTensor> ts = make_test9_tensors();
    std::vector<size_t> order;
    for (size_t i = 0; i < ts.size(); ++i) order.push_back(i);
    const std::vector<uint8_t> pack = build_pack(ts, order, order, 0);

    // the straightforward walk
    std::string err;
    const std::vector<C3PackStatsRecord> rs = walk_bytes(pack, err);
    check(rs.size() == 5, "t9 all five entries are kept");
    if (rs.size() != 5) return;
    const C3PackStatsRecord* up = find_by_name(rs, ts[1].name.c_str());
    const C3PackStatsRecord* down = find_by_name(rs, ts[2].name.c_str());
    const C3PackStatsRecord* sup = find_by_name(rs, ts[3].name.c_str());
    const C3PackStatsRecord* bias = find_by_name(rs, ts[0].name.c_str());
    check(up != nullptr && up->kind == "moe_expert_up", "t9 up kind");
    check(down != nullptr && down->kind == "moe_expert_down", "t9 down kind");
    check(sup != nullptr && sup->kind == "moe_shared", "t9 shared kind");
    check(bias != nullptr && bias->kind == "router_bias", "t9 bias kind");
    check_eq(static_cast<long long>(up->weights), 4096, "t9 up weights");
    check_eq(static_cast<long long>(up->groups), 128, "t9 up groups");
    check_eq(static_cast<long long>(up->bytes), 2304, "t9 up bytes");
    check_eq(static_cast<long long>(up->code[15]), 128, "t9 up c_p7");   // 2 per row x 64 rows
    check_eq(static_cast<long long>(up->code[11]), 3968, "t9 up c_3");   // 62 per row x 64 rows
    check_eq(static_cast<long long>(up->live_groups), 128, "t9 up live_groups");
    check_eq(static_cast<long long>(up->levels_sum), 256, "t9 up levels_sum");
    check_eq(static_cast<long long>(up->outlier_groups), 128, "t9 up outlier_groups");
    check_eq(static_cast<long long>(sup->zero_weights), 2048, "t9 shared zero_weights");
    check_eq(static_cast<long long>(sup->zero_cols), 32, "t9 shared zero_cols");
    check_eq(static_cast<long long>(sup->zero_rows), 0, "t9 shared zero_rows");
    check_eq(static_cast<long long>(bias->weights), 128, "t9 bias weights");
    check_eq(static_cast<long long>(bias->bytes), 512, "t9 bias bytes");
    check(bias->counted_codes == false, "t9 bias is not counted");

    // kind and total add up (weights and bytes)
    const std::string tsv = c3_pack_stats_tsv_text(rs);
    const std::vector<std::vector<std::string>> rows = tsv_rows(tsv);
    const auto cell_u = [](const std::vector<std::string>& r, int i) {
        return std::strtoull(r[static_cast<size_t>(i)].c_str(), nullptr, 10);
    };
    uint64_t sum_w = 0, sum_b = 0;
    uint64_t kind_w = 0, kind_b = 0;
    for (const auto& r : rows) {
        if (r[0] == "kind") {
            kind_w += cell_u(r, 7);
            kind_b += cell_u(r, 9);
        }
        if (r[0] == "total") {
            sum_w = cell_u(r, 7);
            sum_b = cell_u(r, 9);
            check(r[3] == "mixed", "t9 the total row's dtype is mixed");
        }
    }
    check_eq(static_cast<long long>(kind_w), static_cast<long long>(sum_w),
             "t9 the kinds' weights add up to the total");
    check_eq(static_cast<long long>(kind_b), static_cast<long long>(sum_b),
             "t9 the kinds' bytes add up to the total");
    check_eq(static_cast<long long>(sum_w), 16512, "t9 the total weights");
    check_eq(static_cast<long long>(sum_b), 21504, "t9 the total bytes");

    // two walks give the same TSV text
    std::string err2;
    const std::vector<C3PackStatsRecord> rs2 = walk_bytes(pack, err2);
    check(c3_pack_stats_tsv_text(rs2) == tsv, "t9 two walks give the same TSV text");

    // the file cut short by one byte gives the bad-pack error
    {
        const std::filesystem::path dir = std::filesystem::temp_directory_path();
        const std::filesystem::path file = dir / "c3_pack_stats_test_short.c3q";
        {
            std::ofstream f(file, std::ios::binary);
            f.write(reinterpret_cast<const char*>(pack.data()),
                    static_cast<std::streamsize>(pack.size() - 1));
        }
        C3PackStatsOptions opt;
        std::vector<C3PackStatsRecord> out;
        std::string e;
        const bool ok = c3_pack_stats_read_pack(file.string(), opt, out, e);
        std::error_code ec;
        std::filesystem::remove(file, ec);
        check(!ok, "t9 a file cut short by one byte is refused");
        check(!e.empty() && e.find('\n') == std::string::npos,
              "t9 the bad-pack reason is one line");
    }

    // reviewer 4: 48-byte gaps and the data stored in another order than the table lists it -
    // a position worked out from the neighbour gives wrong counts.
    std::vector<size_t> data_order{4, 3, 2, 1, 0};
    const std::vector<uint8_t> pack_gapped = build_pack(ts, order, data_order, 48);
    std::string errg;
    const std::vector<C3PackStatsRecord> rsg = walk_bytes(pack_gapped, errg);
    check(rsg.size() == 5, "t9 gaps: all five entries are kept");
    if (rsg.size() == 5) {
        bool same = true;
        std::string why;
        for (size_t i = 0; i < 5; ++i) {
            const C3PackStatsRecord* a = find_by_name(rs, ts[i].name.c_str());
            const C3PackStatsRecord* b = find_by_name(rsg, ts[i].name.c_str());
            if (a == nullptr || b == nullptr || !records_equal(*a, *b, why)) {
                same = false;
                why = ts[i].name + ": " + why;
                break;
            }
        }
        check_msg(same, "t9 gaps: the same counts whatever the layout" +
                            (same ? "" : " (" + why + ")"));
    }

    // reviewer 3: a 24-byte file claiming 4,294,967,295 tensors must fail before any read
    {
        std::vector<uint8_t> absurd(kC3Q4HeaderBytes, 0);
        std::vector<uint8_t> head;
        c3_q4g32_pack_header_append(head, 0xFFFFFFFFu);
        std::memcpy(absurd.data(), head.data(), head.size());
        const std::filesystem::path dir = std::filesystem::temp_directory_path();
        const std::filesystem::path file = dir / "c3_pack_stats_test_absurd.c3q";
        {
            std::ofstream f(file, std::ios::binary);
            f.write(reinterpret_cast<const char*>(absurd.data()),
                    static_cast<std::streamsize>(absurd.size()));
        }
        C3PackStatsOptions opt;
        std::vector<C3PackStatsRecord> out;
        std::string e;
        const bool ok = c3_pack_stats_read_pack(file.string(), opt, out, e);
        std::error_code ec;
        std::filesystem::remove(file, ec);
        check(!ok, "t9 an absurd tensor count is refused");
        check(!e.empty() && e.find('\n') == std::string::npos,
              "t9 the absurd-header reason is one line");
    }
}

// ---- the command line (reviewer 7; needs argv[1] = the built c3_pack_stats binary) ----

#ifndef _WIN32
int run_cmd(const std::string& cmd, const std::string& err_file) {
    const int rc = std::system((cmd + " 2>" + err_file).c_str());
    return rc == -1 ? -1 : rc / 256;  // wait() encoding; std::system's shell gives exit<<8
}

size_t err_lines(const std::string& err_file) {
    std::ifstream f(err_file);
    size_t n = 0;
    std::string line;
    while (std::getline(f, line)) n += line.empty() ? 0 : 1;
    return n;
}
#endif

void test_cli(const char* tool) {
#ifndef _WIN32
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::string tmp = dir.string() + "/c3_pack_stats_cli";
    std::filesystem::create_directories(tmp);
    const std::string tool_q = "\"" + std::string(tool) + "\"";
    const std::string errf = tmp + "/stderr.txt";

    {  // --help: exit 0
        const std::string cmd = tool_q + " --help";
        check_eq(run_cmd(cmd, errf), 0, "cli: --help exits 0");
    }
    {  // no arguments: exit 2
        check_eq(run_cmd(tool_q, errf), 2, "cli: no arguments exits 2");
    }
    {  // an unknown flag: exit 2
        const std::string cmd = tool_q + " somewhere.c3q --bogus";
        check_eq(run_cmd(cmd, errf), 2, "cli: an unknown flag exits 2");
    }

    // the packs the CLI cases need
    const std::vector<TestTensor> ts = make_test9_tensors();
    std::vector<size_t> order;
    for (size_t i = 0; i < ts.size(); ++i) order.push_back(i);
    const std::vector<uint8_t> pack = build_pack(ts, order, order, 0);
    const std::string good = tmp + "/good.c3q";
    {
        std::ofstream f(good, std::ios::binary);
        f.write(reinterpret_cast<const char*>(pack.data()),
                static_cast<std::streamsize>(pack.size()));
    }
    const std::string short_pack = tmp + "/short.c3q";
    {
        std::ofstream f(short_pack, std::ios::binary);
        f.write(reinterpret_cast<const char*>(pack.data()),
                static_cast<std::streamsize>(pack.size() - 1));
    }

    {  // a truncated pack: exit 1 and exactly one line on stderr
        const std::string cmd = tool_q + " \"" + short_pack + "\"";
        check_eq(run_cmd(cmd, errf), 1, "cli: a bad pack exits 1");
        check_eq(static_cast<long long>(err_lines(errf)), 1, "cli: the bad-pack reason is one line");
    }
    {  // a good run with --tsv: exit 0 and a file with the 51-column header
        const std::string out = tmp + "/out.tsv";
        const std::string cmd = tool_q + " \"" + good + "\" --tsv \"" + out + "\"";
        check_eq(run_cmd(cmd, errf), 0, "cli: a good run exits 0");
        std::ifstream f(out);
        std::string line;
        std::getline(f, line);
        check_eq(static_cast<long long>(count_tabs(line)), 50, "cli: the tsv header has 50 tabs");
        std::error_code ec;
        std::filesystem::remove(out, ec);
    }
    {  // --only keeps the matching entries: 2 tensor rows (the routed pair), the other kinds gone
        const std::string out = tmp + "/only.tsv";
        const std::string cmd = tool_q + " \"" + good + "\" --only mixer.experts. --tsv \"" + out + "\"";
        check_eq(run_cmd(cmd, errf), 0, "cli: --only run exits 0");
        std::ifstream f(out);
        size_t tensor_rows = 0;
        std::string line;
        std::getline(f, line);  // the header
        while (std::getline(f, line)) tensor_rows += (line.rfind("tensor\t", 0) == 0);
        check_eq(static_cast<long long>(tensor_rows), 2, "cli: --only keeps the two routed tensors");
        std::error_code ec;
        std::filesystem::remove(out, ec);
    }
    {  // --only with no match: exit 0, the header row only
        const std::string out = tmp + "/none.tsv";
        const std::string cmd = tool_q + " \"" + good + "\" --only no_such_tensor --tsv \"" + out + "\"";
        check_eq(run_cmd(cmd, errf), 0, "cli: --only with no match exits 0");
        std::ifstream f(out);
        size_t lines = 0;
        std::string line;
        while (std::getline(f, line)) ++lines;
        check_eq(static_cast<long long>(lines), 1, "cli: --only with no match leaves the header only");
        std::error_code ec;
        std::filesystem::remove(out, ec);
    }
    {  // a --tsv path in a folder that does not exist: exit 1, one line, not a silent success
        const std::string cmd = tool_q + " \"" + good + "\" --tsv \"" + tmp + "/no_such_dir/x.tsv\"";
        check_eq(run_cmd(cmd, errf), 1, "cli: an unwritable --tsv exits 1");
        check_eq(static_cast<long long>(err_lines(errf)), 1,
                 "cli: the unwritable-tsv reason is one line");
    }
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
#else
    (void)tool;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    test_single_group_pins();
    test_hand_bytes_pins();
    test_scale_variance();
    test_gaussian_bands();
    test_unit_counters();
    test_units_badscale();
    test_accumulator_split();
    test_tsv_shape();
    test_pack_walk();
    if (argc > 1) test_cli(argv[1]);
    std::printf("c3_pack_stats_test: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
