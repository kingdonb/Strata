// engine/src/cascade3/c3_path_parity_test.cpp - the --path-parity report arithmetic, on the CPU
// (no model, no GPU): the top-2 read's tie-break and gap, the per-file report's counters,
// flip records and max/mean abs on hand-checkable synthetic rows, and the dump mode's
// routing-id copy-out over chunks of unequal length.
#include "c3_path_parity.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata::cascade3;

static int g_failures = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

static bool near(float a, float b, float eps = 1e-6f) {
    return std::fabs(a - b) <= eps;
}

static void test_top2() {
    std::printf("c3_path_parity_test: the top-2 read\n");
    {
        std::vector<float> row = {1.0f, 5.0f, 3.0f, -2.0f};
        const C3PathTop2 t = c3_path_top2(row.data(), row.size());
        check(t.top1 == 1, "clear winner: the argmax id");
        check(near(t.gap, 2.0f), "clear winner: gap = top1 - top2");
    }
    {
        // An exact tie between ids 2 and 7: the lower id wins, the gap is 0.
        std::vector<float> row = {0.0f, 1.0f, 4.0f, 4.0f};
        const C3PathTop2 t = c3_path_top2(row.data(), row.size());
        check(t.top1 == 2, "exact tie: the lower id wins");
        check(t.gap == 0.0f, "exact tie: gap 0");
    }
    {
        // A tie against the first element: id 0 wins over the equal later value.
        std::vector<float> row = {3.0f, -1.0f, 3.0f, 2.0f};
        const C3PathTop2 t = c3_path_top2(row.data(), row.size());
        check(t.top1 == 0, "tie with element 0: id 0 wins");
        check(t.gap == 0.0f, "tie with element 0: gap 0");
    }
    {
        // A near-tie: a small positive gap survives the scan.
        std::vector<float> row = {1.0f, 2.0f, 2.0f + 1e-4f, 0.0f};
        const C3PathTop2 t = c3_path_top2(row.data(), row.size());
        check(t.top1 == 2, "near-tie: the true argmax id");
        check(near(t.gap, 1e-4f), "near-tie: the small gap");
    }
    {
        // The runner-up sits before the winner.
        std::vector<float> row = {9.0f, 0.0f, 10.0f, 1.0f};
        const C3PathTop2 t = c3_path_top2(row.data(), row.size());
        check(t.top1 == 2 && near(t.gap, 1.0f), "runner-up before the winner");
    }
    {
        // Element 0 is the clear winner: the runner-up is among the later elements, and it
        // may sit right behind id 0 or at the end of the row.
        std::vector<float> row = {5.0f, 1.0f, 2.0f};
        const C3PathTop2 t = c3_path_top2(row.data(), row.size());
        check(t.top1 == 0 && near(t.gap, 3.0f), "element 0 wins: gap = 5 - 2");
        std::vector<float> next = {5.0f, 4.5f, 2.0f};
        const C3PathTop2 u = c3_path_top2(next.data(), next.size());
        check(u.top1 == 0 && near(u.gap, 0.5f), "element 0 wins, runner-up next to it: gap 0.5");
        std::vector<float> pair = {-1.0f, -3.0f};
        const C3PathTop2 v = c3_path_top2(pair.data(), pair.size());
        check(v.top1 == 0 && near(v.gap, 2.0f), "element 0 wins, two negative elements: gap 2");
    }
    {
        std::vector<float> row = {7.5f};
        const C3PathTop2 t = c3_path_top2(row.data(), row.size());
        check(t.top1 == 0 && t.gap == 0.0f, "single-element row: id 0, gap 0");
    }
}

static void test_report() {
    std::printf("c3_path_parity_test: the per-file report\n");
    // vocab 4. Both rows' argmax is id 1 at position 0 (no flip); at position 1 the decode
    // row's argmax is id 1 (gap 0.4) and the prefill row's is id 2 (gap 0.3) - a near-tie
    // flip, the shape the real run looks for. Every number below is hand-checkable.
    std::vector<float> d0 = {0.0f, 5.0f, 1.0f, 0.0f};
    std::vector<float> p0 = {0.0f, 4.5f, 1.0f, 0.0f};  // argmax 1 both; row sum 0.5
    std::vector<float> d1 = {0.0f, 5.0f, 4.6f, 0.0f};
    std::vector<float> p1 = {0.0f, 4.4f, 4.7f, 0.0f};  // flip 1 -> 2; row max 0.6, sum 0.7
    C3PathReport r;
    r.add(0, d0.data(), p0.data(), 4);
    r.add(1, d1.data(), p1.data(), 4);
    check(r.positions == 2, "positions counted");
    check(r.flips == 1, "one flip");
    check(near(static_cast<float>(r.max_abs), 0.6f), "overall max_abs = the flip row's 0.6");
    check(near(static_cast<float>(r.mean_abs(4)), 1.2 / 8.0),
          "mean_abs = sum_abs / (positions * vocab) = 1.2/8");
    check(r.pos_min_gap.size() == 2 && near(r.pos_min_gap[0], 3.5f),
          "pos_min_gap[0] = min(4, 3.5)");
    check(near(r.pos_min_gap[1], 0.3f), "pos_min_gap[1] = min(0.4, 0.3)");
    check(r.flip_records.size() == 1, "one flip record");
    if (!r.flip_records.empty()) {
        const C3PathFlip& f = r.flip_records[0];
        check(f.pos == 1 && f.decode_id == 1 && f.prefill_id == 2, "flip record: pos and ids");
        check(near(f.decode_gap, 0.4f) && near(f.prefill_gap, 0.3f),
              "flip record: the two gaps");
        check(near(f.row_max_abs, 0.6f), "flip record: the row max_abs");
    }
    // The flip-record cap: 40 flip positions on a 3-wide vocab, only the first 32 kept.
    std::vector<float> da = {0.0f, 2.0f, 1.0f}, pa = {1.0f, 2.0f, 3.0f};
    C3PathReport r2;
    for (size_t i = 0; i < 40; ++i) r2.add(i, da.data(), pa.data(), 3);
    check(r2.flips == 40, "the counters cover every position past the cap");
    check(r2.flip_records.size() == C3PathReport::kMaxFlipRecords,
          "the flip records cap at kMaxFlipRecords");
    check(r2.flip_records.front().pos == 0 && r2.flip_records.back().pos == 31,
          "the kept records are the file-order head");
}

static void test_chunk_routes() {
    std::printf("c3_path_parity_test: the dump mode's routing ids, chunk by chunk\n");
    // 3 MoE blocks, 2 ids a position; a 7-position prompt in chunks of 3, 3 and 1, the staging
    // buffer sized for a full chunk and reused, as the mode does. Every id names its own
    // [block][position][k], so an id in the wrong place or a missing one shows.
    const size_t n_moe = 3, n = 7, chunk = 3, k_topk = 2;
    const auto id = [](size_t b, size_t p, size_t k) {
        return static_cast<int>(1000 * (b + 1) + 10 * p + k);
    };
    std::vector<int> staged(n_moe * chunk * k_topk, 0), ids(n_moe * n * k_topk, 0);
    for (size_t pos = 0; pos < n; pos += chunk) {
        const size_t take = std::min(chunk, n - pos);
        for (size_t b = 0; b < n_moe; ++b)  // the engine's write: the chunk's own stride
            for (size_t i = 0; i < take; ++i)
                for (size_t k = 0; k < k_topk; ++k)
                    staged[(b * take + i) * k_topk + k] = id(b, pos + i, k);
        c3_path_put_chunk_routes(ids.data(), staged.data(), n_moe, n, pos, take, k_topk);
    }
    size_t wrong = 0;
    for (size_t b = 0; b < n_moe; ++b)
        for (size_t p = 0; p < n; ++p)
            for (size_t k = 0; k < k_topk; ++k)
                if (ids[(b * n + p) * k_topk + k] != id(b, p, k)) ++wrong;
    check(wrong == 0, "every [block][position][k] holds its own id (3 + 3 + 1 positions)");
}

int main() {
    test_top2();
    test_report();
    test_chunk_routes();
    std::printf(g_failures == 0 ? "c3_path_parity_test: all ok\n"
                                : "c3_path_parity_test: %d FAILURES\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
