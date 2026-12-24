// engine/src/cascade3/c3_path_parity.hpp - the --path-parity report's arithmetic.
//
// The mode compares, per prompt position, the logits row the decode path produced
// (decode_step, the per-token GEMV) against the row the chunked prefill path produced (the
// batched-GEMM trunk plus the same decode-shaped lm_head tail). This header holds the pure
// row math both sides of that comparison need - the top-2 read, the per-file report
// accumulator and the dump mode's routing-id copy-out - so a CPU test can pin it without a
// GPU. The mode itself lives in c3_main.cpp (run_path_parity_gpu); the rows come from the
// engine's prefill_chunk_rows.
#ifndef STRATA_CASCADE3_C3_PATH_PARITY_HPP
#define STRATA_CASCADE3_C3_PATH_PARITY_HPP

#include <algorithm>
#include <cstddef>
#include <vector>

namespace strata::cascade3 {

// One row's top-2 read: the argmax id and the gap between the top two logits. Ties go to the
// lower id - the engine's own greedy tie-break, the same rule tools/cascade3_pack_compare.py
// applies to its top-1 agreement column. gap is 0 on an exact tie and for a one-element row.
struct C3PathTop2 {
    int top1 = 0;
    float gap = 0.0f;
};

inline C3PathTop2 c3_path_top2(const float* row, size_t n) {
    C3PathTop2 t;
    if (n == 0) return t;
    // The runner-up starts at element 1, not at element 0: when id 0 is the winner, no later
    // element displaces it, and a runner-up equal to the winner would read as a tie.
    float best = row[0], second = n > 1 ? row[1] : row[0];
    size_t best_i = 0;
    for (size_t i = 1; i < n; ++i) {
        const float v = row[i];
        if (v > best) {
            second = best;
            best = v;
            best_i = i;
        } else if (v > second) {
            second = v;
        }
    }
    t.top1 = static_cast<int>(best_i);
    t.gap = best - second;
    return t;
}

// One top-1 flip's record (a position where the two paths' argmax ids differ). The gaps are
// each path's own top1-minus-top2 at that position; row_max_abs is that row pair's max
// |decode - prefill|.
struct C3PathFlip {
    size_t pos = 0;
    int decode_id = 0, prefill_id = 0;
    float decode_gap = 0.0f, prefill_gap = 0.0f;
    float row_max_abs = 0.0f;
};

// The per-file accumulator: add() one position at a time, then read the counters. The flip
// records cap at kMaxFlipRecords (the printer shows what it holds plus a "... N more" line);
// the counters and the overall max/mean always cover every position. pos_min_gap holds one
// float per position - the smaller of the two paths' gaps there - for the near-ties reading
// (the tool computes its own percentiles over it).
struct C3PathReport {
    static constexpr size_t kMaxFlipRecords = 32;

    size_t positions = 0;
    size_t flips = 0;
    double max_abs = 0.0;
    double sum_abs = 0.0;
    float flip_gap_min = 0.0f, flip_gap_max = 0.0f;  // every flip's min-gap bounds (the
    std::vector<C3PathFlip> flip_records;            // near-ties reading; not cap-limited)
    std::vector<float> pos_min_gap;

    void add(size_t pos, const float* decode_row, const float* prefill_row, size_t vocab) {
        ++positions;
        const C3PathTop2 da = c3_path_top2(decode_row, vocab);
        const C3PathTop2 pa = c3_path_top2(prefill_row, vocab);
        float row_max = 0.0f;
        double row_sum = 0.0;
        for (size_t i = 0; i < vocab; ++i) {
            const double d = static_cast<double>(decode_row[i]) -
                             static_cast<double>(prefill_row[i]);
            const double ad = d < 0 ? -d : d;
            if (ad > row_max) row_max = static_cast<float>(ad);
            row_sum += ad;
        }
        if (row_max > max_abs) max_abs = row_max;
        sum_abs += row_sum;
        pos_min_gap.push_back(da.gap < pa.gap ? da.gap : pa.gap);
        if (da.top1 != pa.top1) {
            ++flips;
            const float fg = da.gap < pa.gap ? da.gap : pa.gap;
            if (flips == 1 || fg < flip_gap_min) flip_gap_min = fg;
            if (fg > flip_gap_max) flip_gap_max = fg;
            if (flip_records.size() < kMaxFlipRecords)
                flip_records.push_back({pos, da.top1, pa.top1, da.gap, pa.gap, row_max});
        }
    }

    double mean_abs(size_t vocab) const {
        const double n = static_cast<double>(positions) * static_cast<double>(vocab);
        return n > 0 ? sum_abs / n : 0.0;
    }
};

// The dump mode's routing ids, one prefill chunk at a time. The engine writes a chunk's ids at
// that chunk's own stride, [n_moe][take][k_topk] (C3BlockCapture::route_ids), from the start of
// the buffer it was given; the dump file is [n_moe][n][k_topk] over the whole prompt. This
// copies the chunk that starts at prompt position pos into its place in the file's layout.
inline void c3_path_put_chunk_routes(int* prompt_ids, const int* chunk_ids, size_t n_moe, size_t n,
                                     size_t pos, size_t take, size_t k_topk) {
    for (size_t b = 0; b < n_moe; ++b)
        std::copy_n(chunk_ids + b * take * k_topk, take * k_topk,
                    prompt_ids + (b * n + pos) * k_topk);
}

}  // namespace strata::cascade3

#endif  // STRATA_CASCADE3_C3_PATH_PARITY_HPP
