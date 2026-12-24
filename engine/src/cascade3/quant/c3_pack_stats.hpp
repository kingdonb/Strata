// engine/src/cascade3/quant/c3_pack_stats.hpp - a CPU-only statistics reader for .c3q packs
// (c3_pack_stats, tickets 001128 Part A and 001134 Part B). It counts how a pack's Q4G32 codes
// and FP16 scales are used, which rows and columns decode to zero, and how many of the experts'
// units are zero, dead or weak; it runs no model, needs no GPU and changes no pack. Header-only,
// std-only, includes only c3_q4g32.hpp (the format and the container).
//
// Units: one unit of an expert is a row of its up matrix and the same column of its down matrix,
// so it belongs to the pair and not to one tensor. The accumulators sum the squares of the
// decoded weights (up per row, down per column) and the walk brings the two sides together. The
// TSV shows units, zero_units, dead_units and weak_units at the levels that own whole pairs:
// `expert`, `block` (the block's routed experts), the kind `moe_shared`, and `total`. They stay 0
// at `tensor`, `block_role` and the kinds of one side. `unpaired` counts tensors without a
// partner; it is set on the tensor and adds up at every level.
//
// Reading rules (ticket step 5): every dtype-2 (Q4G32) entry gets the full counters; a dtype-1
// (BF16) entry with ".shared_experts." in the name gets zero_weights, zero_rows, zero_cols and
// the unit counters; a dtype-0 entry with "e_score_correction" gets the router line; every other
// entry is name, dtype and bytes only. Dtypes 3-5 are not decoded.
//
// Decode (ticket step 6): BF16 widens the 16 bits into the top half of a float. Q4G32 takes
// s = c3_fp16_unpack(the group's FP16 bits), q = (nibble ^ 8) - 8, weight = q * s. Nibble
// 0x8 is -8 and 0x0 is 0 (the comment at c3_q4g32.hpp:20 mis-states this; the decode wins).
// A weight "decodes to zero" when q == 0 or s == 0 - a scale-0 group's nibbles still count by
// their decoded value, so they are zero weights and never decrement the non-zero column and
// row tallies. A group whose s is not finite counts in the code counts and in badscale_groups
// and nowhere else; its weights count as not zero, also for zero_rows and zero_cols.
//
// The three variances var_row, var_col and var_resid are in OCTAVES SQUARED (the printed
// heading says so too), not octaves.
#pragma once

#include "c3_q4g32.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace strata::cascade3 {
namespace quant {

// ---- the record (one per tensor; merged copies aggregate) ----

struct C3PackStatsRecord {
    std::string name;
    std::string kind;
    uint8_t dtype = 0;
    bool dtype_mixed = false;  // merged only: the merged tensors' dtypes disagree
    uint64_t tensors = 0;      // 1 on a tensor record, the merged count otherwise
    uint64_t rows = 0, cols = 0, weights = 0, groups = 0, bytes = 0;
    uint64_t code[16] = {};  // c_n8 .. c_0 .. c_p7, index q + 8
    uint64_t zero_weights = 0, zero_groups = 0, scale0_groups = 0, badscale_groups = 0;
    uint64_t live_groups = 0, levels_sum = 0, few_level_groups = 0;
    uint64_t outlier_groups = 0, one_sided_groups = 0;
    uint64_t zero_rows = 0, zero_cols = 0;
    double h_code = 0, log2s_min = 0, log2s_max = 0, log2s_std = 0;
    double var_row = 0, var_col = 0, var_resid = 0, h_scale = 0, alloc_gain = 0;
    // Filled at the levels that own a pair; a tensor record keeps the first four at 0. unpaired
    // is a tensor-level flag and rolls up through the merges.
    uint64_t units = 0, zero_units = 0, dead_units = 0, weak_units = 0, unpaired = 0;
    // The bytes a repack without the dead units could free (stdout only, no TSV column).
    uint64_t repack_bytes = 0;
    // The walk's square sums, moved out of the record as soon as the tensor's partner arrives
    // (a unit belongs to a pair, so they never stay on a record). An up matrix keeps one sum
    // per row, a down matrix one per column; sq_bad marks the rows, columns respectively, that
    // a group whose scale is not finite (Q4G32) or a weight that is not finite (BF16) touched.
    std::vector<double> sq;
    std::vector<uint8_t> sq_bad;
    // What this record's stdout line may print as a number ("-" otherwise): counted_rows
    // covers zero_weights / zero_rows / zero_cols, counted_codes the code- and scale-derived
    // numbers. The TSV keeps its zeros either way.
    bool counted_rows = false, counted_codes = false;
};

// ---- kinds by name (ticket step 8) ----

inline bool c3_pack_stats_ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

inline const char* c3_pack_stats_kind(const std::string& name) {
    if (name.find(".shared_experts.") != std::string::npos) return "moe_shared";
    if (name.find(".experts.") != std::string::npos) {
        if (c3_pack_stats_ends_with(name, ".up_proj.weight")) return "moe_expert_up";
        if (c3_pack_stats_ends_with(name, ".down_proj.weight")) return "moe_expert_down";
    }
    if (name.find("e_score_correction") != std::string::npos) return "router_bias";
    return "other";
}

// 1 = an up matrix of a routed or shared expert, 2 = a down matrix, 0 = no side of a pair.
inline uint8_t c3_pack_stats_pair_role(const std::string& name) {
    if (name.find(".shared_experts.") == std::string::npos &&
        name.find(".experts.") == std::string::npos)
        return 0;
    if (c3_pack_stats_ends_with(name, ".up_proj.weight")) return 1;
    if (c3_pack_stats_ends_with(name, ".down_proj.weight")) return 2;
    return 0;
}

// The digits that follow the mark in a name, or "?" when there are none: the layer after
// ".layers.", the expert after ".experts.".
inline std::string c3_pack_stats_number_after(const std::string& name, const char* mark) {
    const size_t at = name.find(mark);
    std::string digits;
    if (at != std::string::npos)
        for (size_t i = at + std::strlen(mark); i < name.size(); ++i) {
            if (name[i] < '0' || name[i] > '9') break;
            digits += name[i];
        }
    return digits.empty() ? std::string("?") : digits;
}

// ---- the 65,536-entry scale-pattern table (built once) ----
// log2(|s|) and s*s of a live group come from the group's raw FP16 pattern, so the hot loop
// never calls log2 (the real pack has 918 million groups). Patterns whose value is 0 or not
// finite stay dead (live == 0) and their l/ss entries are never read.

struct C3PackStatsScaleTable {
    double l[65536] = {};
    double ss[65536] = {};
    uint8_t live[65536] = {};
};

inline const C3PackStatsScaleTable& c3_pack_stats_scale_table() {
    static const C3PackStatsScaleTable t = [] {
        C3PackStatsScaleTable x;
        for (uint32_t p = 0; p <= 0xFFFFu; ++p) {
            const float s = c3_fp16_unpack(static_cast<uint16_t>(p));
            if (std::isfinite(s) && s != 0.0f) {
                const double a = std::fabs(static_cast<double>(s));
                x.l[static_cast<size_t>(p)] = std::log2(a);
                x.ss[static_cast<size_t>(p)] = static_cast<double>(s) * static_cast<double>(s);
                x.live[static_cast<size_t>(p)] = 1;
            }
        }
        return x;
    }();
    return t;
}

// ---- the Q4G32 accumulator ----
// One tensor is counted through begin() -> add_rows()/add_groups() -> finish(), because a read
// is at most 4 MiB while one tensor's data can be 19,955,712 bytes (the shared BF16 pair, read
// by the BF16 accumulator below) and 5,612,544 for a shared one in Q4G32. Everything that
// spans batches lives in the object: the per-column tallies (zero_cols and the column sums of
// log2|s|), the per-row tallies, the scale-pattern counts and the min/max. add_rows() takes
// WHOLE rows and add_groups() WHOLE groups (a batch is never partial), in row-major pack order.

class C3PackStatsQ4G32 {
public:
    // pair_role: 0 nothing extra, 1 = an up matrix (one square sum per row), 2 = a down matrix
    // (one per column). An entry without data allocates no vector.
    void begin(uint64_t rows, uint64_t cols, uint8_t pair_role = 0) {
        *this = C3PackStatsQ4G32{};
        rows_ = rows;
        role_ = pair_role;
        gcols_ = c3_q4g32_cols_ok(static_cast<int>(cols)) ? cols / kC3Q4GroupSize : 0;
        // No rows, or a width the format does not have: nothing to count. Such an entry holds 0
        // bytes, so a broken table can claim any number of rows or columns for it: it must not
        // cost memory (2^32 of either would take 34 GB).
        if (rows_ == 0 || gcols_ == 0) return;
        col_nonzero_.assign(static_cast<size_t>(cols), 0);  // non-zero weights per column
        col_live_.assign(static_cast<size_t>(gcols_), 0);
        col_lsum_.assign(static_cast<size_t>(gcols_), 0.0);
        scale_pat_.assign(65536, 0);
        if (role_ == 1) {
            sq_rows_.reserve(static_cast<size_t>(rows_));
            sq_rows_bad_.reserve(static_cast<size_t>(rows_));
        } else if (role_ == 2) {
            sq_cols_.assign(static_cast<size_t>(cols), 0.0);
            sq_cols_bad_.assign(static_cast<size_t>(cols), 0);
        }
        next_row();
    }

    // Whole rows of packed data (n_rows * row_bytes bytes, in pack order).
    void add_rows(const uint8_t* data, uint64_t n_rows) {
        if (gcols_ == 0) return;
        add_groups(data, n_rows * gcols_);
    }

    // Whole groups of packed data (n_groups * 18 bytes), continuing the current row.
    void add_groups(const uint8_t* data, uint64_t n_groups) {
        if (gcols_ == 0) return;
        const C3PackStatsScaleTable& tab = c3_pack_stats_scale_table();
        for (uint64_t g = 0; g < n_groups; ++g) {
            add_one_group(data + static_cast<size_t>(g) * kC3Q4GroupBytes, tab);
            if (++row_pos_ == gcols_) end_row();
        }
    }

    void finish(C3PackStatsRecord& r) {
        if (rows_ != 0 && gcols_ != 0 && row_pos_ != gcols_) end_row();  // never true on a whole-tensor walk
        r.rows = rows_;
        r.cols = gcols_ * kC3Q4GroupSize;
        r.weights = rows_ * r.cols;
        r.groups = rows_ * gcols_;
        for (int i = 0; i < 16; ++i) r.code[i] = code_[i];
        r.zero_weights = zero_weights_;
        r.zero_groups = zero_groups_;
        r.scale0_groups = scale0_groups_;
        r.badscale_groups = badscale_groups_;
        r.live_groups = live_groups_;
        r.levels_sum = levels_sum_;
        r.few_level_groups = few_level_groups_;
        r.outlier_groups = outlier_groups_;
        r.one_sided_groups = one_sided_groups_;
        r.zero_rows = zero_rows_;
        for (const uint64_t v : col_nonzero_) r.zero_cols += (v == 0);
        uint64_t w = 0;
        for (int i = 0; i < 16; ++i) w += code_[i];
        if (w > 0) r.h_code = entropy_bits(code_, 16, w);
        if (live_groups_ > 0) {
            const double live = static_cast<double>(live_groups_);
            const double grand = l_sum_ / live;
            double s1_col = 0.0;
            for (size_t c = 0; c < col_live_.size(); ++c) {
                if (col_live_[c] > 0)
                    s1_col += col_lsum_[c] * col_lsum_[c] / static_cast<double>(col_live_[c]);
            }
            const double total = std::max(0.0, l_sqsum_ / live - grand * grand);
            r.log2s_min = log2s_min_;
            r.log2s_max = log2s_max_;
            r.log2s_std = std::sqrt(total);
            r.var_row = std::max(0.0, s1_row_ / live - grand * grand);
            r.var_col = std::max(0.0, s1_col / live - grand * grand);
            r.var_resid = std::max(0.0, total - r.var_row - r.var_col);
            r.h_scale = entropy_bits(scale_pat_.data(), scale_pat_.size(), live_groups_);
            r.alloc_gain = 0.5 * std::log2(ss_sum_ / live) - grand;
        }
        // units..unpaired stay 0 on a tensor record (a unit belongs to the pair)
        if (role_ == 1) {
            r.sq = std::move(sq_rows_);
            r.sq_bad = std::move(sq_rows_bad_);
        } else if (role_ == 2) {
            r.sq = std::move(sq_cols_);
            r.sq_bad = std::move(sq_cols_bad_);
        }
    }

private:
    static double entropy_bits(const uint64_t* counts, size_t n, uint64_t total) {
        double h = 0.0;
        const double t = static_cast<double>(total);
        for (size_t i = 0; i < n; ++i) {
            if (counts[i] == 0) continue;
            const double p = static_cast<double>(counts[i]) / t;
            h -= p * std::log2(p);
        }
        return h;
    }

    void next_row() {
        row_nonzero_ = 0;  // counts the row's non-zero weights; 0 at the row end = a zero row
        row_live_ = 0;
        row_lsum_ = 0.0;
        row_sq_ = 0.0;
        row_sq_bad_ = 0;
        row_pos_ = 0;
    }

    void end_row() {
        if (role_ == 1) {
            sq_rows_.push_back(row_sq_);
            sq_rows_bad_.push_back(row_sq_bad_);
        }
        if (row_nonzero_ == 0) ++zero_rows_;
        if (row_live_ > 0) s1_row_ += row_lsum_ * row_lsum_ / static_cast<double>(row_live_);
        ++rows_seen_;
        if (rows_seen_ < rows_) next_row();
    }

    void add_one_group(const uint8_t* grp, const C3PackStatsScaleTable& tab) {
        const uint16_t p = static_cast<uint16_t>(
            static_cast<uint16_t>(grp[0]) | static_cast<uint16_t>(static_cast<uint16_t>(grp[1]) << 8));
        const float s = c3_fp16_unpack(p);
        signed char qv[kC3Q4GroupSize];
        int cnt[16] = {};
        uint32_t zeros = 0, wide = 0;
        bool pos = false, neg = false;
        const uint8_t* nib = grp + 2;
        for (int b = 0; b < kC3Q4NibbleBytes; ++b) {
            const unsigned byte = nib[b];
            const unsigned lo = byte & 0xFu, hi = byte >> 4;
            const int q0 = static_cast<int>(lo ^ 8u) - 8;
            const int q1 = static_cast<int>(hi ^ 8u) - 8;
            qv[2 * b] = static_cast<signed char>(q0);
            qv[2 * b + 1] = static_cast<signed char>(q1);
            ++cnt[q0 + 8];
            ++cnt[q1 + 8];
            if (q0 == 0) ++zeros; else if (q0 > 0) pos = true; else neg = true;
            if (q1 == 0) ++zeros; else if (q1 > 0) pos = true; else neg = true;
            if (q0 > 3 || q0 < -3) ++wide;
            if (q1 > 3 || q1 < -3) ++wide;
        }
        for (int i = 0; i < 16; ++i) code_[i] += static_cast<uint64_t>(cnt[i]);
        if (s == 0.0f) {
            // every weight decodes to zero, the q != 0 nibbles included
            zero_weights_ += kC3Q4GroupSize;
            ++scale0_groups_;
            ++zero_groups_;
            return;
        }
        if (!std::isfinite(s)) {
            // The code counts above and this one, and no other counter. Its weights are not zero, so
            // its row is no zero row and its 32 columns are no zero columns.
            ++badscale_groups_;
            const size_t at = static_cast<size_t>(row_pos_) * kC3Q4GroupSize;
            for (int i = 0; i < kC3Q4GroupSize; ++i) ++col_nonzero_[at + static_cast<size_t>(i)];
            row_nonzero_ += kC3Q4GroupSize;
            // Choice B: the weights add nothing to the square sums, but the unit they sit in is
            // flagged - on its row for an up matrix, on its 32 columns for a down matrix.
            if (role_ == 1) row_sq_bad_ = 1;
            else if (role_ == 2)
                for (int i = 0; i < kC3Q4GroupSize; ++i)
                    sq_cols_bad_[at + static_cast<size_t>(i)] = 1;
            return;
        }
        zero_weights_ += zeros;
        const size_t cbase = static_cast<size_t>(row_pos_) * kC3Q4GroupSize;
        for (int i = 0; i < kC3Q4GroupSize; ++i) {
            if (qv[i] == 0) continue;  // decodes to zero: not a non-zero weight
            ++col_nonzero_[cbase + static_cast<size_t>(i)];
            ++row_nonzero_;
        }
        // Choice A: the square sums decode through the table's s*s - a group adds s*s * sum(q*q)
        // to its row and s*s * q*q to each of its 32 columns.
        if (role_ == 1) {
            uint64_t q2 = 0;
            for (int i = 0; i < kC3Q4GroupSize; ++i)
                q2 += static_cast<uint64_t>(qv[i] * qv[i]);
            row_sq_ += tab.ss[p] * static_cast<double>(q2);
        } else if (role_ == 2) {
            const double ss = tab.ss[p];
            for (int i = 0; i < kC3Q4GroupSize; ++i)
                if (qv[i] != 0)
                    sq_cols_[cbase + static_cast<size_t>(i)] +=
                        ss * static_cast<double>(qv[i] * qv[i]);
        }
        if (zeros == kC3Q4GroupSize) {
            ++zero_groups_;
            return;
        }
        // a live group: s finite, not 0, and not a zero group
        const double l = tab.l[p];
        l_sum_ += l;
        l_sqsum_ += l * l;
        ss_sum_ += tab.ss[p];
        if (live_groups_ == 0 || l < log2s_min_) log2s_min_ = l;
        if (live_groups_ == 0 || l > log2s_max_) log2s_max_ = l;
        ++scale_pat_[p];
        ++live_groups_;
        int distinct = 0;
        for (int i = 0; i < 16; ++i) distinct += (cnt[i] != 0);
        levels_sum_ += static_cast<uint64_t>(distinct);
        if (distinct <= 8) ++few_level_groups_;
        if (wide <= 1) ++outlier_groups_;  // |q| sorted descending: the second is <= 3
        if (!(pos && neg)) ++one_sided_groups_;
        ++col_live_[static_cast<size_t>(row_pos_)];
        col_lsum_[static_cast<size_t>(row_pos_)] += l;
        ++row_live_;
        row_lsum_ += l;
    }

    uint64_t rows_ = 0, gcols_ = 0;
    uint64_t code_[16] = {};
    uint64_t zero_weights_ = 0, zero_groups_ = 0, scale0_groups_ = 0, badscale_groups_ = 0;
    uint64_t live_groups_ = 0, levels_sum_ = 0, few_level_groups_ = 0;
    uint64_t outlier_groups_ = 0, one_sided_groups_ = 0;
    uint64_t zero_rows_ = 0, rows_seen_ = 0;
    std::vector<uint64_t> col_nonzero_, col_live_, scale_pat_;
    std::vector<double> col_lsum_;
    uint64_t row_nonzero_ = 0, row_live_ = 0, row_pos_ = 0;
    double row_lsum_ = 0.0, s1_row_ = 0.0;
    double l_sum_ = 0.0, l_sqsum_ = 0.0, ss_sum_ = 0.0, log2s_min_ = 0.0, log2s_max_ = 0.0;
    uint8_t role_ = 0;
    double row_sq_ = 0.0;
    uint8_t row_sq_bad_ = 0;
    std::vector<double> sq_rows_, sq_cols_;
    std::vector<uint8_t> sq_rows_bad_, sq_cols_bad_;
};

// ---- the BF16 accumulator (zero weights, rows and columns only) ----

class C3PackStatsBF16 {
public:
    // pair_role: 0 nothing extra, 1 = an up matrix (one square sum per row), 2 = a down matrix
    // (one per column). An entry without data allocates no vector.
    void begin(uint64_t rows, uint64_t cols, uint8_t pair_role = 0) {
        *this = C3PackStatsBF16{};
        rows_ = rows;
        role_ = pair_role;
        cols_ = cols;
        // no rows or no columns: nothing to count, and no memory for what the table claims
        if (rows_ == 0 || cols_ == 0) return;
        col_nonzero_.assign(static_cast<size_t>(cols), 0);  // non-zero weights per column
        if (role_ == 1) {
            sq_rows_.reserve(static_cast<size_t>(rows_));
            sq_rows_bad_.reserve(static_cast<size_t>(rows_));
        } else if (role_ == 2) {
            sq_cols_.assign(static_cast<size_t>(cols), 0.0);
            sq_cols_bad_.assign(static_cast<size_t>(cols), 0);
        }
        next_row();
    }

    // Whole elements (n_elems * 2 bytes), continuing the current row.
    void add_elems(const uint8_t* data, uint64_t n_elems) {
        if (cols_ == 0) return;
        for (uint64_t i = 0; i < n_elems; ++i) {
            const uint16_t b = static_cast<uint16_t>(
                static_cast<uint16_t>(data[2 * i]) | static_cast<uint16_t>(data[2 * i + 1] << 8));
            const uint32_t bits = static_cast<uint32_t>(b) << 16;
            float v;
            std::memcpy(&v, &bits, sizeof v);
            if (v == 0.0f) {  // +0 and -0 both decode to zero
                ++zero_weights_;
            } else {
                ++col_nonzero_[static_cast<size_t>(row_pos_)];
                ++row_nonzero_;
                if (role_ != 0) {
                    // Choice B: a weight that is not finite adds nothing to the square sums and
                    // flags its unit; a finite one adds its square.
                    if (std::isfinite(v)) {
                        const double wd = static_cast<double>(v);
                        if (role_ == 1) row_sq_ += wd * wd;
                        else sq_cols_[static_cast<size_t>(row_pos_)] += wd * wd;
                    } else if (role_ == 1) row_sq_bad_ = 1;
                    else sq_cols_bad_[static_cast<size_t>(row_pos_)] = 1;
                }
            }
            if (++row_pos_ == cols_) end_row();
        }
    }

    // Whole rows (n_rows * cols * 2 bytes).
    void add_rows(const uint8_t* data, uint64_t n_rows) { add_elems(data, n_rows * cols_); }

    void finish(C3PackStatsRecord& r) {
        if (rows_ != 0 && cols_ != 0 && row_pos_ != cols_) end_row();  // never true on a whole-tensor walk
        r.rows = rows_;
        r.cols = cols_;
        r.weights = rows_ * cols_;
        r.zero_weights = zero_weights_;
        r.zero_rows = zero_rows_;
        for (const uint64_t v : col_nonzero_) r.zero_cols += (v == 0);
        // no groups, no code or scale numbers (the TSV keeps 0 there)
        if (role_ == 1) {
            r.sq = std::move(sq_rows_);
            r.sq_bad = std::move(sq_rows_bad_);
        } else if (role_ == 2) {
            r.sq = std::move(sq_cols_);
            r.sq_bad = std::move(sq_cols_bad_);
        }
    }

private:
    void next_row() {
        row_nonzero_ = 0;  // counts the row's non-zero weights; 0 at the row end = a zero row
        row_sq_ = 0.0;
        row_sq_bad_ = 0;
        row_pos_ = 0;
    }

    void end_row() {
        if (role_ == 1) {
            sq_rows_.push_back(row_sq_);
            sq_rows_bad_.push_back(row_sq_bad_);
        }
        if (row_nonzero_ == 0) ++zero_rows_;
        ++rows_seen_;
        if (rows_seen_ < rows_) next_row();
    }

    uint64_t rows_ = 0, cols_ = 0;
    uint64_t zero_weights_ = 0, zero_rows_ = 0, rows_seen_ = 0;
    std::vector<uint64_t> col_nonzero_;
    uint64_t row_nonzero_ = 0, row_pos_ = 0;
    uint8_t role_ = 0;
    double row_sq_ = 0.0;
    uint8_t row_sq_bad_ = 0;
    std::vector<double> sq_rows_, sq_cols_;
    std::vector<uint8_t> sq_rows_bad_, sq_cols_bad_;
};

// ---- the unit counters of one pair (ticket step 11; the Part A review's broken-scale rule) ----
// strength[j] = up_sq[j] * sqrt(down_sq[j]), both sums of squares of the decoded weights in
// double. A unit flagged on either side (a group whose scale is not finite, or a BF16 weight
// that is not finite) has no honest strength: it counts in `units` only, never in zero, dead
// or weak, and it is left out of the median. The median is element (n - 1) / 2 of the clean
// strengths sorted from small to large; with no clean unit left, med = 0. zero / dead / weak
// count a strength of 0, below med / 4096, below med / 64; zero is part of dead and dead of
// weak.

struct C3PackStatsUnits {
    uint64_t units = 0, zero_units = 0, dead_units = 0, weak_units = 0;
};

inline C3PackStatsUnits c3_pack_stats_unit_counts(const std::vector<double>& up_sq,
                                                  const std::vector<uint8_t>& up_bad,
                                                  const std::vector<double>& down_sq,
                                                  const std::vector<uint8_t>& down_bad) {
    C3PackStatsUnits out;
    const size_t u = up_sq.size();
    if (u == 0 || down_sq.size() != u || up_bad.size() != u || down_bad.size() != u) return out;
    out.units = u;
    std::vector<double> st(u);
    for (size_t j = 0; j < u; ++j) st[j] = up_sq[j] * std::sqrt(down_sq[j]);
    std::vector<double> clean;
    clean.reserve(u);
    for (size_t j = 0; j < u; ++j)
        if (!(up_bad[j] != 0 || down_bad[j] != 0)) clean.push_back(st[j]);
    double med = 0.0;
    if (!clean.empty()) {
        std::sort(clean.begin(), clean.end());
        med = clean[(clean.size() - 1) / 2];
    }
    const double dead_thr = med / 4096.0, weak_thr = med / 64.0;
    for (size_t j = 0; j < u; ++j) {
        if (up_bad[j] != 0 || down_bad[j] != 0) continue;  // flagged: counts in units only
        if (st[j] == 0.0) {
            ++out.zero_units;
            ++out.dead_units;
            ++out.weak_units;
        } else {
            if (st[j] < dead_thr) ++out.dead_units;
            if (st[j] < weak_thr) ++out.weak_units;
        }
    }
    return out;
}

// ---- the bytes a repack could free (ticket step 13) ----
// An expert stored without its dead units has a narrower up matrix (fewer rows) and a narrower
// down matrix (fewer columns). Q4G32 packs columns in groups of 32, so with a Q4G32 side only
// whole groups of 32 units can go: floor(dead / 32) * 96,768 bytes for a pair 2,688 wide (32
// rows of up at 1,512 bytes, one 18-byte group in each of down's 2,688 rows). A BF16 pair can
// lose single units: 10,752 bytes each. A side in another dtype counts as nothing to free.

inline uint64_t c3_pack_stats_repack_bytes(uint64_t dead_units, uint8_t up_dtype, uint64_t up_cols,
                                           uint8_t down_dtype, uint64_t down_rows) {
    const bool q4 = up_dtype == kC3Q4DtypeQ4G32 || down_dtype == kC3Q4DtypeQ4G32;
    const uint64_t gone = q4 ? dead_units / kC3Q4GroupSize * kC3Q4GroupSize : dead_units;
    uint64_t bytes = 0;
    if (up_dtype == kC3Q4DtypeQ4G32) bytes += gone * (up_cols / kC3Q4GroupSize) * kC3Q4GroupBytes;
    if (up_dtype == kC3Q4DtypeBF16) bytes += gone * up_cols * 2u;
    if (down_dtype == kC3Q4DtypeQ4G32) bytes += gone / kC3Q4GroupSize * down_rows * kC3Q4GroupBytes;
    if (down_dtype == kC3Q4DtypeBF16) bytes += gone * down_rows * 2u;
    return bytes;
}

// ---- the router's correction bias (ticket step 12) ----
// The router takes the 6 experts with the largest sigmoid(...) + bias, with a strict > (see
// c3_moe_route in moe/c3_moe_ref.hpp). A sigmoid lies between 0 and 1, so expert e can never be
// taken when at least 6 others have bias[j] > (float)(bias[e] + 1.0f): static_dead lists those.
// An expert is never above its own bias + 1, so "6 others" is the sixth largest bias of all.

struct C3PackStatsRouter {
    std::string name, layer;
    uint64_t experts = 0, not_finite = 0;
    float min = 0.0f, max = 0.0f, spread = 0.0f;  // over the finite values
    std::vector<uint64_t> static_dead;
};

inline C3PackStatsRouter c3_pack_stats_router(const std::vector<float>& bias) {
    constexpr size_t kTopK = 6;
    C3PackStatsRouter r;
    r.experts = bias.size();
    std::vector<float> top;  // every value that can be compared
    bool first = true;
    for (const float b : bias) {
        if (!std::isnan(b)) top.push_back(b);
        if (!std::isfinite(b)) {
            ++r.not_finite;
            continue;
        }
        if (first || b < r.min) r.min = b;
        if (first || b > r.max) r.max = b;
        first = false;
    }
    r.spread = r.max - r.min;
    if (top.size() < kTopK) return r;
    std::nth_element(top.begin(), top.begin() + (kTopK - 1), top.end(),
                     [](float a, float b) { return a > b; });
    const float sixth = top[kTopK - 1];
    for (size_t e = 0; e < bias.size(); ++e)
        if (sixth > static_cast<float>(bias[e] + 1.0f)) r.static_dead.push_back(e);
    return r;
}

// ---- merging (ticket step 9) ----
// Whole-number counters add; h_code comes from the summed code counts; log2s_min/max are the
// min and max; the other scale numbers are means weighted by live groups. rows and cols are 0
// on a merged record; the dtype cell is the tensors' shared dtype, or "mixed".

inline C3PackStatsRecord c3_pack_stats_merge(const std::vector<const C3PackStatsRecord*>& rs,
                                             const char* kind_name) {
    C3PackStatsRecord m;
    m.kind = kind_name;
    m.tensors = rs.size();
    uint64_t code[16] = {};
    double w_std = 0.0, w_row = 0.0, w_col = 0.0, w_resid = 0.0, w_hs = 0.0, w_ag = 0.0;
    bool have_min = false, have_max = false, first_dtype = true;
    for (const C3PackStatsRecord* r : rs) {
        m.weights += r->weights;
        m.groups += r->groups;
        m.bytes += r->bytes;
        for (int i = 0; i < 16; ++i) code[i] += r->code[i];
        m.zero_weights += r->zero_weights;
        m.zero_groups += r->zero_groups;
        m.scale0_groups += r->scale0_groups;
        m.badscale_groups += r->badscale_groups;
        m.live_groups += r->live_groups;
        m.levels_sum += r->levels_sum;
        m.few_level_groups += r->few_level_groups;
        m.outlier_groups += r->outlier_groups;
        m.one_sided_groups += r->one_sided_groups;
        m.zero_rows += r->zero_rows;
        m.zero_cols += r->zero_cols;
        m.units += r->units;
        m.zero_units += r->zero_units;
        m.dead_units += r->dead_units;
        m.weak_units += r->weak_units;
        m.unpaired += r->unpaired;
        m.repack_bytes += r->repack_bytes;
        m.counted_rows = m.counted_rows || r->counted_rows;
        m.counted_codes = m.counted_codes || r->counted_codes;
        if (first_dtype) {
            m.dtype = r->dtype;
            first_dtype = false;
        } else if (m.dtype != r->dtype) {
            m.dtype_mixed = true;
        }
        if (r->live_groups > 0) {
            const double w = static_cast<double>(r->live_groups);
            if (!have_min || r->log2s_min < m.log2s_min) m.log2s_min = r->log2s_min;
            if (!have_max || r->log2s_max > m.log2s_max) m.log2s_max = r->log2s_max;
            have_min = have_max = true;
            w_std += r->log2s_std * w;
            w_row += r->var_row * w;
            w_col += r->var_col * w;
            w_resid += r->var_resid * w;
            w_hs += r->h_scale * w;
            w_ag += r->alloc_gain * w;
        }
    }
    for (int i = 0; i < 16; ++i) m.code[i] = code[i];
    uint64_t wsum = 0;
    for (int i = 0; i < 16; ++i) wsum += code[i];
    if (wsum > 0) {
        double h = 0.0;
        for (int i = 0; i < 16; ++i) {
            if (code[i] == 0) continue;
            const double p = static_cast<double>(code[i]) / static_cast<double>(wsum);
            h -= p * std::log2(p);
        }
        m.h_code = h;
    }
    if (m.live_groups > 0) {
        const double w = static_cast<double>(m.live_groups);
        m.log2s_std = w_std / w;
        m.var_row = w_row / w;
        m.var_col = w_col / w;
        m.var_resid = w_resid / w;
        m.h_scale = w_hs / w;
        m.alloc_gain = w_ag / w;
    }
    return m;
}

// ---- the TSV (ticket step 9: 51 columns) ----

inline const char* const* c3_pack_stats_tsv_header_names() {
    static const char* const kCols[51] = {
        "level", "name", "kind", "dtype", "tensors", "rows", "cols", "weights", "groups", "bytes",
        "c_n8", "c_n7", "c_n6", "c_n5", "c_n4", "c_n3", "c_n2", "c_n1", "c_0",
        "c_p1", "c_p2", "c_p3", "c_p4", "c_p5", "c_p6", "c_p7",
        "zero_weights", "zero_groups", "scale0_groups", "badscale_groups", "live_groups",
        "levels_sum", "few_level_groups", "outlier_groups", "one_sided_groups",
        "zero_rows", "zero_cols",
        "h_code", "log2s_min", "log2s_max", "log2s_std", "var_row", "var_col", "var_resid",
        "h_scale", "alloc_gain",
        "units", "zero_units", "dead_units", "weak_units", "unpaired"};
    return kCols;
}

inline void c3_pack_stats_tsv_append_row(std::string& out, const char* level,
                                         const C3PackStatsRecord& r) {
    char cell[64];
    auto put_u = [&](uint64_t v) {
        std::snprintf(cell, sizeof cell, "%llu", static_cast<unsigned long long>(v));
        out += cell;
    };
    auto put_f = [&](double v) {
        std::snprintf(cell, sizeof cell, "%.6f", v);
        out += cell;
    };
    auto put_tab_u = [&](uint64_t v) {
        out += '\t';
        put_u(v);
    };
    auto put_tab_f = [&](double v) {
        out += '\t';
        put_f(v);
    };
    out += level;
    out += '\t';
    out += r.name;
    out += '\t';
    out += r.kind;
    out += '\t';
    if (r.dtype_mixed) {
        out += "mixed";
    } else {
        put_u(r.dtype);
    }
    put_tab_u(r.tensors);
    put_tab_u(r.rows);
    put_tab_u(r.cols);
    put_tab_u(r.weights);
    put_tab_u(r.groups);
    put_tab_u(r.bytes);
    for (int i = 0; i < 16; ++i) put_tab_u(r.code[i]);
    put_tab_u(r.zero_weights);
    put_tab_u(r.zero_groups);
    put_tab_u(r.scale0_groups);
    put_tab_u(r.badscale_groups);
    put_tab_u(r.live_groups);
    put_tab_u(r.levels_sum);
    put_tab_u(r.few_level_groups);
    put_tab_u(r.outlier_groups);
    put_tab_u(r.one_sided_groups);
    put_tab_u(r.zero_rows);
    put_tab_u(r.zero_cols);
    put_tab_f(r.h_code);
    put_tab_f(r.log2s_min);
    put_tab_f(r.log2s_max);
    put_tab_f(r.log2s_std);
    put_tab_f(r.var_row);
    put_tab_f(r.var_col);
    put_tab_f(r.var_resid);
    put_tab_f(r.h_scale);
    put_tab_f(r.alloc_gain);
    put_tab_u(r.units);
    put_tab_u(r.zero_units);
    put_tab_u(r.dead_units);
    put_tab_u(r.weak_units);
    put_tab_u(r.unpaired);
    out += '\n';
}

// Records grouped by a name, in first-seen order.
struct C3PackStatsGroup {
    std::string name;
    std::vector<const C3PackStatsRecord*> records;
};

struct C3PackStatsGroups {
    std::vector<C3PackStatsGroup> list;
    std::map<std::string, size_t> at;  // name -> its place in list

    void add(const std::string& name, const C3PackStatsRecord& r) {
        const auto known = at.emplace(name, list.size());
        if (known.second) list.push_back({name, {}});
        list[known.first->second].records.push_back(&r);
    }
    const C3PackStatsGroup* find(const std::string& name) const {
        const auto it = at.find(name);
        return it == at.end() ? nullptr : &list[it->second];
    }
};

// The full table: one header row, then the levels tensor (file order), expert, block_role, block
// and kind (each in first-seen order) and total. block_role and block hold the routed experts, so
// the blocks add up to the kinds moe_expert_up and moe_expert_down. The unit counters come from
// the expert records, because a unit belongs to a pair: a merge of tensors has none.
inline std::string c3_pack_stats_tsv_text(const std::vector<C3PackStatsRecord>& tensors,
                                          const std::vector<C3PackStatsRecord>& experts) {
    std::string out;
    const char* const* cols = c3_pack_stats_tsv_header_names();
    for (int i = 0; i < 51; ++i) {
        if (i != 0) out += '\t';
        out += cols[i];
    }
    out += '\n';
    C3PackStatsGroups roles, blocks, kinds, block_experts;
    C3PackStatsGroup all{"total", {}}, all_experts{"total", {}}, shared{"moe_shared", {}};
    for (const C3PackStatsRecord& r : tensors) {
        c3_pack_stats_tsv_append_row(out, "tensor", r);
        kinds.add(r.kind, r);
        all.records.push_back(&r);
        const bool up = r.kind == "moe_expert_up";
        if (!up && r.kind != "moe_expert_down") continue;
        const std::string layer = c3_pack_stats_number_after(r.name, ".layers.");
        roles.add(layer + (up ? ".up" : ".down"), r);
        blocks.add(layer, r);
    }
    for (const C3PackStatsRecord& r : experts) {
        c3_pack_stats_tsv_append_row(out, "expert", r);
        all_experts.records.push_back(&r);
        if (r.kind == "moe_shared") shared.records.push_back(&r);
        else block_experts.add(r.name.substr(0, r.name.find('.')), r);
    }
    // One merged row: the tensors' counters, and the unit counters of the pairs when the level
    // owns pairs.
    auto put = [&out](const char* level, const C3PackStatsGroup& g, const std::string& kind,
                      const C3PackStatsGroup* pairs) {
        C3PackStatsRecord m = c3_pack_stats_merge(g.records, kind.c_str());
        m.name = g.name;
        if (pairs != nullptr) {
            const C3PackStatsRecord p = c3_pack_stats_merge(pairs->records, "");
            m.units = p.units;
            m.zero_units = p.zero_units;
            m.dead_units = p.dead_units;
            m.weak_units = p.weak_units;
        }
        c3_pack_stats_tsv_append_row(out, level, m);
    };
    for (const C3PackStatsGroup& g : roles.list)
        put("block_role", g, g.records.front()->kind, nullptr);
    for (const C3PackStatsGroup& g : blocks.list)
        put("block", g, "moe_expert", block_experts.find(g.name));
    // a kind row's name cell is the kind name
    for (const C3PackStatsGroup& g : kinds.list)
        put("kind", g, g.name, g.name == shared.name ? &shared : nullptr);
    if (!tensors.empty()) put("total", all, "total", &all_experts);
    return out;
}

// ---- the unit lines per block (ticket step 13) ----

struct C3PackStatsBlock {
    std::string layer;
    C3PackStatsRecord routed, shared;   // merged expert records: unit counters and repack_bytes
    const C3PackStatsRecord* worst = nullptr;  // the routed expert with the most dead units
};

// One entry per block in first-seen order, then the whole pack as the last one ("total"). The
// pointers go into `experts`. No experts: no entries.
inline std::vector<C3PackStatsBlock> c3_pack_stats_blocks(
    const std::vector<C3PackStatsRecord>& experts) {
    C3PackStatsGroups groups;
    for (const C3PackStatsRecord& r : experts) groups.add(r.name.substr(0, r.name.find('.')), r);
    for (const C3PackStatsRecord& r : experts) groups.add("total", r);
    std::vector<C3PackStatsBlock> out;
    for (const C3PackStatsGroup& g : groups.list) {
        C3PackStatsBlock b;
        b.layer = g.name;
        std::vector<const C3PackStatsRecord*> routed, shared;
        for (const C3PackStatsRecord* r : g.records) {
            (r->kind == "moe_shared" ? shared : routed).push_back(r);
            if (r->kind != "moe_shared" && r->units > 0 &&
                (b.worst == nullptr || r->dead_units > b.worst->dead_units))
                b.worst = r;
        }
        b.routed = c3_pack_stats_merge(routed, "moe_expert");
        b.shared = c3_pack_stats_merge(shared, "moe_shared");
        out.push_back(std::move(b));
    }
    return out;
}

// ---- streaming one entry's data into an accumulator (at most 4 MiB per read) ----

inline bool c3_pack_stats_read_exact(std::ifstream& f, uint8_t* dst, size_t bytes,
                                     const std::string& name, std::string& err) {
    if (f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes)) &&
        static_cast<size_t>(f.gcount()) == bytes) {
        return true;
    }
    err = "unexpected end of file while reading '" + name + "'";
    return false;
}

// Whole-row batches when a row fits the buffer, else whole-group slices (row ends stay exact:
// the accumulator fires them on group counts).
inline bool c3_pack_stats_stream_q4g32(std::ifstream& f, const C3Q4PackEntry& e,
                                       C3PackStatsQ4G32& acc, std::vector<uint8_t>& buf,
                                       std::string& err) {
    const uint64_t gcols = e.cols / kC3Q4GroupSize;  // a multiple of 32: the table was checked
    const uint64_t row_bytes = gcols * kC3Q4GroupBytes;
    f.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);  // the entry's own offset
    if (!f) {
        err = "cannot seek to '" + e.name + "'";
        return false;
    }
    if (row_bytes == 0 || e.rows == 0) return true;
    if (row_bytes <= buf.size()) {
        const uint64_t rows_per_read = buf.size() / row_bytes;
        for (uint64_t done = 0; done < e.rows;) {
            const uint64_t take = std::min<uint64_t>(e.rows - done, rows_per_read);
            if (!c3_pack_stats_read_exact(f, buf.data(),
                                          static_cast<size_t>(take * row_bytes), e.name, err))
                return false;
            acc.add_rows(buf.data(), take);
            done += take;
        }
    } else {
        const uint64_t groups_per_read = buf.size() / kC3Q4GroupBytes;
        const uint64_t total_groups = static_cast<uint64_t>(e.rows) * gcols;
        for (uint64_t done = 0; done < total_groups;) {
            const uint64_t take = std::min<uint64_t>(total_groups - done, groups_per_read);
            if (!c3_pack_stats_read_exact(f, buf.data(),
                                          static_cast<size_t>(take * kC3Q4GroupBytes), e.name, err))
                return false;
            acc.add_groups(buf.data(), take);
            done += take;
        }
    }
    return true;
}

inline bool c3_pack_stats_stream_bf16(std::ifstream& f, const C3Q4PackEntry& e,
                                      C3PackStatsBF16& acc, std::vector<uint8_t>& buf,
                                      std::string& err) {
    const uint64_t row_bytes = static_cast<uint64_t>(e.cols) * 2u;
    f.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);
    if (!f) {
        err = "cannot seek to '" + e.name + "'";
        return false;
    }
    if (row_bytes == 0 || e.rows == 0) return true;
    if (row_bytes <= buf.size()) {
        const uint64_t rows_per_read = buf.size() / row_bytes;
        for (uint64_t done = 0; done < e.rows;) {
            const uint64_t take = std::min<uint64_t>(e.rows - done, rows_per_read);
            if (!c3_pack_stats_read_exact(f, buf.data(),
                                          static_cast<size_t>(take * row_bytes), e.name, err))
                return false;
            acc.add_rows(buf.data(), take);
            done += take;
        }
    } else {
        const uint64_t elems_per_read = buf.size() / 2u;
        const uint64_t total_elems = static_cast<uint64_t>(e.rows) * e.cols;
        for (uint64_t done = 0; done < total_elems;) {
            const uint64_t take = std::min<uint64_t>(total_elems - done, elems_per_read);
            if (!c3_pack_stats_read_exact(f, buf.data(), static_cast<size_t>(take * 2u), e.name,
                                          err))
                return false;
            acc.add_elems(buf.data(), take);
            done += take;
        }
    }
    return true;
}

// A flat FP32 entry (a router's correction bias: one value per expert).
inline bool c3_pack_stats_read_fp32(std::ifstream& f, const C3Q4PackEntry& e,
                                    std::vector<float>& out, std::vector<uint8_t>& buf,
                                    std::string& err) {
    f.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);
    if (!f) {
        err = "cannot seek to '" + e.name + "'";
        return false;
    }
    for (uint64_t left = e.data_bytes / 4u; left > 0;) {
        const uint64_t take = std::min<uint64_t>(left, buf.size() / 4u);
        if (!c3_pack_stats_read_exact(f, buf.data(), static_cast<size_t>(take * 4u), e.name, err))
            return false;
        for (uint64_t i = 0; i < take; ++i) {
            const uint8_t* p = buf.data() + 4u * i;
            const uint32_t bits = static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 |
                                  static_cast<uint32_t>(p[2]) << 16 |
                                  static_cast<uint32_t>(p[3]) << 24;
            float v;
            std::memcpy(&v, &bits, sizeof v);
            out.push_back(v);
        }
        left -= take;
    }
    return true;
}

// ---- the file walk ----

struct C3PackStatsOptions {
    std::string only;  // --only SUBSTR: keep the entries whose name contains it ("" keeps all)
};

// What a walk returns: one record per kept entry in file order; one record per expert (named
// "L.E" or "L.shared", the merge of its two tensors plus the unit counters of the pair) and one
// router line per correction bias, both in first-seen order.
struct C3PackStatsPack {
    std::vector<C3PackStatsRecord> tensors, experts;
    std::vector<C3PackStatsRouter> routers;
};

// Brings the two sides of each expert together, in whatever order the file has them. A side
// that was not decoded (a dtype without counters) gives its expert no unit counters and is not
// unpaired. A side whose partner never comes is unpaired, and so are both sides when up's rows
// and down's columns are not the same number or a side holds no data. Names are unique in a pack
// (read_pack refuses one that is not), so a prefix has one up and one down at most.
class C3PackStatsPairs {
public:
    // Call once per tensor of an expert, right after it was counted and put into `tensors`.
    void add(std::vector<C3PackStatsRecord>& tensors, size_t at) {
        const std::string& name = tensors[at].name;
        const uint8_t role = c3_pack_stats_pair_role(name);
        const std::string prefix = name.substr(0, name.rfind(role == 1 ? ".up_proj." : ".down_proj."));
        const auto known = expert_of_.emplace(prefix, experts_.size());
        if (known.second) {
            Expert x;
            const bool shared = name.find(".shared_experts.") != std::string::npos;
            x.name = c3_pack_stats_number_after(name, ".layers.") + "." +
                     (shared ? std::string("shared") : c3_pack_stats_number_after(name, ".experts."));
            x.kind = shared ? "moe_shared" : "moe_expert";
            experts_.push_back(std::move(x));
        }
        Expert& x = experts_[known.first->second];
        x.tensors.push_back(at);
        const auto w = waiting_.find(prefix);
        if (w == waiting_.end()) {
            waiting_.emplace(prefix, at);
            return;
        }
        C3PackStatsRecord& up = tensors[role == 1 ? at : w->second];
        C3PackStatsRecord& down = tensors[role == 1 ? w->second : at];
        waiting_.erase(w);
        if (up.counted_rows && down.counted_rows) {
            if (up.sq.empty() || up.sq.size() != down.sq.size()) {
                up.unpaired = down.unpaired = 1;
            } else {
                const C3PackStatsUnits u =
                    c3_pack_stats_unit_counts(up.sq, up.sq_bad, down.sq, down.sq_bad);
                x.units.units += u.units;
                x.units.zero_units += u.zero_units;
                x.units.dead_units += u.dead_units;
                x.units.weak_units += u.weak_units;
                x.repack_bytes += c3_pack_stats_repack_bytes(u.dead_units, up.dtype, up.cols,
                                                             down.dtype, down.rows);
            }
        }
        drop_sums(up);
        drop_sums(down);
    }

    // After the last tensor: marks what is left without a partner and builds the expert records.
    std::vector<C3PackStatsRecord> finish(std::vector<C3PackStatsRecord>& tensors) {
        for (const auto& w : waiting_) leave_alone(tensors[w.second]);
        waiting_.clear();
        std::vector<C3PackStatsRecord> out;
        out.reserve(experts_.size());
        for (const Expert& x : experts_) {
            std::vector<const C3PackStatsRecord*> sides;
            for (const size_t at : x.tensors) sides.push_back(&tensors[at]);
            C3PackStatsRecord r = c3_pack_stats_merge(sides, x.kind);
            r.name = x.name;
            r.units = x.units.units;
            r.zero_units = x.units.zero_units;
            r.dead_units = x.units.dead_units;
            r.weak_units = x.units.weak_units;
            r.repack_bytes = x.repack_bytes;
            out.push_back(std::move(r));
        }
        return out;
    }

private:
    struct Expert {
        std::string name;
        const char* kind = "";
        std::vector<size_t> tensors;
        C3PackStatsUnits units;
        uint64_t repack_bytes = 0;
    };

    static void drop_sums(C3PackStatsRecord& r) {
        std::vector<double>().swap(r.sq);
        std::vector<uint8_t>().swap(r.sq_bad);
    }
    static void leave_alone(C3PackStatsRecord& r) {
        if (r.counted_rows) r.unpaired = 1;
        drop_sums(r);
    }

    std::vector<Expert> experts_;
    std::map<std::string, size_t> expert_of_;  // prefix -> experts_ index
    std::map<std::string, size_t> waiting_;    // prefix -> the tensor still without its partner
};

// The table's own consistency, on top of the parser's per-entry checks: every entry lies inside
// the file, no name appears twice, no two entries share bytes, and a Q4G32 width is a multiple of
// 32. A table that breaks one of these describes no real pack: with shared bytes a small file
// could ask for any amount of memory, and with a name twice the pairing would depend on the order.
inline bool c3_pack_stats_check_table(const std::vector<C3Q4PackEntry>& entries, uint64_t size,
                                      std::string& err) {
    std::vector<const C3Q4PackEntry*> by;
    by.reserve(entries.size());
    for (const C3Q4PackEntry& e : entries) {
        // never the sum of the two, it can overflow
        if (!(e.data_offset <= size && e.data_bytes <= size - e.data_offset)) {
            err = "entry '" + e.name + "': its data (offset " + std::to_string(e.data_offset) +
                  ", bytes " + std::to_string(e.data_bytes) + ") does not fit the file's " +
                  std::to_string(size) + " bytes";
            return false;
        }
        if (e.dtype == kC3Q4DtypeQ4G32 && e.cols % kC3Q4GroupSize != 0) {
            err = "entry '" + e.name + "': " + std::to_string(e.cols) +
                  " columns, but Q4G32 packs columns in groups of 32";
            return false;
        }
        by.push_back(&e);
    }
    std::sort(by.begin(), by.end(), [](const C3Q4PackEntry* a, const C3Q4PackEntry* b) {
        return a->name < b->name;
    });
    for (size_t i = 1; i < by.size(); ++i)
        if (by[i]->name == by[i - 1]->name) {
            err = "the name '" + by[i]->name + "' appears twice in the table";
            return false;
        }
    by.erase(std::remove_if(by.begin(), by.end(),
                            [](const C3Q4PackEntry* e) { return e->data_bytes == 0; }),
             by.end());
    std::sort(by.begin(), by.end(), [](const C3Q4PackEntry* a, const C3Q4PackEntry* b) {
        return a->data_offset < b->data_offset;
    });
    for (size_t i = 1; i < by.size(); ++i)
        if (by[i]->data_offset - by[i - 1]->data_offset < by[i - 1]->data_bytes) {
            err = "the entries '" + by[i - 1]->name + "' and '" + by[i]->name +
                  "' share bytes of the file";
            return false;
        }
    return true;
}

// Reads one .c3q pack: parses the header and the table, checks the table (above), then counts
// the kept entries. One thread, std::ifstream, whole rows and groups,
// at most 4 MiB per read. Returns false with a one-line reason for a bad pack.
inline bool c3_pack_stats_read_pack(const std::string& path, const C3PackStatsOptions& opt,
                                    C3PackStatsPack& out, std::string& err) {
    out = C3PackStatsPack{};
    err.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open '" + path + "'";
        return false;
    }
    f.seekg(0, std::ios::end);
    if (!f) {
        err = "cannot seek '" + path + "'";
        return false;
    }
    const uint64_t size = static_cast<uint64_t>(f.tellg());
    f.seekg(0, std::ios::beg);

    std::vector<uint8_t> head_buf(kC3Q4HeaderBytes);
    if (!c3_pack_stats_read_exact(f, head_buf.data(), head_buf.size(), path, err)) {
        err = "the file is smaller than the 24-byte header";
        return false;
    }
    C3Q4PackHeader h;
    if (!c3_q4g32_pack_header_parse(head_buf.data(), head_buf.size(), h, err)) return false;
    // A broken header must not cost memory: the claimed table must fit the file before
    // anything is allocated or read for the table.
    if (h.n_tensors > (size - kC3Q4HeaderBytes) / kC3Q4EntryBytes) {
        err = "the header claims " + std::to_string(h.n_tensors) +
              " tensors, more than the file's " + std::to_string(size) + " bytes can table";
        return false;
    }

    // The table, in reads of at most 4 MiB that hold whole 160-byte entries. The parser reads
    // a file-shaped buffer (its 24-byte header first), so every chunk re-carries the header.
    const size_t chunk_entries = (4u * 1024u * 1024u) / kC3Q4EntryBytes;  // 26214 entries
    std::vector<C3Q4PackEntry> entries(static_cast<size_t>(h.n_tensors));
    std::vector<uint8_t> buf(kC3Q4HeaderBytes + chunk_entries * kC3Q4EntryBytes);
    std::memcpy(buf.data(), head_buf.data(), kC3Q4HeaderBytes);
    for (uint64_t done = 0; done < h.n_tensors;) {
        const uint64_t take = std::min<uint64_t>(h.n_tensors - done, chunk_entries);
        const size_t take_bytes = static_cast<size_t>(take) * kC3Q4EntryBytes;
        if (!c3_pack_stats_read_exact(f, buf.data() + kC3Q4HeaderBytes, take_bytes, path, err)) {
            err = "the entry table is cut short at entry " + std::to_string(done);
            return false;
        }
        for (uint64_t i = 0; i < take; ++i) {
            if (!c3_q4g32_pack_entry_parse_expert(buf.data(), buf.size(), static_cast<size_t>(i),
                                                  entries[static_cast<size_t>(done + i)], err)) {
                err = "entry " + std::to_string(done + i) + ": " + err;
                return false;
            }
        }
        done += take;
    }

    // Checked before anything is counted.
    if (!c3_pack_stats_check_table(entries, size, err)) return false;

    out.tensors.reserve(entries.size());
    C3PackStatsPairs pairs;
    buf.resize(4u * 1024u * 1024u);
    for (const C3Q4PackEntry& e : entries) {
        if (!opt.only.empty() && e.name.find(opt.only) == std::string::npos) continue;
        C3PackStatsRecord r;
        r.name = e.name;
        r.kind = c3_pack_stats_kind(e.name);
        r.dtype = e.dtype;
        r.tensors = 1;
        r.rows = e.rows;
        r.cols = e.cols;
        r.weights = static_cast<uint64_t>(e.rows) * static_cast<uint64_t>(e.cols);
        r.groups = e.dtype == kC3Q4DtypeQ4G32 && e.cols % kC3Q4GroupSize == 0
                       ? static_cast<uint64_t>(e.rows) *
                             static_cast<uint64_t>(e.cols / kC3Q4GroupSize)
                       : 0;
        r.bytes = e.data_bytes;
        const uint8_t role = c3_pack_stats_pair_role(e.name);
        if (e.dtype == kC3Q4DtypeQ4G32) {
            C3PackStatsQ4G32 acc;
            acc.begin(e.rows, e.cols, role);
            if (!c3_pack_stats_stream_q4g32(f, e, acc, buf, err)) return false;
            acc.finish(r);
            r.counted_rows = true;
            r.counted_codes = true;
        } else if (e.dtype == kC3Q4DtypeBF16 &&
                   e.name.find(".shared_experts.") != std::string::npos) {
            C3PackStatsBF16 acc;
            acc.begin(e.rows, e.cols, role);
            if (!c3_pack_stats_stream_bf16(f, e, acc, buf, err)) return false;
            acc.finish(r);
            r.counted_rows = true;
        } else if (e.dtype == kC3Q4DtypeFP32 && r.kind == "router_bias") {
            std::vector<float> bias;
            if (!c3_pack_stats_read_fp32(f, e, bias, buf, err)) return false;
            C3PackStatsRouter line = c3_pack_stats_router(bias);
            line.name = e.name;
            line.layer = c3_pack_stats_number_after(e.name, ".layers.");
            out.routers.push_back(std::move(line));
        }
        out.tensors.push_back(std::move(r));
        if (role != 0) pairs.add(out.tensors, out.tensors.size() - 1);
    }
    out.experts = pairs.finish(out.tensors);
    return true;
}

}  // namespace quant
}  // namespace strata::cascade3
