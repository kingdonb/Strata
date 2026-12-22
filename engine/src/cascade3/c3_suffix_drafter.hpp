// engine/src/cascade3/c3_suffix_drafter.hpp - the suffix/n-gram speculative drafter: a CPU-side
// token history plus two lookup tables, proposing continuation tokens for the batched verify
// pass.  Pure header + standalone test (c3_suffix_drafter_test.cpp), the shape of the sibling
// c3_prefix_cache.hpp / c3_host_snap_cache.hpp: no GPU, no model, no toolkit, no dependency
// beyond the standard library.
//
// The idea (ported as a concept from upstream strata-glimmer's dual-table suffix drafter, written
// fresh here - cleanroom, zero ggml/llama.cpp): text that repeats proposes itself.  The tables
// index the prompt's 4-grams (Table A - what the user sent) and the generated output's 4-grams
// plus a 3-gram fallback (Tables B/B3 - what the model itself tends to repeat: JSON scaffolding,
// tool-call envelopes, repeated code lines).  propose() matches the history's last 4 tokens (3
// for the fallback) and returns the continuation that followed a previous occurrence, capped at
// the caller's max_draft.
//
// The drafter never decides what is emitted: its proposals are candidates the GPU verify pass
// checks against the model's own picks (C3GpuEngine's verify_chunk; see c3_main.cpp's
// suffix_round_).  A wrong proposal costs a wasted verify pass, never a wrong token - the
// drafter's quality shapes the speedup, its correctness shapes nothing.
//
// Tables map a 64-bit mixed key to at most kMaxOcc history positions, most-recent-first.  A hash
// collision can only surface as a candidate whose tokens do not match the context - every
// candidate is verified token-by-token against the live history before it may propose, so
// collisions cost a skipped candidate, never a bad draft.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace strata::cascade3 {

class C3SuffixDrafter {
public:
    static constexpr int kMinMatch = 4;   // Tables A/B propose only behind a 4-token context match
    static constexpr int kMinMatchFallback = 3;  // Table B3's shorter match
    static constexpr int kMaxOcc = 16;    // history positions kept per key, most-recent-first
    static constexpr int kDefaultMaxDraft = 8;  // the round's draft cap (the CLI's --suffix-k)

    // Counters the caller may report (the round-level bookkeeping - rounds, full accepts,
    // restores - stays with the caller, which knows the walk's outcome).
    struct Stats {
        uint64_t asks = 0;       // propose() calls
        uint64_t proposals = 0;  // propose() calls that returned a non-empty draft
        uint64_t drafted = 0;    // draft tokens proposed in total
    };

    // Starts a request: the history becomes exactly `prompt` (Table A indexes its 4-grams), the
    // generated tables clear.  Every commit() afterwards appends generated tokens to Table B/B3.
    void reset(const std::vector<int32_t>& prompt) {
        hist_ = prompt;
        table_a_.clear();
        table_b_.clear();
        table_b3_.clear();
        gen_start_ = static_cast<int>(hist_.size());
        stats_ = Stats{};
        index_new_windows_(/*from=*/0);
    }

    // The request emitted more tokens: they join the history and index into Table B (4-grams
    // touching generated output) and Table B3 (3-grams).  Call once per round with exactly the
    // round's emitted tokens, in order.
    void commit(const std::vector<int32_t>& tokens) {
        if (tokens.empty()) return;
        const int old_end = static_cast<int>(hist_.size());
        hist_.insert(hist_.end(), tokens.begin(), tokens.end());
        index_new_windows_(old_end);
    }

    // The proposal for what follows the history's last token: the longest continuation any table
    // holds behind a verified context match, capped at max_draft (<= kDefaultMaxDraft is not
    // enforced - the caller owns the cap).  Empty when no table matches (the caller decodes
    // plain).  Deterministic: the tables' walk order and the history are both deterministic.
    std::vector<int32_t> propose(int max_draft) {
        ++stats_.asks;
        if (max_draft <= 0) return {};
        const int n = static_cast<int>(hist_.size());
        if (n < kMinMatchFallback) return {};
        // Table B first (the model's own recent repeats), then Table A (the prompt), then the
        // B3 fallback (a 3-token match).  First verified occurrence with continuation wins -
        // most-recent-first keeps the draft on the text's latest phrasing.
        std::vector<int32_t> out = propose_from_(table_b_, kMinMatch, max_draft);
        if (out.empty()) out = propose_from_(table_a_, kMinMatch, max_draft);
        if (out.empty() && n >= kMinMatchFallback)
            out = propose_from_(table_b3_, kMinMatchFallback, max_draft);
        if (!out.empty()) {
            ++stats_.proposals;
            stats_.drafted += static_cast<uint64_t>(out.size());
        }
        return out;
    }

    size_t history_size() const { return hist_.size(); }
    const Stats& stats() const { return stats_; }

private:
    using Table = std::unordered_map<uint64_t, std::vector<int32_t>>;

    // SplitMix64-style mix of an n-token window: the tables' key.  Not collision-free - the
    // candidate verification below is what makes collisions harmless.
    static uint64_t mix_window_(const int32_t* t, int n) noexcept {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(t[i])) + 0x9e3779b97f4a7c15ULL +
                 (h << 6) + (h >> 2);
        }
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        h ^= h >> 31;
        return h;
    }

    // Indexes the windows that became complete when the history grew to include [from, end):
    // 4-gram windows starting at max(0, from - 3) .. end - 4, and 3-gram windows starting at
    // max(0, from - 2) .. end - 3 (Table B3's shorter windows complete one token sooner).  A
    // 4-gram fully inside the prompt indexes Table A; one touching generated output indexes
    // Table B, and its 3-gram prefix joins Table B3 when that 3-gram touches generated output
    // too (the prompt's 3-grams stay out - Table A's 4-grams already cover them).  Most-
    // recent-first occupancy: new positions push back, the oldest drops past kMaxOcc.
    void index_new_windows_(int from) {
        const int end = static_cast<int>(hist_.size());
        for (int i = std::max(0, from - (kMinMatch - 1)); i + kMinMatch <= end; ++i) {
            const uint64_t key = mix_window_(hist_.data() + i, kMinMatch);
            add_occurrence_((i + kMinMatch <= gen_start_) ? table_a_ : table_b_, key, i);
        }
        for (int i = std::max(0, from - (kMinMatchFallback - 1)); i + kMinMatchFallback <= end;
             ++i) {
            if (i + kMinMatchFallback > gen_start_)  // the 3-gram touches generated output
                add_occurrence_(table_b3_, mix_window_(hist_.data() + i, kMinMatchFallback), i);
        }
    }

    static void add_occurrence_(Table& t, uint64_t key, int pos) {
        std::vector<int32_t>& occ = t[key];
        occ.push_back(static_cast<int32_t>(pos));
        if (static_cast<int>(occ.size()) > kMaxOcc)
            occ.erase(occ.begin(), occ.begin() + (occ.size() - kMaxOcc));
    }

    // Walks `table`'s candidates for the history's last `match` tokens, most-recent-first, and
    // returns the first verified occurrence's continuation (up to max_draft tokens, at least 1).
    std::vector<int32_t> propose_from_(const Table& table, int match, int max_draft) const {
        const int n = static_cast<int>(hist_.size());
        if (n < match) return {};
        const int32_t* ctx = hist_.data() + (n - match);
        const auto it = table.find(mix_window_(ctx, match));
        if (it == table.end()) return {};
        for (size_t c = it->second.size(); c-- > 0;) {
            const int p = it->second[c];
            if (p + match > n) continue;  // a stale window past a reset cannot happen; belt
            bool ok = true;
            for (int i = 0; i < match; ++i)
                if (hist_[static_cast<size_t>(p) + static_cast<size_t>(i)] != ctx[i]) {
                    ok = false;
                    break;
                }
            if (!ok) continue;  // hash collision (or a stale position): skip the candidate
            const int avail = n - (p + match);
            if (avail <= 0) continue;  // the occurrence is the context itself; try an older one
            const int take = avail < max_draft ? avail : max_draft;
            return std::vector<int32_t>(hist_.begin() + (p + match),
                                        hist_.begin() + (p + match) + take);
        }
        return {};
    }

    std::vector<int32_t> hist_;  // the request's tokens: the prompt, then the generated output
    int gen_start_ = 0;          // hist_[0, gen_start) is the prompt (Table A's range)
    Table table_a_;              // the prompt's 4-grams
    Table table_b_;              // the generated output's 4-grams
    Table table_b3_;             // the generated output's 3-grams (the short-match fallback)
    Stats stats_{};
};

}  // namespace strata::cascade3
