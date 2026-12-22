// engine/src/cascade3/c3_suffix_drafter_test.cpp - standalone CPU test for the suffix/n-gram
// speculative drafter (c3_suffix_drafter.hpp): the table indexing, the proposal walk, the caps
// and the collision-safe verification.  Needs no GPU, no model, no toolkit, no network:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_suffix_drafter_test.cpp -o c3_suffix_drafter_test && ./c3_suffix_drafter_test
//
// (the sibling CMakeLists.txt builds and registers the same binary as c3_suffix_drafter_test).
//
// What it checks:
//   1. Table A (the prompt's 4-grams): an exact in-prompt repeat proposes the continuation that
//      followed it; the max_draft cap truncates; a fresh drafter replays the same proposal
//      (determinism);
//   2. Table B (the generated output's 4-grams): committed tokens propose their own repeats and
//      are consulted before Table A (the generated output's latest phrasing wins);
//   3. Table B3 (the generated 3-gram fallback): a 3-token generated repeat proposes behind a
//      3-token match when no 4-gram matches the context anywhere;
//   4. the guards: no proposal under 4 history tokens, none for a context whose every occurrence
//      lacks a continuation, none on empty tables or a max_draft of 0; a continuation-less
//      newest occurrence (the context is the history's tail) falls back to an older one;
//   5. recency and occupancy: the same context at two positions proposes the latest occurrence's
//      continuation; past kMaxOcc occurrences the bookkeeping stays consistent (the walk lands
//      on a kept position);
//   6. the stats counters move the way the calls say (asks / proposals / drafted).
//
// Note on expectations: the history is cyclic - a continuation is whatever followed the matched
// occurrence IN the history, so it can wrap past the block's end.  The most-recent-first walk
// picks the newest occurrence that still has continuation tokens left.
#include "c3_suffix_drafter.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using strata::cascade3::C3SuffixDrafter;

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

void check_eq(const std::vector<int32_t>& got, const std::vector<int32_t>& want, const char* what) {
    ++checks;
    if (got == want) return;
    ++failures;
    std::fprintf(stderr, "FAIL: %s (got %zu ids [", what, got.size());
    for (int32_t t : got) std::fprintf(stderr, " %d", t);
    std::fprintf(stderr, " ], want %zu [", want.size());
    for (int32_t t : want) std::fprintf(stderr, " %d", t);
    std::fprintf(stderr, " ])\n");
}

// A deterministic pseudo-random token stream (an LCG, the parity harness's shape) so the tests
// need no tokenizer and no fixture file.
std::vector<int32_t> lcg_tokens(size_t n, uint64_t seed, int32_t modulus) {
    std::vector<int32_t> out;
    out.reserve(n);
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        out.push_back(static_cast<int32_t>((s >> 33) % static_cast<uint64_t>(modulus)));
    }
    return out;
}

// `block` repeated `reps` times, then its first `trigger` tokens again (the repeated prompt's
// shape: the drafter should propose the block's continuation behind the trigger).
std::vector<int32_t> repeated_prompt(const std::vector<int32_t>& block, int reps, int trigger) {
    std::vector<int32_t> out;
    for (int r = 0; r < reps; ++r) out.insert(out.end(), block.begin(), block.end());
    out.insert(out.end(), block.begin(), block.begin() + trigger);
    return out;
}

}  // namespace

int main() {
    // ---- 1. Table A: an exact prompt repeat proposes its continuation -----------------------
    {
        const std::vector<int32_t> block = {11, 22, 33, 44, 55, 66, 77, 88};
        C3SuffixDrafter d;
        // The history ends with the block's first 4 again: the context matches the trigger's own
        // head occurrence (no continuation - it is the tail) and falls to the previous
        // repetition, whose continuation starts with the block's second half.
        d.reset(repeated_prompt(block, 3, 4));
        check_eq(d.propose(4), {55, 66, 77, 88}, "Table A proposes the repeat's continuation");
        check_eq(d.propose(2), {55, 66}, "the max_draft cap truncates the proposal");
        check_eq(d.propose(1), {55}, "a max_draft of 1 still proposes");
        // A wider cap takes the cyclic continuation (the history repeats, so the continuation
        // wraps past the block's end).
        check_eq(d.propose(8), {55, 66, 77, 88, 11, 22, 33, 44},
                 "the cyclic continuation follows the history, not the block");
        C3SuffixDrafter d2;
        d2.reset(repeated_prompt(block, 3, 4));
        check_eq(d2.propose(4), {55, 66, 77, 88}, "the proposal is deterministic");
    }
    {
        // The trigger is a partial block: the newest occurrence with continuation is one block
        // repetition back, and the (cyclic) continuation caps at max_draft.
        const std::vector<int32_t> block = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        C3SuffixDrafter d;
        d.reset(repeated_prompt(block, 4, 3));  // ... 1 2 3
        // The context is 10 1 2 3; the newest occurrence with continuation is one repetition
        // back, whose cyclic continuation caps at the 8 asked for.
        check_eq(d.propose(8), {4, 5, 6, 7, 8, 9, 10, 1}, "the proposal caps at max_draft");
    }

    // ---- 2. Table B: committed generated tokens propose their own repeats ------------------
    {
        const std::vector<int32_t> prompt = lcg_tokens(40, 0xC3F00DULL, 90000);
        C3SuffixDrafter d;
        d.reset(prompt);
        check(d.propose(8).empty(), "an unrepeatable prompt proposes nothing");
        // The model emitted a JSON-ish envelope, filler, then the envelope's head again: the
        // context (the last 4 = the envelope's tail) continues with the filler and the
        // envelope's restart (the history's cyclic continuation).
        const std::vector<int32_t> env = {500, 501, 502, 503, 504, 505, 506, 507};
        const std::vector<int32_t> filler = lcg_tokens(6, 7ULL, 90000);
        d.commit(env);
        d.commit(filler);
        d.commit(env);
        std::vector<int32_t> want = filler;
        want.push_back(500);
        want.push_back(501);
        check_eq(d.propose(8), want, "Table B proposes the generated envelope's repeat");
        check(d.history_size() == prompt.size() + 2 * env.size() + filler.size(),
              "commit grows the history by exactly the committed tokens");
    }
    {
        // Table B is consulted before Table A: both hold the context, B's (generated, newer)
        // continuation wins.
        C3SuffixDrafter d;
        d.reset({1, 2, 3, 4, 50, 60, 70, 80, 91, 5, 5, 5, 5});  // A holds 50 60 70 80 -> 91 ...
        d.commit({50, 60, 70, 80, 92});                          // B: the envelope, then 92
        d.commit({50, 60, 70, 80});                              // the history ends on the context
        check_eq(d.propose(8), {92, 50, 60, 70, 80},
                 "Table B's generated continuation wins over Table A's");
    }

    // ---- 3. Table B3: the 3-token generated fallback ---------------------------------------
    {
        C3SuffixDrafter d;
        d.reset(lcg_tokens(32, 0xB3FA11ULL, 90000));  // an unrepeatable prompt: no 4-gram matches
        const std::vector<int32_t> filler = lcg_tokens(5, 11ULL, 90000);
        d.commit({71, 72, 73, 80});
        d.commit(filler);
        d.commit({71, 72, 73});  // the history ends on the 3-gram; its only earlier occurrence
                                 // continues with 80, the filler and the 3-gram again (cyclic)
        check_eq(d.propose(4), {80, filler[0], filler[1], filler[2]},
                 "Table B3 proposes behind a 3-token generated match");
    }

    // ---- 4. the guards ----------------------------------------------------------------------
    {
        C3SuffixDrafter d;
        d.reset({5, 6, 7});
        check(d.propose(8).empty(), "under 4 history tokens: no proposal");
        d.reset({1, 2, 3, 4});
        check(d.propose(8).empty(), "a 4-token history's context has no continuation");
        C3SuffixDrafter e;
        e.reset({});
        check(e.propose(8).empty(), "an empty prompt proposes nothing");
        e.commit({1, 2, 3, 4, 5, 6, 7, 8});
        e.commit({1, 2, 3, 4, 5, 6, 7, 8});
        // The context (the last 4) is 5 6 7 8; its earlier occurrence continues with the cyclic
        // restart of the generated run.
        check_eq(e.propose(8), {1, 2, 3, 4, 5, 6, 7, 8},
                 "a generated-only history still proposes");
        C3SuffixDrafter h;
        h.reset({});
        h.commit({1, 2, 3});
        h.commit({1, 2, 3});
        check_eq(h.propose(8), {1, 2, 3}, "a 3-token generated repeat proposes via B3");
        C3SuffixDrafter f;
        f.reset({1, 2, 3, 4, 9, 9, 1, 2, 3, 4});
        check_eq(f.propose(8), {9, 9, 1, 2, 3, 4},
                 "a continuation-less newest occurrence falls back older");
        C3SuffixDrafter g;
        g.reset({1, 2, 3, 4, 5, 1, 2, 3, 4});
        // The older occurrence has exactly 5 tokens of continuation left (avail-limited, under
        // the cap): the proposal is the tail, never padding.
        check_eq(g.propose(8), {5, 1, 2, 3, 4},
                 "the continuation is the available tail, not padding");
        check(g.propose(0).empty(), "a max_draft of 0 proposes nothing");
    }

    // ---- 5. recency and occupancy -----------------------------------------------------------
    {
        C3SuffixDrafter d;
        // The context 10 20 30 40 occurs three times (the last is the continuation-less tail);
        // the walk takes the latest with continuation (-> 42), not the oldest (-> 41).
        d.reset({10, 20, 30, 40, 41, 10, 20, 30, 40, 42, 10, 20, 30, 40});
        check_eq(d.propose(8), {42, 10, 20, 30, 40},
                 "the latest occurrence's continuation wins");
        // Past kMaxOcc (16) occurrences of the same 4-gram the tables keep the newest 16, and
        // the walk still lands on a kept, verified position (21 occurrences here).
        C3SuffixDrafter occ;
        std::vector<int32_t> prompt;
        for (int i = 0; i < 20; ++i) {
            prompt.insert(prompt.end(), {7, 7, 7, 7});
            prompt.push_back(200 + i);
        }
        prompt.insert(prompt.end(), {7, 7, 7, 7});  // the history ends on the context
        occ.reset(prompt);
        // The newest occurrence (the tail) has no continuation; the one before it continues
        // with 219 and the 7-run (the cyclic continuation, capped at 4).
        check_eq(occ.propose(4), {219, 7, 7, 7},
                 "past the occupancy cap the walk stays on live positions");
    }

    // ---- 6. the stats -----------------------------------------------------------------------
    {
        C3SuffixDrafter d;
        d.reset(repeated_prompt({1, 2, 3, 4, 5, 6}, 3, 4));
        (void)d.propose(8);
        (void)d.propose(8);
        (void)d.propose(8);  // the history does not move between proposes: same counters
        const C3SuffixDrafter::Stats s = d.stats();
        check(s.asks == 3, "every propose() counts an ask");
        check(s.proposals == 3, "every answering propose() counts a proposal");
        check(s.drafted == 18, "each proposal drafts its continuation (3 x 6 here)");
        d.commit({5, 6, 7, 8});
        (void)d.propose(8);
        check(d.stats().asks == 4, "commit does not touch the ask counter");
    }

    std::fprintf(stderr, "c3_suffix_drafter_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
