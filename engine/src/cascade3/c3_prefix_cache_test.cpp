// engine/src/cascade3/c3_prefix_cache_test.cpp - standalone CPU test for the Cascade-3
// prompt-prefix checkpoint (c3_prefix_cache.hpp): the hit/miss decision logic, and the exact
// state equivalence a hit relies on - continuing from a saved Mamba-2 layer snapshot versus a
// full fresh run must give bitwise-identical final states and outputs, and attention continuing
// from the checkpoint boundary (over the stale KV a previous generation left in the planes) must
// give bitwise-identical outputs and planes.  Needs no GPU, no model, no downloads:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_prefix_cache_test.cpp -o c3_prefix_cache_test && ./c3_prefix_cache_test
//
// (the sibling CMakeLists.txt builds and registers the same binary as c3_prefix_cache_test).
//
// What it checks:
//   1. the decision logic: c3_prefix_lcp; a hit only for a valid checkpoint strictly extended by
//      the prompt; misses for a shorter match, a divergence inside the prefix, an equal-length
//      repeat (next_id must come from a fresh token), and a stale checkpoint;
//   2. Mamba-2 snapshot/restore equivalence (the zero-drift test): fresh P+S on one slot vs
//      P -> save -> the source slot keeps stepping -> restore into a fresh slot -> S - the final
//      conv and SSM states and the last step's output bitwise equal; a different suffix on the
//      restored state diverges (the test can see drift);
//   3. attention position-boundary equivalence: fresh P+S in one pass vs P, a simulated
//      generation G (stale KV beyond the boundary), then S re-written from the boundary - the S
//      outputs bitwise equal (the stale tail is never read) and the planes over the live token
//      range bitwise equal.
#include "c3_prefix_cache.hpp"
#include "attn/c3_attn_ref.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::cascade3;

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

// Bit-exact float buffer compare (the reference is deterministic, so parity holds bitwise).
void check_bitwise(const float* a, const float* b, size_t n, const char* what) {
    ++checks;
    if (a != nullptr && b != nullptr && std::memcmp(a, b, n * sizeof(float)) == 0) return;
    float max_diff = 0.0f;
    if (a != nullptr && b != nullptr) {
        for (size_t i = 0; i < n; ++i) {
            const float d = std::fabs(a[i] - b[i]);
            if (d > max_diff) max_diff = d;
        }
    }
    ++failures;
    std::fprintf(stderr, "FAIL: %s (max |diff| = %.9g)\n", what, max_diff);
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
    float uniform01() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }  // [0, 1)
    float symmetric() { return uniform01() * 2.0f - 1.0f; }                                // [-1, 1)
    void fill(std::vector<float>& v, float amp) {
        for (float& x : v) x = symmetric() * amp;
    }
};

// A full Cascade-3 Mamba-2 layer of pseudo-random weights (sizes per C3Mamba2Dims) - the
// c3_mamba2_ref_test pattern.
struct LayerWeights {
    std::vector<float> in_proj, conv_weight, conv_bias, a_log, dt_bias, d_skip, norm_weight, out_proj;

    static LayerWeights make(int d_model, uint64_t seed) {
        using D = C3Mamba2Dims;
        SplitMix64 rng(seed);
        LayerWeights w;
        w.in_proj.resize(static_cast<size_t>(D::kInProjRows) * d_model);
        for (float& v : w.in_proj) v = 0.05f * rng.symmetric();
        w.conv_weight.resize(static_cast<size_t>(D::kXBC) * D::kDConv);
        for (float& v : w.conv_weight) v = 0.5f * rng.symmetric();
        w.conv_bias.resize(D::kXBC);
        for (float& v : w.conv_bias) v = 0.1f * rng.symmetric();
        w.a_log.resize(D::kDt);
        for (float& v : w.a_log) v = std::log(1.0f + 15.0f * rng.uniform01());  // A in [1, 16]
        w.dt_bias.resize(D::kDt);
        for (float& v : w.dt_bias) v = 0.5f * rng.symmetric();
        w.d_skip.resize(D::kDt);
        for (float& v : w.d_skip) v = 0.5f * rng.symmetric();
        w.norm_weight.resize(D::kDInner);
        for (float& v : w.norm_weight) v = 1.0f + 0.2f * rng.symmetric();
        w.out_proj.resize(static_cast<size_t>(d_model) * static_cast<size_t>(D::kDInner));
        for (float& v : w.out_proj) v = 0.05f * rng.symmetric();
        return w;
    }

    C3Mamba2Weights view() {
        C3Mamba2Weights v;
        v.d_model = static_cast<int>(in_proj.size() / static_cast<size_t>(C3Mamba2Dims::kInProjRows));
        v.in_proj = in_proj.data();
        v.conv_weight = conv_weight.data();
        v.conv_bias = conv_bias.data();
        v.a_log = a_log.data();
        v.dt_bias = dt_bias.data();
        v.d_skip = d_skip.data();
        v.norm_weight = norm_weight.data();
        v.out_proj = out_proj.data();
        return v;
    }
};

void copy_slot_state(const C3Mamba2States& st, int slot, std::vector<float>& conv,
                     std::vector<float>& ssm) {
    conv.assign(st.conv(slot), st.conv(slot) + C3Mamba2Dims::kConvStatePerSlot);
    ssm.assign(st.ssm(slot), st.ssm(slot) + C3Mamba2Dims::kSsmStatePerSlot);
}

// The reference's attention weight set, small entries so the softmax stays soft.
C3AttnWeights random_attn_weights(SplitMix64& rng, float amp) {
    C3AttnWeights w;
    w.alloc();
    rng.fill(w.wq, amp);
    rng.fill(w.wk, amp);
    rng.fill(w.wv, amp);
    rng.fill(w.wo, amp);
    return w;
}

// The bytes of one (slot, layer) plane pair's first n_tokens tokens, compared across two caches.
bool plane_tokens_eq(const C3KVCache& a, const C3KVCache& b, int slot, int layer, int n_tokens) {
    if (a.elem_size() != b.elem_size()) return false;
    const size_t elems = static_cast<size_t>(n_tokens) * C3AttnDims::kHeadDim;
    for (int kv = 0; kv < 2; ++kv)
        for (int h = 0; h < C3AttnDims::kNKVHeads; ++h) {
            const size_t ab = a.plane_base(slot, layer, kv, h) * a.elem_size();
            const size_t bb = b.plane_base(slot, layer, kv, h) * b.elem_size();
            const size_t bytes = elems * a.elem_size();
            if (ab + bytes > a.data.size() || bb + bytes > b.data.size()) return false;
            if (std::memcmp(a.data.data() + ab, b.data.data() + bb, bytes) != 0) return false;
        }
    return true;
}

// --- 1. the decision logic ---

void test_decision_logic() {
    std::printf("c3_prefix_cache_test: the hit/miss decision logic\n");
    size_t reuse = 999;

    check(c3_prefix_lcp({}, {}) == 0, "lcp of two empty sequences is 0");
    check(c3_prefix_lcp({1, 2, 3}, {1, 2, 3, 4}) == 3, "lcp of a strict prefix is the shorter length");
    check(c3_prefix_lcp({1, 2, 3}, {1, 2, 9, 4}) == 2, "lcp stops at the first divergence");
    check(c3_prefix_lcp({7, 7}, {8, 7}) == 0, "lcp of diverging-first-token sequences is 0");

    C3PrefixCheckpoint ck;
    ck.tokens = {10, 20, 30};
    ck.kv_pos = 3;
    ck.valid = true;

    check(c3_prefix_cache_hit(ck, {10, 20, 30, 40, 50}, reuse) && reuse == 3,
          "a strict extension is a hit at the checkpoint's boundary");
    check(!c3_prefix_cache_hit(ck, {10, 20, 30}, reuse),
          "an equal-length repeat is a miss (next_id must come from a fresh token)");
    check(!c3_prefix_cache_hit(ck, {10, 20}, reuse),
          "a shorter matching prompt is a miss (no snapshot at that boundary)");
    check(!c3_prefix_cache_hit(ck, {10, 20, 99, 40}, reuse),
          "a divergence inside the prefix is a miss");
    check(!c3_prefix_cache_hit(ck, {10, 20, 30, 40, 30, 20, 10}, reuse) ||
              reuse == 3,
          "a later divergence after the boundary does not extend the reuse length");
    check(!c3_prefix_cache_hit(ck, {9, 20, 30, 40}, reuse),
          "a first-token divergence is a miss");

    C3PrefixCheckpoint stale;
    stale.tokens = {10, 20, 30};
    stale.valid = false;
    check(!c3_prefix_cache_hit(stale, {10, 20, 30, 40}, reuse),
          "an invalidated checkpoint is a miss");

    C3PrefixCheckpoint fresh_but_short;
    fresh_but_short.tokens = {10};
    fresh_but_short.valid = true;
    check(c3_prefix_cache_hit(fresh_but_short, {10, 11}, reuse) && reuse == 1,
          "a one-token checkpoint extends like any other");
}

// --- 1b. the multi-checkpoint ring ---

void test_ring_logic() {
    std::printf("c3_prefix_cache_test: the multi-checkpoint ring\n");
    size_t reuse = 999;
    size_t entry = kC3PrefixRingNoTag;
    size_t evicted = kC3PrefixRingNoTag;

    // (a) the hit picks the LONGEST strict prefix among multiple checkpoints
    C3PrefixRing ring;
    c3_ring_save(ring, {10}, 1, 0, nullptr);
    c3_ring_save(ring, {10, 20}, 2, 1, nullptr);
    c3_ring_save(ring, {10, 20, 30}, 3, 2, nullptr);
    check(ring.entries.size() == 3, "the ring holds every distinct checkpoint");
    check(c3_ring_hit(ring, {10, 20, 30, 40}, reuse, &entry) && reuse == 3 && entry == 2,
          "the longest matching checkpoint wins");
    check(c3_ring_hit(ring, {10, 20, 99}, reuse, &entry) && reuse == 2 && entry == 1,
          "a divergence inside a longer entry falls back to the shorter one");
    check(c3_ring_hit(ring, {10, 99}, reuse, &entry) && reuse == 1 && entry == 0,
          "a one-token shared prefix still hits");
    check(!c3_ring_hit(ring, {10}, reuse, &entry),
          "an equal-length repeat of the shortest entry is a miss");
    check(c3_ring_hit(ring, {10, 20}, reuse, &entry) && reuse == 1 && entry == 0,
          "a shorter matching prompt still hits the shorter checkpoint");
    check(!c3_ring_hit(ring, {11, 22, 33, 44}, reuse, &entry),
          "a prompt matching no entry is a miss");
    check(!c3_ring_hit(C3PrefixRing{}, {10, 20}, reuse, &entry),
          "an empty ring is a miss");

    // (b) retry/branch after a tail edit (a truncated think block, a regenerated tool call):
    //     the latest checkpoint misses but the retained older one - the shared prefix - hits
    C3PrefixRing ring4;
    const std::vector<int> hist1 = {1, 2, 3};        // a first turn's prompt
    const std::vector<int> hist2 = {1, 2, 3, 4, 5};  // the next turn: a strict extension
    c3_ring_save(ring4, hist1, 3, 0, nullptr);
    check(c3_ring_hit(ring4, hist2, reuse, &entry) && reuse == 3,
          "the next turn hits the first turn's checkpoint");
    c3_ring_save(ring4, hist2, 5, 1, nullptr);
    const std::vector<int> hist2b = {1, 2, 3, 4, 9};  // the same history with an edited tail
    check(c3_ring_hit(ring4, hist2b, reuse, &entry) && reuse == 3,
          "the edited-tail retry hits the retained older checkpoint, not the stale latest");
    std::vector<size_t> pruned;
    check(c3_ring_prune(ring4, hist2b, &pruned) == 1 && pruned.size() == 1 && pruned[0] == 1,
          "the prune drops the stale latest checkpoint and reports its pair");
    check(ring4.entries.size() == 1 && ring4.entries[0].ck.tokens == hist1,
          "the shared-prefix checkpoint survives the prune");
    c3_ring_save(ring4, hist2b, 5, 2, nullptr);
    check(c3_ring_hit(ring4, {1, 2, 3, 4, 9, 10}, reuse, &entry) && reuse == 5,
          "the retried turn's checkpoint extends like any other");

    // (b2) a prompt sharing no strict prefix with the ring prunes everything
    C3PrefixRing ring5;
    c3_ring_save(ring5, {1, 2, 3}, 3, 0, nullptr);
    check(!c3_ring_hit(ring5, {1, 2, 9}, reuse, &entry),
          "an interior divergence is a miss");
    pruned.clear();
    check(c3_ring_prune(ring5, {1, 2, 9}, &pruned) == 1 && pruned[0] == 0,
          "the prune drops an entry that is no strict prefix of the new prompt");
    check(ring5.entries.empty(), "the ring is empty after a full prune");
    check(c3_ring_prune(ring5, {1, 2, 9}, &pruned) == 0,
          "pruning an empty ring removes nothing");

    // (c) LRU eviction at capacity, and dedupe (a refresh displaces the old pair, not an entry)
    C3PrefixRing ring6;
    for (int t = 1; t <= 4; ++t) {
        evicted = kC3PrefixRingNoTag;
        c3_ring_save(ring6, {t}, 1, static_cast<size_t>(t - 1), &evicted);
        check(evicted == kC3PrefixRingNoTag, "saving below capacity evicts nothing");
    }
    check(ring6.entries.size() == kC3PrefixRingCapacity, "the ring holds its capacity");
    evicted = kC3PrefixRingNoTag;
    c3_ring_save(ring6, {5}, 1, 4, &evicted);
    check(evicted == 0 && ring6.entries.size() == kC3PrefixRingCapacity,
          "saving past capacity evicts the LRU entry and reports its tag");
    check(!c3_ring_hit(ring6, {1, 9}, reuse, &entry), "the evicted checkpoint no longer hits");
    check(c3_ring_hit(ring6, {2, 9}, reuse, &entry) && reuse == 1,
          "the survivors still hit");
    evicted = kC3PrefixRingNoTag;
    c3_ring_save(ring6, {2}, 1, 9, &evicted);  // touch {2}: a refresh, not an insert
    check(evicted == 1 && ring6.entries.size() == kC3PrefixRingCapacity,
          "re-saving a live entry refreshes it in place and reports its displaced pair");
    evicted = kC3PrefixRingNoTag;
    c3_ring_save(ring6, {6}, 1, 5, &evicted);
    check(evicted == 2, "the refreshed entry is not the LRU victim - the untouched one is");
    check(c3_ring_hit(ring6, {3, 9}, reuse, &entry) == false,
          "the newly evicted checkpoint no longer hits");
    check(c3_ring_hit(ring6, {2, 9}, reuse, &entry) && reuse == 1,
          "the refreshed checkpoint still hits");

    // (d) the strict-extension invariant: a hit's reuse length is always an exact saved
    //     boundary - never an interior common prefix of a checkpoint, never a rewind to a
    //     boundary no snapshot was taken at
    C3PrefixRing ring7;
    c3_ring_save(ring7, {7, 8}, 2, 0, nullptr);
    c3_ring_save(ring7, {7, 8, 9}, 3, 1, nullptr);
    check(c3_ring_hit(ring7, {7, 8, 9, 10}, reuse, &entry) && reuse == 3 && entry == 1,
          "reuse is the longest saved boundary, not the prompt's interior common prefix");
    check(c3_ring_hit(ring7, {7, 8, 9, 1}, reuse, &entry) && reuse == 3,
          "a later divergence after the boundary does not extend the reuse length");
    size_t entry7 = entry;
    check(ring7.entries[entry7].ck.tokens.size() == reuse,
          "every reuse length equals the matched checkpoint's own boundary");

    // (d2) an entry equal in length to the prompt is not a strict prefix: pruned, then its
    //      re-save re-references it fresh (the engine's same-prompt retry path)
    C3PrefixRing ring8;
    const std::vector<int> same = {4, 5, 6};
    c3_ring_save(ring8, same, 3, 0, nullptr);
    pruned.clear();
    check(c3_ring_prune(ring8, same, &pruned) == 1,
          "an entry equal in length to the prompt is pruned (no boundary below it)");
    check(ring8.entries.empty(), "the equal-length entry is gone");
    c3_ring_save(ring8, same, 3, 1, nullptr);
    check(ring8.entries.size() == 1 && ring8.entries[0].ck.tokens == same &&
              ring8.entries[0].tag == 1,
          "the re-saved prompt re-references the fresh pair");
    check(!c3_ring_hit(ring8, same, reuse, &entry),
          "the equal-length prompt still cannot hit its own checkpoint");
}

// --- 1c. the interior grid checkpoint's ring entry (the serve prefill's grid save) ---

void test_ring_interior_entries() {
    std::printf("c3_prefix_cache_test: the interior grid checkpoint's ring entry\n");
    size_t reuse = 999;
    size_t entry = kC3PrefixRingNoTag;
    size_t evicted = kC3PrefixRingNoTag;

    // A first prompt's prefill: the grid checkpoint (interior), then the turn's end save.
    C3PrefixRing ring;
    const std::vector<int> grid_tokens = {1, 2, 3, 4};        // prompt[0, g), g the grid point
    const std::vector<int> full_tokens = {1, 2, 3, 4, 5, 6};  // the same prompt's end
    evicted = 99;
    check(c3_ring_save_interior(ring, grid_tokens, 4, 7, &evicted) == 0 &&
              evicted == kC3PrefixRingNoTag,
          "the first interior save inserts and evicts nothing");
    check(ring.entries.size() == 1 && ring.entries[0].interior &&
              ring.entries[0].ck.tokens == grid_tokens && ring.entries[0].ck.kv_pos == 4 &&
              ring.entries[0].tag == 7,
          "the interior entry carries the grid boundary");
    (void)c3_ring_save(ring, full_tokens, 6, 8, nullptr);
    check(ring.entries.size() == 2 && !ring.entries[1].interior && ring.entries[1].tag == 8,
          "the turn's end save lands beside the interior entry as a plain entry");

    // The next prefill's interior save replaces the interior entry in place - same pair - and
    // the turn checkpoint keeps its entry and its pair.
    evicted = 99;
    check(c3_ring_save_interior(ring, {1, 2, 3}, 3, 7, &evicted) == 0 &&
              evicted == kC3PrefixRingNoTag,
          "the next interior save replaces the interior entry and evicts nothing");
    check(ring.entries.size() == 2 && ring.entries[0].interior &&
              ring.entries[0].ck.tokens == std::vector<int>({1, 2, 3}) &&
              ring.entries[0].tag == 7 && ring.entries[1].ck.tokens == full_tokens &&
              ring.entries[1].tag == 8,
          "the interior entry is replaced in place; the turn entry is untouched");

    // The hit test: the interior entry is a first-class citizen.
    check(c3_ring_hit(ring, {1, 2, 3, 4}, reuse, &entry) && reuse == 3 && entry == 0,
          "a prompt the turn entry equals in length still hits the interior boundary");
    check(c3_ring_hit(ring, full_tokens, reuse, &entry) && reuse == 3 && entry == 0,
          "the identical prompt (a retry) hits the interior boundary - the equal-length turn "
          "entry is skipped by the strict-extension rule");
    check(c3_ring_hit(ring, {1, 2, 3, 9, 9}, reuse, &entry) && reuse == 3 && entry == 0,
          "a prompt diverging after the grid point hits the interior entry");
    check(!c3_ring_hit(ring, {1, 2, 9, 4, 5}, reuse, &entry),
          "a prompt diverging before the grid point is a miss");

    // The prune keeps or drops the interior entry by the same rule it applies to any entry.
    std::vector<size_t> pruned;
    check(c3_ring_prune(ring, {1, 2, 3, 9, 9}, &pruned) == 1 && pruned[0] == 8 &&
              ring.entries.size() == 1 && ring.entries[0].interior,
          "the prune keeps the interior entry and drops the turn entry it no longer prefixes");

    // A full ring with no interior entry: the interior save is skipped, never evicts a turn
    // checkpoint (the engines log the skip and go on).
    C3PrefixRing full;
    for (size_t t = 0; t < kC3PrefixRingCapacity; ++t) {
        std::vector<int> tokens(static_cast<size_t>(t) + 1, static_cast<int>(t) + 10);
        (void)c3_ring_save(full, tokens, static_cast<int>(t) + 1, t, nullptr);
    }
    check(full.entries.size() == kC3PrefixRingCapacity, "the ring is at capacity");
    evicted = 99;
    check(c3_ring_save_interior(full, {42, 42}, 2, 9, &evicted) == kC3PrefixRingNoTag &&
              evicted == kC3PrefixRingNoTag && full.entries.size() == kC3PrefixRingCapacity,
          "an interior save into a full ring is skipped without evicting anything");

    // The failed interior save's salvage: the interior entry drops with its pair reported.
    (void)c3_ring_save_interior(ring, {5, 5}, 2, 3, nullptr);
    evicted = kC3PrefixRingNoTag;
    check(c3_ring_drop_interior(ring, &evicted) && ring.entries.empty() && evicted == 3,
          "the interior entry drops with its pair reported");
    check(!c3_ring_drop_interior(ring, nullptr), "no interior entry, nothing drops");
}

// --- 2. the Mamba-2 snapshot/restore equivalence ---

void test_mamba2_restore_equivalence() {
    std::printf("c3_prefix_cache_test: Mamba-2 snapshot/restore equivalence (d_model=512)\n");
    const int d_model = 512;
    const size_t dm = static_cast<size_t>(d_model);
    LayerWeights lw = LayerWeights::make(d_model, 0xC3C1ull);
    C3Mamba2Weights w = lw.view();
    C3Mamba2Scratch sc;

    // The schedule: P (the checkpointed prompt), G (the generation the source slot keeps
    // running after the save - what a real request does between prefill and the next turn),
    // S (the next request's suffix), and Alt (a different suffix, for the negative control).
    const int p_len = 12, g_len = 4, s_len = 5;
    std::vector<float> p_tok(static_cast<size_t>(p_len) * dm), g_tok(static_cast<size_t>(g_len) * dm),
        s_tok(static_cast<size_t>(s_len) * dm), alt_tok(static_cast<size_t>(s_len) * dm);
    SplitMix64 rng(0x9C3ull);
    rng.fill(p_tok, 0.1f);
    rng.fill(g_tok, 0.1f);
    rng.fill(s_tok, 0.1f);
    rng.fill(alt_tok, 0.1f);
    for (size_t i = 0; i < alt_tok.size(); ++i) alt_tok[i] += 0.05f;  // Alt differs from S

    std::vector<float> out(dm, 0.0f);

    // Fresh: P then S on slot 0, nothing in between - what a full re-prefill computes.
    C3Mamba2States fresh(3);
    for (int t = 0; t < p_len; ++t)
        c3_mamba2_decode_step(w, fresh, 0, p_tok.data() + static_cast<size_t>(t) * dm, out.data(), sc);
    std::vector<float> fresh_last_out(dm, 0.0f);
    for (int t = 0; t < s_len; ++t) {
        float* dst = t + 1 == s_len ? fresh_last_out.data() : out.data();
        c3_mamba2_decode_step(w, fresh, 0, s_tok.data() + static_cast<size_t>(t) * dm, dst, sc);
    }
    std::vector<float> fresh_conv, fresh_ssm;
    copy_slot_state(fresh, 0, fresh_conv, fresh_ssm);

    // Cached: P on slot 1, save at the boundary, G on slot 1 (the snapshot must not move with
    // it), restore into slot 2, S on slot 2 - what a cache hit computes.
    C3Mamba2States cached(3);
    for (int t = 0; t < p_len; ++t)
        c3_mamba2_decode_step(w, cached, 1, p_tok.data() + static_cast<size_t>(t) * dm, out.data(), sc);
    std::vector<float> conv_ckpt(C3Mamba2Dims::kConvStatePerSlot, 0.0f),
        ssm_ckpt(C3Mamba2Dims::kSsmStatePerSlot, 0.0f);
    c3_mamba2_layer_save(cached, 1, conv_ckpt.data(), ssm_ckpt.data());
    for (int t = 0; t < g_len; ++t)
        c3_mamba2_decode_step(w, cached, 1, g_tok.data() + static_cast<size_t>(t) * dm, out.data(), sc);
    std::vector<float> conv_after_gen, ssm_after_gen;
    copy_slot_state(cached, 1, conv_after_gen, ssm_after_gen);
    check(std::memcmp(conv_ckpt.data(), conv_after_gen.data(),
                      C3Mamba2Dims::kConvStatePerSlot * sizeof(float)) != 0 &&
              std::memcmp(ssm_ckpt.data(), ssm_after_gen.data(),
                          C3Mamba2Dims::kSsmStatePerSlot * sizeof(float)) != 0,
          "the source slot's states moved on after the save (the snapshot is a copy)");
    c3_mamba2_layer_restore(cached, 2, conv_ckpt.data(), ssm_ckpt.data());
    std::vector<float> cached_last_out(dm, 0.0f);
    for (int t = 0; t < s_len; ++t) {
        float* dst = t + 1 == s_len ? cached_last_out.data() : out.data();
        c3_mamba2_decode_step(w, cached, 2, s_tok.data() + static_cast<size_t>(t) * dm, dst, sc);
    }
    std::vector<float> cached_conv, cached_ssm;
    copy_slot_state(cached, 2, cached_conv, cached_ssm);

    check_bitwise(fresh_conv.data(), cached_conv.data(), C3Mamba2Dims::kConvStatePerSlot,
                  "restored continuation == fresh prefill, conv states bitwise");
    check_bitwise(fresh_ssm.data(), cached_ssm.data(), C3Mamba2Dims::kSsmStatePerSlot,
                  "restored continuation == fresh prefill, SSM states bitwise");
    check_bitwise(fresh_last_out.data(), cached_last_out.data(), dm,
                  "restored continuation == fresh prefill, last step's output bitwise");

    // Negative control: a different suffix on the same restored state diverges - the test can
    // see drift when it exists.
    c3_mamba2_layer_restore(cached, 2, conv_ckpt.data(), ssm_ckpt.data());
    for (int t = 0; t < s_len; ++t)
        c3_mamba2_decode_step(w, cached, 2, alt_tok.data() + static_cast<size_t>(t) * dm, out.data(), sc);
    std::vector<float> alt_conv, alt_ssm;
    copy_slot_state(cached, 2, alt_conv, alt_ssm);
    check(std::memcmp(fresh_conv.data(), alt_conv.data(),
                      C3Mamba2Dims::kConvStatePerSlot * sizeof(float)) != 0,
          "a different suffix on the restored state diverges (conv)");
    check(std::memcmp(fresh_ssm.data(), alt_ssm.data(),
                      C3Mamba2Dims::kSsmStatePerSlot * sizeof(float)) != 0,
          "a different suffix on the restored state diverges (SSM)");
}

// --- 3. the attention position-boundary equivalence ---

void test_attention_boundary_equivalence() {
    std::printf("c3_prefix_cache_test: attention position-boundary equivalence\n");
    SplitMix64 rng(0xA77Eull);
    C3AttnWeights w = random_attn_weights(rng, 0.08f);
    const size_t dm = static_cast<size_t>(C3AttnDims::kDModel);

    const int p_len = 10, g_len = 6, s_len = 4;
    const int cap = p_len + g_len + 2;
    std::vector<float> p_tok(static_cast<size_t>(p_len) * dm), g_tok(static_cast<size_t>(g_len) * dm),
        s_tok(static_cast<size_t>(s_len) * dm);
    rng.fill(p_tok, 0.2f);
    rng.fill(g_tok, 0.2f);
    rng.fill(s_tok, 0.2f);

    C3KVCache fresh, hit;
    fresh.alloc(1, cap, C3KVDType::F32);
    hit.alloc(1, cap, C3KVDType::F32);

    // Fresh: P then S in one pass on slot 0 - what a full re-prefill computes.
    std::vector<float> out(dm, 0.0f);
    std::vector<std::vector<float>> fresh_s_out;
    for (int t = 0; t < p_len; ++t)
        c3_attn_decode(w, fresh, 0, 0, p_tok.data() + static_cast<size_t>(t) * dm, t, nullptr,
                       out.data());
    for (int t = 0; t < s_len; ++t) {
        fresh_s_out.emplace_back(dm, 0.0f);
        c3_attn_decode(w, fresh, 0, 0, s_tok.data() + static_cast<size_t>(t) * dm, p_len + t, nullptr,
                       fresh_s_out.back().data());
    }

    // Hit-shaped: P on slot 0, then a simulated generation G (stale KV beyond the boundary at
    // p_len - longer than S so its tail survives the suffix's writes), then the position
    // bookkeeping rewound to p_len (what the engine's cur_pos_ restore does) and S re-written
    // from there: each S token overwrites the stale G plane at its position and attends
    // [0, pos).
    for (int t = 0; t < p_len; ++t)
        c3_attn_decode(w, hit, 0, 0, p_tok.data() + static_cast<size_t>(t) * dm, t, nullptr,
                       out.data());
    for (int t = 0; t < g_len; ++t)
        c3_attn_decode(w, hit, 0, 0, g_tok.data() + static_cast<size_t>(t) * dm, p_len + t, nullptr,
                       out.data());
    std::vector<std::vector<float>> hit_s_out;
    for (int t = 0; t < s_len; ++t) {
        hit_s_out.emplace_back(dm, 0.0f);
        c3_attn_decode(w, hit, 0, 0, s_tok.data() + static_cast<size_t>(t) * dm, p_len + t, nullptr,
                       hit_s_out.back().data());
    }

    for (int t = 0; t < s_len; ++t)
        check_bitwise(fresh_s_out[static_cast<size_t>(t)].data(),
                      hit_s_out[static_cast<size_t>(t)].data(), dm,
                      "S from the boundary (stale tail in the planes) == fresh S, output bitwise");
    check(plane_tokens_eq(fresh, hit, 0, 0, p_len + s_len),
          "the live token range's K/V planes are bitwise equal after the boundary rewrite");
}

// --- the checkpoint-pair failure decision (F6) ---

void test_ckpt_pair_failure_decision() {
    std::printf("c3_prefix_cache_test: the checkpoint-pair failure decision\n");
    using D = strata::cascade3::C3CkptPairDecision;
    // The final save (after a fully-read prompt): an out-of-memory pair allocation reuses
    // the oldest saved state, or skips when the ring has nothing to give; every other
    // error keeps its road (the request fails).
    check(c3_ckpt_pair_failure_decision(true, true, true) == D::ReuseOldest,
          "final save + OOM + a ring entry: reuse the oldest saved state");
    check(c3_ckpt_pair_failure_decision(true, true, false) == D::Skip,
          "final save + OOM + an empty ring: skip the save");
    check(c3_ckpt_pair_failure_decision(true, false, true) == D::Fail,
          "final save + a non-OOM error: the request fails (its road)");
    check(c3_ckpt_pair_failure_decision(true, false, false) == D::Fail,
          "final save + a non-OOM error, empty ring: fail");
    // The interior save: any take failure skips - a turn checkpoint is never evicted for it.
    check(c3_ckpt_pair_failure_decision(false, true, true) == D::Skip,
          "interior save + OOM: skip, never evict a turn checkpoint");
    check(c3_ckpt_pair_failure_decision(false, false, true) == D::Skip,
          "interior save + a non-OOM error: skip");
    check(c3_ckpt_pair_failure_decision(false, true, false) == D::Skip,
          "interior save + OOM, empty ring: skip");
    check(c3_ckpt_pair_failure_decision(false, false, false) == D::Skip,
          "interior save + a non-OOM error, empty ring: skip");
}

// The next turn of the slot's own chat: no restore, the slot stands where the prompt goes on.
void test_live_goes_on() {
    std::printf("c3_prefix_cache_test: the chat goes on where the slot stands\n");
    const std::vector<int> live = {1, 2, 3, 4, 5};
    check(c3_live_goes_on(live, 5, false, {1, 2, 3, 4, 5, 6}), "a prompt that goes on");
    check(!c3_live_goes_on(live, 5, false, live), "the same tokens: one must be left to read");
    check(!c3_live_goes_on(live, 5, false, {1, 2, 3, 4}), "a shorter prompt");
    check(!c3_live_goes_on(live, 5, false, {1, 2, 3, 9, 5, 6}), "another word in the reply");
    check(!c3_live_goes_on(live, 5, true, {1, 2, 3, 4, 5, 6}), "a step failed half way: the state is not trusted");
    check(!c3_live_goes_on(live, 4, false, {1, 2, 3, 4, 5, 6}), "a read that was stopped: the position is behind the tokens");
    check(!c3_live_goes_on({}, 0, false, {1}), "an empty slot");
    C3PrefixRing ring;
    check(c3_ring_last_prompt(ring) == 0, "no checkpoint: no last prompt");
    c3_ring_save(ring, {1, 2}, 2, 0, nullptr);
    c3_ring_save(ring, {1, 2, 3}, 3, 1, nullptr);
    c3_ring_save_interior(ring, {1, 2, 3, 4}, 4, 2, nullptr);
    check(c3_ring_last_prompt(ring) == 3, "the longest turn, not the grid checkpoint");
}

}  // namespace

int main() {
    test_decision_logic();
    test_ring_logic();
    test_ring_interior_entries();
    test_ckpt_pair_failure_decision();
    test_mamba2_restore_equivalence();
    test_attention_boundary_equivalence();
    test_live_goes_on();
    std::printf("c3_prefix_cache_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
