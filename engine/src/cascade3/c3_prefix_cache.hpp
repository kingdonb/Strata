// engine/src/cascade3/c3_prefix_cache.hpp - the per-slot prompt-prefix checkpoint: the pure
// decision logic both serve engines share (c3_main.cpp's CpuEngine and GpuEngine), plus the
// Mamba-2 layer save/restore helpers the CPU engine and the equivalence test use.
//
// Why the exact-prefix rule: a Mamba-2 slot's conv/SSM state is the recurrence's result after
// every token fed so far, so a snapshot is only ever valid at exactly the boundary it was taken
// at.  Rewinding kv_pos to an interior common prefix would pair a correct attention prefix with
// a wrong Mamba-2 state - the cache therefore reuses state only when the new prompt strictly
// extends the checkpointed tokens, and prefills everything after that boundary.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "mamba2/c3_mamba2_ref.hpp"  // C3Mamba2States and the per-slot state sizes

namespace strata::cascade3 {

// One slot's checkpoint, saved right after the slot's prefill completes: the prompt's token ids
// and the KV position the prefill reached.  The Mamba-2 floats the position belongs to live in
// the engine's own checkpoint buffers (host vectors on the CPU path, device bytes behind the
// bridge's save/restore calls on the CUDA path); this struct is the bookkeeping that says when
// those bytes may be restored.
struct C3PrefixCheckpoint {
    bool valid = false;
    std::vector<int> tokens;  // the checkpointed prompt, the token ids as they were fed
    int kv_pos = 0;           // the KV position after those tokens (tokens.size() when saved)
};

// Longest common prefix length of two token id sequences.
inline size_t c3_prefix_lcp(const std::vector<int>& a, const std::vector<int>& b) {
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    size_t i = 0;
    for (; i < n && a[i] == b[i]; ++i) {}
    return i;
}

// The hit test.  Reuse is only sound when the new prompt is a strict extension of the
// checkpointed tokens: the snapshot's states and kv_pos belong to exactly that boundary, and at
// least one token must remain to feed so the request's next_id is computed fresh.  On hit,
// *reuse_len is the number of tokens the engine may skip (the checkpoint's kv_pos); every other
// shape - a shorter prompt, a divergence anywhere in the prefix, an equal-length repeat, a stale
// checkpoint - is a miss and the caller prefills from 0.
inline bool c3_prefix_cache_hit(const C3PrefixCheckpoint& ck, const std::vector<int>& prompt,
                                size_t& reuse_len) {
    if (!ck.valid || prompt.size() <= ck.tokens.size()) return false;
    if (std::memcmp(prompt.data(), ck.tokens.data(), ck.tokens.size() * sizeof(int)) != 0)
        return false;
    reuse_len = ck.tokens.size();
    return true;
}

// ---- one Mamba-2 layer's snapshot of one slot ------------------------------------
//
// Plain float copies: kConvStatePerSlot + kSsmStatePerSlot floats per (layer, slot).  The
// per-slot checkpoint buffers are caller-owned and layer-major - layer li's conv window at
// [li * kConvStatePerSlot] and SSM state at [li * kSsmStatePerSlot] - so a whole slot's
// checkpoint (23 layers, the plan's MAMBA2_STATE_BYTES_PER_SLOT) is one buffer pair, and these
// two calls are its per-layer inner loop.

inline void c3_mamba2_layer_save(const C3Mamba2States& states, int slot, float* conv_dst,
                                 float* ssm_dst) {
    std::memcpy(conv_dst, states.conv(slot), C3Mamba2Dims::kConvStatePerSlot * sizeof(float));
    std::memcpy(ssm_dst, states.ssm(slot), C3Mamba2Dims::kSsmStatePerSlot * sizeof(float));
}

inline void c3_mamba2_layer_restore(C3Mamba2States& states, int slot, const float* conv_src,
                                    const float* ssm_src) {
    std::memcpy(states.conv(slot), conv_src, C3Mamba2Dims::kConvStatePerSlot * sizeof(float));
    std::memcpy(states.ssm(slot), ssm_src, C3Mamba2Dims::kSsmStatePerSlot * sizeof(float));
}

// ---- the multi-checkpoint ring ---------------------------------------------------
//
// The per-slot cache generalized from one checkpoint to a small LRU ring (agentic sessions
// retry, branch and truncate_history_thinking their way to prompts that share a long prefix
// with an OLDER turn rather than strictly extending the latest one).  The soundness rule is
// the same per entry: a snapshot is only ever restored at exactly the boundary it was taken
// at - a hit's reuse length is always an entry's whole tokens.size(), never an interior
// common prefix of it.
//
// One rule the callers must keep (the KV-plane provenance rule): a full prefill from reset
// rewrites the slot's KV planes, so after a request with prompt P an entry is only sound
// while its tokens are a strict prefix of P.  The engines call c3_ring_prune(ring, P) on
// every new request - after the hit lookup (the hit entry survives it), before the prefill
// - and c3_ring_save(ring, P, ...) after the prefill completes.  Pruning before the prefill
// is safe even when the prefill then fails: prefix entries' plane region is either untouched
// (the hit path) or rewritten with the same tokens from reset (the miss path).

// Ring capacity per slot: 4 checkpoints x ~47.6 MiB of Mamba-2 floats each, allocated only
// as slots actually save (the engines' buffer-pair pools grow lazily up to this).
inline constexpr size_t kC3PrefixRingCapacity = 4;

// The "no tag" sentinel: a ring entry's tag is the caller's buffer-pair index (the engines
// store it there; this header never touches the floats), kC3PrefixRingNoTag when unset.
inline constexpr size_t kC3PrefixRingNoTag = static_cast<size_t>(-1);

struct C3PrefixRingEntry {
    C3PrefixCheckpoint ck;
    size_t tag = kC3PrefixRingNoTag;  // the caller's buffer-pair index for ck's floats
    uint64_t stamp = 0;               // LRU clock, bumped on every save touching the entry
    // A prefill's mid-prompt grid checkpoint (c3_ring_save_interior; the CUDA serve's
    // kC3CheckpointGrid), as opposed to a turn's end-of-prompt save (c3_ring_save).  The engines
    // keep at most one interior entry per slot, replacing it in place on every grid save, and it
    // is invisible to the hit and prune rules below - an interior checkpoint's tokens are a
    // strict prefix of any later prompt that shares them, exactly like a turn checkpoint's.
    bool interior = false;
};

struct C3PrefixRing {
    std::vector<C3PrefixRingEntry> entries;  // at most kC3PrefixRingCapacity, all valid
    uint64_t clock = 0;                      // the LRU stamp source
};

// Evicts the least recently used entry and reports its tag, so the caller recycles the
// entry's buffer pair.  Returns false only on an empty ring.
inline bool c3_ring_evict_lru(C3PrefixRing& ring, size_t* evicted_tag) {
    if (ring.entries.empty()) return false;
    size_t oldest = 0;
    for (size_t i = 1; i < ring.entries.size(); ++i)
        if (ring.entries[i].stamp < ring.entries[oldest].stamp) oldest = i;
    if (evicted_tag) *evicted_tag = ring.entries[oldest].tag;
    ring.entries.erase(ring.entries.begin() + static_cast<std::ptrdiff_t>(oldest));
    return true;
}

// The checkpoint-pair decision when take_ckpt_pair_ failed (F6).  The final save runs after
// the prompt was read to its end - the client's tokens are already good - so an
// out-of-memory pair allocation must not fail the request: the road reuses the oldest saved
// state of the same slot (the ring's LRU entry gives up its pair for this save), or, when
// the ring has nothing to give, skips the save with one log line; the next turn then
// re-reads more, but correctly.  Every other error keeps its road: the request fails (a
// fatal error ends the engine first, at the caller's check).  The interior save never
// evicts a turn checkpoint (its own rule, see save_interior_checkpoint_'s comment): any
// take failure there takes the Skip road with its log line and the prefill goes on.
enum class C3CkptPairDecision { ReuseOldest, Skip, Fail };
inline C3CkptPairDecision c3_ckpt_pair_failure_decision(bool final_save, bool alloc_oom,
                                                        bool ring_has_entry) {
    if (!final_save) return C3CkptPairDecision::Skip;  // the interior save's never-evict rule
    if (!alloc_oom) return C3CkptPairDecision::Fail;   // every other error keeps its road
    return ring_has_entry ? C3CkptPairDecision::ReuseOldest : C3CkptPairDecision::Skip;
}

// Saves one checkpoint into the ring: the entry index it lives at afterwards.  An entry with
// identical tokens is refreshed in place (stamp, kv_pos, tag) and its displaced old tag is
// reported through *evicted_tag so the caller recycles the pair it just filled; otherwise
// the entry is inserted, evicting the LRU entry first when the ring is at capacity.  Every
// reported evicted_tag != kC3PrefixRingNoTag is a buffer pair the caller may reuse or free.
inline size_t c3_ring_save(C3PrefixRing& ring, const std::vector<int>& tokens, int kv_pos,
                           size_t tag, size_t* evicted_tag) {
    if (evicted_tag) *evicted_tag = kC3PrefixRingNoTag;
    for (size_t i = 0; i < ring.entries.size(); ++i) {
        C3PrefixRingEntry& e = ring.entries[i];
        if (e.ck.tokens != tokens) continue;
        const size_t displaced = (e.tag != tag) ? e.tag : kC3PrefixRingNoTag;
        e.ck.kv_pos = kv_pos;
        e.ck.valid = true;
        e.tag = tag;
        e.stamp = ++ring.clock;
        if (evicted_tag) *evicted_tag = displaced;
        return i;
    }
    if (ring.entries.size() >= kC3PrefixRingCapacity) {
        size_t displaced = kC3PrefixRingNoTag;
        c3_ring_evict_lru(ring, &displaced);
        if (evicted_tag) *evicted_tag = displaced;
    }
    C3PrefixRingEntry e;
    e.ck.tokens = tokens;
    e.ck.kv_pos = kv_pos;
    e.ck.valid = true;
    e.tag = tag;
    e.stamp = ++ring.clock;
    ring.entries.push_back(std::move(e));
    return ring.entries.size() - 1;
}

// Saves one INTERIOR checkpoint (the serve prefill's grid checkpoint): the ring's existing
// interior entry is replaced in place - one slot holds at most one interior entry at any time -
// and no turn checkpoint is ever evicted for it.  With no interior entry yet and room below
// capacity the save inserts; with the ring at capacity it is SKIPPED (kC3PrefixRingNoTag, no
// eviction, the caller recycles the pair it filled): the interior checkpoint is an optimization
// and must never cost a turn checkpoint.  Returns the entry index it lives at afterwards, or
// kC3PrefixRingNoTag when skipped; a replaced entry whose old pair differs from `tag` reports the
// old pair through *evicted_tag, like c3_ring_save's.
inline size_t c3_ring_save_interior(C3PrefixRing& ring, const std::vector<int>& tokens, int kv_pos,
                                    size_t tag, size_t* evicted_tag) {
    if (evicted_tag) *evicted_tag = kC3PrefixRingNoTag;
    for (size_t i = 0; i < ring.entries.size(); ++i) {
        C3PrefixRingEntry& e = ring.entries[i];
        if (!e.interior) continue;
        if (e.tag != tag && evicted_tag) *evicted_tag = e.tag;
        e.ck.tokens = tokens;
        e.ck.kv_pos = kv_pos;
        e.ck.valid = true;
        e.tag = tag;
        e.stamp = ++ring.clock;
        return i;
    }
    if (ring.entries.size() >= kC3PrefixRingCapacity) return kC3PrefixRingNoTag;
    C3PrefixRingEntry e;
    e.ck.tokens = tokens;
    e.ck.kv_pos = kv_pos;
    e.ck.valid = true;
    e.tag = tag;
    e.stamp = ++ring.clock;
    e.interior = true;
    ring.entries.push_back(std::move(e));
    return ring.entries.size() - 1;
}

// Removes the ring's interior entry and reports its tag (a buffer pair to recycle).  The failed
// interior save's salvage: a save that failed part-copied may have left the pair holding bytes
// the entry's tokens no longer describe, so the entry cannot survive the failure.
inline bool c3_ring_drop_interior(C3PrefixRing& ring, size_t* dropped_tag) {
    for (size_t i = 0; i < ring.entries.size(); ++i) {
        if (!ring.entries[i].interior) continue;
        if (dropped_tag) *dropped_tag = ring.entries[i].tag;
        ring.entries.erase(ring.entries.begin() + static_cast<std::ptrdiff_t>(i));
        return true;
    }
    return false;
}

// The ring's hit test: the LONGEST valid checkpoint that is a strict prefix of the prompt -
// the single checkpoint's c3_prefix_cache_hit rule, applied per entry and maximized.  On
// hit, *reuse_len is the matched entry's tokens.size() (its exact boundary; the engines
// rewind to it and prefill the suffix) and *entry_index identifies the ring entry (its tag
// is the buffer pair to restore from).  Every other shape - no matching entry, an
// equal-length repeat, a shorter prompt, a divergence anywhere - is a miss and the caller
// prefills from 0.
inline bool c3_ring_hit(const C3PrefixRing& ring, const std::vector<int>& prompt,
                        size_t& reuse_len, size_t* entry_index) {
    size_t best = kC3PrefixRingNoTag;
    for (size_t i = 0; i < ring.entries.size(); ++i) {
        const C3PrefixCheckpoint& ck = ring.entries[i].ck;
        if (!ck.valid || ck.tokens.empty() || prompt.size() <= ck.tokens.size()) continue;
        if (std::memcmp(prompt.data(), ck.tokens.data(), ck.tokens.size() * sizeof(int)) != 0)
            continue;
        if (best == kC3PrefixRingNoTag ||
            ck.tokens.size() > ring.entries[best].ck.tokens.size())
            best = i;
    }
    if (best == kC3PrefixRingNoTag) return false;
    reuse_len = ring.entries[best].ck.tokens.size();
    if (entry_index) *entry_index = best;
    return true;
}

// Does the prompt simply go on where the slot stands?  live is every token the slot consumed (the
// last prompt and the reply that was fed back), kv_pos its KV position, dirty the mark of a step
// that failed half way.  Then nothing is restored: the KV and the Mamba-2 state are the prompt's
// first kv_pos tokens as they are, and the model's own last reply is not read again.
inline bool c3_live_goes_on(const std::vector<int>& live, int kv_pos, bool dirty,
                            const std::vector<int>& prompt) {
    return !dirty && kv_pos > 0 && live.size() == static_cast<size_t>(kv_pos) &&
           prompt.size() > live.size() &&
           std::memcmp(prompt.data(), live.data(), live.size() * sizeof(int)) == 0;
}

// Where the slot's last prompt ended: the longest turn checkpoint (0 when none was saved).
inline size_t c3_ring_last_prompt(const C3PrefixRing& ring) {
    size_t end = 0;
    for (const C3PrefixRingEntry& e : ring.entries)
        if (e.ck.valid && !e.interior) end = std::max(end, e.ck.tokens.size());
    return end;
}

// Drops every entry whose tokens are NOT a strict prefix of the prompt (an entry equal in
// length to the prompt goes too - there is no snapshot boundary to reuse below it and the
// request's own save re-references it fresh).  This is the KV-plane provenance rule from
// the block comment above; call it on every new request, after the hit lookup and before
// the prefill.  Reports the removed entries' tags in removal order (buffer pairs to
// recycle) and returns how many entries went.
inline size_t c3_ring_prune(C3PrefixRing& ring, const std::vector<int>& prompt,
                            std::vector<size_t>* evicted_tags) {
    size_t removed = 0;
    size_t i = 0;
    while (i < ring.entries.size()) {
        const C3PrefixCheckpoint& ck = ring.entries[i].ck;
        const bool keep = ck.valid && prompt.size() > ck.tokens.size() &&
                          std::memcmp(prompt.data(), ck.tokens.data(),
                                      ck.tokens.size() * sizeof(int)) == 0;
        if (keep) {
            ++i;
            continue;
        }
        if (evicted_tags) evicted_tags->push_back(ring.entries[i].tag);
        ring.entries.erase(ring.entries.begin() + static_cast<std::ptrdiff_t>(i));
        ++removed;
    }
    return removed;
}

}  // namespace strata::cascade3
