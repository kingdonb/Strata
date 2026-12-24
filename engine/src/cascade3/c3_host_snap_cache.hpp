// engine/src/cascade3/c3_host_snap_cache.hpp - the host-RAM conversation snapshot cache: the
// pure decision logic the GpuEngine (c3_main.cpp) drives, testable with no GPU and no model,
// in the shape of the sibling c3_prefix_cache.hpp (pure header + standalone test).
//
// Why it exists: a slot's VRAM state (the KV planes' written prefix [0, kv_pos) plus the
// Mamba-2 conv/SSM pool slice) is destroyed whenever a new prompt ring-misses on that slot -
// c3_ring_prune drops the non-prefix checkpoints and reset_slot_ zeroes the state before the
// full prefill.  With n_slots = 1 (the Cascade-3 default) every side request does exactly that
// to the main chat, and the next turn of the main chat re-prefills the whole history.  The fix:
// stash the doomed state to host RAM first, restore it when a later prompt strictly extends it.
//
// A host snapshot is SELF-CONTAINED - it carries its own KV bytes, a copy of the planes at
// save time - so unlike a VRAM-ring checkpoint it is subject to no provenance rule: it stays
// sound forever (the KV for a token sequence is a pure function of that sequence), any slot
// can adopt it, and eviction is purely LRU + budget.  A snapshot is only ever reused at its
// exact boundary: the new prompt must strictly extend the snapshot's whole token list (the
// Mamba-2 recurrence belongs to that boundary and no other).
//
// The byte buffers are raw bytes because they ride the bridge's void* copy calls; the layout
// contract they carry is documented below and pinned by c3_host_snap_cache_test.cpp:
//   kv    [kv_pos * KV_BYTES_PER_TOKEN] = 24 chunks (one per attention plane) of
//         kv_pos * plane-chunk bytes each, in c3_attn_kv_plane_base enumeration order -
//         layer-major, then K then V, then KV-head-major: chunk index (layer * 2 + kv) * 2 +
//         head.  The chunk stride is the ACTIVE KV dtype's per-token plane bytes
//         (c3_kv_plane_chunk_bytes_per_token): BF16 256 (the row's BF16 elements); Q8/FP8 130
//         (the row's 128 data bytes, then its 2 scale bytes).  The layout is
//         capacity-independent; the device side supplies the capacity (the ACTIVE tier) to
//         plane_base.  A snapshot only ever restores into an engine whose KV dtype matches
//         snap.kv_dtype - the engine's restore path checks the tag and treats a mismatch as a
//         lookup miss (a snapshot is never converted between dtypes).
//   conv  [n_mamba * C3Mamba2Dims::kConvStatePerSlot * 4] and
//   ssm   [n_mamba * C3Mamba2Dims::kSsmStatePerSlot * 4], layer-major - the same ranges the
//         engine's save_slot_states/restore_slot_states copy between the pools and the ring's
//         device pairs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "mamba2/c3_mamba2_ref.hpp"  // C3Mamba2Dims (the per-slot conv/ssm float counts)
#include "plan/c3_memory_plan.hpp"   // plan::MAMBA2_STATE_BYTES_PER_SLOT
#include "quant/c3_kv_quant.hpp"     // C3KvDtype, the active dtype's byte rates

namespace strata::cascade3 {

// Snapshot count cap (the ring's kC3PrefixRingCapacity shape; the byte budget is the real knob
// and comes from STRATA_C3_HOST_SNAP_MB).
inline constexpr size_t kC3HostSnapMaxEntries = 4;

// The 24 attention planes per slot (6 layers x 2 (K, V) x 2 KV heads) and one plane's written
// bytes per token (2 KV heads x 128 head_dim x BF16).
inline constexpr size_t kC3HostSnapPlanes = 24;
inline constexpr size_t kC3HostSnapChunkBytes = 256;

// The "no entry" index, for the lookup and save returns.
inline constexpr size_t kC3HostSnapNone = static_cast<size_t>(-1);

// The KV prefix's bytes at the ACTIVE dtype's rate (bf16 default: the plan's 6,144 B/token
// across the 6 attention layers; q8/fp8 3,120).
inline size_t c3_host_snap_kv_bytes(int kv_pos, C3KvDtype dtype = C3KvDtype::BF16) {
    return static_cast<size_t>(kv_pos) * c3_kv_bytes_per_token(dtype);
}

// One snapshot's total bytes: the KV prefix plus the fixed Mamba-2 state (49,930,240 B).
inline size_t c3_host_snap_bytes(int kv_pos, C3KvDtype dtype = C3KvDtype::BF16) {
    return c3_host_snap_kv_bytes(kv_pos, dtype) + static_cast<size_t>(plan::MAMBA2_STATE_BYTES_PER_SLOT);
}

// The live stash's eligibility (the serve engine's stash guard, extracted so the CPU test
// can red/green it): the slot's live state may only be stashed when the bookkeeping agrees
// (the consumed stream's length equals the KV position), the slot is CLEAN, and the bytes
// fit the budget.  The lengths alone cannot see a half-advanced step: a decode that fails
// after some segments leaves the Mamba-2 state moved forward while kv_pos and live_tokens_
// stay put, and the lengths still agree - the dirty flag is what refuses that state.
// POLARITY (the dangerous part, the test fails if the two are swapped): slot_dirty is
// true = NOT clean = refuse; false = clean = may stash.
inline bool c3_host_snap_live_eligible(int kv_pos, size_t live_len, bool slot_dirty,
                                       size_t snapshot_bytes, size_t budget_bytes) {
    if (kv_pos <= 0) return false;
    if (static_cast<size_t>(kv_pos) != live_len) return false;
    if (slot_dirty) return false;
    return snapshot_bytes <= budget_bytes;
}

// One plane's chunk bytes at kv_pos - the per-chunk stride of the KV host buffer.  BF16:
// kv_pos * 256.  Q8/FP8: kv_pos * 130 (the data region [kv_pos * 128) then the scale region
// [kv_pos * 2)).
inline size_t c3_host_snap_plane_chunk_bytes(int kv_pos, C3KvDtype dtype = C3KvDtype::BF16) {
    return static_cast<size_t>(kv_pos) * c3_kv_plane_chunk_bytes_per_token(dtype);
}

// The KV host buffer's chunk order, one chunk per attention plane: layer-major, then K (0)
// then V (1), then KV-head-major - the same enumeration c3_attn_kv_plane_base addresses the
// device planes with.  Chunk i of the kv buffer is plane i's written slice [0, kv_pos).
inline size_t c3_host_snap_chunk_index(int layer, int kv, int head) {
    return (static_cast<size_t>(layer) * 2 + static_cast<size_t>(kv)) * 2 +
           static_cast<size_t>(head);
}

struct C3HostSnap {
    std::vector<int> tokens;  // the snapshot boundary's token ids (exactly kv_pos of them)
    int kv_pos = 0;           // the KV position the states belong to (== tokens.size())
    C3KvDtype kv_dtype = C3KvDtype::BF16;  // the dtype the KV bytes were saved in
    uint64_t stamp = 0;       // LRU clock, bumped on every save touching the entry
    std::vector<uint8_t> kv;    // [kv_pos * the dtype's rate], 24 chunks per the layout above
    std::vector<uint8_t> conv;  // [n_mamba * kConvStatePerSlot * 4], layer-major
    std::vector<uint8_t> ssm;   // [n_mamba * kSsmStatePerSlot * 4], layer-major
};

struct C3HostSnapCache {
    std::vector<C3HostSnap> entries;  // all valid
    uint64_t clock = 0;               // the LRU stamp source
    size_t bytes = 0;                 // the live entries' total host bytes
};

// Evicts the least recently used entry.  Returns false only on an empty cache.
inline bool c3_host_snap_evict_lru(C3HostSnapCache& cache) {
    if (cache.entries.empty()) return false;
    size_t oldest = 0;
    for (size_t i = 1; i < cache.entries.size(); ++i)
        if (cache.entries[i].stamp < cache.entries[oldest].stamp) oldest = i;
    cache.bytes -= cache.entries[oldest].kv.size() + cache.entries[oldest].conv.size() +
                   cache.entries[oldest].ssm.size();
    cache.entries.erase(cache.entries.begin() + static_cast<std::ptrdiff_t>(oldest));
    return true;
}

// Saves one snapshot whose byte buffers the CALLER already filled (the bridge's D2H copies are
// synchronous, so the bytes are in place when this runs).  Refusals (return kC3HostSnapNone,
// nothing saved, nothing evicted):
//   - kv_pos <= 0 (nothing to stash),
//   - tokens.size() != (size_t)kv_pos (the engine's live-token tracking drifted - the snapshot
//     would be unsound, never save it),
//   - kv.size() != c3_host_snap_kv_bytes(kv_pos, snap.kv_dtype) or the byte bookkeeping doesn't
//     sum (the snap's own dtype sizes its bytes),
//   - one snapshot alone exceeds budget_bytes (it could never be kept).
// An entry with identical tokens is refreshed in place (new buffers, new stamp); otherwise the
// entry is appended and LRU entries are evicted while the cache is over either cap.  Returns
// the entry's index.
inline size_t c3_host_snap_save(C3HostSnapCache& cache, C3HostSnap&& snap, size_t budget_bytes,
                                size_t max_entries) {
    if (snap.kv_pos <= 0) return kC3HostSnapNone;
    if (snap.tokens.size() != static_cast<size_t>(snap.kv_pos)) return kC3HostSnapNone;
    if (snap.kv.size() != c3_host_snap_kv_bytes(snap.kv_pos, snap.kv_dtype)) return kC3HostSnapNone;
    const size_t total = snap.kv.size() + snap.conv.size() + snap.ssm.size();
    if (total != c3_host_snap_bytes(snap.kv_pos, snap.kv_dtype)) return kC3HostSnapNone;
    if (total > budget_bytes) return kC3HostSnapNone;

    for (size_t i = 0; i < cache.entries.size(); ++i) {
        if (cache.entries[i].tokens != snap.tokens) continue;
        cache.bytes -= cache.entries[i].kv.size() + cache.entries[i].conv.size() +
                       cache.entries[i].ssm.size();
        cache.entries[i] = std::move(snap);
        cache.entries[i].stamp = ++cache.clock;
        cache.bytes += cache.entries[i].kv.size() + cache.entries[i].conv.size() +
                       cache.entries[i].ssm.size();
        return i;
    }

    // Evict LRU entries until inserting the new one fits both caps (the single-entry budget
    // guard above means the loop always terminates with the new entry keeping its place).
    while ((cache.entries.size() + 1 > max_entries || cache.bytes + total > budget_bytes) &&
           !cache.entries.empty())
        c3_host_snap_evict_lru(cache);
    cache.entries.push_back(std::move(snap));
    cache.entries.back().stamp = ++cache.clock;
    cache.bytes += total;
    return cache.entries.size() - 1;
}

// Drops every snapshot that the prompt strictly extends - each one the hit test below could hand
// to it.  For a prompt whose prefill ended in a non-finite row: one of them may hold the state
// that did it, and the retry must read from token 0.  Returns how many went.
inline size_t c3_host_snap_drop_prefixes(C3HostSnapCache& cache, const std::vector<int>& prompt) {
    size_t dropped = 0;
    for (size_t i = 0; i < cache.entries.size();) {
        const C3HostSnap& e = cache.entries[i];
        if (prompt.size() <= e.tokens.size() ||
            std::memcmp(prompt.data(), e.tokens.data(), e.tokens.size() * sizeof(int)) != 0) {
            ++i;
            continue;
        }
        cache.bytes -= e.kv.size() + e.conv.size() + e.ssm.size();
        cache.entries.erase(cache.entries.begin() + static_cast<std::ptrdiff_t>(i));
        ++dropped;
    }
    return dropped;
}

// The hit test: the LONGEST valid snapshot the prompt strictly extends (the whole token list
// must match - the snapshot's states belong to exactly that boundary).  On hit, *reuse_len is
// the matched entry's tokens.size() and the return is its index.  Misses: an empty cache, a
// shorter prompt, a divergence anywhere, an equal-length repeat.
inline size_t c3_host_snap_lookup(const C3HostSnapCache& cache, const std::vector<int>& prompt,
                                  size_t& reuse_len) {
    size_t best = kC3HostSnapNone;
    for (size_t i = 0; i < cache.entries.size(); ++i) {
        const C3HostSnap& e = cache.entries[i];
        if (e.tokens.empty() || prompt.size() <= e.tokens.size()) continue;
        if (std::memcmp(prompt.data(), e.tokens.data(), e.tokens.size() * sizeof(int)) != 0)
            continue;
        if (best == kC3HostSnapNone || e.tokens.size() > cache.entries[best].tokens.size())
            best = i;
    }
    if (best == kC3HostSnapNone) return kC3HostSnapNone;
    reuse_len = cache.entries[best].tokens.size();
    return best;
}

}  // namespace strata::cascade3
