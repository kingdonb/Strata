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
// can adopt it, and what leaves is decided by the budget, the last use and the length alone.
//
// ONE ENTRY IS ONE CONVERSATION.  The KV is prefix-shaped: the bytes of a long prompt hold the
// bytes of every beginning of it.  The Mamba-2 state is not: it belongs to one boundary and no
// other.  So an entry keeps the KV once, for its longest boundary, and beside it a few MARKS -
// boundaries with their own Mamba-2 state (the live end, the last prompt's end, the grid
// checkpoint).  A snapshot is only ever reused at a mark: the new prompt must strictly extend
// the tokens up to it.  Before, every boundary was an entry with its own KV copy and four
// entries were the most: one conversation filled the cache, and two side requests in a row
// pushed the main chat out (c3_host_snap_cache_test.cpp, test_side_requests).
//
// The byte buffers are raw bytes because they ride the bridge's void* copy calls; the layout
// contract they carry is documented below and pinned by c3_host_snap_cache_test.cpp:
//   kv    [kv_pos * KV_BYTES_PER_TOKEN] = 24 chunks (one per attention plane) of
//         kv_pos * plane-chunk bytes each (kv_pos = the entry's longest boundary; a restore at a
//         shorter mark reads the head of every chunk), in c3_attn_kv_plane_base enumeration order -
//         layer-major, then K then V, then KV-head-major: chunk index (layer * 2 + kv) * 2 +
//         head.  The chunk stride is the ACTIVE KV dtype's per-token plane bytes
//         (c3_kv_plane_chunk_bytes_per_token): BF16 256 (the row's BF16 elements); Q8/FP8 130
//         (the row's 128 data bytes, then its 2 scale bytes).  The layout is
//         capacity-independent; the device side supplies the capacity (the ACTIVE tier) to
//         plane_base.  A snapshot only ever restores into an engine whose KV dtype matches
//         snap.kv_dtype - the engine's restore path checks the tag and treats a mismatch as a
//         lookup miss (a snapshot is never converted between dtypes).
//   conv  [n_mamba * C3Mamba2Dims::kConvStatePerSlot * 4] and
//   ssm   [n_mamba * C3Mamba2Dims::kSsmStatePerSlot * 4] per mark, layer-major - the same ranges the
//         engine's save_slot_states/restore_slot_states copy between the pools and the ring's
//         device pairs.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "mamba2/c3_mamba2_ref.hpp"  // C3Mamba2Dims (the per-slot conv/ssm float counts)
#include "plan/c3_memory_plan.hpp"   // plan::MAMBA2_STATE_BYTES_PER_SLOT
#include "quant/c3_kv_quant.hpp"     // C3KvDtype, the active dtype's byte rates

namespace strata::cascade3 {

// How many conversations at most.  The byte budget (STRATA_C3_HOST_SNAP_MB, or the engine's own
// from the free RAM) is the real knob; this only bounds the lookup.
inline constexpr size_t kC3HostSnapMaxEntries = 64;

// How many marks one conversation keeps, the longest ones: the live end, the last prompt's end,
// the grid checkpoint just below it and one earlier turn.  47.6 MiB each.
inline constexpr size_t kC3HostSnapMaxMarks = 4;

// The shortest conversation worth its 48 MiB and more of RAM: a title request of 300 tokens is
// read again in a fraction of a second, and forty of them must not push a long chat out.
inline constexpr int kC3HostSnapMinTokens = 512;

// The card's own checkpoints serve a prompt for free, but they are not always the better start.
// This many tokens decide both questions (c3_host_snap_plan): what the slot holds behind the
// start of a prompt that does not go on with it is parked first when it is so long; and a parked
// mark so much longer than the card's checkpoint is taken instead of it.
inline constexpr size_t kC3HostSnapLeaveTokens = 2048;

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

// One boundary of a conversation and the Mamba-2 state that belongs to it.
struct C3HostSnapMark {
    int kv_pos = 0;
    std::vector<uint8_t> conv;  // [n_mamba * kConvStatePerSlot * 4], layer-major
    std::vector<uint8_t> ssm;   // [n_mamba * kSsmStatePerSlot * 4], layer-major
};

struct C3HostSnap {
    std::vector<int> tokens;  // the token ids up to the longest mark (exactly kv_pos of them)
    int kv_pos = 0;           // the longest mark (== tokens.size()); the KV bytes cover [0, kv_pos)
    int prompt_end = 0;       // where its last prompt ended: what follows is the model's own reply
    C3KvDtype kv_dtype = C3KvDtype::BF16;  // the dtype the KV bytes were saved in
    uint64_t stamp = 0;       // LRU clock, bumped on every save and every use
    std::vector<uint8_t> kv;  // [kv_pos * the dtype's rate], 24 chunks per the layout above
    std::vector<C3HostSnapMark> marks;  // ascending kv_pos, the last one == kv_pos
};

struct C3HostSnapCache {
    std::vector<C3HostSnap> entries;  // all valid
    uint64_t clock = 0;               // the LRU stamp source
    size_t bytes = 0;                 // the live entries' total host bytes
};

inline size_t c3_host_snap_entry_bytes(const C3HostSnap& e) {
    size_t n = e.kv.size();
    for (const C3HostSnapMark& m : e.marks) n += m.conv.size() + m.ssm.size();
    return n;
}

// What a conversation of kv_pos tokens with this many marks takes.
inline size_t c3_host_snap_need(int kv_pos, size_t n_marks, C3KvDtype dtype) {
    return c3_host_snap_kv_bytes(kv_pos, dtype) +
           n_marks * static_cast<size_t>(plan::MAMBA2_STATE_BYTES_PER_SLOT);
}

// How many tokens a and b begin with together.
inline size_t c3_host_snap_same(const std::vector<int>& a, const std::vector<int>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t same = 0;
    while (same < n && a[same] == b[same]) ++same;
    return same;
}

// True when a is the beginning of b (or all of it).
inline bool c3_host_snap_begins(const std::vector<int>& a, const std::vector<int>& b) {
    return a.size() <= b.size() && c3_host_snap_same(a, b) == a.size();
}

inline void c3_host_snap_erase(C3HostSnapCache& cache, size_t i) {
    cache.bytes -= c3_host_snap_entry_bytes(cache.entries[i]);
    cache.entries.erase(cache.entries.begin() + static_cast<std::ptrdiff_t>(i));
}

// The mark a prompt may start from in one entry: the longest one that the prompt strictly
// extends.  Returns the mark's index, kC3HostSnapNone when there is none.
inline size_t c3_host_snap_mark_for(const C3HostSnap& e, const std::vector<int>& prompt) {
    const size_t same = c3_host_snap_same(e.tokens, prompt);
    for (size_t i = e.marks.size(); i-- > 0;) {
        const size_t at = static_cast<size_t>(e.marks[i].kv_pos);
        if (at <= same && at < prompt.size()) return i;
    }
    return kC3HostSnapNone;
}

// The hit test: the LONGEST mark over all conversations that the prompt strictly extends (the
// Mamba-2 state belongs to exactly that boundary).  On a hit *reuse_len is the mark's position,
// *mark (when asked) its index, and the return is the entry's index.  Misses: an empty cache, a
// divergence before the first mark, a prompt that ends at or before it.
inline size_t c3_host_snap_lookup(const C3HostSnapCache& cache, const std::vector<int>& prompt,
                                  size_t& reuse_len, size_t* mark = nullptr) {
    size_t best = kC3HostSnapNone;
    size_t best_at = 0;
    for (size_t i = 0; i < cache.entries.size(); ++i) {
        const size_t m = c3_host_snap_mark_for(cache.entries[i], prompt);
        if (m == kC3HostSnapNone) continue;
        const size_t at = static_cast<size_t>(cache.entries[i].marks[m].kv_pos);
        if (best != kC3HostSnapNone && at <= best_at) continue;
        best = i;
        best_at = at;
        if (mark != nullptr) *mark = m;
    }
    if (best != kC3HostSnapNone) reuse_len = best_at;
    return best;
}

// Marks the conversation this prompt will start from as just used and returns its stamp, for
// C3HostSnapRoom::keep: the slot's old conversation is parked BEFORE the lookup, and making
// room for it must not throw out the one the request is about to need.  0 = the prompt finds
// nothing here.
inline uint64_t c3_host_snap_hold(C3HostSnapCache& cache, const std::vector<int>& prompt) {
    size_t reuse = 0;
    const size_t i = c3_host_snap_lookup(cache, prompt, reuse);
    if (i == kC3HostSnapNone) return 0;
    return cache.entries[i].stamp = ++cache.clock;
}

// What a save may take.
struct C3HostSnapRoom {
    size_t budget_bytes = 0;
    size_t max_entries = kC3HostSnapMaxEntries;
    size_t host_bytes = static_cast<size_t>(-1);  // the RAM free above the floor right now (-1: not measured)
    uint64_t keep = 0;                            // the stamp of an entry that must stay (0: none)
};

// The entry that leaves for a conversation of kv_pos tokens: the least recently used one that is
// no longer than it, and only when there is none, the least recently used of all.  A row of
// short side requests takes turns in the room of the first one instead of pushing the long chat
// out, which costs the most to read again.  kC3HostSnapNone when nothing may go.
inline size_t c3_host_snap_victim(const C3HostSnapCache& cache, int kv_pos, uint64_t keep) {
    size_t best = kC3HostSnapNone;
    bool best_longer = true;
    for (size_t i = 0; i < cache.entries.size(); ++i) {
        const C3HostSnap& e = cache.entries[i];
        if (keep != 0 && e.stamp == keep) continue;
        const bool longer = e.kv_pos > kv_pos;
        if (best == kC3HostSnapNone || (best_longer && !longer) ||
            (best_longer == longer && e.stamp < cache.entries[best].stamp)) {
            best = i;
            best_longer = longer;
        }
    }
    return best;
}

// Could `need` bytes be stored if everything but the kept entry left?  Asked before anything
// is thrown out, so a conversation that can never fit costs the others nothing.
inline bool c3_host_snap_can_fit(const C3HostSnapCache& cache, size_t need,
                                 const C3HostSnapRoom& room) {
    size_t kept = 0;
    for (const C3HostSnap& e : cache.entries)
        if (room.keep != 0 && e.stamp == room.keep) kept += c3_host_snap_entry_bytes(e);
    if (kept > room.budget_bytes || need > room.budget_bytes - kept) return false;
    if (room.host_bytes == static_cast<size_t>(-1)) return true;
    return need <= room.host_bytes + (cache.bytes - kept);
}

// Throws entries out (c3_host_snap_victim) until `need` bytes for a conversation of kv_pos
// tokens fit the budget, the count cap and the free RAM.  Runs BEFORE the new bytes are
// allocated: the cache never stands above its budget, not even for a moment.  False = it does
// not fit (nothing else may go).
inline bool c3_host_snap_make_room(C3HostSnapCache& cache, size_t need, int kv_pos,
                                   const C3HostSnapRoom& room) {
    size_t freed = 0;
    while (true) {
        const bool fits = cache.entries.size() < room.max_entries &&
                          need <= room.budget_bytes && cache.bytes <= room.budget_bytes - need &&
                          (room.host_bytes == static_cast<size_t>(-1) ||
                           need <= room.host_bytes + freed);
        if (fits) return true;
        const size_t i = c3_host_snap_victim(cache, kv_pos, room.keep);
        if (i == kC3HostSnapNone) return false;
        freed += c3_host_snap_entry_bytes(cache.entries[i]);
        c3_host_snap_erase(cache, i);
    }
}

// Inserts one snapshot whose byte buffers the CALLER already filled (the bridge's D2H copies are
// synchronous, so the bytes are in place when this runs).  Refusals (return kC3HostSnapNone,
// nothing saved, nothing evicted):
//   - kv_pos <= 0 (nothing to stash) or no mark,
//   - tokens.size() != (size_t)kv_pos (the engine's live-token tracking drifted - the snapshot
//     would be unsound, never save it),
//   - marks not ascending, or the last one not at kv_pos,
//   - kv.size() != c3_host_snap_kv_bytes(kv_pos, snap.kv_dtype) or a mark's bytes that are not
//     one Mamba-2 state,
//   - it could not fit even alone (C3HostSnapRoom).
// An entry with identical tokens is replaced; otherwise others leave until it fits.
// Returns the entry's index.
inline size_t c3_host_snap_save(C3HostSnapCache& cache, C3HostSnap&& snap,
                                const C3HostSnapRoom& room) {
    if (snap.kv_pos <= 0 || snap.marks.empty()) return kC3HostSnapNone;
    if (snap.tokens.size() != static_cast<size_t>(snap.kv_pos)) return kC3HostSnapNone;
    if (snap.kv.size() != c3_host_snap_kv_bytes(snap.kv_pos, snap.kv_dtype)) return kC3HostSnapNone;
    int before = 0;
    for (const C3HostSnapMark& m : snap.marks) {
        if (m.kv_pos <= before || m.conv.size() + m.ssm.size() !=
                                      static_cast<size_t>(plan::MAMBA2_STATE_BYTES_PER_SLOT))
            return kC3HostSnapNone;
        before = m.kv_pos;
    }
    if (before != snap.kv_pos) return kC3HostSnapNone;
    const size_t total = c3_host_snap_entry_bytes(snap);
    if (!c3_host_snap_can_fit(cache, total, room)) return kC3HostSnapNone;
    for (size_t i = 0; i < cache.entries.size(); ++i)
        if (cache.entries[i].tokens == snap.tokens) {
            c3_host_snap_erase(cache, i);
            break;
        }
    if (!c3_host_snap_make_room(cache, total, snap.kv_pos, room)) return kC3HostSnapNone;
    cache.entries.push_back(std::move(snap));
    cache.entries.back().stamp = ++cache.clock;
    cache.bytes += total;
    return cache.entries.size() - 1;
}

// How a park ended.  Nothing: there was nothing worth it (too short, or in RAM already).
enum class C3HostSnapPark { Parked, Nothing, NoRoom, CopyFailed };

// Parks the conversation a slot still holds.  `stream` is what the slot consumed; `held` the
// boundaries whose Mamba-2 state is still there (each a beginning of `stream`, any order, the
// live end among them when it may be trusted).  copy_kv(dst, kv_pos) and
// copy_mark(kv_pos, conv, ssm) move the bytes off the card and return false when they could not;
// conv_bytes is the conv half's size.
//
// An older entry of the same conversation is folded in: the marks that still hold stay where they
// are longer than what else there is, its KV goes.  It is the same conversation when the new
// stream holds its last prompt whole; the reply after it may differ (a client that leaves the
// thinking out, or writes the reply its own way), and would otherwise leave a dead copy behind on
// every turn.  Not the entry the request is about to start from (room.keep) - that one stays
// whole.  prompt_end is where the stream's last prompt ended.
//
// The older copy goes before the new bytes are asked for, so a copy off the card that fails
// after that (a fault of the card, or no memory in spite of the check) leaves neither.
template <class CopyKv, class CopyMark>
C3HostSnapPark c3_host_snap_park(C3HostSnapCache& cache, const std::vector<int>& stream,
                                 std::vector<int> held, int prompt_end, C3KvDtype dtype,
                                 size_t conv_bytes, const C3HostSnapRoom& room, CopyKv&& copy_kv,
                                 CopyMark&& copy_mark) {
    std::sort(held.begin(), held.end());
    held.erase(std::unique(held.begin(), held.end()), held.end());
    while (!held.empty() && held.front() <= 0) held.erase(held.begin());
    while (!held.empty() && static_cast<size_t>(held.back()) > stream.size()) held.pop_back();
    if (held.empty() || held.back() < kC3HostSnapMinTokens || room.budget_bytes == 0)
        return C3HostSnapPark::Nothing;

    C3HostSnap snap;
    snap.kv_pos = held.back();
    snap.prompt_end = prompt_end > 0 ? std::min(prompt_end, snap.kv_pos) : snap.kv_pos;
    snap.kv_dtype = dtype;
    snap.tokens.assign(stream.begin(), stream.begin() + snap.kv_pos);
    for (C3HostSnap& e : cache.entries) {  // a longer version is here, with a mark at this end
        if (e.kv_dtype != dtype || !c3_host_snap_begins(snap.tokens, e.tokens)) continue;
        for (const C3HostSnapMark& m : e.marks)
            if (m.kv_pos == snap.kv_pos) return C3HostSnapPark::Nothing;
    }

    // The boundaries to keep: what the slot holds and what an older entry of this conversation
    // holds, the longest ones, fewer when RAM is short (the longest is worth the most).
    std::vector<size_t> older(cache.entries.size(), 0);  // the tokens still shared, 0: another one
    std::vector<int> want = held;
    for (size_t i = 0; i < cache.entries.size(); ++i) {
        const C3HostSnap& e = cache.entries[i];
        if (e.kv_dtype != dtype || (room.keep != 0 && e.stamp == room.keep)) continue;
        const size_t same = c3_host_snap_same(e.tokens, snap.tokens);
        if (same < static_cast<size_t>(std::max(e.prompt_end, 1))) continue;
        older[i] = same;
        for (const C3HostSnapMark& m : e.marks)
            if (static_cast<size_t>(m.kv_pos) <= same) want.push_back(m.kv_pos);
    }
    std::sort(want.begin(), want.end());
    want.erase(std::unique(want.begin(), want.end()), want.end());
    if (want.size() > kC3HostSnapMaxMarks)
        want.erase(want.begin(), want.end() - static_cast<std::ptrdiff_t>(kC3HostSnapMaxMarks));
    while (!want.empty() &&
           !c3_host_snap_can_fit(cache, c3_host_snap_need(snap.kv_pos, want.size(), dtype), room))
        want.erase(want.begin());
    if (want.empty()) {  // not even with one mark: then what a shorter boundary leaves of it
        held.pop_back();
        const C3HostSnapPark st =
            c3_host_snap_park(cache, stream, std::move(held), prompt_end, dtype, conv_bytes, room,
                              copy_kv, copy_mark);
        return st == C3HostSnapPark::Nothing ? C3HostSnapPark::NoRoom : st;
    }

    // Fold the older entries in.  Their RAM comes back before the new bytes are asked for.
    C3HostSnapRoom left = room;
    std::vector<C3HostSnapMark> had;
    for (size_t i = older.size(); i-- > 0;) {
        if (older[i] == 0) continue;
        const size_t all = c3_host_snap_entry_bytes(cache.entries[i]);
        cache.bytes -= all;
        size_t moved = 0;
        for (C3HostSnapMark& m : cache.entries[i].marks) {
            const bool wanted = static_cast<size_t>(m.kv_pos) <= older[i] &&
                                std::binary_search(want.begin(), want.end(), m.kv_pos);
            const bool on_card = std::binary_search(held.begin(), held.end(), m.kv_pos);
            if (!wanted || on_card) continue;
            moved += m.conv.size() + m.ssm.size();
            had.push_back(std::move(m));
        }
        if (left.host_bytes != static_cast<size_t>(-1)) left.host_bytes += all - moved;
        cache.entries.erase(cache.entries.begin() + static_cast<std::ptrdiff_t>(i));
    }
    size_t moved = 0;
    for (const C3HostSnapMark& m : had) moved += m.conv.size() + m.ssm.size();
    // The folded-in marks are in RAM already: the free RAM must only cover the rest.
    if (left.host_bytes != static_cast<size_t>(-1)) left.host_bytes += moved;
    if (!c3_host_snap_make_room(cache, c3_host_snap_need(snap.kv_pos, want.size(), dtype),
                                snap.kv_pos, left))
        return C3HostSnapPark::NoRoom;

    snap.kv.resize(c3_host_snap_kv_bytes(snap.kv_pos, dtype));
    if (!copy_kv(snap.kv.data(), snap.kv_pos)) return C3HostSnapPark::CopyFailed;
    for (const int at : want) {
        C3HostSnapMark m;
        for (C3HostSnapMark& h : had)
            if (h.kv_pos == at) m = std::move(h);
        if (m.conv.empty()) {
            m.conv.resize(conv_bytes);
            m.ssm.resize(static_cast<size_t>(plan::MAMBA2_STATE_BYTES_PER_SLOT) - conv_bytes);
            if (!copy_mark(at, m.conv.data(), m.ssm.data())) return C3HostSnapPark::CopyFailed;
        }
        m.kv_pos = at;
        snap.marks.push_back(std::move(m));
    }
    left.host_bytes = static_cast<size_t>(-1);  // the bytes are allocated, the RAM was asked above
    return c3_host_snap_save(cache, std::move(snap), left) == kC3HostSnapNone
               ? C3HostSnapPark::NoRoom
               : C3HostSnapPark::Parked;
}

// Where a request starts, and what becomes of the conversation the slot holds.
struct C3HostSnapPlan {
    bool card = false;   // from what is on the card (else: host RAM, or token 0)
    bool park = false;   // the slot's conversation is parked first
    uint64_t keep = 0;   // the parked conversation the request starts from (C3HostSnapRoom::keep)
};

// card_hit / card_reuse: what c3_live_goes_on or c3_ring_hit said; last_prompt: the end of the
// slot's last prompt; held: how many tokens the slot holds, the reply included.
//
// A start at the end of the last prompt or later is the conversation going on, whatever became
// of the reply, and copies nothing.  A start before it is a retry, a step back, or another conversation
// that begins the same: what the slot holds behind it is overwritten, so it is parked when it is
// long enough.
inline C3HostSnapPlan c3_host_snap_plan(C3HostSnapCache& cache, const std::vector<int>& prompt,
                                        bool card_hit, size_t card_reuse, size_t last_prompt,
                                        size_t held) {
    C3HostSnapPlan p;
    size_t host_reuse = 0;
    if (card_hit) (void)c3_host_snap_lookup(cache, prompt, host_reuse);
    p.card = card_hit && host_reuse < card_reuse + kC3HostSnapLeaveTokens;
    if (p.card) {
        p.park = card_reuse < last_prompt && held >= card_reuse + kC3HostSnapLeaveTokens;
    } else {
        p.park = true;
        p.keep = c3_host_snap_hold(cache, prompt);
    }
    return p;
}

// Drops every mark that the prompt strictly extends - each one the hit test above could hand
// to it - and an entry with its last mark.  For a prompt whose prefill ended in a non-finite
// row: one of them may hold the state that did it, and the retry must read from token 0.
// Returns how many marks went.
inline size_t c3_host_snap_drop_prefixes(C3HostSnapCache& cache, const std::vector<int>& prompt) {
    size_t dropped = 0;
    for (size_t i = 0; i < cache.entries.size();) {
        C3HostSnap& e = cache.entries[i];
        const size_t m = c3_host_snap_mark_for(e, prompt);  // it and every shorter one
        if (m == kC3HostSnapNone) {
            ++i;
            continue;
        }
        for (size_t k = 0; k <= m; ++k) cache.bytes -= e.marks[k].conv.size() + e.marks[k].ssm.size();
        e.marks.erase(e.marks.begin(), e.marks.begin() + static_cast<std::ptrdiff_t>(m + 1));
        dropped += m + 1;
        if (e.marks.empty())
            c3_host_snap_erase(cache, i);
        else
            ++i;
    }
    return dropped;
}

}  // namespace strata::cascade3
