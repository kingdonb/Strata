// engine/src/cascade3/c3_host_snap_cache_test.cpp - standalone CPU test for the host-RAM
// conversation snapshot cache (c3_host_snap_cache.hpp): the byte math, the KV chunk layout's
// agreement with the device planes' c3_attn_kv_plane_base enumeration, the save guards, the
// LRU + budget eviction, the longest-strict-prefix lookup, the slice-bound property a
// restore relies on (the KV host buffer covers exactly [0, kv_pos) and a restore writes
// nothing past it), and parking whole conversations: a long chat with side requests between
// its turns, played through the engine's own order of calls.  Needs no GPU, no model, no
// downloads:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_host_snap_cache_test.cpp -o c3_host_snap_cache_test
//   ./c3_host_snap_cache_test
//
// (the sibling CMakeLists.txt builds and registers the same binary as c3_host_snap_cache_test).
#include "c3_host_snap_cache.hpp"
#include "c3_prefix_cache.hpp"   // the checkpoints on the card, which park and lookup work beside
#include "attn/c3_attn_ref.hpp"  // c3_attn_kv_plane_base: the device planes' addressing

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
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

// Deterministic pseudo-random bytes (splitmix64; no <random>, so every platform agrees).
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    void fill(std::vector<uint8_t>& v) {
        for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint8_t>(next() >> 56);
    }
};

// One snapshot's per-slot state sizes, the split the plan's MAMBA2_STATE_BYTES_PER_SLOT sums.
size_t conv_bytes() {
    return static_cast<size_t>(plan::NUM_MAMBA) *
           static_cast<size_t>(C3Mamba2Dims::kConvStatePerSlot) * 4;
}
size_t ssm_bytes() {
    return static_cast<size_t>(plan::NUM_MAMBA) *
           static_cast<size_t>(C3Mamba2Dims::kSsmStatePerSlot) * 4;
}

// A well-formed snapshot: tokens start..start+kv_pos-1 (so a start=0 snapshot is a prefix of
// every higher-start one of the same length, the shape the eviction and lookup tests need), the
// right buffer sizes, pseudo-random bytes.  The caller fills kv itself where the layout matters.
C3HostSnap make_snap(int kv_pos, uint64_t seed, int start = 0) {
    C3HostSnap s;
    s.tokens.resize(static_cast<size_t>(kv_pos));
    for (int i = 0; i < kv_pos; ++i) s.tokens[static_cast<size_t>(i)] = start + i;
    s.kv_pos = kv_pos;
    s.kv.resize(c3_host_snap_kv_bytes(kv_pos));
    s.marks.resize(1);
    s.marks[0].kv_pos = kv_pos;
    s.marks[0].conv.resize(conv_bytes());
    s.marks[0].ssm.resize(ssm_bytes());
    SplitMix64 rng(seed);
    rng.fill(s.kv);
    rng.fill(s.marks[0].conv);
    rng.fill(s.marks[0].ssm);
    return s;
}

C3HostSnapRoom room_of(size_t budget, size_t max_entries = 4) {
    C3HostSnapRoom r;
    r.budget_bytes = budget;
    r.max_entries = max_entries;
    return r;
}

// --- 1. the byte math ---

void test_byte_math() {
    std::printf("c3_host_snap_cache_test: the byte math\n");
    check(c3_host_snap_kv_bytes(0) == 0, "an empty prefix is 0 KV bytes");
    check(c3_host_snap_kv_bytes(1) == 6144, "one token: 6 KiB of KV (6 layers x 1024 B)");
    check(c3_host_snap_kv_bytes(16384) == 100663296ull, "16K tokens: 100,663,296 B of KV");
    check(c3_host_snap_kv_bytes(131072) == 805306368ull, "128K tokens: 805,306,368 B of KV");
    check(c3_host_snap_bytes(0) == static_cast<size_t>(plan::MAMBA2_STATE_BYTES_PER_SLOT),
          "the Mamba-2 state is the whole of a 0-token snapshot");
    check(c3_host_snap_bytes(16384) == 100663296ull + 49930240ull,
          "a 16K snapshot: KV + the 49,930,240 B Mamba-2 state");
    check(conv_bytes() + ssm_bytes() ==
              static_cast<size_t>(plan::MAMBA2_STATE_BYTES_PER_SLOT),
          "the conv+ssm split sums to the plan's per-slot state");
    check(kC3HostSnapPlanes == 24, "24 planes per slot (6 layers x 2 (K,V) x 2 KV heads)");
    check(kC3HostSnapChunkBytes == 256, "one plane's written bytes per token: 2 heads x 128 x BF16");
    check(kC3HostSnapPlanes * kC3HostSnapChunkBytes == 6144,
          "the 24 chunks make the plan's 6,144 B/token");
}

// --- 1b. the dtype-parameterized byte math ---

void test_dtype_bytes() {
    std::printf("c3_host_snap_cache_test: the dtype-parameterized byte math\n");
    check(c3_host_snap_kv_bytes(1, C3KvDtype::Q8) == 3120,
          "one q8 token: 3,120 B (24 planes x 130)");
    check(c3_host_snap_kv_bytes(1, C3KvDtype::FP8) == 3120, "one fp8 token: the same 3,120 B");
    check(c3_host_snap_kv_bytes(16384, C3KvDtype::Q8) == 51118080ull,
          "16K q8 tokens: 51,118,080 B");
    check(c3_host_snap_kv_bytes(131072, C3KvDtype::Q8) == 408944640ull,
          "128K q8 tokens: 408,944,640 B");
    check(c3_host_snap_plane_chunk_bytes(4, C3KvDtype::Q8) == 520,
          "one plane's q8 chunk at kv_pos 4: 4 x 130 = 520 B");
    check(c3_host_snap_plane_chunk_bytes(4, C3KvDtype::BF16) == 1024,
          "one plane's bf16 chunk at kv_pos 4: 4 x 256 = 1024 B");

    // A q8-tagged snapshot saves when its bytes match the q8 rate, and a bf16-sized buffer
    // under a q8 tag is refused (the rate and the tag must agree).
    const size_t budget = 4ull * 1024ull * 1024ull * 1024ull;
    C3HostSnapCache cache;
    C3HostSnap q8 = make_snap(16, 7);
    q8.kv_dtype = C3KvDtype::Q8;
    check(c3_host_snap_save(cache, std::move(q8), room_of(budget)) == kC3HostSnapNone,
          "a q8 tag with bf16-sized KV bytes is refused");
    check(cache.entries.empty(), "the refusal saves nothing");

    C3HostSnap q8_ok = make_snap(16, 7);
    q8_ok.kv_dtype = C3KvDtype::Q8;
    q8_ok.kv.resize(c3_host_snap_kv_bytes(16, C3KvDtype::Q8));
    SplitMix64(7).fill(q8_ok.kv);
    const size_t idx = c3_host_snap_save(cache, std::move(q8_ok), room_of(budget));
    check(idx != kC3HostSnapNone && cache.bytes == c3_host_snap_bytes(16, C3KvDtype::Q8),
          "a q8 snapshot saves at the q8 rate and books the q8 bytes");
    size_t reuse = 0;
    std::vector<int> prompt(static_cast<size_t>(17));
    for (int i = 0; i < 17; ++i) prompt[static_cast<size_t>(i)] = i;
    check(c3_host_snap_lookup(cache, prompt, reuse) == idx && reuse == 16,
          "the q8 snapshot is found by the prompt like any other");
}

// --- 2. the KV chunk layout vs the device planes ---

void test_chunk_layout() {
    std::printf("c3_host_snap_cache_test: the chunk order matches c3_attn_kv_plane_base\n");
    // The host chunk order must be the device planes' enumeration order, at ANY capacity (the
    // host layout is capacity-independent; the device side supplies the capacity).
    for (int capacity : {1, 7, 131072}) {
        for (int layer = 0; layer < 6; ++layer)
            for (int kv = 0; kv < 2; ++kv)
                for (int head = 0; head < 2; ++head) {
                    const size_t plane =
                        c3_attn_kv_plane_base(0, layer, kv, head, 6, 2, capacity, 128) /
                        (static_cast<size_t>(capacity) * static_cast<size_t>(C3AttnDims::kHeadDim));
                    char what[128];
                    std::snprintf(what, sizeof(what),
                                  "plane index of (layer %d, kv %d, head %d) at capacity %d",
                                  layer, kv, head, capacity);
                    check(plane == c3_host_snap_chunk_index(layer, kv, head), what);
                }
    }
}

// --- 3. the save guards ---

void test_save_guards() {
    std::printf("c3_host_snap_cache_test: the save guards\n");
    const size_t budget = 4ull * 1024ull * 1024ull * 1024ull;  // 4 GiB: nothing refuses on size
    C3HostSnapCache cache;

    check(c3_host_snap_save(cache, make_snap(0, 1), room_of(budget)) ==
              kC3HostSnapNone,
          "a 0-token snapshot is refused (nothing to stash)");
    check(cache.entries.empty(), "a refused save leaves the cache untouched");

    C3HostSnap drifted = make_snap(4, 2);
    drifted.tokens.pop_back();  // 3 tokens for kv_pos 4: the tracking-drift shape
    check(c3_host_snap_save(cache, std::move(drifted), room_of(budget)) ==
              kC3HostSnapNone,
          "tokens.size() != kv_pos is refused (unsound snapshot)");
    check(cache.entries.empty(), "the drift refusal saves nothing");

    C3HostSnap bad_kv = make_snap(4, 3);
    bad_kv.kv.pop_back();
    check(c3_host_snap_save(cache, std::move(bad_kv), room_of(budget)) ==
              kC3HostSnapNone,
          "a wrong-size kv buffer is refused");

    C3HostSnap bad_sum = make_snap(4, 4);
    bad_sum.marks[0].ssm.resize(ssm_bytes() + 1);
    check(c3_host_snap_save(cache, std::move(bad_sum), room_of(budget)) ==
              kC3HostSnapNone,
          "a mark that is not one Mamba-2 state is refused");

    C3HostSnap no_mark = make_snap(4, 7);
    no_mark.marks.clear();
    check(c3_host_snap_save(cache, std::move(no_mark), room_of(budget)) == kC3HostSnapNone,
          "KV without any Mamba-2 state is refused (nothing could start from it)");
    C3HostSnap short_mark = make_snap(4, 8);
    short_mark.marks[0].kv_pos = 3;
    check(c3_host_snap_save(cache, std::move(short_mark), room_of(budget)) == kC3HostSnapNone,
          "the last mark must be the end of the tokens");

    check(c3_host_snap_save(cache, make_snap(4, 5), room_of(c3_host_snap_bytes(4) - 1)) == kC3HostSnapNone,
          "one snapshot over the whole budget is refused");
    check(cache.entries.empty(), "the oversize refusal saves nothing");

    const size_t idx = c3_host_snap_save(cache, make_snap(4, 6), room_of(budget));
    check(idx != kC3HostSnapNone && cache.entries.size() == 1,
          "a well-formed snapshot is saved");
    check(cache.bytes == c3_host_snap_bytes(4), "the byte accounting matches the entry");
}

// --- 4. the LRU + budget eviction ---

void test_eviction() {
    std::printf("c3_host_snap_cache_test: the LRU + budget eviction\n");
    const int n = 5;  // one over the count cap
    std::vector<size_t> sizes(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) sizes[static_cast<size_t>(i)] = c3_host_snap_bytes((i + 1) * 8);

    // The count cap: the oldest entry goes first, the freshest survives.
    C3HostSnapCache cache;
    for (int i = 0; i < n; ++i)
        check(c3_host_snap_save(cache, make_snap((i + 1) * 8, 100 + static_cast<uint64_t>(i)), room_of(4ull << 30)) != kC3HostSnapNone,
              "save succeeds under the 4 GiB budget");
    check(cache.entries.size() == 4, "the count cap holds 4 entries");
    check(cache.entries[0].tokens.size() == 16, "the first-saved entry was evicted (LRU)");
    check(cache.entries.back().tokens.size() == 40, "the last-saved entry survived");
    size_t sum = 0;
    for (const C3HostSnap& e : cache.entries) sum += c3_host_snap_entry_bytes(e);
    check(cache.bytes == sum, "the byte counter tracks the live entries exactly");

    // A refresh keeps one entry, updates its buffers and its stamp: the refreshed entry then
    // outlives entries saved before it.
    C3HostSnapCache rc;
    for (int i = 0; i < 4; ++i)
        (void)c3_host_snap_save(rc, make_snap(8 * (i + 1), 200 + static_cast<uint64_t>(i)), room_of(4ull << 30));
    const size_t before = rc.bytes;
    check(c3_host_snap_save(rc, make_snap(8, 42), room_of(4ull << 30)) != kC3HostSnapNone,
          "re-saving the same tokens is accepted");
    check(rc.entries.size() == 4 && rc.bytes == before,
          "the refresh replaced the entry in place (count and bytes unchanged)");
    size_t reuse = 0;
    // A prompt strictly longer than the refreshed boundary but shorter than the others hits
    // only the refreshed entry.
    const size_t hit = c3_host_snap_lookup(rc, make_snap(12, 0).tokens, reuse);
    check(hit != kC3HostSnapNone && reuse == 8, "the refreshed entry is the one lookup finds");
    // Three new saves now: the refreshed entry must survive them (its stamp is the newest).
    for (int i = 0; i < 3; ++i)
        (void)c3_host_snap_save(rc, make_snap(64 + 8 * i, 300 + static_cast<uint64_t>(i)), room_of(4ull << 30));
    bool refreshed_alive = false;
    for (const C3HostSnap& e : rc.entries)
        if (e.tokens.size() == 8) refreshed_alive = true;
    check(refreshed_alive, "the refreshed entry outlived the three older ones (stamp won)");

    // The budget cap: entries are evicted until the live bytes fit again.  A 64-token budget
    // (50.3 MB) holds one 32-token snapshot (50.1 MB) and almost nothing beside it.
    const size_t budget = c3_host_snap_bytes(64);
    C3HostSnapCache bc;
    (void)c3_host_snap_save(bc, make_snap(32, 400), room_of(budget));
    check(bc.entries.size() == 1 && bc.bytes == c3_host_snap_bytes(32),
          "one 32-token snapshot fits a 64-token budget");
    (void)c3_host_snap_save(bc, make_snap(32, 401, 32), room_of(budget));
    check(bc.entries.size() == 1 && bc.entries[0].tokens.front() == 32 &&
              bc.bytes == c3_host_snap_bytes(32),
          "the second save evicted the first (two never fit that budget)");
    (void)c3_host_snap_save(bc, make_snap(64, 403), room_of(budget));
    check(bc.entries.size() == 1 && bc.entries[0].tokens.size() == 64,
          "a full-budget snapshot replaced the smaller one");
}

// --- 5. the longest-strict-prefix lookup ---

void test_lookup() {
    std::printf("c3_host_snap_cache_test: the longest-strict-prefix lookup\n");
    C3HostSnapCache cache;
    size_t reuse = 9999;
    check(c3_host_snap_lookup(cache, {1, 2, 3}, reuse) == kC3HostSnapNone,
          "an empty cache is a miss");

    (void)c3_host_snap_save(cache, make_snap(100, 500), room_of(1ull << 30, 8));
    (void)c3_host_snap_save(cache, make_snap(500, 501), room_of(1ull << 30, 8));

    check(c3_host_snap_lookup(cache, make_snap(500, 0).tokens, reuse) != kC3HostSnapNone &&
              reuse == 100,
          "an equal-length repeat of the longer entry still only reuses the shorter boundary "
          "(states belong to their boundary only)");
    check(c3_host_snap_lookup(cache, {7, 2, 3}, reuse) == kC3HostSnapNone,
          "a first-token divergence is a miss");
    check(c3_host_snap_lookup(cache, make_snap(3, 0).tokens, reuse) == kC3HostSnapNone,
          "a shorter prompt is a miss");

    // tokens are 0..n-1 + salt; a 600-token prompt extends both - the longer boundary wins.
    std::vector<int> long_prompt(static_cast<size_t>(600));
    for (int i = 0; i < 600; ++i) long_prompt[static_cast<size_t>(i)] = i;
    check(c3_host_snap_lookup(cache, long_prompt, reuse) != kC3HostSnapNone && reuse == 500,
          "a prompt extending both entries reuses the longest boundary");

    // A prompt diverging inside the longer boundary but past the shorter one hits the shorter.
    std::vector<int> mid_prompt(static_cast<size_t>(300));
    for (int i = 0; i < 300; ++i) mid_prompt[static_cast<size_t>(i)] = i;
    mid_prompt[200] = 99999;  // diverges inside the 500 boundary, past the 100 boundary
    reuse = 9999;
    check(c3_host_snap_lookup(cache, mid_prompt, reuse) != kC3HostSnapNone && reuse == 100,
          "a divergence past a shorter boundary still reuses that boundary");
}

// --- 6. the slice bounds: a restore writes nothing past reuse ---

void test_slice_bounds() {
    std::printf("c3_host_snap_cache_test: the KV slice bounds\n");
    // A fake slot plane region: capacity 64 tokens x 24 planes x 128 elements x 2 B, flat in
    // plane_base order.  The snapshot gathers each plane's written slice; the restore scatters
    // them back - exactly the bridge's copy loops, byte for byte.
    const int capacity = 64;
    const int kv_pos = 16;
    const size_t plane_elems = static_cast<size_t>(capacity) * C3AttnDims::kHeadDim;
    const size_t plane_bytes = plane_elems * 2;
    std::vector<uint8_t> planes(kC3HostSnapPlanes * plane_bytes);
    SplitMix64 rng(900);
    rng.fill(planes);

    // Save: gather plane i's written slice [0, kv_pos) into chunk i (the bridge's D2H loop).
    C3HostSnap snap = make_snap(kv_pos, 901);
    for (int layer = 0; layer < 6; ++layer)
        for (int kv = 0; kv < 2; ++kv)
            for (int head = 0; head < 2; ++head) {
                const size_t src =
                    c3_attn_kv_plane_base(0, layer, kv, head, 6, 2, capacity, 128) * 2;
                const size_t dst = c3_host_snap_chunk_index(layer, kv, head) *
                                   static_cast<size_t>(kv_pos) * kC3HostSnapChunkBytes;
                std::memcpy(snap.kv.data() + dst, planes.data() + src,
                            static_cast<size_t>(kv_pos) * kC3HostSnapChunkBytes);
            }

    // A later prefill dirties everything (the reset + side-request shape); keep the dirty
    // state as the untouched-tail reference.
    SplitMix64 dirty_rng(902);
    for (size_t i = 0; i < planes.size(); ++i)
        planes[i] = static_cast<uint8_t>(dirty_rng.next() >> 56);
    const std::vector<uint8_t> dirty = planes;

    // Restore: scatter the chunks back over [0, kv_pos) - nothing else may move.
    for (int layer = 0; layer < 6; ++layer)
        for (int kv = 0; kv < 2; ++kv)
            for (int head = 0; head < 2; ++head) {
                const size_t dst =
                    c3_attn_kv_plane_base(0, layer, kv, head, 6, 2, capacity, 128) * 2;
                const size_t src = c3_host_snap_chunk_index(layer, kv, head) *
                                   static_cast<size_t>(kv_pos) * kC3HostSnapChunkBytes;
                std::memcpy(planes.data() + dst, snap.kv.data() + src,
                            static_cast<size_t>(kv_pos) * kC3HostSnapChunkBytes);
            }

    for (int layer = 0; layer < 6; ++layer)
        for (int kv = 0; kv < 2; ++kv)
            for (int head = 0; head < 2; ++head) {
                const size_t base =
                    c3_attn_kv_plane_base(0, layer, kv, head, 6, 2, capacity, 128) * 2;
                const size_t chunk = c3_host_snap_chunk_index(layer, kv, head) *
                                     static_cast<size_t>(kv_pos) * kC3HostSnapChunkBytes;
                char what[128];
                std::snprintf(what, sizeof(what),
                              "plane (layer %d, kv %d, head %d): the restored slice is the "
                              "snapshot's bytes", layer, kv, head);
                check(std::memcmp(planes.data() + base, snap.kv.data() + chunk,
                                  static_cast<size_t>(kv_pos) * kC3HostSnapChunkBytes) == 0,
                      what);
                std::snprintf(what, sizeof(what),
                              "plane (layer %d, kv %d, head %d): the tail past reuse is "
                              "untouched", layer, kv, head);
                check(std::memcmp(planes.data() + base +
                                      static_cast<size_t>(kv_pos) * kC3HostSnapChunkBytes,
                                  dirty.data() + base +
                                      static_cast<size_t>(kv_pos) * kC3HostSnapChunkBytes,
                                  plane_bytes - static_cast<size_t>(kv_pos) *
                                                     kC3HostSnapChunkBytes) == 0,
                      what);
            }

    // And the snapshot is self-contained: it still looks up after the planes were dirtied.
    C3HostSnapCache cache;
    (void)c3_host_snap_save(cache, std::move(snap), room_of(1ull << 30, 8));
    std::vector<int> prompt(static_cast<size_t>(kv_pos) + 4);
    for (int i = 0; i < kv_pos + 4; ++i) prompt[static_cast<size_t>(i)] = i;
    size_t reuse = 0;
    check(c3_host_snap_lookup(cache, prompt, reuse) != kC3HostSnapNone && reuse == kv_pos,
          "a self-contained snapshot survives the planes being rewritten");
}

// --- 7. the live-stash eligibility (F3): the dirty flag's polarity is the contract ---

void test_live_eligibility() {
    std::printf("c3_host_snap_cache_test: the live-stash eligibility (the dirty flag)\n");
    const size_t budget = 4ull * 1024ull * 1024ull * 1024ull;

    // POLARITY (this test fails if the flag's meaning is swapped): dirty = true must
    // REFUSE, even when the lengths agree - the half-advanced step's exact shape.
    check(!c3_host_snap_live_eligible(4, 4, true, c3_host_snap_bytes(4), budget),
          "a DIRTY slot is refused even when the lengths agree (dirty means not clean)");
    check(c3_host_snap_live_eligible(4, 4, false, c3_host_snap_bytes(4), budget),
          "a clean slot with agreeing lengths and room is eligible");

    // The half-advanced step explicitly: the Mamba-2 state moved forward, kv_pos and
    // live_tokens_ did not - the lengths AGREE, only the flag knows to refuse.
    check(!c3_host_snap_live_eligible(8, 8, true, c3_host_snap_bytes(8), budget),
          "the half-advanced step: agreeing lengths, dirty flag, refused");

    // The pre-existing guards keep their shape under the flag:
    check(!c3_host_snap_live_eligible(0, 0, false, c3_host_snap_bytes(0), budget),
          "kv_pos 0 is refused (nothing to stash)");
    check(!c3_host_snap_live_eligible(4, 3, false, c3_host_snap_bytes(4), budget),
          "a short live stream is refused (the length guard)");
    check(!c3_host_snap_live_eligible(4, 5, false, c3_host_snap_bytes(4), budget),
          "a long live stream is refused (the length guard, the other way)");
    check(!c3_host_snap_live_eligible(4, 4, false, c3_host_snap_bytes(4),
                                      c3_host_snap_bytes(4) - 1),
          "an over-budget snapshot is refused");
    check(!c3_host_snap_live_eligible(4, 4, true, c3_host_snap_bytes(4),
                                      c3_host_snap_bytes(4) - 1),
          "dirty and over budget: still refused");
}

// --- 8. a refused prompt drops what it could start from again ---

void test_drop_prefixes() {
    std::printf("c3_host_snap_cache_test: a refused prompt drops the snapshots it extends\n");
    const auto snap_of = [](const std::vector<int>& tokens) {
        C3HostSnap s;
        s.tokens = tokens;
        s.kv_pos = static_cast<int>(tokens.size());
        s.kv.resize(c3_host_snap_kv_bytes(s.kv_pos));
        s.marks.resize(1);
        s.marks[0].kv_pos = s.kv_pos;
        s.marks[0].conv.resize(static_cast<size_t>(plan::MAMBA2_STATE_BYTES_PER_SLOT));  // conv + ssm bytes
        return s;
    };
    C3HostSnapCache cache;
    const std::vector<std::vector<int>> kept = {{1, 2, 9}, {1, 2, 3, 4, 5}, {1, 2, 3, 4, 5, 6}};
    const size_t budget = 8ull * 1024ull * 1024ull * 1024ull;
    (void)c3_host_snap_save(cache, snap_of({1, 2}), room_of(budget, 8));
    for (const auto& t : kept) (void)c3_host_snap_save(cache, snap_of(t), room_of(budget, 8));
    (void)c3_host_snap_save(cache, snap_of({1, 2, 3, 4}), room_of(budget, 8));
    check(cache.entries.size() == 5, "five snapshots saved");

    const std::vector<int> prompt = {1, 2, 3, 4, 5};
    size_t reuse = 0;
    check(c3_host_snap_lookup(cache, prompt, reuse) != kC3HostSnapNone && reuse == 4,
          "before: the prompt would start from the 4-token snapshot");
    check(c3_host_snap_drop_prefixes(cache, prompt) == 2, "the two snapshots it extends go");
    check(c3_host_snap_lookup(cache, prompt, reuse) == kC3HostSnapNone,
          "after: the same prompt finds nothing and reads from token 0");
    bool same = cache.entries.size() == kept.size();
    size_t bytes = 0;
    for (size_t i = 0; same && i < kept.size(); ++i) {
        same = cache.entries[i].tokens == kept[i];
        bytes += c3_host_snap_bytes(cache.entries[i].kv_pos);
    }
    check(same, "a branch, an equal prompt and a longer one stay, in their order");
    check(cache.bytes == bytes, "the byte count is what the rest takes");
    check(c3_host_snap_drop_prefixes(cache, prompt) == 0 && cache.bytes == bytes,
          "a second call finds nothing to drop");
}

// --- 9. whole conversations: the engine's order of calls, with a fake card ---

// A slot of the engine without a card.  The "KV rows" on the card are the token ids themselves
// (one int in every plane chunk's row, the rest zero) and the "Mamba-2 state" of a boundary is a
// hash of the tokens up to it, so a restore that lands the wrong rows or the wrong boundary's
// state shows.  request() makes the calls GpuEngine::step makes, in its order.
struct FakeSlot {
    C3HostSnapCache cache;
    C3PrefixRing ring;
    std::vector<int> live;      // what the slot consumed
    std::vector<int> card;      // the token id each KV row was written for
    uint64_t state = 0;         // the slot's recurrent state
    std::vector<uint64_t> pair_state;  // [tag]
    size_t budget = 4096ull << 20;
    size_t free_ram = static_cast<size_t>(-1);
    C3HostSnapPark last_park = C3HostSnapPark::Nothing;
    size_t copies = 0;          // Mamba-2 states moved off the card
    size_t peak = 0;            // the most the cache ever held, new bytes included
    bool sound = true;          // every restore landed the rows and the state of its boundary

    static uint64_t hash(const std::vector<int>& t, size_t n) {
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<uint64_t>(t[i])) * 1099511628211ull;
        return h;
    }
    static constexpr C3KvDtype kDtype = C3KvDtype::Q8;

    void park(uint64_t keep) {
        std::vector<int> held;
        if (!live.empty()) held.push_back(static_cast<int>(live.size()));
        for (const C3PrefixRingEntry& e : ring.entries) held.push_back(e.ck.kv_pos);
        C3HostSnapRoom room;
        room.budget_bytes = budget;
        room.host_bytes = free_ram;
        room.keep = keep;
        last_park = c3_host_snap_park(
            cache, live, held, static_cast<int>(c3_ring_last_prompt(ring)), kDtype, conv_bytes(), room,
            [&](uint8_t* dst, int n) {
                peak = std::max(peak, cache.bytes + c3_host_snap_kv_bytes(n, kDtype));
                const size_t chunk = c3_host_snap_plane_chunk_bytes(n, kDtype);
                for (size_t p = 0; p < kC3HostSnapPlanes; ++p)
                    for (int i = 0; i < n; ++i)
                        std::memcpy(dst + p * chunk + static_cast<size_t>(i) * 128,
                                    &card[static_cast<size_t>(i)], sizeof(int));
                return true;
            },
            [&](int at, uint8_t* conv, uint8_t*) {
                ++copies;
                uint64_t h = state;
                if (at != static_cast<int>(live.size()))
                    for (const C3PrefixRingEntry& e : ring.entries)
                        if (e.ck.kv_pos == at) h = pair_state[e.tag];
                std::memcpy(conv, &h, sizeof h);
                return true;
            });
        peak = std::max(peak, cache.bytes);
    }

    // Returns how many tokens of the prompt were not read again.
    size_t request(const std::vector<int>& prompt, int reply) {
        size_t reuse = 0, entry = 0;
        const bool goes_on = c3_live_goes_on(live, static_cast<int>(live.size()), false, prompt);
        if (goes_on) reuse = live.size();
        const bool hit = goes_on || c3_ring_hit(ring, prompt, reuse, &entry);
        const C3HostSnapPlan plan =
            c3_host_snap_plan(cache, prompt, hit, reuse, c3_ring_last_prompt(ring), live.size());
        if (plan.park) park(plan.keep);
        if (plan.card && goes_on) {
            // the slot stands where the prompt goes on: nothing moves
        } else if (plan.card) {
            state = pair_state[ring.entries[entry].tag];
        } else {
            reuse = 0;
            size_t mark = 0;
            const size_t i = c3_host_snap_lookup(cache, prompt, reuse, &mark);
            state = hash(prompt, 0);
            if (i != kC3HostSnapNone) {
                const C3HostSnap& e = cache.entries[i];
                const size_t chunk = c3_host_snap_plane_chunk_bytes(e.kv_pos, kDtype);
                card.assign(reuse, -1);
                for (size_t k = 0; k < reuse; ++k)
                    std::memcpy(&card[k], e.kv.data() + 23 * chunk + k * 128, sizeof(int));
                std::memcpy(&state, e.marks[mark].conv.data(), sizeof state);
            } else {
                reuse = 0;
                card.clear();
            }
        }
        c3_ring_prune(ring, prompt, nullptr);
        // what the slot holds now must be the prompt's beginning, rows and state
        sound = sound && card.size() >= reuse && state == hash(prompt, reuse) &&
                std::equal(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(reuse),
                           card.begin());
        if (prompt.size() > 1024) {
            const size_t grid = (prompt.size() - 1) / 1024 * 1024;
            if (grid > reuse) {
                pair_state.push_back(hash(prompt, grid));
                c3_ring_save_interior(ring, {prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(grid)},
                                      static_cast<int>(grid), pair_state.size() - 1, nullptr);
            }
        }
        pair_state.push_back(hash(prompt, prompt.size()));
        c3_ring_save(ring, prompt, static_cast<int>(prompt.size()), pair_state.size() - 1, nullptr);
        live = prompt;
        for (int i = 0; i + 1 < reply; ++i) live.push_back(900000000 + static_cast<int>(prompt.size()) + i);
        card = live;
        state = hash(live, live.size());
        return reuse;
    }
};

std::vector<int> words(int first, int n) {
    std::vector<int> v(static_cast<size_t>(n));
    std::iota(v.begin(), v.end(), first);
    return v;
}
std::vector<int> plus(std::vector<int> a, const std::vector<int>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

void test_side_requests() {
    std::printf("c3_host_snap_cache_test: a long chat with side requests between its turns\n");
    // 2026-12-27: with one entry per boundary and four entries in all, two side requests in a row
    // left nothing of the long chat (reuse 0 of 21,697 tokens), whatever the budget.
    for (int sides : {1, 2, 3, 12})
        for (int len : {300, 1500}) {
            FakeSlot s;
            s.request(words(1000000, 20000), 200);
            for (int t = 0; t < 2; ++t) s.request(plus(s.live, words(5000000 + t * 1000, 500)), 200);
            const std::vector<int> next = plus(s.live, words(7000000, 100));
            const size_t all = s.live.size();
            for (int k = 0; k < sides; ++k) s.request(words(10000000 * (k + 2), len), 50);
            const size_t got = s.request(next, 100);
            char what[160];
            std::snprintf(what, sizeof what, "%d side request(s) of %d tokens: the long chat starts "
                          "from its live end (%zu of %zu)", sides, len, got, all);
            check(got == all && s.sound, what);
            for (const C3HostSnap& e : s.cache.entries)
                check(e.marks.size() <= kC3HostSnapMaxMarks, "at most four marks");
        }

    // A title request is not worth 48 MiB: forty of them leave nothing in RAM.
    FakeSlot few;
    for (int k = 0; k < 40; ++k) few.request(words(1000000 * (k + 1), 300), 50);
    check(few.cache.entries.empty() && few.last_park == C3HostSnapPark::Nothing,
          "conversations under 512 tokens are not parked");

    // A client that writes the reply differently: the last prompt's end is the best sound start.
    FakeSlot s;
    s.request(words(1000000, 20000), 200);
    const std::vector<int> prompt = s.ring.entries.back().ck.tokens;
    s.request(words(30000000, 1500), 50);
    check(s.request(plus(prompt, words(8000000, 300)), 10) == prompt.size() && s.sound,
          "a reply that tokenizes differently: the start is the end of the last prompt");
    // and one that changed the end of the last prompt too: the grid checkpoint below it.
    s.request(words(40000000, 1500), 50);
    std::vector<int> changed(prompt.begin(), prompt.end() - 100);
    changed = plus(changed, words(8100000, 400));
    check(s.request(changed, 10) == 19456 && s.sound,
          "a changed last question: the start is the grid checkpoint below it");
}

void test_one_entry_per_chat() {
    std::printf("c3_host_snap_cache_test: one conversation is one entry\n");
    FakeSlot s;
    s.request(words(1000000, 20000), 200);
    for (int t = 0; t < 6; ++t) {
        s.request(words(20000000 + t * 100000, 1500), 50);                       // a side request
        // the chat goes on, and its client left the reply of the turn before out
        check(s.request(plus(words(1000000, 20000), words(5000000, 100 * (t + 1))), 200) ==
                  20000u + 100u * static_cast<size_t>(t),
              "without the last reply: every turn starts at the end of the last prompt");
    }
    s.request(words(60000000, 1500), 50);
    size_t of_chat = 0, bytes = 0;
    for (const C3HostSnap& e : s.cache.entries) {
        of_chat += e.tokens.front() == 1000000;
        bytes += c3_host_snap_entry_bytes(e);
        check(e.marks.size() <= kC3HostSnapMaxMarks && e.marks.back().kv_pos == e.kv_pos &&
                  std::is_sorted(e.marks.begin(), e.marks.end(),
                                 [](const auto& a, const auto& b) { return a.kv_pos < b.kv_pos; }),
              "at most four marks, in order, the last one at the end");
    }
    check(s.sound && bytes == s.cache.bytes, "the byte count is what the entries hold");
    check(of_chat == 1, "the versions with the replies it left out are gone: no dead copies");

    FakeSlot g;  // the same, but every turn continues the last one
    g.request(words(1000000, 20000), 200);
    std::vector<int> chat = g.live;
    for (int t = 0; t < 6; ++t) {
        g.request(words(20000000 + t * 100000, 1500), 50);
        const size_t before = g.copies;
        check(g.request(plus(chat, words(5000000 + 1000 * t, 100)), 200) == chat.size(),
              "every turn starts from the live end");
        check(g.copies - before <= 3, "a side request's park copies its own states only");
        chat = g.live;
    }
    g.request(words(60000000, 1500), 50);
    of_chat = 0;
    for (const C3HostSnap& e : g.cache.entries) of_chat += e.tokens.front() == 1000000;
    check(g.sound && of_chat == 1, "a chat that goes on is one entry: the older version is folded in");
}

void test_the_needed_one_stays() {
    std::printf("c3_host_snap_cache_test: making room never throws out the chat that is coming back\n");
    // Room for the long chat and one short one: the short ones take turns.
    FakeSlot s;
    s.budget = c3_host_snap_need(40000, 4, FakeSlot::kDtype) + c3_host_snap_need(2000, 1, FakeSlot::kDtype);
    s.request(words(1000000, 40000), 1);
    for (int k = 0; k < 9; ++k) s.request(words(50000000 + 100000 * k, 1500), 50);
    check(s.request(plus(words(1000000, 40000), words(5000000, 10)), 10) == 40000 && s.sound,
          "nine side requests, room for one: the long chat is still there");
    // but a long chat nobody comes back to does go for another long one
    s.request(words(80000000, 41000), 1);
    s.request(words(90000000, 1500), 1);
    check(s.request(plus(words(80000000, 41000), words(5000000, 10)), 10) == 41000 && s.sound,
          "the next long chat takes its place");

    // Something has to go for the chat on the card (41,000), and the one that is coming back
    // (40,000) is the obvious one by length: the longer old chat goes instead.
    FakeSlot u;
    u.budget = 480ull << 20;
    u.request(words(10000000, 50000), 1);
    u.request(words(20000000, 40000), 1);
    u.request(words(30000000, 41000), 1);
    check(u.cache.entries.size() == 2, "two chats parked, the third on the card");
    check(u.request(plus(words(20000000, 40000), words(5000000, 10)), 10) == 40000 && u.sound,
          "the chat that is coming back is not given up for the one that leaves the card");
    check(u.last_park == C3HostSnapPark::Parked && u.cache.entries.size() == 2 &&
              u.cache.bytes <= u.budget,
          "and that one is parked in the room of the oldest");

    // Use counts as use: the chat a prompt starts from is the newest one afterwards.
    const uint64_t held = c3_host_snap_hold(u.cache, plus(words(20000000, 40000), {1}));
    bool newest = held != 0;
    for (const C3HostSnap& e : u.cache.entries) newest = newest && e.stamp <= held;
    check(newest, "a held chat has the newest stamp");

    // Two chats that do not fit together: the one on the card is given up, the parked one is used.
    FakeSlot t;
    t.budget = c3_host_snap_need(40000, 2, FakeSlot::kDtype);
    t.request(words(1000000, 40000), 1);
    t.request(words(50000000, 39000), 1);
    const size_t parked = t.cache.entries.size();
    check(parked == 1 && t.request(plus(words(1000000, 40000), words(5000000, 10)), 10) == 40000,
          "a budget for one of two chats: the parked one is not lost for the other");
    check(t.last_park == C3HostSnapPark::NoRoom && t.cache.entries.size() == 1 && t.sound,
          "the other one is refused, and nothing was thrown out for it");
}

void test_ram() {
    std::printf("c3_host_snap_cache_test: the budget and the free RAM\n");
    FakeSlot s;
    s.budget = 600ull << 20;
    for (int k = 0; k < 20; ++k) s.request(words(1000000 * (k + 1) * 3, 20000 + 100 * k), 20);
    check(s.peak <= s.budget && s.cache.entries.size() >= 2,
          "twenty chats: never above the budget, not even while a new one is written");
    check(s.request(plus(words(1000000 * 19 * 3, 20000 + 1800), words(5, 5)), 5) == 21800 && s.sound,
          "the last but one is still there");

    FakeSlot r;  // free RAM for one chat only
    r.request(words(1000000, 30000), 1);
    r.free_ram = c3_host_snap_need(30000, 2, FakeSlot::kDtype);
    r.request(words(50000000, 30000), 1);
    check(r.last_park == C3HostSnapPark::Parked && r.cache.entries.back().marks.size() == 2,
          "little free RAM: fewer marks, the longest ones");
    r.free_ram = 0;
    r.request(words(60000000, 30000), 1);
    check(r.last_park == C3HostSnapPark::Parked && r.cache.entries.size() == 1 &&
              r.cache.entries[0].tokens.front() == 50000000,
          "no free RAM: the new one takes the place of the older one");
    r.cache = {};
    r.request(words(70000000, 30000), 1);
    check(r.last_park == C3HostSnapPark::NoRoom && r.cache.entries.empty() && r.sound,
          "no free RAM and nothing to give up: not parked");
    FakeSlot g;  // a parked chat that went on: its own old bytes count as room
    g.request(words(1000000, 30000), 1);
    g.request(words(50000000, 1500), 1);
    g.request(words(1000000, 30100), 1);
    g.free_ram = 4ull << 20;
    g.request(words(60000000, 1500), 1);
    check(g.last_park == C3HostSnapPark::Parked &&
              g.request(words(1000000, 30200), 1) == 30100 && g.sound,
          "no free RAM: the newer version takes the older one's place");

    FakeSlot big;  // a chat that can never fit costs the others nothing
    big.budget = 700ull << 20;
    big.request(words(1000000, 20000), 1);
    big.request(words(2000000, 20000), 1);
    big.request(words(3000000, 250000), 1);
    const size_t before = big.cache.entries.size();
    big.ring.entries.clear();  // no shorter boundary to fall back to
    big.request(words(4000000, 1500), 1);
    check(before == 2 && big.last_park == C3HostSnapPark::NoRoom && big.cache.entries.size() == 2,
          "a chat over the whole budget: refused, and nobody left for it");
    big.free_ram = 0;
    big.budget = 8192ull << 20;
    big.request(words(3000000, 250000), 1);
    big.ring.entries.clear();
    big.request(words(5000000, 1500), 1);
    check(big.last_park == C3HostSnapPark::NoRoom && big.cache.entries.size() >= 2,
          "a chat over the free RAM and all that could be given up: the same");

    FakeSlot part;  // the whole does not fit, its last prompt does
    part.budget = c3_host_snap_need(20000, 1, FakeSlot::kDtype);
    part.request(words(1000000, 20000), 30000);
    part.request(words(2000000, 1500), 1);
    check(part.last_park == C3HostSnapPark::Parked &&
              part.request(plus(words(1000000, 20000), words(5000000, 10)), 1) == 20000 && part.sound,
          "a long reply that does not fit: the chat is parked up to its last prompt");
    FakeSlot off;
    off.budget = 0;
    off.request(words(1000000, 3000), 5);
    off.request(words(2000000, 3000), 5);
    check(off.last_park == C3HostSnapPark::Nothing && off.cache.entries.empty(), "budget 0: off");
}

void test_the_same_beginning() {
    std::printf("c3_host_snap_cache_test: chats that begin the same\n");
    // One checkpoint on the card is the start of both chats: the prompt "hits" there, and what
    // the slot held behind it used to be overwritten without a copy.
    FakeSlot s;
    const std::vector<int> system = words(1000000, 13000);
    s.request(system, 1);
    s.request(plus(system, words(2000000, 30000)), 100);
    const std::vector<int> a = s.live;
    check(s.request(plus(system, words(3000000, 20000)), 100) == 13000, "chat B starts at the shared 13,000");
    check(s.last_park == C3HostSnapPark::Parked, "chat A was parked first");
    const std::vector<int> b = s.live;
    check(s.request(plus(a, words(4000000, 50)), 100) == a.size(),
          "back to A: its parked copy, not the shared beginning on the card");
    check(s.request(plus(b, words(4100000, 50)), 100) == b.size(), "back to B: the same");
    check(s.sound, "rows and states were the right ones each time");

    // The same prompt again (a retry) and the next turn are no other chat: nothing is copied.
    FakeSlot r;
    r.request(words(1000000, 13000), 100);
    const std::vector<int> once = r.ring.entries.back().ck.tokens;
    r.last_park = C3HostSnapPark::Nothing;
    check(r.request(once, 100) == 12288 && r.cache.entries.empty(), "a retry copies nothing");
    const size_t stands = r.live.size();
    check(r.request(plus(r.live, words(5000000, 20)), 50) == stands && r.cache.entries.empty() && r.sound,
          "a next turn goes on where the slot stands: its own reply is not read again");

    // Nor does the next turn of a client that leaves a long reply out.
    r.request(plus(once, words(6000000, 10)), 5000);
    check(r.request(plus(r.ring.entries.back().ck.tokens, words(6100000, 10)), 10) == 13010 &&
              r.last_park == C3HostSnapPark::Nothing && r.cache.entries.empty() && r.sound,
          "a next turn without the 5,000 tokens of the last reply copies nothing");

    // A long reply after a short question, and another chat with the same system prompt: the
    // start is the grid checkpoint inside the shared part, and 30,000 tokens of reply behind it.
    FakeSlot l;
    l.request(plus(system, words(2000000, 200)), 30000);
    const std::vector<int> long_reply = l.live;
    check(l.request(plus(system, words(3000000, 200)), 10) == 12288, "B starts at the grid checkpoint");
    check(l.request(plus(long_reply, words(4000000, 10)), 10) == long_reply.size() && l.sound,
          "A's long reply was parked, not overwritten");

    // A parked chat that is not used is not protected: B is the newer one, and there is room for one.
    FakeSlot n;
    n.budget = c3_host_snap_need(60000, 4, FakeSlot::kDtype) + (8ull << 20);
    n.request(system, 1);
    n.request(plus(system, words(2000000, 30000)), 1);
    n.request(words(90000000, 1500), 1);   // A is parked
    n.request(system, 1);
    n.request(plus(system, words(3000000, 30000)), 1);  // B, from the system prompt on the card
    const std::vector<int> newer = n.live;
    n.request(plus(system, words(3500000, 500)), 1);
    check(n.request(plus(newer, words(4000000, 10)), 1) == newer.size() && n.sound,
          "the older chat with the same beginning gives its room to the newer one");
}

void test_the_held_one_is_not_folded() {
    std::printf("c3_host_snap_cache_test: the chat a request starts from stays whole\n");
    // The slot holds a longer version of the parked chat; the request goes back to a mark that
    // only the parked version has, below the four marks the new one would keep.
    FakeSlot s;
    s.request(words(1000000, 5000), 1);
    s.request(words(20000000, 1500), 1);
    for (int n : {9000, 13000, 17000, 21000}) s.request(words(1000000, n), 1);
    const std::vector<int> back = plus(words(1000000, 5000), words(7000000, 3000));
    check(s.request(back, 1) == 5000 && s.sound, "back to 5,000: from the parked version");
}

void test_already_there() {
    std::printf("c3_host_snap_cache_test: a conversation that is in RAM already\n");
    FakeSlot s;
    s.request(words(1000000, 20000), 1);
    s.request(words(2000000, 1500), 5);
    const size_t entries = s.cache.entries.size(), copies = s.copies;
    s.live = words(1000000, 20000);  // the slot holds exactly the parked end again
    s.card = s.live;
    s.ring.entries.clear();
    s.park(0);
    check(s.last_park == C3HostSnapPark::Nothing && s.copies == copies &&
              s.cache.entries.size() == entries,
          "it is not copied a second time");
}

}  // namespace

int main() {
    test_byte_math();
    test_dtype_bytes();
    test_chunk_layout();
    test_save_guards();
    test_eviction();
    test_lookup();
    test_slice_bounds();
    test_live_eligibility();
    test_drop_prefixes();
    test_side_requests();
    test_one_entry_per_chat();
    test_the_needed_one_stays();
    test_ram();
    test_the_same_beginning();
    test_the_held_one_is_not_folded();
    test_already_there();
    std::printf("c3_host_snap_cache_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
