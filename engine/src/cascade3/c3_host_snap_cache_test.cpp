// engine/src/cascade3/c3_host_snap_cache_test.cpp - standalone CPU test for the host-RAM
// conversation snapshot cache (c3_host_snap_cache.hpp): the byte math, the KV chunk layout's
// agreement with the device planes' c3_attn_kv_plane_base enumeration, the save guards, the
// LRU + budget eviction, the longest-strict-prefix lookup, and the slice-bound property a
// restore relies on (the KV host buffer covers exactly [0, kv_pos) and a restore writes
// nothing past it).  Needs no GPU, no model, no downloads:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_host_snap_cache_test.cpp -o c3_host_snap_cache_test
//   ./c3_host_snap_cache_test
//
// (the sibling CMakeLists.txt builds and registers the same binary as c3_host_snap_cache_test).
#include "c3_host_snap_cache.hpp"
#include "attn/c3_attn_ref.hpp"  // c3_attn_kv_plane_base: the device planes' addressing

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
    s.conv.resize(conv_bytes());
    s.ssm.resize(ssm_bytes());
    SplitMix64 rng(seed);
    rng.fill(s.kv);
    rng.fill(s.conv);
    rng.fill(s.ssm);
    return s;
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
    check(c3_host_snap_save(cache, std::move(q8), budget, kC3HostSnapMaxEntries) == kC3HostSnapNone,
          "a q8 tag with bf16-sized KV bytes is refused");
    check(cache.entries.empty(), "the refusal saves nothing");

    C3HostSnap q8_ok = make_snap(16, 7);
    q8_ok.kv_dtype = C3KvDtype::Q8;
    q8_ok.kv.resize(c3_host_snap_kv_bytes(16, C3KvDtype::Q8));
    SplitMix64(7).fill(q8_ok.kv);
    const size_t idx = c3_host_snap_save(cache, std::move(q8_ok), budget, kC3HostSnapMaxEntries);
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

    check(c3_host_snap_save(cache, make_snap(0, 1), budget, kC3HostSnapMaxEntries) ==
              kC3HostSnapNone,
          "a 0-token snapshot is refused (nothing to stash)");
    check(cache.entries.empty(), "a refused save leaves the cache untouched");

    C3HostSnap drifted = make_snap(4, 2);
    drifted.tokens.pop_back();  // 3 tokens for kv_pos 4: the tracking-drift shape
    check(c3_host_snap_save(cache, std::move(drifted), budget, kC3HostSnapMaxEntries) ==
              kC3HostSnapNone,
          "tokens.size() != kv_pos is refused (unsound snapshot)");
    check(cache.entries.empty(), "the drift refusal saves nothing");

    C3HostSnap bad_kv = make_snap(4, 3);
    bad_kv.kv.pop_back();
    check(c3_host_snap_save(cache, std::move(bad_kv), budget, kC3HostSnapMaxEntries) ==
              kC3HostSnapNone,
          "a wrong-size kv buffer is refused");

    C3HostSnap bad_sum = make_snap(4, 4);
    bad_sum.ssm.resize(ssm_bytes() + 1);
    check(c3_host_snap_save(cache, std::move(bad_sum), budget, kC3HostSnapMaxEntries) ==
              kC3HostSnapNone,
          "a kv+conv+ssm sum mismatch is refused");

    check(c3_host_snap_save(cache, make_snap(4, 5), c3_host_snap_bytes(4) - 1,
                            kC3HostSnapMaxEntries) == kC3HostSnapNone,
          "one snapshot over the whole budget is refused");
    check(cache.entries.empty(), "the oversize refusal saves nothing");

    const size_t idx = c3_host_snap_save(cache, make_snap(4, 6), budget, kC3HostSnapMaxEntries);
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
        check(c3_host_snap_save(cache, make_snap((i + 1) * 8, 100 + static_cast<uint64_t>(i)),
                                4ull * 1024ull * 1024ull * 1024ull,
                                kC3HostSnapMaxEntries) != kC3HostSnapNone,
              "save succeeds under the 4 GiB budget");
    check(cache.entries.size() == kC3HostSnapMaxEntries, "the count cap holds 4 entries");
    check(cache.entries[0].tokens.size() == 16, "the first-saved entry was evicted (LRU)");
    check(cache.entries.back().tokens.size() == 40, "the last-saved entry survived");
    size_t sum = 0;
    for (const C3HostSnap& e : cache.entries) sum += e.kv.size() + e.conv.size() + e.ssm.size();
    check(cache.bytes == sum, "the byte counter tracks the live entries exactly");

    // A refresh keeps one entry, updates its buffers and its stamp: the refreshed entry then
    // outlives entries saved before it.
    C3HostSnapCache rc;
    for (int i = 0; i < 4; ++i)
        (void)c3_host_snap_save(rc, make_snap(8 * (i + 1), 200 + static_cast<uint64_t>(i)),
                                4ull * 1024ull * 1024ull * 1024ull, kC3HostSnapMaxEntries);
    const size_t before = rc.bytes;
    check(c3_host_snap_save(rc, make_snap(8, 42), 4ull * 1024ull * 1024ull * 1024ull,
                            kC3HostSnapMaxEntries) != kC3HostSnapNone,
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
        (void)c3_host_snap_save(rc, make_snap(64 + 8 * i, 300 + static_cast<uint64_t>(i)),
                                4ull * 1024ull * 1024ull * 1024ull, kC3HostSnapMaxEntries);
    bool refreshed_alive = false;
    for (const C3HostSnap& e : rc.entries)
        if (e.tokens.size() == 8) refreshed_alive = true;
    check(refreshed_alive, "the refreshed entry outlived the three older ones (stamp won)");

    // The budget cap: entries are evicted until the live bytes fit again.  A 64-token budget
    // (50.3 MB) holds one 32-token snapshot (50.1 MB) and almost nothing beside it.
    const size_t budget = c3_host_snap_bytes(64);
    C3HostSnapCache bc;
    (void)c3_host_snap_save(bc, make_snap(32, 400), budget, kC3HostSnapMaxEntries);
    check(bc.entries.size() == 1 && bc.bytes == c3_host_snap_bytes(32),
          "one 32-token snapshot fits a 64-token budget");
    (void)c3_host_snap_save(bc, make_snap(32, 401, 32), budget, kC3HostSnapMaxEntries);
    check(bc.entries.size() == 1 && bc.entries[0].tokens.front() == 32 &&
              bc.bytes == c3_host_snap_bytes(32),
          "the second save evicted the first (two never fit that budget)");
    (void)c3_host_snap_save(bc, make_snap(64, 403), budget, kC3HostSnapMaxEntries);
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

    (void)c3_host_snap_save(cache, make_snap(100, 500), 1ull << 30, 8);
    (void)c3_host_snap_save(cache, make_snap(500, 501), 1ull << 30, 8);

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
    (void)c3_host_snap_save(cache, std::move(snap), 1ull << 30, 8);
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
        s.conv.resize(static_cast<size_t>(plan::MAMBA2_STATE_BYTES_PER_SLOT));  // conv + ssm bytes
        return s;
    };
    C3HostSnapCache cache;
    const std::vector<std::vector<int>> kept = {{1, 2, 9}, {1, 2, 3, 4, 5}, {1, 2, 3, 4, 5, 6}};
    const size_t budget = 8ull * 1024ull * 1024ull * 1024ull;
    (void)c3_host_snap_save(cache, snap_of({1, 2}), budget, 8);
    for (const auto& t : kept) (void)c3_host_snap_save(cache, snap_of(t), budget, 8);
    (void)c3_host_snap_save(cache, snap_of({1, 2, 3, 4}), budget, 8);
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
    std::printf("c3_host_snap_cache_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
