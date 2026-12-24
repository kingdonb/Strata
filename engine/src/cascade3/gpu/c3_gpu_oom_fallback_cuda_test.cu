// engine/src/cascade3/gpu/c3_gpu_oom_fallback_cuda_test.cu - the KV-growth OOM fallback's
// on-card checks (the release-and-retry dance 94d5514bf added, and the cleanup the
// recovery review asked for).  Needs a card; skips cleanly without one:
//
//   cmake -S engine/src/cascade3/gpu -B build-c3-gpu && cmake --build build-c3-gpu -j
//   ctest --test-dir build-c3-gpu            # runs on a card; skips cleanly without one
//
// The test engine is deliberately SMALL and uses a BF16 cache (said so because it fixes
// the growth's alloc call order): the real dims, a three-block pattern "M*E" (one Mamba,
// one attention, one MoE block LAST - the real model ends in an expert block too), a
// 32,768 ceiling (one rung: 16K -> 32K) and a pool that outgrows the tier delta.  With a
// BF16 cache the growth's alloc_dev_ calls are: 1 = the new KV buffer, 2 = the new KV
// again after the early pool release, 3+ = the pool (step 4's shrinking retry, or the
// rebuild on the failure exit).  The test-only hooks fail exact call numbers, each
// trigger planting a REAL impossible cudaMalloc so the sticky last-error is left exactly
// as a real OOM leaves it; the test checks the plant really failed and really left the
// error (cudaPeekAtLastError), so nothing here can pass by accident.
//
// What it checks (hook masks are 1-based call numbers):
//   case 0: the growth fits at once, only the POOL alloc fails once (mask 0b10) - the
//           growth lands one slot down and NO sticky error rides (red before the fix:
//           the next healthy launch reported the stale "out of memory");
//   case 1: the new KV fails (0b001), the pool releases, the retry fits (call 2), the
//           pool alloc then fails once (0b100 -> mask 0b101) - same landing, same
//           cleanliness, the prefix byte-identical (red before the fix);
//   case 2: the growth fails for good (mask 0b011) - the pool is back at its old size,
//           the note says what happened, the next request succeeds (a guard: this exit
//           already consumed its error before the fix).  The RED parts live on a second,
//           pool-less engine (resident_expert_slots = 0): the note must NOT claim a
//           release that never happened, and a later gate entry (a weightless decode's
//           tier-holds early return) must not carry the stale note;
//   case 3: calls 1, 2 AND 3 fail (mask 0b111) - the rebuild fails once, then fits one
//           slot down (a guard: the failure exit already consumed its error);
//   case 4: the prefix copy fails once after an early release (test_fail_prefix_copy +
//           mask 0b001) - the error comes back, the pool is back, the engine's tracked
//           VRAM is what it was, the next request succeeds (red before the fix: the new
//           buffers leaked and the pool stayed gone).

#include "c3_gpu_engine.hpp"
#include "../c3_host_snap_cache.hpp"  // c3_host_snap_kv_bytes (the restore/save buffers)
#include "../plan/c3_memory_plan.hpp" // KV_TIER_START + kv_next_tier (the expectations)

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace strata::cascade3;
using namespace strata::cascade3::gpu;

int g_checks = 0;
int g_failures = 0;
cudaStream_t g_stream = nullptr;  // the test's own stream (the engine has no default stream)

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// The test's engine config: the real dims, BF16 on purpose (it fixes the growth's alloc
// call order: 1 = new KV, 2 = new KV after the release, 3+ = the pool), the small "M*E"
// pattern (Mamba, attention, one MoE last), one rung of ladder (16K -> 32K).
C3GpuConfig test_config() {
    C3GpuConfig cfg = C3GpuConfig::cascade3_default();
    cfg.n_slots = 1;
    cfg.kv_capacity = 32768;
    cfg.kv_dtype = C3KvDtype::BF16;
    cfg.elastic_kv = true;
    cfg.expert_dtype = C3GpuExpertDtype::Q4G32;
    std::vector<BlockSpec> blocks;
    int nm = 0, na = 0, ne = 0;
    std::string perr;
    if (!parse_c3_pattern("M*E", blocks, nm, na, ne, perr)) {  // the small pattern is valid
        std::fprintf(stderr, "FAIL: the test pattern did not parse: %s\n", perr.c_str());
        blocks.clear();
        blocks.push_back(BlockSpec{});
        blocks.back().kind = BlockKind::MOE;
    }
    cfg.block_kinds.clear();
    for (const BlockSpec& b : blocks) cfg.block_kinds.push_back(b.kind);
    return cfg;
}

std::vector<uint8_t> make_snapshot(int pos) {
    std::vector<uint8_t> snap(c3_host_snap_kv_bytes(pos, C3KvDtype::BF16));
    uint64_t r = c3_gpu_splitmix_seed(0x4f4f4d313236ull);  // 'OOM126'
    for (auto& b : snap) b = static_cast<uint8_t>(c3_gpu_draw01(r) * 256.0);
    return snap;
}

// The sticky-error probe: the launch helpers end in return cudaGetLastError(), so a
// leftover error surfaces exactly there; cudaPeekAtLastError reads the same slot without
// clearing.  preload_expert_vram is the still-works launch (real stream work; skipped on
// a pool-less engine, where the next restore stands in).
void check_no_sticky(C3GpuEngine& engine, const char* what, bool with_pool) {
    check(cudaPeekAtLastError() == cudaSuccess, what);
    if (with_pool)
        check(engine.preload_expert_vram(0, g_stream) == cudaSuccess,
              "the engine still streams an expert after the growth (a clean launch)");
    check(cudaStreamSynchronize(g_stream) == cudaSuccess, "the stream is clean after the growth");
}

// One engine's shared fixture: init, the 10K prefix adopted into the first tier, the
// sizes the expectations need.  Returns false when init failed (the case reports it).
struct Fixture {
    C3GpuEngine engine;
    std::vector<uint8_t> snap10, snap20;
    size_t expert_bytes = 0, pool_bytes = 0, tier_delta = 0, vram_before = 0;
    int want = 0;

    bool make(int resident_slots) {
        const C3GpuConfig cfg = test_config();
        std::string err;
        if (engine.init(cfg, resident_slots, g_stream, err) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the case's engine init: %s\n", err.c_str());
            return false;
        }
        check(engine.kv_tier() == (int)plan::KV_TIER_START, "the engine starts at the 16K tier");
        check(engine.kv_bytes_per_token() == 6144,
              "the BF16 rate is 6,144 B/token (6 layers - the fixture the call order rests on)");
        snap10 = make_snapshot(10000);
        snap20 = make_snapshot(20000);
        if (engine.restore_slot_kv_prefix(0, snap10.data(), 10000, g_stream) != cudaSuccess ||
            cudaStreamSynchronize(g_stream) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: the 10K prefix did not adopt into the first tier\n");
            return false;
        }
        engine.set_kv_pos(0, 10000);
        // The fixture's own sanity: the 10K round-trip is byte-identical at the first tier
        // (the growth cases below then compare the FULL 20K prefix - a shorter comparison
        // would read each plane's first 10K tokens, which are NOT a byte prefix of the
        // snapshot: the plane chunks live at p * chunk(kv_pos) offsets, so a 20K restore
        // followed by a 10K save legitimately differs from the 10K snapshot past plane 0).
        std::vector<uint8_t> rt(c3_host_snap_kv_bytes(10000, C3KvDtype::BF16));
        if (engine.save_slot_kv_prefix(0, rt.data(), 10000, g_stream) != cudaSuccess ||
            cudaStreamSynchronize(g_stream) != cudaSuccess ||
            std::memcmp(rt.data(), snap10.data(), snap10.size()) != 0) {
            std::fprintf(stderr, "FAIL: the fixture's 10K round-trip is not byte-identical\n");
            return false;
        }
        expert_bytes =
            c3_gpu_routed_expert_bytes_q4g32(C3AttnDims::kDModel, C3MoeDims::kMoeIntermediate);
        pool_bytes = (size_t)resident_slots * expert_bytes;
        tier_delta = (size_t)(32768 - 16384) * engine.kv_bytes_per_token();
        want = pool_bytes > tier_delta ? (int)((pool_bytes - tier_delta) / expert_bytes) : 0;
        vram_before = engine.vram_bytes_allocated();
        return true;
    }
};

}  // namespace

int main() {
    int dev = 0;
    const cudaError_t dev_rc = cudaGetDeviceCount(&dev);
    if (dev_rc != cudaSuccess || dev == 0) {
        std::printf("c3_gpu_oom_fallback_cuda_test: no CUDA device (%s), skipped\n",
                    cudaGetErrorString(dev_rc));
        return 0;
    }
    std::printf("c3_gpu_oom_fallback_cuda_test: the KV-growth OOM fallback's release, retry, "
                "rebuild and note\n");
    if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: the test stream creation failed\n");
        return 1;
    }

    const int resident0 = 32;  // ~154 MiB of pool: outgrows the 96 MiB tier delta

    // ---- case 0: the growth fits at once; only the POOL allocation fails once ----
    {
        Fixture fx;
        if (!fx.make(resident0)) return 1;
        fx.engine.test_fail_alloc_calls(0x2u);  // call 2 = step 4's pool alloc
        const cudaError_t grow =
            fx.engine.restore_slot_kv_prefix(0, fx.snap20.data(), 20000, g_stream);
        fx.engine.test_fail_alloc_disarm();
        check(grow == cudaSuccess, "case 0: the growth survives the pool alloc's one failure");
        check(fx.engine.kv_tier() == 32768, "case 0: the tier grew 16K -> 32K");
        char what[160];
        std::snprintf(what, sizeof what, "case 0: the pool lands one slot below the arithmetic "
                                         "(want %d, got %d)", fx.want, fx.engine.pool_slots());
        check(fx.want >= 2 && fx.engine.pool_slots() == fx.want - 1, what);
        check(fx.engine.test_planted_count() == 1, "case 0: the hook planted exactly one failure");
        check(fx.engine.test_planted_rc() != cudaSuccess, "case 0: the planted alloc really failed");
        check(fx.engine.test_planted_peek() == fx.engine.test_planted_rc(),
              "case 0: the planted alloc really left the sticky error");
        check_no_sticky(fx.engine, "case 0: NO sticky error rides after the growth", true);
        std::vector<uint8_t> back(fx.snap20.size());
        check(fx.engine.save_slot_kv_prefix(0, back.data(), 20000, g_stream) == cudaSuccess,
              "case 0: the prefix saves back cleanly");
        check(std::memcmp(back.data(), fx.snap20.data(), fx.snap20.size()) == 0,
              "case 0: the 20K prefix survived the growth byte-for-byte");
        fx.engine.destroy();
    }

    // ---- case 1: the new KV fails, the pool releases, the retry fits, the pool alloc
    //      then fails once (mask 0b101: calls 1 and 3) ----
    {
        Fixture fx;
        if (!fx.make(resident0)) return 1;
        fx.engine.test_fail_alloc_calls(0x5u);
        const cudaError_t grow =
            fx.engine.restore_slot_kv_prefix(0, fx.snap20.data(), 20000, g_stream);
        fx.engine.test_fail_alloc_disarm();
        check(grow == cudaSuccess, "case 1: the fallback releases the pool and the retry fits");
        check(fx.engine.kv_tier() == 32768, "case 1: the tier grew 16K -> 32K");
        char what[160];
        std::snprintf(what, sizeof what, "case 1: the pool lands one slot below the arithmetic "
                                         "(want %d, got %d)", fx.want, fx.engine.pool_slots());
        check(fx.want >= 2 && fx.engine.pool_slots() == fx.want - 1, what);
        check(fx.engine.test_planted_count() == 2, "case 1: the hook planted exactly two failures");
        check(fx.engine.test_planted_rc() != cudaSuccess, "case 1: the planted alloc really failed");
        check(fx.engine.test_planted_peek() == fx.engine.test_planted_rc(),
              "case 1: the planted alloc really left the sticky error");
        check_no_sticky(fx.engine, "case 1: NO sticky error rides after the fallback", true);
        std::vector<uint8_t> back(fx.snap20.size());
        check(fx.engine.save_slot_kv_prefix(0, back.data(), 20000, g_stream) == cudaSuccess,
              "case 1: the prefix saves back cleanly");
        check(std::memcmp(back.data(), fx.snap20.data(), fx.snap20.size()) == 0,
              "case 1: the 20K prefix survived the release-and-retry growth byte-for-byte");
        fx.engine.destroy();
    }

    // ---- case 2: the growth fails for good (mask 0b011: calls 1 and 2) - a guard on the
    //      pool engine; the RED parts run on a pool-less engine below ----
    {
        Fixture fx;
        if (!fx.make(resident0)) return 1;
        fx.engine.test_fail_alloc_calls(0x3u);
        const cudaError_t grow =
            fx.engine.restore_slot_kv_prefix(0, fx.snap20.data(), 20000, g_stream);
        fx.engine.test_fail_alloc_disarm();
        check(grow == cudaErrorMemoryAllocation, "case 2: the growth fails for good");
        check(fx.engine.pool_slots() == resident0,
              "case 2: the pool is rebuilt at its old size (the guard)");
        check(cudaPeekAtLastError() == cudaSuccess,
              "case 2: the failure exit leaves no sticky error (the guard)");
        const std::string& note = fx.engine.last_growth_note();
        check(!note.empty() && note.find("released") != std::string::npos,
              "case 2: the note says the pool was released (32 slots were)");
        check(fx.engine.restore_slot_kv_prefix(0, fx.snap20.data(), 20000, g_stream) ==
                  cudaSuccess,
              "case 2: the next request succeeds (the guard)");
        fx.engine.destroy();
    }
    // case 2's red parts: a pool-less engine (the --vram-experts-mb 0 shape).
    {
        Fixture fx;
        if (!fx.make(0)) return 1;
        check(fx.engine.pool_slots() == 0, "case 2b: the engine has no pool");
        fx.engine.test_fail_alloc_calls(0x1u);  // call 1 = the new KV; no pool to release
        const cudaError_t grow =
            fx.engine.restore_slot_kv_prefix(0, fx.snap20.data(), 20000, g_stream);
        fx.engine.test_fail_alloc_disarm();
        check(grow != cudaSuccess, "case 2b: the growth fails");
        const std::string& note = fx.engine.last_growth_note();
        check(note.find("released") == std::string::npos,
              "case 2b: the note does not claim a release that never happened");
        check(note.find("no expert pool") != std::string::npos,
              "case 2b: the note says there was no pool to release");
        // The stale-note probe: a weightless decode_step's gate entry tier-holds (the gate
        // runs before the engine's weights check), so this is the later-error shape the
        // clear-at-top fix covers.
        int out = -1;
        check(fx.engine.decode_step(0, 0, &out, g_stream, false) != cudaSuccess,
              "case 2b: the weightless decode errors as the probe intends");
        check(fx.engine.last_growth_note().empty(),
              "case 2b: the failed growth's note does not ride the later gate entry");
        check(fx.engine.restore_slot_kv_prefix(0, fx.snap20.data(), 20000, g_stream) ==
                  cudaSuccess,
              "case 2b: the next request succeeds (the guard)");
        fx.engine.destroy();
    }

    // ---- case 3: calls 1, 2 AND 3 fail (mask 0b111) - the rebuild fails once, then fits
    //      one slot down (a guard: this exit already consumed its error before the fix) ----
    {
        Fixture fx;
        if (!fx.make(resident0)) return 1;
        fx.engine.test_fail_alloc_calls(0x7u);
        const cudaError_t grow =
            fx.engine.restore_slot_kv_prefix(0, fx.snap20.data(), 20000, g_stream);
        fx.engine.test_fail_alloc_disarm();
        check(grow == cudaErrorMemoryAllocation, "case 3: the growth fails for good");
        char what[160];
        std::snprintf(what, sizeof what, "case 3: the rebuild lands one slot down (want %d, "
                                         "got %d)", resident0 - 1, fx.engine.pool_slots());
        check(fx.engine.pool_slots() == resident0 - 1, what);
        check(!fx.engine.last_growth_note().empty(), "case 3: the note is set");
        check(cudaPeekAtLastError() == cudaSuccess,
              "case 3: the failure exit leaves no sticky error (the guard)");
        check(fx.engine.restore_slot_kv_prefix(0, fx.snap20.data(), 20000, g_stream) ==
                  cudaSuccess,
              "case 3: the next request succeeds (the guard)");
        fx.engine.destroy();
    }

    // ---- case 4: the prefix copy fails once after an early release (mask 0b001 + the
    //      copy hook) - the error comes back, the pool and the VRAM count come back ----
    {
        Fixture fx;
        if (!fx.make(resident0)) return 1;
        fx.engine.test_fail_alloc_calls(0x1u);  // call 1 fails: the pool releases early
        fx.engine.test_fail_prefix_copy();      // the copy then fails once
        const cudaError_t grow =
            fx.engine.restore_slot_kv_prefix(0, fx.snap20.data(), 20000, g_stream);
        fx.engine.test_fail_alloc_disarm();
        check(grow != cudaSuccess, "case 4: the copy's failure comes back");
        check(fx.engine.pool_slots() == resident0,
              "case 4: the pool is back (the leaked-buffers exit left it gone)");
        check(fx.engine.vram_bytes_allocated() == fx.vram_before,
              "case 4: the engine's tracked VRAM is what it was before (no leaked buffers)");
        check(cudaPeekAtLastError() == cudaSuccess,
              "case 4: the copy's error was consumed at the exit (no sticky rides)");
        check(fx.engine.restore_slot_kv_prefix(0, fx.snap20.data(), 20000, g_stream) ==
                  cudaSuccess,
              "case 4: the next request succeeds");
        fx.engine.destroy();
    }

    cudaStreamDestroy(g_stream);
    if (g_failures != 0) {
        std::fprintf(stderr, "c3_gpu_oom_fallback_cuda_test: %d check(s), %d failure(s)\n",
                     g_checks, g_failures);
        return 1;
    }
    std::printf("c3_gpu_oom_fallback_cuda_test: %d check(s) - all checks passed\n", g_checks);
    return 0;
}
