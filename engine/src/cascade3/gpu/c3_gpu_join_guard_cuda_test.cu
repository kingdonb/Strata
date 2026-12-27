// engine/src/cascade3/gpu/c3_gpu_join_guard_cuda_test.cu - the CPU-miss join guard's
// on-card checks (the F2 half of the fatal-error ticket: an error return between
// start_async and the join must not leave the workers running on a job array whose
// function has returned).  Needs a card; skips cleanly without one:
//
//   cmake -S engine/src/cascade3/gpu -B build-c3-gpu && cmake --build build-c3-gpu -j
//   ctest --test-dir build-c3-gpu            # runs on a card; skips cleanly without one
//
// The test engine is deliberately SMALL (the OOM-fallback test's shape): the real dims,
// the three-block pattern "M*E", BF16 KV, a Q4G32 expert pool of 8 resident slots (the
// overlap road needs capacity >= top-k, and 8 < total_experts keeps the CPU-miss mode
// active).  No trunk weights: the test calls run_expert_section_ DIRECTLY through its
// test entry, staging the routing itself - the only weights the overlap road touches are
// the MoE block's shared_up/shared_down, which the test allocates zeroed.
//
// What it checks (the red without the guard, the green with it):
//   case 0: a healthy overlap road - 8 fresh routed experts (3 land in the CPU-miss
//           pool below the promote threshold), the call succeeds, the pool is idle
//           afterwards, the stream is clean;
//   case 1: ten rounds back-to-back with the planted failure at the first
//           post-start_async site (a plain invalid-value, the context stays alive):
//           each round returns the planted error, the workers are JOINED the moment the
//           call returns (test_cpu_miss_idle - red before the guard: the workers were
//           still running), the stream stays clean, and the healthy call after the last
//           planted round still succeeds;
//   F4, F5, F7: what a failed step may leave behind - see each section.
#include "c3_gpu_bridge.hpp"
#include "c3_gpu_engine.hpp"
#include "c3_host_snap_cache.hpp"  // c3_host_snap_kv_bytes (the F4 case's snapshot size)

#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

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

// The test's engine config: the real dims, the small "M*E" pattern (Mamba, attention,
// one MoE block last), BF16 KV, elastic off (the direct expert-section calls never touch
// the KV), a Q4G32 pool 8 slots deep.
C3GpuConfig test_config() {
    C3GpuConfig cfg = C3GpuConfig::cascade3_default();
    cfg.n_slots = 1;
    cfg.kv_capacity = 4096;
    cfg.kv_dtype = C3KvDtype::BF16;
    cfg.elastic_kv = false;
    cfg.expert_dtype = C3GpuExpertDtype::Q4G32;
    std::vector<BlockSpec> blocks;
    int nm = 0, na = 0, ne = 0;
    std::string perr;
    if (!parse_c3_pattern("M*E", blocks, nm, na, ne, perr)) {
        std::fprintf(stderr, "FAIL: the test pattern did not parse: %s\n", perr.c_str());
        blocks.clear();
        blocks.push_back(BlockSpec{});
        blocks.back().kind = BlockKind::MOE;
    }
    cfg.block_kinds.clear();
    for (const BlockSpec& b : blocks) cfg.block_kinds.push_back(b.kind);
    return cfg;
}

}  // namespace

int main() {
    // Card probe: skip cleanly without one (the ctest entry stays green on a CPU node).
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("c3_gpu_join_guard_cuda_test: SKIP - no CUDA device visible\n");
        return 0;
    }
    if (cudaStreamCreate(&g_stream) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: the test stream\n");
        return 1;
    }

    C3GpuEngine engine;
    std::string err;
    if (engine.init(test_config(), 8, g_stream, err) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: the engine init: %s\n", err.c_str());
        return 1;
    }
    check(!engine.last_logits_nonfinite(), "F5: no flag before the first step");
    const int top_k = C3MoeDims::kTopK;
    const int d_model = C3AttnDims::kDModel;
    check(engine.expert_cache().total_experts() >= 10 * top_k,
          "the engine has enough experts for ten rounds of fresh routing");
    std::fprintf(stderr, "(diag: lru capacity=%d total=%d topk=%d cpu_miss_active=%d)\n",
                 engine.expert_cache().capacity(), engine.expert_cache().total_experts(),
                 top_k, (int)engine.cpu_miss_active());

    // The only weights the overlap road touches: the MoE block's shared expert pair
    // (zeroed device BF16 - the gemv runs, the numbers are irrelevant here).
    __nv_bfloat16 *shared_up = nullptr, *shared_down = nullptr;
    const size_t shared_up_bytes =
        (size_t)C3MoeDims::kSharedIntermediate * (size_t)d_model * sizeof(__nv_bfloat16);
    check(cudaMalloc(&shared_up, shared_up_bytes) == cudaSuccess, "the shared_up alloc");
    check(cudaMalloc(&shared_down, shared_up_bytes) == cudaSuccess, "the shared_down alloc");
    check(cudaMemsetAsync(shared_up, 0, shared_up_bytes, g_stream) == cudaSuccess,
          "the shared_up fill");
    check(cudaMemsetAsync(shared_down, 0, shared_up_bytes, g_stream) == cudaSuccess,
          "the shared_down fill");
    check(cudaStreamSynchronize(g_stream) == cudaSuccess, "the shared buffers filled");
    C3GpuMoeDeviceBlock moe_blocks[1] = {};
    moe_blocks[0].shared_up = shared_up;
    moe_blocks[0].shared_down = shared_down;
    C3GpuTrunkDeviceWeights weights{};
    weights.moe = moe_blocks;
    engine.attach_weights(weights);

    // The pinned expert store's bytes for every routed expert (a plain memcpy; the
    // numbers are irrelevant, the runs only check error codes and the join).
    for (int gid = 0; gid < engine.expert_cache().total_experts(); ++gid) {
        uint8_t* p = engine.pinned_expert_bytes(gid);
        if (p == nullptr) continue;
        const size_t n = engine.expert_bytes();
        for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>((i % 251) + 1);
    }
    // The x_norm row the CPU-miss workers read.
    float* x_norm = engine.test_x_norm();
    for (int i = 0; i < d_model; ++i) x_norm[i] = 0.25f;

    // The id map (disjoint, so no case's leftovers turn another case's promotes into
    // hits): the planted rounds' warm/plant ids live in 3..92, case 0 takes 93..98, case
    // 0b warms 0..2 and routes 103..114, the final healthy call takes 115..120.

    // Case 0: the healthy CPU-miss road - 6 fresh routed experts (each at its first
    // consecutive miss, all below the promote threshold): 6 jobs in the pool, the call
    // succeeds, the pool is idle afterwards, the stream is clean.
    for (int k = 0; k < top_k; ++k) engine.test_routing_ids()[k] = 93 + k;
    cudaError_t rc = engine.test_run_expert_section(0, 0, g_stream);
    const C3GpuPerfStats p0 = engine.perf_stats();
    std::fprintf(stderr, "(diag: case0 rc=%d hits=%llu misses=%llu cpu=%llu resident=%d)\n",
                 (int)rc, (unsigned long long)p0.expert_hits,
                 (unsigned long long)p0.expert_misses, (unsigned long long)p0.cpu_expert_runs,
                 engine.expert_cache().resident_count());
    check(rc == cudaSuccess, "case 0: the healthy CPU-miss road succeeds");
    check(p0.cpu_expert_runs == top_k, "case 0: all six routed experts ran in the pool");
    check(cudaStreamSynchronize(g_stream) == cudaSuccess, "case 0: the stream is clean");
    check(engine.test_cpu_miss_idle(), "case 0: the pool is idle after the join");

    // Case 0b: the healthy promote road - the same three ids called four times reach
    // their fourth consecutive miss on the fourth call and go through the seat-and-copy
    // path (the copy loop the planted rounds plant into).  The fresh ids (103..114) ride
    // the pool each call and stay below the threshold.
    for (int call = 0; call < 4; ++call) {
        for (int k = 0; k < 3; ++k) engine.test_routing_ids()[k] = k;
        for (int k = 3; k < top_k; ++k) engine.test_routing_ids()[k] = 100 + call * 3 + k;
        rc = engine.test_run_expert_section(0, 0, g_stream);
        check(rc == cudaSuccess, "case 0b: the promote road's call succeeds");
    }
    check(engine.expert_cache().resident_count() >= 3,
          "case 0b: the promoted experts are resident");
    check(engine.test_cpu_miss_idle(), "case 0b: the pool is idle after the join");

    // Case 1: ten planted rounds back-to-back (the concurrency stress the pool's rules
    // ask for).  Each round warms three ids to their third consecutive miss with three
    // healthy calls, then plants and routes a mixed set: the warmed three are at their
    // fourth miss (the promote path, the copy loop) and three fresh ids ride the pool
    // (the workers) - so the planted early return has workers to join.
    for (int round = 0; round < 10; ++round) {
        const int base = 3 + round * 9;
        const auto route = [&](int a0, int a1, int a2, int b0, int b1, int b2) {
            engine.test_routing_ids()[0] = a0;
            engine.test_routing_ids()[1] = a1;
            engine.test_routing_ids()[2] = a2;
            engine.test_routing_ids()[3] = b0;
            engine.test_routing_ids()[4] = b1;
            engine.test_routing_ids()[5] = b2;
        };
        // The warmed three (base+0..2) reach count 3 over three healthy calls; the
        // count-builders (base+3..5) reach three too but are not routed again.
        for (int warm = 0; warm < 3; ++warm) {
            route(base + 0, base + 1, base + 2, base + 3, base + 4, base + 5);
            rc = engine.test_run_expert_section(0, 0, g_stream);
            check(rc == cudaSuccess, "the warmup call succeeds");
        }
        // The planted call: the warmed three promote (the copy loop runs), the fresh
        // three (base+6..8) run in the pool (the workers the guard must join).
        route(base + 0, base + 1, base + 2, base + 6, base + 7, base + 8);
        engine.test_fail_miss_copy();
        const C3GpuPerfStats pb = engine.perf_stats();
        rc = engine.test_run_expert_section(0, 0, g_stream);
        const C3GpuPerfStats pa = engine.perf_stats();
        if (rc != cudaErrorInvalidValue)
            std::fprintf(stderr,
                         "(round %d rc=%d resident=%d dmiss=%llu dcpu=%llu dh2d=%llu)\n",
                         round, (int)rc, engine.expert_cache().resident_count(),
                         (unsigned long long)(pa.expert_misses - pb.expert_misses),
                         (unsigned long long)(pa.cpu_expert_runs - pb.cpu_expert_runs),
                         (unsigned long long)(pa.h2d_bytes - pb.h2d_bytes));
        check(rc == cudaErrorInvalidValue, "the planted failure came back");
        check(engine.test_cpu_miss_idle(),
              "the workers are joined the moment the call returns (the guard's wait)");
        check(cudaStreamSynchronize(g_stream) == cudaSuccess,
              "the stream stays clean across the early return");
    }
    // The healthy call after the last planted round (the next dispatch must not race a
    // left-behind worker; red before the guard: this round raced running workers).
    for (int k = 0; k < top_k; ++k) engine.test_routing_ids()[k] = 115 + k;
    rc = engine.test_run_expert_section(0, 0, g_stream);
    check(rc == cudaSuccess, "the healthy call after the planted rounds succeeds");
    check(cudaStreamSynchronize(g_stream) == cudaSuccess, "the final stream is clean");
    check(engine.test_cpu_miss_idle(), "the pool is idle at the end");

    // ---- F4: the host-snapshot restore's all-or-nothing shape ----
    std::printf("c3_gpu_join_guard_cuda_test: the host-snap restore's all-or-nothing shape\n");
    {
        const size_t conv_b = (size_t)C3Mamba2Dims::kConvStatePerSlot * 4;  // one Mamba block
        const size_t ssm_b = (size_t)C3Mamba2Dims::kSsmStatePerSlot * 4;
        const int reuse = 8;
        const size_t kv_b = c3_host_snap_kv_bytes(reuse);
        std::vector<uint8_t> conv_in(conv_b), ssm_in(ssm_b), kv_in(kv_b);
        for (size_t i = 0; i < conv_b; ++i) conv_in[i] = static_cast<uint8_t>(i % 251 + 1);
        for (size_t i = 0; i < ssm_b; ++i) ssm_in[i] = static_cast<uint8_t>((i % 241) + 7);
        for (size_t i = 0; i < kv_b; ++i) kv_in[i] = static_cast<uint8_t>((i % 233) + 3);
        std::vector<uint8_t> conv_back(conv_b), ssm_back(ssm_b);

        // RED (the old two-step shape, the documented hazard): the Mamba-2 halves land,
        // then the KV copy is planted to fail - the slot is neither the snapshot nor the
        // reset state, and a full prefill from 0 would build on the snapshot's state.
        engine.test_fail_restore_kv_copy();
        check(engine.restore_slot_states_host(0, reinterpret_cast<const float*>(conv_in.data()),
                                              reinterpret_cast<const float*>(ssm_in.data()),
                                              g_stream) == cudaSuccess,
              "F4 red: the Mamba-2 halves restore");
        check(engine.restore_slot_kv_prefix(0, kv_in.data(), reuse, g_stream) ==
                  cudaErrorInvalidValue,
              "F4 red: the planted KV-copy failure comes back");
        check(cudaPeekAtLastError() == cudaErrorInvalidValue,
              "F4 red: the planted failure is a real one, it stays the thread's last error");
        cudaGetLastError();
        check(engine.save_slot_states_host(0, reinterpret_cast<float*>(conv_back.data()),
                                           reinterpret_cast<float*>(ssm_back.data()),
                                           g_stream) == cudaSuccess,
              "F4 red: the state reads back");
        check(std::memcmp(conv_back.data(), conv_in.data(), conv_b) == 0 &&
                  std::memcmp(ssm_back.data(), ssm_in.data(), ssm_b) == 0,
              "F4 red: the pools hold the snapshot's Mamba-2 (the half-restored hazard)");
        check(engine.kv_pos(0) == 0, "F4 red: kv_pos never moved");

        // GREEN (the wrapper): the same planted KV failure, and the engine re-zeroes on
        // the way out - the slot is exactly at the reset state, the caller's full prefill
        // from position 0 is safe.
        engine.test_fail_restore_kv_copy();
        cudaError_t fe = cudaSuccess;
        const int st = engine.restore_host_snap_slot(
            0, reinterpret_cast<const float*>(conv_in.data()),
            reinterpret_cast<const float*>(ssm_in.data()), kv_in.data(), reuse, g_stream, &fe);
        check(st == -1, "F4 green: the wrapper reports the reset-state road");
        check(fe == cudaErrorInvalidValue, "F4 green: the underlying error rides first_err");
        check(engine.kv_pos(0) == 0, "F4 green: kv_pos untouched on the failure road");
        check(engine.save_slot_states_host(0, reinterpret_cast<float*>(conv_back.data()),
                                           reinterpret_cast<float*>(ssm_back.data()),
                                           g_stream) == cudaSuccess,
              "F4 green: the state reads back");
        bool all_zero = true;
        for (size_t i = 0; i < conv_b; ++i) all_zero = all_zero && conv_back[i] == 0;
        for (size_t i = 0; i < ssm_b; ++i) all_zero = all_zero && ssm_back[i] == 0;
        check(all_zero, "F4 green: the Mamba-2 pools are re-zeroed (the reset state)");
        // The planted failure is a real call, so it left a last error.  The caller goes on with
        // a full prefill: its kernel launches must not report the old error.
        check(cudaPeekAtLastError() == cudaSuccess, "F4 green: the failed copy's error is taken away");
        for (int k = 0; k < top_k; ++k) engine.test_routing_ids()[k] = 115 + k;
        check(engine.test_run_expert_section(0, 0, g_stream) == cudaSuccess &&
                  cudaStreamSynchronize(g_stream) == cudaSuccess,
              "F4 green: the next kernel launches succeed");

        // A healthy wrapper call restores the snapshot exactly: status 0, the bytes match,
        // kv_pos rewinds to the boundary.
        const int st_ok = engine.restore_host_snap_slot(
            0, reinterpret_cast<const float*>(conv_in.data()),
            reinterpret_cast<const float*>(ssm_in.data()), kv_in.data(), reuse, g_stream, &fe);
        check(st_ok == 0, "F4: the healthy restore reports restored");
        check(engine.kv_pos(0) == reuse, "F4: kv_pos rewinds to the boundary");
        check(engine.save_slot_states_host(0, reinterpret_cast<float*>(conv_back.data()),
                                           reinterpret_cast<float*>(ssm_back.data()),
                                           g_stream) == cudaSuccess,
              "F4: the state reads back");
        check(std::memcmp(conv_back.data(), conv_in.data(), conv_b) == 0 &&
                  std::memcmp(ssm_back.data(), ssm_in.data(), ssm_b) == 0,
              "F4: the healthy restore lands the snapshot's exact Mamba-2 bytes");

        // The same copy gives back a shorter boundary of itself (BF16: 8 tokens parked, 5 asked).
        const int part = 5;
        const int st_part = engine.restore_host_snap_slot(
            0, reinterpret_cast<const float*>(conv_in.data()),
            reinterpret_cast<const float*>(ssm_in.data()), kv_in.data(), part, g_stream, &fe, reuse);
        check(st_part == 0 && engine.kv_pos(0) == part, "a shorter boundary restores");
        std::vector<uint8_t> kv_back(c3_host_snap_kv_bytes(part));
        check(engine.save_slot_kv_prefix(0, kv_back.data(), part, g_stream) == cudaSuccess,
              "the shorter boundary's rows save back");
        bool heads = true;
        for (size_t p = 0; p < kC3HostSnapPlanes; ++p)
            heads = heads && std::memcmp(kv_back.data() + p * c3_host_snap_plane_chunk_bytes(part),
                                         kv_in.data() + p * c3_host_snap_plane_chunk_bytes(reuse),
                                         c3_host_snap_plane_chunk_bytes(part)) == 0;
        check(heads, "every plane holds the head of its longer chunk");
    }

    // ---- F5: a prefill chunk never reports an older step's non-finite row ----
    {
        const int tok = 1;
        engine.test_set_logits_nonfinite();
        check(engine.last_logits_nonfinite(), "F5: the flag is planted");
        // This engine has no trunk weights, so the chunk itself is refused; the flag must be
        // clear all the same.
        check(engine.prefill_chunk(0, &tok, 1, nullptr, false, g_stream) != cudaSuccess,
              "F5: the chunk without weights is refused");
        check(!engine.last_logits_nonfinite(), "F5: the chunk cleared the old flag");
    }

    // ---- F7: a failed step leaves no expert in the table whose bytes never arrived ----
    std::printf("c3_gpu_join_guard_cuda_test: the expert table after a failed step\n");
    {
        // Every expert gets bytes of its own, so a place that holds another one's is seen.
        const size_t n = engine.expert_bytes();
        for (int gid = 0; gid < engine.expert_cache().total_experts(); ++gid)
            std::memset(engine.pinned_expert_bytes(gid), gid + 1, n);
        const auto route = [&](int a, int b, int c) {
            for (int k = 0; k < top_k; ++k) engine.test_routing_ids()[k] = k + 60;
            engine.test_routing_ids()[0] = a;
            engine.test_routing_ids()[1] = b;
            engine.test_routing_ids()[2] = c;
            return engine.test_run_expert_section(0, 0, g_stream);
        };
        // How many places hold other bytes than those of the expert they are marked with.
        std::vector<uint8_t> back(n);
        const auto wrong_places = [&]() {
            int wrong = 0;
            for (int gid = 0; gid < engine.expert_cache().total_experts(); ++gid) {
                const int slot = engine.expert_cache().slot_of(gid);
                if (slot < 0) continue;
                if (cudaMemcpy(back.data(), engine.test_expert_slot(slot), n,
                               cudaMemcpyDeviceToHost) != cudaSuccess ||
                    std::memcmp(back.data(), engine.pinned_expert_bytes(gid), n) != 0)
                    ++wrong;
            }
            return wrong;
        };
        const int slots = engine.expert_cache().capacity();
        engine.reset_expert_cache(g_stream);  // the places filled above hold the old bytes
        check(engine.expert_cache().resident_count() == 0 &&
                  engine.expert_cache().capacity() == slots,
              "F7: the table is empty and as large as before");

        // An expert gets its place at its fourth miss in a row; the first three run on the
        // processor.
        for (int call = 0; call < 4; ++call)
            check(route(20, 21, 22) == cudaSuccess, "F7: the healthy calls succeed");
        check(engine.expert_cache().resident(20) && engine.expert_cache().resident(21) &&
                  engine.expert_cache().resident(22) && wrong_places() == 0,
              "F7: after healthy calls every place holds its own expert's bytes");

        // The hazard: the failed call has given three places away and copied nothing.
        for (int call = 0; call < 3; ++call)
            check(route(30, 31, 32) == cudaSuccess, "F7: the healthy calls succeed");
        engine.test_fail_miss_copy();
        check(route(30, 31, 32) == cudaErrorInvalidValue, "F7: the planted failure comes back");
        check(engine.expert_cache().resident(30) && wrong_places() == 3,
              "F7 red: without the reset three places are marked with bytes they do not hold");

        engine.reset_expert_cache(g_stream);
        check(engine.expert_cache().resident_count() == 0 && wrong_places() == 0 &&
                  engine.expert_cache().capacity() == slots,
              "F7 green: the reset forgets them, and the pool keeps its size");
        for (int call = 0; call < 4; ++call)
            check(route(30, 31, 32) == cudaSuccess, "F7: the calls after the reset succeed");
        check(engine.expert_cache().resident(30) && wrong_places() == 0,
              "F7 green: the experts come back with their own bytes");
    }
    engine.destroy();

    // The bridge calls the reset after every step that fails, whatever the entry.  This engine
    // has no trunk weights, so each step is refused.
    {
        namespace br = strata::cascade3::gpu::bridge;
        br::C3GpuBridge b = br::c3_gpu_bridge_init(test_config(), 8, g_stream, err);
        check(b != nullptr, "F7: the bridge's engine starts");
        const int tok = 1;
        int out = 0;
        std::vector<float> rows((size_t)kC3GpuVocab);
        C3SampleParams params{};
        const auto resets = [&](const char* what, const auto& step) {
            check(br::c3_gpu_bridge_preload_expert_vram(b, 5, g_stream) == 0 &&
                      br::c3_gpu_bridge_resident_experts(b) == 1,
                  "F7: an expert is loaded");
            check(step() != 0, what);
            check(br::c3_gpu_bridge_resident_experts(b) == 0 &&
                      br::c3_gpu_bridge_pool_slots(b) == 8,
                  what);
        };
        if (b != nullptr) {
            resets("F7: decode_step", [&] { return br::c3_gpu_bridge_decode_step(b, 0, tok, &out, g_stream); });
            resets("F7: decode_step_ex", [&] { return br::c3_gpu_bridge_decode_step_ex(b, 0, tok, &out, g_stream, true); });
            resets("F7: decode_step_sample", [&] { return br::c3_gpu_bridge_decode_step_sample(b, 0, tok, g_stream); });
            resets("F7: decode_step_sample_gpu", [&] {
                return br::c3_gpu_bridge_decode_step_sample_gpu(b, 0, tok, params, 0.5f, &out, g_stream); });
            resets("F7: prefill_chunk", [&] { return br::c3_gpu_bridge_prefill_chunk(b, 0, &tok, 1, &out, g_stream, true); });
            resets("F7: prefill_chunk_rows", [&] { return br::c3_gpu_bridge_prefill_chunk_rows(b, 0, &tok, 1, rows.data(), g_stream); });
            resets("F7: prefill_chunk_sample", [&] {
                return br::c3_gpu_bridge_prefill_chunk_sample(b, 0, &tok, 1, &out, params, 0.5f, g_stream); });
            resets("F7: a preload that is refused", [&] { return br::c3_gpu_bridge_preload_expert_vram(b, -1, g_stream); });
            // A call that cannot seat an expert leaves the table alone.
            check(br::c3_gpu_bridge_preload_expert_vram(b, 5, g_stream) == 0 &&
                      br::c3_gpu_bridge_reset_slot(b, -1, g_stream) != 0 &&
                      br::c3_gpu_bridge_resident_experts(b) == 1,
                  "F7: a refused slot reset keeps the experts");
            check(cudaPeekAtLastError() == cudaSuccess, "F7: no error is left behind");
        }
        br::c3_gpu_bridge_destroy(b);
    }

    cudaStreamDestroy(g_stream);
    cudaFree(shared_up);
    cudaFree(shared_down);
    std::printf("c3_gpu_join_guard_cuda_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
