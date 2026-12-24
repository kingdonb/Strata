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
//           planted round still succeeds.
#include "c3_gpu_engine.hpp"

#include <cstdio>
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
    const int top_k = C3MoeDims::kTopK;
    const int d_model = C3AttnDims::kDModel;
    check(engine.total_experts() >= 10 * top_k,
          "the engine has enough experts for ten rounds of fresh routing");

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
    for (int gid = 0; gid < engine.total_experts(); ++gid) {
        uint8_t* p = engine.pinned_expert_bytes(gid);
        if (p == nullptr) continue;
        const size_t n = engine.expert_bytes();
        for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>((i % 251) + 1);
    }
    // The x_norm row the CPU-miss workers read.
    float* x_norm = engine.test_x_norm();
    for (int i = 0; i < d_model; ++i) x_norm[i] = 0.25f;

    // Case 0: the healthy overlap road (8 fresh misses: 3 CPU-miss jobs below the
    // promote threshold, the rest through the seat-and-copy path).
    for (int k = 0; k < top_k; ++k) engine.test_routing_ids()[k] = k;
    cudaError_t rc = engine.test_run_expert_section(0, 0, g_stream);
    check(rc == cudaSuccess, "case 0: the healthy overlap road succeeds");
    check(cudaStreamSynchronize(g_stream) == cudaSuccess, "case 0: the stream is clean");
    check(engine.test_cpu_miss_idle(), "case 0: the pool is idle after the join");

    // Case 1: ten planted rounds back-to-back (the concurrency stress the pool's rules
    // ask for).  Fresh routing ids each round so the CPU-miss classification never
    // drains (every round dispatches 3 workers).
    for (int round = 0; round < 10; ++round) {
        for (int k = 0; k < top_k; ++k)
            engine.test_routing_ids()[k] = round * top_k + k;
        engine.test_fail_miss_copy();
        rc = engine.test_run_expert_section(0, 0, g_stream);
        check(rc == cudaErrorInvalidValue, "the planted failure came back");
        check(engine.test_cpu_miss_idle(),
              "the workers are joined the moment the call returns (the guard's wait)");
        check(cudaStreamSynchronize(g_stream) == cudaSuccess,
              "the stream stays clean across the early return");
    }
    // The healthy call after the last planted round (the next dispatch must not race a
    // left-behind worker; red before the guard: this round raced running workers).
    for (int k = 0; k < top_k; ++k) engine.test_routing_ids()[k] = 10 * top_k + k;
    rc = engine.test_run_expert_section(0, 0, g_stream);
    check(rc == cudaSuccess, "the healthy call after the planted rounds succeeds");
    check(cudaStreamSynchronize(g_stream) == cudaSuccess, "the final stream is clean");
    check(engine.test_cpu_miss_idle(), "the pool is idle at the end");

    cudaStreamDestroy(g_stream);
    cudaFree(shared_up);
    cudaFree(shared_down);
    std::printf("c3_gpu_join_guard_cuda_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
