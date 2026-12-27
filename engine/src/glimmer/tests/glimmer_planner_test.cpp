// SPDX-License-Identifier: MIT
// Pure-host regression test for glimmer_planner.hpp prefill_chunk candidate selection.
#include "../glimmer_planner.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::glimmer;

namespace {

GlimmerPlacementRequest make_rdna_req(GlimmerArchClass arch, uint64_t vram_gib, bool is_windows) {
    GlimmerPlacementRequest req{};
    req.n_gpus = 1;
    req.is_windows = is_windows;
    req.arch_override = arch;
    req.vram_bytes[0] = vram_gib * kGiB;
    req.host_ram_available_bytes = 48ull * kGiB;
    req.total_active_bytes = 12ull * kGiB + 512ull * kMiB;
    req.draft_bytes = 1536ull * kMiB;
    req.selector_bytes = 512ull * kMiB;
    req.requested_ctx = 131072;
    req.requested_parallel = 1;
    req.kv_override = GlimmerKvFormat::Q8_0;
    return req;
}

void check_eq(const char* name, int got, int want) {
    if (got != want) {
        std::fprintf(stderr, "[FAIL] %s: got prefill_chunk=%d, want %d\n", name, got, want);
        std::exit(1);
    }
    std::printf("[PASS] %s: prefill_chunk=%d\n", name, got);
}

} // namespace

int main() {
    // Windows RDNA3 (24 GiB) sets wddm_chunk_cap=512 and must select 512, not fall through to 256.
    check_eq("win_rdna3_24gb", plan_glimmer_placement(make_rdna_req(GlimmerArchClass::Rdna3, 24, true)).prefill_chunk, 512);
    // Windows RDNA3.5 (24 GiB) also caps at 512.
    check_eq("win_rdna35_24gb", plan_glimmer_placement(make_rdna_req(GlimmerArchClass::Rdna35, 24, true)).prefill_chunk, 512);
    // Windows RDNA4 (24 GiB) caps at 1024; tighter headroom (~1.6 GiB) steps down cleanly to 512 instead of 256.
    check_eq("win_rdna4_24gb", plan_glimmer_placement(make_rdna_req(GlimmerArchClass::Rdna4, 24, true)).prefill_chunk, 1024);
    check_eq("win_rdna4_tight_steps_to_512", plan_glimmer_placement(make_rdna_req(GlimmerArchClass::Rdna4, 18, true)).prefill_chunk, 512);
    // Windows RDNA2 remains capped at 256.
    check_eq("win_rdna2_24gb", plan_glimmer_placement(make_rdna_req(GlimmerArchClass::Rdna2, 24, true)).prefill_chunk, 256);
    // The fork's own case: RTX 5060 Ti 16 GB (CUDA names 15,849 MiB), Muse-Glimmer-1.5-30B GSQ-RCO-IQ3_XXS with DFlash-2 Q4_K, Linux.
    // At 256K the headroom is about 200 MiB under what 1024 asks for, and the step fell to 256.
    GlimmerPlacementRequest r{};
    r.sm_major = 12;
    r.sm_count = 36;
    r.vram_bytes[0] = 15849ull * kMiB;
    r.host_ram_available_bytes = 60ull * kGiB;
    r.layer_ffn_bytes.fill(7151ull * kMiB / kGlimmerLayers);
    r.layer_non_ffn_bytes.fill(1635ull * kMiB / kGlimmerLayers);
    r.head_and_norms_bytes = 681ull * kMiB;
    r.draft_bytes = 1501ull * kMiB;
    r.selector_bytes = 197ull * kMiB;
    r.draft_policy = GlimmerDraftPolicy::On;
    r.requested_ctx = 131072;
    check_eq("linux_5060ti_128k", plan_glimmer_placement(r).prefill_chunk, 1024);
    r.requested_ctx = 262144;
    check_eq("linux_5060ti_256k", plan_glimmer_placement(r).prefill_chunk, 512);
    r.vram_bytes[0] = 12288ull * kMiB;
    check_eq("linux_12gb_256k", plan_glimmer_placement(r).prefill_chunk, 256);
    std::printf("glimmer_planner_test: ALL PASSED\n");
    return 0;
}
