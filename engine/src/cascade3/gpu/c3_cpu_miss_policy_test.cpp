// engine/src/cascade3/gpu/c3_cpu_miss_policy_test.cpp - standalone CPU test for the
// decode-side CPU-miss MoE's activation policy (c3_parse_cpu_experts_env,
// c3_cpu_miss_default_threads and c3_cpu_miss_active in c3_gpu_engine.hpp).  Needs no
// GPU, no toolkit, no downloads - the policy sits beside the LRU in the header's CPU part
// and a plain C++ compiler never sees the CUDA parts:
//
//   g++ -O2 -std=c++20 -Wall -Wextra c3_cpu_miss_policy_test.cpp -o c3_cpu_miss_policy_test && ./c3_cpu_miss_policy_test
// (the sibling CMakeLists.txt builds and registers the same binary).
//
// What it checks:
//   1. the env contract: unset/''/auto/default -> Auto, 0/off/false/no -> Off, an integer
//      N -> Fixed (capped at 16, <= 0 -> Off), garbage -> Auto, leading/trailing spaces;
//   2. the Auto worker count: min(cores, 8) with a 1 floor (an unknown count never
//      leaves the pool empty);
//   3. the dormancy matrix: Off, a BF16 storage, all experts fitting in VRAM, or a pool
//      shallower than top-k each keep the engine dormant; a spilling Q4G32 engine with a
//      top-k-deep pool activates;
//   4. the promote threshold's value (the routing loop's contract);
//   5. the prefill hybrid's env contract (STRATA_CPU_PREFILL_MAX_TOKENS): unset/'' -> 2,
//      "0" -> 0, 1..8 -> the value, negative/over-8/garbage -> 2, surrounding spaces.

#include "c3_gpu_engine.hpp"

#include <cstdio>

using namespace strata::cascade3;
using namespace strata::cascade3::gpu;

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

void check_mode(C3CpuExpertsMode got, C3CpuExpertsMode want, const char* what) {
    ++checks;
    if (got != want) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s (got mode %d, want %d)\n", what, (int)got, (int)want);
    }
}

// ---- 1. the env contract ----

void test_env_parse() {
    check_mode(c3_parse_cpu_experts_env(nullptr).mode, C3CpuExpertsMode::Auto,
               "unset env: Auto");
    check_mode(c3_parse_cpu_experts_env("").mode, C3CpuExpertsMode::Auto, "empty env: Auto");
    check_mode(c3_parse_cpu_experts_env("   ").mode, C3CpuExpertsMode::Auto,
               "spaces only: Auto");
    check_mode(c3_parse_cpu_experts_env("auto").mode, C3CpuExpertsMode::Auto, "auto: Auto");
    check_mode(c3_parse_cpu_experts_env("DEFAULT").mode, C3CpuExpertsMode::Auto,
               "default (any case): Auto");
    check_mode(c3_parse_cpu_experts_env("0").mode, C3CpuExpertsMode::Off, "0: Off");
    check_mode(c3_parse_cpu_experts_env("OFF").mode, C3CpuExpertsMode::Off, "off (any case): Off");
    check_mode(c3_parse_cpu_experts_env("false").mode, C3CpuExpertsMode::Off, "false: Off");
    check_mode(c3_parse_cpu_experts_env("No").mode, C3CpuExpertsMode::Off, "no: Off");
    check_mode(c3_parse_cpu_experts_env("  0  ").mode, C3CpuExpertsMode::Off,
               "0 with spaces: Off");
    const C3CpuExpertsEnv four = c3_parse_cpu_experts_env("4");
    check_mode(four.mode, C3CpuExpertsMode::Fixed, "4: Fixed");
    check(four.threads == 4, "4: threads 4");
    const C3CpuExpertsEnv big = c3_parse_cpu_experts_env("256");
    check_mode(big.mode, C3CpuExpertsMode::Fixed, "256: Fixed (the Cascade-3 cap, not an error)");
    check(big.threads == 16, "256: threads clamp to 16");
    check_mode(c3_parse_cpu_experts_env("1").mode, C3CpuExpertsMode::Fixed, "1: Fixed");
    check_mode(c3_parse_cpu_experts_env("nonsense").mode, C3CpuExpertsMode::Auto,
               "garbage: Auto");
    check_mode(c3_parse_cpu_experts_env("4x").mode, C3CpuExpertsMode::Auto,
               "trailing garbage: Auto");
}

// ---- 2. the Auto worker count ----

void test_default_threads() {
    const int n = c3_cpu_miss_default_threads();
    check(n >= 1, "the Auto count never drops below 1 (an unknown count cannot disable the pool)");
    check(n <= 8, "the Auto count caps at 8");
}

// ---- 3. the dormancy matrix ----

void test_dormancy_matrix() {
    const C3CpuExpertsEnv on = c3_parse_cpu_experts_env("auto");
    const C3CpuExpertsEnv off = c3_parse_cpu_experts_env("0");
    C3CpuExpertsEnv fixed{};
    fixed.mode = C3CpuExpertsMode::Fixed;
    fixed.threads = 3;
    // The real shape: 2944 experts, 500 resident slots, a top-k-deep pool, Q4G32.
    check(c3_cpu_miss_active(on, 500, 2944, C3GpuExpertDtype::Q4G32, 500),
          "spilling Q4G32 with a deep pool: active");
    check(c3_cpu_miss_active(fixed, 500, 2944, C3GpuExpertDtype::Q4G32, 500),
          "STRATA_CPU_EXPERTS=N: active with the same shape");
    check(!c3_cpu_miss_active(off, 500, 2944, C3GpuExpertDtype::Q4G32, 500),
          "STRATA_CPU_EXPERTS=0: dormant");
    check(!c3_cpu_miss_active(on, 2944, 2944, C3GpuExpertDtype::Q4G32, 2944),
          "every expert fits in VRAM: dormant");
    check(!c3_cpu_miss_active(on, 3000, 2944, C3GpuExpertDtype::Q4G32, 500),
          "more slots than experts: dormant");
    check(!c3_cpu_miss_active(on, 500, 2944, C3GpuExpertDtype::BF16, 500),
          "BF16 routed experts: dormant (the pool's format is Q4G32)");
    check(!c3_cpu_miss_active(on, 500, 2944, C3GpuExpertDtype::Q4G32, 5),
          "a pool shallower than top-k: dormant (the inline decode path)");
    check(!c3_cpu_miss_active(on, 500, 2944, C3GpuExpertDtype::Q4G32, 0),
          "a 0-slot pool: dormant");
    check(!c3_cpu_miss_active(on, 500, 0, C3GpuExpertDtype::Q4G32, 500),
          "no routed experts: dormant");
}

// ---- 4. the promote threshold ----

void test_promote_threshold() {
    check(kC3CpuMissPromoteThreshold == 4,
          "the promote threshold is 4 (three CPU misses, then a VRAM promotion)");
}

// ---- 5. the prefill hybrid's env contract ----

void test_prefill_max_tokens_parse() {
    const int dflt = kC3CpuPrefillMaxTokensDefault;
    check(dflt == 2, "the prefill threshold's default is 2");
    check(c3_parse_cpu_prefill_max_env(nullptr) == dflt, "unset env: default 2");
    check(c3_parse_cpu_prefill_max_env("") == dflt, "empty env: default 2");
    check(c3_parse_cpu_prefill_max_env("   ") == dflt, "spaces only: default 2");
    check(c3_parse_cpu_prefill_max_env("0") == 0, "0: the prefill path dormant");
    check(c3_parse_cpu_prefill_max_env("  0  ") == 0, "0 with spaces: 0");
    check(c3_parse_cpu_prefill_max_env("1") == 1, "1: threshold 1");
    check(c3_parse_cpu_prefill_max_env("3") == 3, "3: threshold 3");
    check(c3_parse_cpu_prefill_max_env("8") == 8, "8: threshold 8 (the cap passes through)");
    check(c3_parse_cpu_prefill_max_env("9") == dflt, "9 (over the cap): default 2");
    check(c3_parse_cpu_prefill_max_env("-1") == dflt, "-1: default 2");
    check(c3_parse_cpu_prefill_max_env("nonsense") == dflt, "garbage: default 2");
    check(c3_parse_cpu_prefill_max_env("2x") == dflt, "trailing garbage: default 2");
    check(c3_parse_cpu_prefill_max_env("  3  ") == 3, "3 with spaces: 3");
}

}  // namespace

int main() {
    std::printf("c3_cpu_miss_policy_test\n");
    test_env_parse();
    test_default_threads();
    test_dormancy_matrix();
    test_promote_threshold();
    test_prefill_max_tokens_parse();
    std::printf("c3_cpu_miss_policy_test: %d checks, %d failure(s) - %s\n", checks, failures,
                failures ? "FAIL" : "all checks passed");
    return failures ? 1 : 0;
}
