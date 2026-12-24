// engine/src/cascade3/plan/c3_memory_plan.hpp - Nemotron-Labs Cascade-3-30B-A3B (nemotron_h_moe): the 16 GB VRAM
// / pinned-RAM memory planner.
//
// The plan splits the model's ~31.58B parameters between the card and pinned host RAM.  The trunk (embeddings +
// lm_head, the 23 Mamba-2 mixers, the 6 attention blocks, the 23 shared experts, the router and the norms), the
// BF16 KV cache (full context x slots) and the FP32 Mamba-2 states (slots) are fixed VRAM residents: if they
// alone exceed VRAM minus the reserve, the plan is impossible (fits is false, no expert is resident).  The
// budget that is left fills whole routed experts - 23 x 128 = 2944, each the same size, so the resident count is
// an exact integer division - and the experts that do not fit are the pinned overflow.  When the host RAM cannot
// pin the overflow either, the plan does not fit either.
//
// Header-only, std-only and CPU-only: no GPU, no toolkit, no network, no engine dependency.  Self-contained like
// the sibling directories (the bucket arithmetic restates what weights/c3_weights_spec.hpp pins; that header is
// not included here - the test reads it to cross-check the sums, so a constants change must move all three files
// in one commit).  The test pins every number:
//
//   cmake -S engine/src/cascade3/plan -B build-cascade3-plan
//   cmake --build build-cascade3-plan -j
//   ctest --test-dir build-cascade3-plan --output-on-failure
//
// The CUDA engine (strata-cascade3) arrives with its own tickets; this tree stays CPU-buildable the whole way.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::cascade3::plan {

// ---- the architecture's fixed numbers (the constants c3_config.hpp and weights/c3_weights_spec.hpp carry) ----
inline constexpr int NUM_BLOCKS = 52;  // one per letter of the pattern: 23 M, 23 E, 6 *
inline constexpr int NUM_MAMBA = 23;
inline constexpr int NUM_ATTENTION = 6;
inline constexpr int NUM_MOE = 23;
inline constexpr int HIDDEN_SIZE = 2688;
inline constexpr int VOCAB_SIZE = 131072;
inline constexpr int CONTEXT_LENGTH = 131072;  // the config's context, the KV sizing's ceiling
inline constexpr int EXPERTS_PER_MOE = 128;
inline constexpr int TOTAL_EXPERTS = NUM_MOE * EXPERTS_PER_MOE;  // 2944 routed experts
inline constexpr int MOE_INTERMEDIATE = 1856;                    // routed expert: hidden -> 1856 -> hidden
inline constexpr int SHARED_INTERMEDIATE = 3712;                 // shared expert: hidden -> 3712 -> hidden

// Mamba-2 ('M'): 64 SSM heads x 64 = d_inner 4096, d_state 128, 8 B/C groups, conv 4 -> xBC 6144, in_proj 10304.
inline constexpr int MAMBA_SSM_HEADS = 64;
inline constexpr int MAMBA_D_HEAD = 64;
inline constexpr int MAMBA_D_STATE = 128;
inline constexpr int MAMBA_N_GROUPS = 8;
inline constexpr int MAMBA_D_CONV = 4;
inline constexpr int MAMBA_D_INNER = MAMBA_SSM_HEADS * MAMBA_D_HEAD;                    // 4096
inline constexpr int MAMBA_XBC = MAMBA_D_INNER + 2 * MAMBA_N_GROUPS * MAMBA_D_STATE;    // 6144
inline constexpr int MAMBA_IN_PROJ_ROWS = MAMBA_D_INNER + MAMBA_XBC + MAMBA_SSM_HEADS;  // 10304

// Attention ('*'): NoPE GQA, 32 heads x 128 over 2 KV heads x 128 (Q 4096, KV 256).
inline constexpr int ATTN_HEADS = 32;
inline constexpr int ATTN_KV_HEADS = 2;
inline constexpr int ATTN_HEAD_DIM = 128;
inline constexpr int ATTN_Q_DIM = ATTN_HEADS * ATTN_HEAD_DIM;      // 4096
inline constexpr int ATTN_KV_DIM = ATTN_KV_HEADS * ATTN_HEAD_DIM;  // 256

// ---- where the parameters sit: computed from the constants, never measured ----
struct C3WeightBuckets {
    long long routed_experts = 0;  // 23 x 128 routed experts, up + down (non-gated: one up matrix)
    long long router = 0;          // per MoE block: gate (128 x 2688) + e_score_correction_bias (128)
    long long shared_experts = 0;  // per MoE block: the shared expert, up + down
    long long mamba = 0;           // in_proj, out_proj, conv1d weight + bias, A, D, dt_bias, norm
    long long attention = 0;       // q, k, v, o (biases off)
    long long embed_lm_head = 0;   // untied: the table and the head
    long long norms = 0;           // 52 block pre-norms + backbone.norm_f

    // The trunk is everything the plan must hold in VRAM besides the routed experts.  The brief lists
    // embed + lm_head, Mamba, attention and the shared experts; the router and the norms ride along (8 MB, and
    // the router has to be resident for every token anyway).
    long long trunk() const { return router + shared_experts + mamba + attention + embed_lm_head + norms; }
    long long total() const { return routed_experts + trunk(); }
};

inline C3WeightBuckets default_weight_buckets() {
    C3WeightBuckets b;
    const long long h = HIDDEN_SIZE, v = VOCAB_SIZE;
    b.routed_experts = ((long long)MOE_INTERMEDIATE * h + h * MOE_INTERMEDIATE) * EXPERTS_PER_MOE * NUM_MOE;
    b.router = ((long long)EXPERTS_PER_MOE * h + EXPERTS_PER_MOE) * NUM_MOE;
    b.shared_experts = ((long long)SHARED_INTERMEDIATE * h + h * SHARED_INTERMEDIATE) * NUM_MOE;
    b.mamba = ((long long)MAMBA_IN_PROJ_ROWS * h + h * MAMBA_D_INNER + (long long)MAMBA_XBC * MAMBA_D_CONV +
               MAMBA_XBC + (long long)MAMBA_SSM_HEADS * MAMBA_D_STATE + MAMBA_SSM_HEADS + MAMBA_SSM_HEADS +
               MAMBA_D_INNER) * NUM_MAMBA;
    b.attention = ((long long)ATTN_Q_DIM * h + (long long)ATTN_KV_DIM * h + (long long)ATTN_KV_DIM * h +
                   (long long)h * ATTN_Q_DIM) * NUM_ATTENTION;
    b.embed_lm_head = v * h + h * v;
    b.norms = (long long)NUM_BLOCKS * h + h;
    return b;
}

// ---- the per-slot runtime state, what c3_config.hpp sizes for this arch ----
// Mamba-2 FP32, per layer: the conv state xBC x (d_conv-1) x 4 B = 73,728 plus the SSM state 64 x 64 x 128 x 4 B
// = 2,097,152.  KV BF16, per layer: 2 KV heads x 128 x K+V x 2 B = 1,024.
inline constexpr uint64_t MAMBA2_STATE_BYTES_PER_SLOT =
    (uint64_t)NUM_MAMBA * ((uint64_t)MAMBA_XBC * (MAMBA_D_CONV - 1) * 4 +
                           (uint64_t)MAMBA_SSM_HEADS * MAMBA_D_HEAD * MAMBA_D_STATE * 4);
inline constexpr uint64_t KV_BYTES_PER_TOKEN =
    (uint64_t)NUM_ATTENTION * (2 * (uint64_t)ATTN_KV_HEADS * ATTN_HEAD_DIM * 2);

// ---- the KV storage dtypes and the elastic tier ladder ----

// The engine accepts --ctx up to this ceiling (tokens per slot).  The arch's CONTEXT_LENGTH
// (131072) is the trained context, not a mechanical limit: the 6 attention layers are NoPE
// (no positional encoding) and the Mamba-2 mixers are a pure recurrence, so serving beyond
// it works - its output quality there is an open empirical question, and the engine logs a
// note when a caller asks for more than the trained length.
inline constexpr long long KV_CTX_CEILING = 524288;  // 512K tokens per slot

// The elastic ladder starts here and doubles: 16K -> 32K -> 64K -> 128K -> 256K -> 512K.
inline constexpr long long KV_TIER_START = 16384;

// The first allocation's size in tokens: elastic starts at the small tier (or the ceiling
// when that is smaller), static allocates the whole ceiling - today's shape.
inline long long kv_initial_tier(bool elastic, long long ceiling) {
    if (!elastic) return ceiling;
    return KV_TIER_START < ceiling ? KV_TIER_START : ceiling;
}

// The next rung: double, clamped to the ceiling; the ceiling itself (or below) means no rung
// is left - the caller keeps the tier it has.
inline long long kv_next_tier(long long tier, long long ceiling) {
    const long long doubled = tier * 2;
    if (doubled >= ceiling) return ceiling > tier ? ceiling : tier;
    return doubled;
}

// ---- the elastic growth's planning arithmetic (CPU-only) --------------------
//
// The engine's release fallback TRIGGERS ON THE FAILED ALLOCATION ITSELF, never on these
// numbers: the new-tier cudaMalloc fails, the pool releases, the alloc is retried once.
// These helpers compute what the release log line, the OOM error note and the startup
// bound report - which is also what the CPU ctest pins (including the field run's
// measured 768 MiB ask).

// One tier's KV bytes at the active dtype's per-token rate: the whole allocation the growth
// step asks for (slots x tier x rate), what the field run measured at 768 MiB
// (2 slots x 65,536 tokens x 6,144 B/token).
inline uint64_t kv_tier_bytes(uint64_t kv_bytes_per_token, int n_slots, long long tier) {
    return kv_bytes_per_token * (uint64_t)n_slots * (uint64_t)tier;
}

struct C3KvGrowthPlan {
    uint64_t new_kv_bytes = 0;       // the step's ask (the new tier's buffers)
    uint64_t deficit_bytes = 0;      // the ask over the free bytes at the attempt (0 = fits as-is)
    int slots_to_release = 0;        // experts whose bytes cover the deficit (ceil, clamped to resident)
    bool fits_after_release = false; // free + the whole resident pool covers the ask (reporting only)
};

inline C3KvGrowthPlan plan_kv_growth(uint64_t new_kv_bytes, uint64_t free_bytes,
                                     uint64_t expert_bytes, int resident_slots) {
    C3KvGrowthPlan p;
    p.new_kv_bytes = new_kv_bytes;
    const int resident = resident_slots > 0 ? resident_slots : 0;
    if (new_kv_bytes > free_bytes) {
        p.deficit_bytes = new_kv_bytes - free_bytes;
        const uint64_t need = expert_bytes > 0
            ? (p.deficit_bytes + expert_bytes - 1) / expert_bytes
            : (uint64_t)resident + 1;  // no expert size known: nothing covers the deficit
        p.slots_to_release = need > (uint64_t)resident ? resident : (int)need;
    }
    p.fits_after_release = new_kv_bytes <= free_bytes + (uint64_t)resident * expert_bytes;
    return p;
}

// ---- the serve's prefill-chunk scratch (the pool sizing's shared estimate) ----
//
// The chunked prefill's row scratch, per chunk token: the exact sum of the GPU engine's
// init-time chunk buffers (d_model 2688, q_dim 4096, kv_dim 256, top_k 6,
// moe_intermediate 1856, shared_intermediate 3712; moe_h holds 6*1856 = 11136 floats a
// token, the shared expert's 3712 rides inside it).  The engine allocates chunk x this
// once at init and the pool sizing subtracts the same number - one source, so the printed
// pool stays the truth and the two sides cannot drift apart.
inline constexpr uint64_t kC3PrefillChunkScratchPerToken = 338788;

// The estimate's fixed part: the decode step scratch, the cuBLAS workspace and the margin
// that do not scale with the chunk.  512 x per-token + this is exactly the 240 MiB the
// pool sizing always subtracted (kGpuScratchBytes), so the default plan is unchanged.
inline constexpr uint64_t kC3ServeFixedScratchBytes = 78198784;  // 240 MiB - 512 x 338788

// The serve's prefill chunk asks: 512 (the default) and 1024 (opt-in: faster prefill at a
// pool cost the plan accounts for. On the sandbox RTX 4000 SFF Ada a local patch measured
// +8.1% at 4,608 prompt tokens and +12.4% at 32,768, profiler off for the 4,608 baseline;
// the option's own runs are in docs/CASCADE3.md).
inline constexpr int kC3PrefillChunkDefault = 512;
inline constexpr int kC3PrefillChunkMax = 1024;

// The serve's scratch estimate for a chosen chunk (what c3_main subtracts from free VRAM
// before sizing the expert pool, and what the engine really allocates for the chunk rows).
// constexpr: the gpu header's static_asserts evaluate it (nvcc's note is explicit about it).
constexpr uint64_t c3_serve_scratch_bytes(int chunk) {
    const int c = chunk > 0 ? chunk : kC3PrefillChunkDefault;
    return static_cast<uint64_t>(c) * kC3PrefillChunkScratchPerToken + kC3ServeFixedScratchBytes;
}

// The --prefill-chunk fallback: 1024 keeps serving only when its pool holds at least
// floor_pct of the 512 plan's pool.  90 because the measured cost of the bigger scratch on
// this card class is about 3% of the pool (2,592 -> 2,510 slots on the sandbox's 20 GB) -
// three times that measured loss is the guard, and a card that would lose a tenth of its
// pool to a scratch resize is starved for the knob and serves on with 512.
inline int pick_prefill_chunk(int pool_512, int pool_1024, int floor_pct = 90) {
    if (pool_512 <= 0) return kC3PrefillChunkDefault;  // nothing to compare: stay with 512
    return static_cast<long long>(pool_1024) * 100 >= static_cast<long long>(pool_512) * floor_pct
               ? kC3PrefillChunkMax
               : kC3PrefillChunkDefault;
}

// The largest prompt the plan can hold on this card: the largest ladder tier whose steady
// state fits the measured budget - KV at the tier + states + scratch + reserve <= free_bytes,
// where free_bytes is the post-trunk free the pool sizing measured (the pool gives way
// first, so the growth transient is strictly looser and one bound suffices).  At least the
// initial tier: startup allocated it.
inline long long largest_holdable_tokens(uint64_t free_bytes, uint64_t states_bytes,
                                         uint64_t scratch_bytes, uint64_t reserve_bytes,
                                         uint64_t kv_bytes_per_token, int n_slots,
                                         long long ceiling) {
    long long tier = kv_initial_tier(true, ceiling);
    if (kv_bytes_per_token == 0 || n_slots <= 0) return tier;
    const uint64_t fixed_other = states_bytes + scratch_bytes + reserve_bytes;
    const uint64_t budget = free_bytes > fixed_other ? free_bytes - fixed_other : 0;
    long long holdable = tier;
    while (kv_tier_bytes(kv_bytes_per_token, n_slots, tier) <= budget) {
        holdable = tier;
        const long long next = kv_next_tier(tier, ceiling);
        if (next <= tier) break;
        tier = next;
    }
    return holdable;
}

// ---- the plan ----

struct C3PlanInput {
    // The weights' precision, bits per weight: 4.50 = Q4_K_M, 4.25 = IQ4_XS, 3.50 = IQ3_S, 16 = BF16.  Any value
    // works; each bucket rounds up to the whole byte (the common quants land on whole bytes anyway).
    double expert_bpw = 4.5;
    double trunk_bpw = 4.5;
    // The runtime shape: the KV cache and the Mamba-2 states scale with both, the weights do not.
    long long max_ctx = CONTEXT_LENGTH;  // tokens per slot
    int n_slots = 1;                     // parallel slots; each holds its own KV and Mamba-2 state
    // The KV cache's active byte rate per token per slot (the dtype's c3_kv_bytes_per_token;
    // the BF16 default is the constant above) and the FIRST allocation's size in tokens:
    // 0 sizes the KV at max_ctx (static), an elastic plan passes its starting tier.
    uint64_t kv_bytes_per_token = KV_BYTES_PER_TOKEN;
    long long kv_initial_tier_tokens = 0;
    // The memory the plan may use.  16 GiB is the RTX 5060 Ti, this plan's home card; the reserve is desktop and
    // scratch the engine must not touch; the host budget is what may be pinned for the overflow experts.
    uint64_t vram_bytes = (uint64_t)16 << 30;
    uint64_t vram_reserve_bytes = (uint64_t)512 << 20;
    // The serve's scratch estimate (c3_serve_scratch_bytes of the chosen prefill chunk):
    // subtracted beside the reserve, so the printed resident count matches the engine's
    // real pool sizing.  0 (the default) keeps the historical print - the plan subtracts
    // the scratch only when the caller names the chunk it serves with.
    uint64_t scratch_bytes = 0;
    uint64_t host_ram_bytes = 0;
    // The parameter buckets.  The defaults are this arch's numbers; a caller may restate them (a sibling
    // config), but then the KV / state rates above no longer describe it.
    C3WeightBuckets buckets = default_weight_buckets();
};

// bits -> bytes, rounded up to the whole byte.  Exact for every bpw a quant ships (halves and quarters: the
// products are whole bytes here); the 1e-9 slack only keeps an arbitrary bpw whose double product lands a hair
// above an integer from paying an extra byte.
inline uint64_t bits_to_bytes(uint64_t params, double bpw) {
    const double raw = (double)params * bpw / 8.0;
    return (uint64_t)std::ceil(raw - 1e-9);
}

struct C3MemoryPlan {
    uint64_t vram_budget_bytes = 0;    // vram_bytes - vram_reserve_bytes (0 when the reserve eats the card)
    // The fixed VRAM residents.
    long long trunk_params = 0;        // what the trunk carries (the buckets minus the routed experts)
    uint64_t trunk_bytes = 0;          // at trunk_bpw
    uint64_t kv_bytes = 0;             // the ACTIVE tier x n_slots tokens at kv_bytes_per_token
    long long kv_tier_tokens = 0;      // the tier kv_bytes sizes (0 = static at max_ctx)
    uint64_t mamba_state_bytes = 0;    // n_slots at MAMBA2_STATE_BYTES_PER_SLOT
    uint64_t fixed_bytes = 0;          // trunk + kv + states
    // The routed experts.
    uint64_t expert_bytes_per_expert = 0;
    int resident_experts = 0;          // on the card
    int total_experts = TOTAL_EXPERTS;
    int pinned_ram_experts = 0;        // in pinned host RAM
    uint64_t resident_expert_bytes = 0;
    uint64_t pinned_ram_bytes = 0;
    // The totals.
    uint64_t vram_used_bytes = 0;      // fixed_bytes + resident_expert_bytes
    uint64_t vram_free_bytes = 0;      // budget - used; below one expert while resident < total
    uint64_t vram_overflow_bytes = 0;  // fixed_bytes - budget, when the fixed side alone overflows
    bool vram_fits = false;            // the fixed side fits the budget
    bool host_fits = false;            // the pinned overflow fits host_ram_bytes
    bool fits = false;                 // vram_fits && host_fits: the plan is servable as computed
};

inline C3MemoryPlan plan_c3_memory(const C3PlanInput& in) {
    C3MemoryPlan p;
    p.total_experts = TOTAL_EXPERTS;
    // A reserve at or above the card leaves nothing; a negative ctx or slot count is a caller bug - treat it as
    // 0 rather than let it wrap.
    p.vram_budget_bytes = in.vram_bytes > in.vram_reserve_bytes ? in.vram_bytes - in.vram_reserve_bytes : 0;
    if (p.vram_budget_bytes > in.scratch_bytes) p.vram_budget_bytes -= in.scratch_bytes;
    else p.vram_budget_bytes = 0;
    const long long ctx = in.max_ctx > 0 ? in.max_ctx : 0;
    const long long slots = in.n_slots > 0 ? in.n_slots : 0;

    p.trunk_params = in.buckets.trunk();
    p.trunk_bytes = bits_to_bytes((uint64_t)p.trunk_params, in.trunk_bpw);
    const long long kv_tokens = in.kv_initial_tier_tokens > 0 ? in.kv_initial_tier_tokens : ctx;
    p.kv_bytes = in.kv_bytes_per_token * (uint64_t)kv_tokens * (uint64_t)slots;
    p.kv_tier_tokens = in.kv_initial_tier_tokens > 0 ? in.kv_initial_tier_tokens : 0;
    p.mamba_state_bytes = MAMBA2_STATE_BYTES_PER_SLOT * (uint64_t)slots;
    p.fixed_bytes = p.trunk_bytes + p.kv_bytes + p.mamba_state_bytes;
    p.expert_bytes_per_expert =
        bits_to_bytes((uint64_t)(in.buckets.routed_experts / p.total_experts), in.expert_bpw);

    p.vram_fits = p.fixed_bytes <= p.vram_budget_bytes;
    if (p.vram_fits) {
        const uint64_t room = p.vram_budget_bytes - p.fixed_bytes;
        uint64_t n = room / p.expert_bytes_per_expert;
        if (n > (uint64_t)p.total_experts) n = (uint64_t)p.total_experts;
        p.resident_experts = (int)n;
    }
    // When the fixed side overflows, no expert is resident and every expert would have to be pinned - which
    // still does not save the trunk, so fits stays false (vram_overflow_bytes says by how much the card misses).
    p.pinned_ram_experts = p.total_experts - p.resident_experts;
    p.resident_expert_bytes = p.expert_bytes_per_expert * (uint64_t)p.resident_experts;
    p.pinned_ram_bytes = p.expert_bytes_per_expert * (uint64_t)p.pinned_ram_experts;
    p.vram_used_bytes = p.fixed_bytes + p.resident_expert_bytes;
    p.vram_free_bytes = p.vram_fits ? p.vram_budget_bytes - p.vram_used_bytes : 0;
    p.vram_overflow_bytes = p.vram_fits ? 0 : p.fixed_bytes - p.vram_budget_bytes;
    p.host_fits = p.pinned_ram_bytes <= in.host_ram_bytes;
    p.fits = p.vram_fits && p.host_fits;
    return p;
}

// ---- the startup line ----

// "15.50 GiB": the plan's one unit.  The smallest number it prints (a slot's Mamba-2 state, ~0.05 GiB) is fine
// at two decimals.
inline std::string gib(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2f GiB", (double)bytes / (1024.0 * 1024.0 * 1024.0));
    return std::string(buf);
}

// The one-line plan the server logs at startup, e.g.
//   [c3] PLAN 4.50/4.50 bpw expert/trunk ctx 131072 slots 1: budget 15.50 GiB, trunk 1.15 GiB + kv 0.75 GiB +
//   ssm 0.05 GiB, experts 2592/2944 resident (13.54 GiB), pinned 352 (1.84 GiB host), fits
inline std::string format_plan_line(const C3PlanInput& in, const C3MemoryPlan& p) {
    char head[512];
    const std::string kv_part = p.kv_tier_tokens > 0
                                    ? gib(p.kv_bytes) + " (tier " + std::to_string(p.kv_tier_tokens) + "/" +
                                          std::to_string(in.max_ctx) + ")"
                                    : gib(p.kv_bytes);
    std::snprintf(head, sizeof head,
                  "[c3] PLAN %.2f/%.2f bpw expert/trunk ctx %lld slots %d: budget %s, trunk %s + kv %s + "
                  "ssm %s, "
                  "experts %d/%d resident (%s)",
                  in.expert_bpw, in.trunk_bpw, in.max_ctx, in.n_slots, gib(p.vram_budget_bytes).c_str(),
                  gib(p.trunk_bytes).c_str(), kv_part.c_str(), gib(p.mamba_state_bytes).c_str(),
                  p.resident_experts, p.total_experts, gib(p.resident_expert_bytes).c_str());
    std::string line(head);
    if (!p.vram_fits) {
        line += ", no-fit: fixed " + gib(p.fixed_bytes) + " > budget by " + gib(p.vram_overflow_bytes) + " (" +
                std::to_string(p.pinned_ram_experts) + " experts would need " + gib(p.pinned_ram_bytes) +
                " of host RAM)";
    } else if (!p.host_fits) {
        line += ", no-fit: pinned " + std::to_string(p.pinned_ram_experts) + " experts needs " +
                gib(p.pinned_ram_bytes) + ", host allows " + gib(in.host_ram_bytes);
    } else if (p.pinned_ram_experts > 0) {
        line += ", pinned " + std::to_string(p.pinned_ram_experts) + " (" + gib(p.pinned_ram_bytes) +
                " host), fits";
    } else {
        line += ", all experts on the card, fits";
    }
    return line;
}

}  // namespace strata::cascade3::plan
