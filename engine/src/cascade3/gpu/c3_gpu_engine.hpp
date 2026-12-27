// engine/src/cascade3/gpu/c3_gpu_engine.hpp - Cascade-3's stream-bound CUDA execution
// engine: the interface, the layout arithmetic and the expert cache.
//
// The engine runs one decode step of the 52-block trunk (23 Mamba-2, 23 MoE, 6 NoPE
// attention; see ../c3_config.hpp) on one CUDA stream: every dense projection goes through
// cuBLAS (BF16 weights, FP32 accumulate via cublasGemmEx; an FP32 path via cublasSgemv),
// every elementwise/recurrent piece through the existing sibling kernels (the Mamba-2
// conv/dt/ssm/gated-norm kernels, the attention decode kernel, the MoE squ-ReLU and
// routing kernels - included from their headers, see the inclusion rules below) plus the
// small kernels this file declares (RMSNorm, residual add, conversions, the KV append,
// the MoE combine, the argmax).  Zero ggml / llama.cpp code, no engine dependency: the
// only includes are the sibling reference headers, which own every tensor's layout.
//
// Precision: the trunk weights live on the card as BF16 (the checkpoint's own dtype; the
// BF16 trunk, the 6-layer BF16 KV cache and the FP32 Mamba-2 states are the plan's fixed
// VRAM residents), the Mamba-2 states are FP32, the KV cache is BF16, and every compute
// buffer is FP32.  cuBLAS multiplies BF16 x BF16 with CUBLAS_COMPUTE_32F, so the FP32
// accumulation differs from the CPU reference's serial order only where a parallel reduce
// does - CPU parity is by tolerance for the cuBLAS pieces, and the sibling kernels keep
// their own contracts.
//
// Stream rules (the point of this engine): every kernel launch, every memcpy and every
// cuBLAS call is bound to the cudaStream_t argument - the GEMV helpers rebind the handle's
// stream before each call, so a caller cannot forget the binding.  No default stream, no
// cudaDeviceSynchronize.  A decode step is not fully asynchronous: each MoE block reads
// its top-k ids back to the host to drive the expert cache, and the final argmax token
// comes back the same way - one cudaStreamSynchronize per MoE block plus one at the end,
// all on the caller's own stream.  A single-threaded caller drives one engine.
//
// The expert cache: the routed experts (23 x 128 = 2944, each the same size) live in a
// VRAM slot pool managed LRU-first over a pinned host RAM backing store
// (cudaHostAlloc + cudaMemcpyAsync on the caller's stream).  Experts are immutable, so an
// eviction is a relabel, never a write-back: the pinned store holds every expert's bytes
// and the pool is a read cache over it.  The bookkeeping (which expert sits in which VRAM
// slot, what is pinned, what the LRU order is) is the std-only C3GpuExpertLru below - the
// one piece of this file a CPU-only machine can run, which is what c3_gpu_lru_test.cpp
// checks.
//
// Inclusion rules: the CPU parts (config, sizes, the LRU cache) compile anywhere; the
// CUDA parts (the device weight structs, the GEMV helper, the kernels, the engine class)
// sit under __CUDACC__ and compile only where nvcc compiles - CPU code that includes this
// header sees none of them.  Exactly one translation unit compiles the definitions: the
// sibling kernel headers are included from c3_gpu_engine.cu under their own implementation
// macros (the same single-TU shape their own .cu files use), so that file is
// self-contained and libc3_gpu_engine.a needs only cudart and cublas.  Consequence: a
// binary links either this library or the three sibling c3_<name>_cuda libraries, never
// both - the kernel and host-function definitions would collide.
//
// Ownership: the trunk weights are borrowed device pointers (a loader ticket uploads
// them); every buffer the engine allocates is the engine's (device scratch, the slot
// state pools, the KV cache, the expert pool) and lives until destroy().  The pinned
// expert store is the engine's too, and the caller fills it byte by byte through
// pinned_expert_bytes(gid) before the first decode - a plain CPU memcpy, no CUDA call.
#pragma once

#include "../c3_config.hpp"             // BlockKind, DEFAULT_PATTERN, parse_c3_pattern
#include "../mamba2/c3_mamba2_ref.hpp"  // C3Mamba2Dims (the Mamba-2 tensor layout)
#include "../attn/c3_attn_ref.hpp"      // C3AttnDims, the KV plane layout, BF16 helpers
#include "../moe/c3_moe_ref.hpp"        // C3MoeDims (the MoE tensor layout)
#include "../quant/c3_q4g32.hpp"        // the .c3q row format and the Q4G32 expert byte sizes
#include "../quant/c3_kv_quant.hpp"     // C3KvDtype: the KV planes' storage dtype + byte rates
#include "../plan/c3_memory_plan.hpp"   // the prefill-chunk scratch model and the chunk asks
#include "c3_gpu_sampling.hpp"          // C3SampleParams (the shared sampling knobs; plain C++)

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <list>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__CUDACC__)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "c3_cpu_moe_pool.hpp"  // the CPU-miss MoE's worker pool (Part 1; Part 2 drives it)
#endif

namespace strata::cascade3::gpu {

// The lm_head's rows and the embed table's (the config's vocab_size; the sibling dims
// structs carry every other width this engine needs).
inline constexpr int kC3GpuVocab = 131072;

// The routed expert set's storage dtype.  BF16 keeps the checkpoint's bits and the cuBLAS
// expert GEMVs (the --model-dir serve).  Q4G32 keeps a .c3q pack's packed bytes verbatim in
// the pinned store and the VRAM pool and runs the warp-per-row quant GEMV instead of cuBLAS
// on the routed experts; the trunk stays BF16/FP32 either way (a pack that quantized the
// trunk dequantizes it on the host at load, so the card's trunk path never changes).
enum class C3GpuExpertDtype { BF16, Q4G32 };

// ---- config ----

// The runtime shape a C3GpuEngine is built for: the model's block order (one letter per
// pre-norm block, as ../c3_config.hpp parses it) plus the per-slot cache geometry.  The
// mixer widths are the fixed constants of C3Mamba2Dims / C3AttnDims / C3MoeDims and are
// not restated here.
struct C3GpuConfig {
    int n_slots = 1;                     // parallel slots; each holds its own Mamba-2 state and KV planes
    int kv_capacity = 131072;            // tokens per slot: the KV CEILING (the config's context_length,
                                         // or --ctx clamped to the plan's 512K acceptance ceiling)
    std::vector<BlockKind> block_kinds;  // one per block, in dispatch order
    C3GpuExpertDtype expert_dtype = C3GpuExpertDtype::BF16;  // the routed experts' storage (see the enum)
    C3KvDtype kv_dtype = C3KvDtype::BF16;  // the KV planes' storage: bf16 (exact), q8 or fp8
    bool elastic_kv = false;             // the KV tier ladder: init at the 16K tier, grow on demand
    // The serve's prefill chunk ask (the parsed --prefill-chunk / STRATA_C3_PREFILL_CHUNK):
    // init sizes the chunk scratch for exactly this many tokens, and the caller's pool
    // sizing subtracted the same bytes (plan::c3_serve_scratch_bytes), so the two agree.
    int prefill_chunk_tokens = plan::kC3PrefillChunkDefault;

    // The real Cascade-3-30B-A3B shape: one slot, full context, DEFAULT_PATTERN parsed.
    static C3GpuConfig cascade3_default();
};

// ---- expert ids and sizes ----

// The cache's global expert id: one per (MoE block, routed expert) pair, row-major over
// the blocks - gid = moe_idx * experts_per_block + expert_id.
inline int c3_gpu_expert_gid(int moe_idx, int expert_id, int experts_per_block) {
    return moe_idx * experts_per_block + expert_id;
}

// The gid's two halves back.
inline void c3_gpu_expert_split(int gid, int experts_per_block, int& moe_idx, int& expert_id) {
    moe_idx = gid / experts_per_block;
    expert_id = gid - moe_idx * experts_per_block;
}

// One routed expert's bytes: the up matrix [moe_intermediate x hidden] and the down
// matrix [hidden x moe_intermediate], both BF16 row-major, concatenated (up first), so
// one contiguous cudaMemcpyAsync moves the whole expert either way between the pinned
// store and a VRAM pool slot.
inline size_t c3_gpu_routed_expert_bytes(int hidden, int moe_intermediate) {
    return (size_t)2 * (size_t)hidden * (size_t)moe_intermediate * 2u;  // up + down, BF16
}

// One routed expert's Q4G32 bytes (the .c3q pack's storage): the up matrix
// [moe_intermediate x hidden] rows of quant::c3_q4g32_row_bytes(hidden), then the down matrix
// [hidden x moe_intermediate] rows of quant::c3_q4g32_row_bytes(moe_intermediate) - the same
// up-then-down order the BF16 layout uses, so the pinned store and the VRAM pool keep one
// contiguous expert per slot and only the stride changes.  The Cascade-3 shape is 5,612,544
// bytes an expert, ~3.56x under the BF16 slot.  0 when a width fails c3_q4g32_cols_ok.
inline size_t c3_gpu_routed_expert_bytes_q4g32(int hidden, int moe_intermediate) {
    return static_cast<size_t>(quant::c3_q4g32_expert_bytes(hidden, moe_intermediate));
}

// One routed expert's bytes in the given storage dtype - the pool slot's stride and the
// pinned store's per-expert stride.
inline size_t c3_gpu_routed_expert_bytes_of(C3GpuExpertDtype dtype, int hidden,
                                            int moe_intermediate) {
    return dtype == C3GpuExpertDtype::Q4G32
               ? c3_gpu_routed_expert_bytes_q4g32(hidden, moe_intermediate)
               : c3_gpu_routed_expert_bytes(hidden, moe_intermediate);
}

// The pinned backing store's size for a whole expert set (what cudaHostAlloc must hold).
inline size_t c3_gpu_pinned_expert_store_bytes(int total_experts, int hidden, int moe_intermediate,
                                               C3GpuExpertDtype dtype = C3GpuExpertDtype::BF16) {
    return (size_t)total_experts * c3_gpu_routed_expert_bytes_of(dtype, hidden, moe_intermediate);
}

// ---- the LRU bookkeeping of the VRAM expert slot pool ----

// One global expert id is either resident in one of `capacity` VRAM slots or lives only
// in the pinned host store.  The class tracks residency, recency and pinning; it never
// touches bytes (the engine moves them) and never allocates beyond its vectors.  A fresh
// miss prefers an empty unpinned slot (lowest index first) and only then evicts the
// least recently used unpinned resident; when every slot is pinned, the acquire fails
// and the caller must not proceed.  Recency: both lookup and acquire bump an expert to
// most-recently-used, so a hot expert survives evictions a FIFO would take.
class C3GpuExpertLru {
public:
    struct Acquired {
        int slot;   // the VRAM slot the expert's bytes live in (or -1 when nothing fit)
        bool hit;   // true when the expert was already resident (no copy is needed)
    };

    C3GpuExpertLru() = default;
    C3GpuExpertLru(int capacity, int total_experts) { reset(capacity, total_experts); }

    // Starts over: nothing resident, nothing pinned.
    void reset(int capacity, int total_experts) {
        capacity_ = capacity > 0 ? capacity : 0;
        total_experts_ = total_experts > 0 ? total_experts : 0;
        slot_to_gid_.assign((size_t)capacity_, -1);
        pinned_.assign((size_t)capacity_, 0);
        slot_lru_.assign((size_t)capacity_, lru_.end());
        gid_to_slot_.clear();
        lru_.clear();
    }

    int capacity() const { return capacity_; }
    int total_experts() const { return total_experts_; }
    int resident_count() const { return (int)gid_to_slot_.size(); }
    bool resident(int gid) const { return gid_to_slot_.count(gid) != 0; }
    int slot_of(int gid) const {
        const auto it = gid_to_slot_.find(gid);
        return it == gid_to_slot_.end() ? -1 : it->second;
    }
    bool slot_pinned(int slot) const {
        return slot >= 0 && slot < capacity_ && pinned_[(size_t)slot] != 0;
    }

    // Hit: the expert's slot, recency bumped.  Miss: -1, no state change.
    int lookup(int gid) {
        const auto it = gid_to_slot_.find(gid);
        if (it == gid_to_slot_.end()) return -1;
        bump(it->second);
        return it->second;
    }

    // Hit: the slot, hit=true (recency bumped).  Miss: the empty-unpinned-then-LRU
    // unpinned slot is taken over - the caller moves the expert's bytes into it - and
    // hit=false.  An out-of-range gid, or a cache with nothing to give (every slot
    // pinned and none free), returns {-1, false} and changes nothing.
    Acquired acquire(int gid) {
        if (gid < 0 || gid >= total_experts_) return {-1, false};
        const auto it = gid_to_slot_.find(gid);
        if (it != gid_to_slot_.end()) {
            bump(it->second);
            return {it->second, true};
        }
        int slot = -1;
        for (int s = 0; s < capacity_ && slot < 0; ++s)
            if (slot_to_gid_[(size_t)s] < 0 && pinned_[(size_t)s] == 0) slot = s;
        if (slot < 0) {
            for (const int vgid : lru_) {
                const int s = gid_to_slot_.at(vgid);
                if (pinned_[(size_t)s] == 0) {
                    slot = s;
                    break;
                }
            }
        }
        if (slot < 0) return {-1, false};
        if (slot_to_gid_[(size_t)slot] >= 0) {
            gid_to_slot_.erase(slot_to_gid_[(size_t)slot]);
            lru_.erase(slot_lru_[(size_t)slot]);
        }
        slot_to_gid_[(size_t)slot] = gid;
        gid_to_slot_[gid] = slot;
        lru_.push_back(gid);
        slot_lru_[(size_t)slot] = std::prev(lru_.end());
        return {slot, false};
    }

    // Pinning: a pinned slot is skipped by eviction (its expert may be in flight).  A
    // pinned empty slot is skipped by the empty-slot choice too - pinning reserves a
    // slot.  Pinning something not resident is a no-op; pinning every slot makes the
    // next miss fail until something unpins.
    void pin(int gid) {
        const auto it = gid_to_slot_.find(gid);
        if (it != gid_to_slot_.end()) pinned_[(size_t)it->second] = 1;
    }
    void unpin(int gid) {
        const auto it = gid_to_slot_.find(gid);
        if (it != gid_to_slot_.end()) pinned_[(size_t)it->second] = 0;
    }
    void pin_slot(int slot) {
        if (slot >= 0 && slot < capacity_) pinned_[(size_t)slot] = 1;
    }
    void unpin_slot(int slot) {
        if (slot >= 0 && slot < capacity_) pinned_[(size_t)slot] = 0;
    }

    void clear() { reset(capacity_, total_experts_); }

    // The resident gids, least recently used first (the test's view of the order).
    std::vector<int> lru_order() const { return std::vector<int>(lru_.begin(), lru_.end()); }

private:
    void bump(int slot) { lru_.splice(lru_.end(), lru_, slot_lru_[(size_t)slot]); }

    int capacity_ = 0;
    int total_experts_ = 0;
    std::vector<int> slot_to_gid_;                    // -1 = empty slot
    std::unordered_map<int, int> gid_to_slot_;        // gid -> slot
    std::list<int> lru_;                              // resident gids, front = least recently used
    std::vector<std::list<int>::iterator> slot_lru_;  // each slot's node in lru_
    std::vector<uint8_t> pinned_;                     // one flag per slot
};

// The routed-expert cache's counters - the serving side's per-request perf line.  Every
// acquire the engine makes (a decode step's top-k, an explicit preload) lands here: a hit
// found the expert resident, a miss streamed its bytes host -> device.  Plain integers,
// so the bridge hands the struct across the C++/CUDA boundary unchanged.
struct C3GpuPerfStats {
    uint64_t expert_hits = 0;    // acquires that found the expert resident (no copy)
    uint64_t expert_misses = 0;  // acquires that found the expert absent (CPU-miss mode runs some on the host)
    uint64_t h2d_bytes = 0;      // the bytes the GPU-path misses streamed host -> device
    uint64_t cpu_expert_runs = 0;  // the absent-expert acquires the CPU pool computed (no PCIe stream)
    uint64_t graph_launches = 0;   // the captured segments' cudaGraphLaunch calls (the graphs road)
};

// ---- the STRATA_CPU_EXPERTS policy (the decode-side CPU-miss MoE's activation) ----
//
// The env contract strata::core::parse_cpu_experts_env ships for the other engines,
// reimplemented here because the cascade3 tree links no core library: unset/''/auto/default
// is Auto, 0/off/false/no is Off, an integer N is Fixed, anything else is Auto.  The
// Cascade-3 worker cap is 16 (core's is 256); a Fixed count over it clamps.  Dormancy (the
// activation predicate below) keeps a dormant engine at today's decode path byte for byte:
// no worker threads, no pinned staging, no counters.
enum class C3CpuExpertsMode { Auto, Off, Fixed };

struct C3CpuExpertsEnv {
    C3CpuExpertsMode mode = C3CpuExpertsMode::Auto;
    int threads = 0;  // Fixed only; always > 0 (the cap is 16)
};

inline bool c3_cpu_experts_eq_icase(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) return false;
    while (*a && *b) {
        if (std::tolower((unsigned char)*a) != std::tolower((unsigned char)*b)) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

inline C3CpuExpertsEnv c3_parse_cpu_experts_env(const char* env) noexcept {
    C3CpuExpertsEnv cfg{};
    if (env == nullptr) return cfg;
    while (*env && std::isspace((unsigned char)*env)) ++env;
    if (*env == '\0' || c3_cpu_experts_eq_icase(env, "auto") ||
        c3_cpu_experts_eq_icase(env, "default"))
        return cfg;
    if (c3_cpu_experts_eq_icase(env, "0") || c3_cpu_experts_eq_icase(env, "off") ||
        c3_cpu_experts_eq_icase(env, "false") || c3_cpu_experts_eq_icase(env, "no")) {
        cfg.mode = C3CpuExpertsMode::Off;
        return cfg;
    }
    char* end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (end != env) {
        while (*end && std::isspace((unsigned char)*end)) ++end;
        if (*end == '\0') {
            if (val <= 0)
                cfg.mode = C3CpuExpertsMode::Off;
            else {
                cfg.mode = C3CpuExpertsMode::Fixed;
                cfg.threads = val > 16 ? 16 : (int)val;
            }
            return cfg;
        }
    }
    return cfg;  // garbage: Auto
}

// The Auto worker count when the CPU-miss MoE activates: min(cores, 8), with a 1 floor so
// an unknown hardware_concurrency() cannot silently leave the pool with no worker.
inline int c3_cpu_miss_default_threads() {
    const unsigned hw = std::thread::hardware_concurrency();
    const int n = hw > 0 ? (int)hw : 1;
    return n > 8 ? 8 : n;
}

// Zero-overhead dormancy: the decode-side CPU-miss MoE runs only when the card cannot hold
// every expert, the routed experts are Q4G32 (the pool's format), the env allows it and the
// VRAM pool is at least top-k deep (a shallower pool keeps the inline decode path).
inline bool c3_cpu_miss_active(const C3CpuExpertsEnv& env, int resident_slots, int total_experts,
                               C3GpuExpertDtype dtype, int pool_slots) {
    if (env.mode == C3CpuExpertsMode::Off) return false;
    if (dtype != C3GpuExpertDtype::Q4G32) return false;
    if (total_experts <= 0 || resident_slots >= total_experts) return false;
    return pool_slots >= C3MoeDims::kTopK;
}

// A non-resident expert runs on the CPU pool for its first three consecutive misses and
// promotes through the GPU H2D overlap path on the fourth - one-off misses never pay a
// 5.35 MiB PCIe copy, a shifted hot set still lands in VRAM.
inline constexpr int kC3CpuMissPromoteThreshold = 4;

// ---- the decode CUDA Graphs (STRATA_C3_CUDA_GRAPHS; see decode_step_impl_) ----
//
// The env's verdict, parsed once at init beside the CPU-experts policy: unset/''/garbage
// -> on (the default - the graphs are the decode loop's fast road), 0/off/false/no -> off
// (today's direct-launch road, byte for byte, for debugging and parity).
inline bool c3_graphs_env_enabled(const char* env) noexcept {
    if (env == nullptr) return true;
    while (*env && std::isspace((unsigned char)*env)) ++env;
    if (*env == '\0') return true;
    if (c3_cpu_experts_eq_icase(env, "0") || c3_cpu_experts_eq_icase(env, "off") ||
        c3_cpu_experts_eq_icase(env, "false") || c3_cpu_experts_eq_icase(env, "no"))
        return false;
    return true;  // "1"/"on"/garbage: on
}

// The decode step's four per-token scalars, one 16-byte device block the captured kernels
// read back: a graph bakes every kernel argument at capture, so anything that moves per
// token - the token's embed row, the KV position, the attention split count - reaches the
// kernels through memory the graph launch cannot change.  The engine copies the block
// host -> device with one cudaMemcpyAsync before the first segment launch; nothing else
// about a step changes between captures, so no graph is ever recaptured as kv_pos advances.
struct C3StepScalars {
    int tok_id;     // decode_step's token id (the embed gather's row)
    int pos;        // the token's KV position (the append kernels' row)
    int cache_pos;  // pos + 1 (the decode kernels attend to [0, cache_pos))
    int n_splits;   // the split branch's split count (0 on the small branch)
};

// The prefill-side hybrid's knob (STRATA_CPU_PREFILL_MAX_TOKENS): a cold group whose token
// count is at or under this threshold runs on the CPU pool instead of streaming 5.35 MiB
// over PCIe to execute a 1-3 token matmul; heavier cold groups keep the streaming path.
// Unset/empty -> 2 (the default), "0" -> 0 (the prefill path dormant, exact pre-hybrid
// parity), 1..8 -> the value; negative, over 8, or non-numeric -> 2.  The 8 ceiling keeps
// the staging bound (n_experts * T rows) sane - the knob is meant to catch 1-3 token
// experts, not to move the whole prefill onto the CPU.
inline constexpr int kC3CpuPrefillMaxTokensDefault = 2;
inline constexpr int kC3CpuPrefillMaxTokensCap = 8;

inline int c3_parse_cpu_prefill_max_env(const char* env) noexcept {
    if (env == nullptr) return kC3CpuPrefillMaxTokensDefault;
    while (*env && std::isspace((unsigned char)*env)) ++env;
    if (*env == '\0') return kC3CpuPrefillMaxTokensDefault;
    char* end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (end == env) return kC3CpuPrefillMaxTokensDefault;  // not a number
    while (*end && std::isspace((unsigned char)*end)) ++end;
    if (*end != '\0') return kC3CpuPrefillMaxTokensDefault;  // trailing garbage
    if (val < 0 || val > kC3CpuPrefillMaxTokensCap) return kC3CpuPrefillMaxTokensDefault;
    return (int)val;
}

// The parity block capture's arm: the --path-parity dump mode's per-block residual readout
// (the parity check's machinery, not part of the serving path).  CPU-visible on purpose:
// the c3_main side sizes and owns the buffers and arms it through the bridge.  The caller
// owns every buffer and keeps them valid until the armed call returns; the engine copies
// into them stream-ordered (the values are ready at the call's own syncs).  Points are the
// same 53 on both roads, same meaning per index: 0 = the embedding row (the trunk's
// input), 1 + b = the residual stream after block b's output (b = 0..51) - on the decode
// road the fused pre-norm materializes s_out(b) in d_x_ at block b+1's start, so the hook
// fires there (and in the tail for b = 51); on the prefill road after each block's
// residual add.  rows: [total_points][rows_per_point][d_model] floats, where total_points
// counts every armed call's points (decode: steps * 53, the caller bumps point_base by 53
// per step; prefill: 53, rows_per_point = the chunk's token count).  route_ids (prefill
// only, may be null): [23][rows_per_point][kTopK] ints, the routing top-k ids as read back
// per MoE block.  captured_points reports how far the last armed call filled (diagnostic).
struct C3BlockCapture {
    float* rows = nullptr;
    int* route_ids = nullptr;
    int point_base = 0;     // the first point index this call writes (decode: the step's)
    int rows_per_point = 1; // decode: 1; prefill: the chunk's token count
    int captured_points = 0;
};

#if defined(__CUDACC__)

// Error check: an erroring cuda call returns its code from the enclosing function.
#ifndef C3_GPU_CUDA_CHECK
#define C3_GPU_CUDA_CHECK(call)                                        \
    do {                                                               \
        const cudaError_t c3_gpu_check_rc_ = (call);                   \
        if (c3_gpu_check_rc_ != cudaSuccess) return c3_gpu_check_rc_;  \
    } while (0)
#endif

// A cuBLAS status as a cudaError_t: success stays success, everything else surfaces as
// cudaErrorUnknown (init's err string carries the status; the step has no string to
// carry it in).
inline cudaError_t c3_gpu_cublas_rc(cublasStatus_t st) {
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}

// ---- the resident trunk's device weights (borrowed pointers; shapes in the comments) ----

// One Mamba-2 block ('M').  The big matrices are BF16; the vectors the sibling kernels
// read are FP32 (the kernels take float*).  The rows of in_proj: z [0, kDInner), xBC
// [kDInner, kDInner + kXBC), dt [kDInner + kXBC, kInProjRows) - c3_mamba2_ref.hpp's
// layout, BF16.
struct C3GpuMambaDeviceBlock {
    const __nv_bfloat16* in_proj = nullptr;   // [kInProjRows x d_model]
    const float* conv_weight = nullptr;       // [kXBC x kDConv]
    const float* conv_bias = nullptr;         // [kXBC]
    const float* a_log = nullptr;             // [kDt]
    const float* dt_bias = nullptr;           // [kDt]
    const float* d_skip = nullptr;            // [kDt]
    const float* norm_weight = nullptr;       // [kDInner]
    const __nv_bfloat16* out_proj = nullptr;  // [d_model x kDInner]
};

// One attention block ('*'): NoPE GQA, no biases anywhere (c3_attn_ref.hpp's layout, BF16).
struct C3GpuAttnDeviceBlock {
    const __nv_bfloat16* wq = nullptr;  // [kQDim x d_model]
    const __nv_bfloat16* wk = nullptr;  // [kKVDim x d_model]
    const __nv_bfloat16* wv = nullptr;  // [kKVDim x d_model]
    const __nv_bfloat16* wo = nullptr;  // [d_model x kQDim]
};

// One MoE block ('E'): the router and the shared expert (the routed experts live in the
// expert cache, not here).  The gate is BF16; the selection bias stays FP32 (the routing
// kernel reads float*).
struct C3GpuMoeDeviceBlock {
    const __nv_bfloat16* gate = nullptr;             // [n_experts x d_model]
    const float* e_score_correction_bias = nullptr;  // [n_experts]; required
    const __nv_bfloat16* shared_up = nullptr;        // [shared_intermediate x d_model]
    const __nv_bfloat16* shared_down = nullptr;      // [d_model x shared_intermediate]
};

// The whole trunk's device weights, one slot per block kind in the parsed order.
struct C3GpuTrunkDeviceWeights {
    const __nv_bfloat16* embed = nullptr;          // [kC3GpuVocab x d_model]
    const float* block_norms = nullptr;            // [n_blocks x d_model], block-major
    const float* final_norm = nullptr;             // [d_model] (backbone.norm_f)
    const __nv_bfloat16* lm_head = nullptr;        // [kC3GpuVocab x d_model], untied
    const C3GpuMambaDeviceBlock* mamba = nullptr;  // [n_mamba]
    const C3GpuAttnDeviceBlock* attn = nullptr;    // [n_attention]
    const C3GpuMoeDeviceBlock* moe = nullptr;      // [n_moe]
};

// One argmax reduction's partial (the block's best value and its logit index).
struct C3GpuArgmaxPartial {
    float v;
    int i;
    int non_finite;  // the block's OR of !isfinite over its logits share (the F5 flag)
};

// The argmax reduction stops at this many blocks (the final kernel scans them in one
// block of the same size).
inline constexpr int kC3GpuMaxArgmaxBlocks = 512;

// ---- the on-card sampled decode (temperature / top-k / top-p; see decode_step_sample_gpu) ----
//
// The card samples with three small kernels over the lm_head row d_logits_ already holds
// after the GEMV, then copies back 4 bytes through d_argmax_out_ (the greedy readback's
// slot).  The candidate scratch is a fixed 1024 pairs; a distribution that sends more
// than that past the cutoff (or a nucleus the cutoff cannot see) answers the sentinel -1
// and the caller falls back to the exact host sampler (c3_gpu_sampling.hpp) with the same
// draw u.
inline constexpr int kC3SampleMaxCand = 1024;

// A token passes the candidate filter while (logits[i] - zmax) / T > this: e^-14 ≈
// 8.3e-7 of the max term.  The argmax always passes (its s is 0).
inline constexpr float kC3SampleLogitCutoff = -14.0f;

// The exp-sum kernel's grid (x 256 threads; 131072 / (128*256) = 4 elements per thread).
inline constexpr int kC3SampleBlocks = 128;

// One collected candidate: the unnormalized exp term and its token id.  The pick kernel
// sorts these by (p desc, id asc) - a total order, so the atomic collection order of the
// sum kernel cannot move the answer.
struct C3GpuSampleCand {
    float p;
    int id;
};

// One sampled step's scalars: the exact global sum of exp terms (double, like the host
// sampler's), how many tokens passed the cutoff, and the row max (the exp's anchor).
// One 16-byte allocation, so a step's reset is one memset.
struct C3GpuSampleState {
    double sum;
    int count;
    float zmax;
};

// The tail of a decode step, after the lm_head GEMV (file-internal; see decode_step and
// decode_step_sample_gpu for the public forms).
enum class C3DecodeTail { Argmax, LogitsHost, SampleGpu };

// ---- the chunked prefill's shape ----

// prefill_chunk's token ceiling: the largest chunk ask the engine accepts (the serve's
// --prefill-chunk validates 512 and 1024; this clamp is the engine's own guard).  The
// caller asks for its chunk size and the engine clamps it to this - the scratch is
// allocated once in init for exactly the ask's tokens, so a larger ask has nowhere to
// land.  The default ask (512) and the per-token scratch live in the plan header
// (plan::kC3PrefillChunkDefault, plan::kC3PrefillChunkScratchPerToken): one source for
// the engine's allocation and the pool sizing's subtraction.
inline constexpr int kC3GpuPrefillMaxTokens = plan::kC3PrefillChunkMax;

// The drift guards (the reviewer's ask): the default chunk's scratch estimate must stay
// the historical 240 MiB the pool sizing always subtracted, and the 1024 ask's estimate
// must be exactly the default plus the extra half-chunk's per-token scratch - so the plan
// the pool sizing assumes and the scratch the engine allocates move together or break
// the build.
static_assert(plan::c3_serve_scratch_bytes(plan::kC3PrefillChunkDefault) == (uint64_t)240 << 20,
              "the default chunk's scratch estimate must stay the historical 240 MiB");
static_assert(plan::c3_serve_scratch_bytes(kC3GpuPrefillMaxTokens) ==
                  ((uint64_t)240 << 20) +
                  (uint64_t)512 * plan::kC3PrefillChunkScratchPerToken,
              "the 1024 ask's scratch estimate must be the default plus the extra half-chunk");

// ---- the kernels this engine adds (definitions in c3_gpu_engine.cu) ----

__global__ void c3_gpu_f32_to_bf16_kernel(const float* src, __nv_bfloat16* dst, int n);
__global__ void c3_gpu_bf16_to_f32_kernel(const __nv_bfloat16* src, float* dst, int n);
__global__ void c3_gpu_residual_add_kernel(float* x, const float* m, int n);
__global__ void c3_gpu_sigmoid_kernel(const float* logits, float* scores, int n);
__global__ void c3_gpu_rmsnorm_kernel(const float* x, const float* w, float* out, int n, float eps);
// The decode path's fused pre-norm: the optional residual add (m, null on a block with
// nothing to add) and the BF16 mirror fold into the single kernel's pass, and the updated
// residual stream is written back to x in place (d_x_ must leave every block holding the
// pre-final-norm stream - debug_read_hidden's contract).
__global__ void c3_gpu_rmsnorm_dual_kernel(float* x, const float* m, const float* w,
                                           float* out_f32, __nv_bfloat16* out_bf16, int n,
                                           float eps);
// The expert activations' squ_relu pass with the BF16 mirror folded in (one launch where
// c3_moe_cuda_squ_relu + f32_to_bf16 ran two).
__global__ void c3_gpu_squ_relu_bf16_kernel(float* h, __nv_bfloat16* h_bf16, int n);
__global__ void c3_gpu_kv_append_bf16_kernel(__nv_bfloat16* cache, int slot, int layer, int pos,
                                             int capacity, const float* k, const float* v);

// The graphs road's twin: the KV position loads from the engine's device scalar block
// (C3StepScalars::pos) instead of a kernel argument a captured graph would freeze.
__global__ void c3_gpu_kv_append_bf16_dev_kernel(__nv_bfloat16* __restrict__ cache, int slot,
                                                 int layer, const int* __restrict__ pos,
                                                 int capacity, const float* __restrict__ k,
                                                 const float* __restrict__ v);
__global__ void c3_gpu_moe_combine_kernel(const float* obuf, const float* shared_out, const float* w,
                                          float* out, int d_model, int top_k);
__global__ void c3_gpu_argmax_partial_kernel(const float* logits, C3GpuArgmaxPartial* partials, int n);
__global__ void c3_gpu_argmax_final_kernel(const C3GpuArgmaxPartial* partials, int* out,
                                           int* nf_out, int n_partials);

// The greedy tail's launcher (the partial pass, then the final): *nf_out (nullable) takes
// the row's non-finite OR - the F5 flag the tail readback copies beside the token.
cudaError_t c3_gpu_launch_argmax(const float* logits, int n, C3GpuArgmaxPartial* partials,
                                 int n_blocks, int* out, int* nf_out, cudaStream_t stream);

// ---- the sampled decode's kernels (definitions in c3_gpu_engine.cu) ----

__global__ void c3_gpu_sample_max_final_kernel(const C3GpuArgmaxPartial* partials,
                                               C3GpuSampleState* state, int* nf_out,
                                               int n_partials);
__global__ void c3_gpu_sample_sum_kernel(const float* __restrict__ logits,
                                         C3GpuSampleState* __restrict__ state,
                                         C3GpuSampleCand* __restrict__ cand, float inv_t,
                                         int n);
__global__ void c3_gpu_sample_pick_kernel(C3GpuSampleState* __restrict__ state,
                                          C3GpuSampleCand* __restrict__ cand, float top_p,
                                          int top_k, float u, int* __restrict__ out);

// The three sampled-decode kernels in stream order (state memset -> max -> exp-sum +
// candidate collect -> sort + draw), on `logits`'s row of n floats.  The parity test
// drives this exact production entry on synthetic rows; decode_step_sample_gpu wraps it
// after the trunk.  `partials`/`n_blocks` are the argmax reduction's scratch (the greedy
// tail's own buffers), `u` the host draw, `p` the request's knobs; the token (or -1 =
// the exact host fallback must answer) lands in *out.
cudaError_t c3_gpu_run_sample_kernels(const float* logits, int n, const C3SampleParams& p, float u,
                                      C3GpuArgmaxPartial* partials, int n_blocks,
                                      C3GpuSampleState* state, C3GpuSampleCand* cand, int* out,
                                      int* nf_out, cudaStream_t stream);

// ---- the chunked prefill's kernels (definitions in c3_gpu_engine.cu) ----

// Every one keeps its sequential counterpart's math and order per token (see the
// definitions for what differs and why - only the GEMMs' FP32 reduce order and the SSM
// chunk kernel's y reduce are tolerance-level vs decode_step).
__global__ void c3_gpu_embed_gather_kernel(const __nv_bfloat16* __restrict__ embed,
                                           const int* __restrict__ tokens, float* __restrict__ x,
                                           int d_model, int n_tokens);
__global__ void c3_gpu_rmsnorm_batch_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                            float* __restrict__ out, int n, float eps);
__global__ void c3_gpu_conv_chunk_kernel(const float* __restrict__ conv_weight,
                                         const float* __restrict__ conv_bias,
                                         const float* __restrict__ ip, float* __restrict__ conv_out,
                                         float* __restrict__ conv_state, int n_tokens);
__global__ void c3_gpu_dt_decay_batch_kernel(const float* __restrict__ ip,
                                             const float* __restrict__ dt_bias,
                                             const float* __restrict__ a_log, float* __restrict__ dt_out,
                                             float* __restrict__ decay, int n_tokens);
__global__ void c3_gpu_ssm_chunk_kernel(const float* __restrict__ conv_out,
                                        const float* __restrict__ dt, const float* __restrict__ decay,
                                        const float* __restrict__ d_skip, float* __restrict__ y,
                                        float* __restrict__ ssm_state, int n_tokens);
__global__ void c3_gpu_gated_norm_batch_kernel(const float* __restrict__ ip,
                                               const float* __restrict__ norm_weight,
                                               float* __restrict__ y, float eps, int n_tokens);
__global__ void c3_gpu_kv_append_chunk_kernel(__nv_bfloat16* __restrict__ cache, int slot, int layer,
                                              int pos, int capacity, const float* __restrict__ k,
                                              const float* __restrict__ v, int n_tokens);
// The chunked prefill's attention launcher (the tile kernel's definitions live in the .cu:
// c3_gpu_attn_prefill_tiled_kernel<kQTile>, compiled for 4 and 8, kC3GpuAttnPrefillBr ships).
// One block per (KV head, Br-token query tile), 16 warps = the KV group's 16 Q heads - the
// .cu's comment has the shape and the traffic argument.  The parity test drives this entry
// directly on a synthetic cache, the way the sampled decode's parity test drives its entry.
cudaError_t c3_gpu_launch_attn_prefill(const __nv_bfloat16* cache, const float* q, float* out,
                                       int capacity, int pos, int slot, int layer, float scale,
                                       int n_tokens, cudaStream_t stream);
// The quantized twin (the parity test drives it the same way, over the split data/scale
// planes; kKvQ is picked from the dtype at the launch site, both instantiations live).
cudaError_t c3_gpu_launch_attn_prefill_q(const uint8_t* data, const uint16_t* scales,
                                         const float* q, float* out, int capacity, int pos,
                                         int slot, int layer, float scale, int n_tokens,
                                         C3KvDtype dtype, cudaStream_t stream);
// The quantized decode's launchers: the split-K entry at cache_pos > 256 (pass 1 writes the
// per-split online-softmax states, pass 2 - the bf16 reduce, the cache never enters it -
// merges them) and the small one-block-per-head walk below it.  The parity test drives them
// the way it drives the prefill entries.
cudaError_t c3_gpu_launch_kv_attn_decode_split_q(const uint8_t* data, const uint16_t* scales,
                                                 const float* q, float* partials, float* out,
                                                 int capacity, int cache_pos, int slot, int layer,
                                                 float scale, int n_splits, C3KvDtype dtype,
                                                 cudaStream_t stream);
cudaError_t c3_gpu_launch_kv_attn_decode_small_q(const uint8_t* data, const uint16_t* scales,
                                                 const float* q, float* out, int capacity,
                                                 int cache_pos, int slot, int layer, float scale,
                                                 C3KvDtype dtype, cudaStream_t stream);
// The quantized append launchers (the decode step's one token and the chunked prefill's
// block-per-row grid; the parity test drives both against the host quantizer's bytes).
cudaError_t c3_gpu_launch_kv_append_q(uint8_t* data, uint16_t* scales, int slot, int layer,
                                      int pos, int capacity, const float* k, const float* v,
                                      C3KvDtype dtype, cudaStream_t stream);
cudaError_t c3_gpu_launch_kv_append_chunk_q(uint8_t* data, uint16_t* scales, int slot, int layer,
                                            int pos, int capacity, const float* k, const float* v,
                                            int n_tokens, C3KvDtype dtype, cudaStream_t stream);
__global__ void c3_gpu_moe_gather_rows_kernel(const __nv_bfloat16* __restrict__ x,
                                              const int* __restrict__ perm,
                                              __nv_bfloat16* __restrict__ xg, int cols, int top_k,
                                              int n_rows);
__global__ void c3_gpu_moe_gather_rows_f32_kernel(const float* __restrict__ x,
                                                  const int* __restrict__ perm,
                                                  float* __restrict__ xg, int cols, int top_k,
                                                  int n_rows);
__global__ void c3_gpu_moe_combine_batch_kernel(const float* __restrict__ obuf,
                                                const float* __restrict__ shared_out,
                                                const float* __restrict__ w,
                                                const int* __restrict__ perm_inv,
                                                float* __restrict__ out, int d_model, int top_k,
                                                int n_tokens);

// ---- the stream-bound dense GEMV helper ----

// Every call rebinds the handle's stream first (the hard rule: no cuBLAS call without an
// explicit stream), then runs one GEMV: y[rows] = W[rows x cols] * x[cols], W row-major.
// The BF16 form multiplies BF16 x BF16 with FP32 accumulate and an FP32 y (cublasGemmEx);
// the FP32 form is the plain cublasSgemv (for an FP32-resident weight set).
struct C3GpuBlas {
    cublasHandle_t handle = nullptr;

    cublasStatus_t gemv_bf16(const __nv_bfloat16* w, const __nv_bfloat16* x, float* y, int rows,
                             int cols, cudaStream_t stream) const;
    cublasStatus_t gemv_f32(const float* w, const float* x, float* y, int rows, int cols,
                            cudaStream_t stream) const;

    // The chunked prefill's dense form: y[c x n] = W[c x rows] * X[c x cols] for n tokens
    // stacked row-major - the same row-major-W mapping gemv_bf16 uses with the token
    // count in place of the 1.  BF16 x BF16, FP32 accumulate, FP32 y (cublasGemmEx);
    // the stream rebinds first, like every call here.
    cublasStatus_t gemm_bf16(const __nv_bfloat16* w, const __nv_bfloat16* x, float* y, int rows,
                             int cols, int n_tokens, cudaStream_t stream) const;
};

// ---- the engine ----

// One decode step - or one chunk of prompt prefill - of the whole 52-block trunk for one
// slot, on the caller's stream.
//
//   decode_step(slot, token, &out_token, stream)
//   prefill_chunk(slot, tokens, n_tokens, &out_last_token, need_logits, stream)
//
// decode_step reads the token's embedding row, runs every block (pre-norm RMSNorm ->
// mixer -> residual add), then the final norm_f, the lm_head GEMV and a greedy argmax,
// and writes the argmax token id.  The slot's Mamba-2 states and KV planes advance;
// kv_pos(slot) grows by one per step.  reset_slot(slot, stream) zeroes a slot's states
// and rewinds its position (a fresh engine has every slot reset already).
//
// prefill_chunk is the same trunk over a chunk of tokens with the dense projections
// batched (gemm_bf16, the GEMVs' cublasGemmEx with the token count where the 1 was) and
// each MoE block's routed experts streamed once for the whole chunk: the chunk's routing
// ids come back in one readback, the host buckets the tokens by expert gid, and every
// expert runs all its tokens before the next expert's.  The recurrence kernels keep
// decode_step's per-token math and causal order, so the states and KV planes a chunk
// leaves are the ones n_tokens sequential steps would (to the GEMMs' FP32 reduce order).
// With need_logits the final norm / lm_head / argmax run on the chunk's last token only.
//
// The engine allocates everything in init (device scratch for one decode step and for
// prefill_chunk_max() prefill tokens, the state pools, the KV cache, the expert pool, the
// pinned expert store), so a step or a chunk allocates nothing.  The weights attach
// separately (attach_weights) and are the caller's to keep alive.
// reads the token's embedding row, runs every block (pre-norm RMSNorm -> mixer ->
// residual add), then the final norm_f and the lm_head GEMV, and either a greedy argmax
// (writes the argmax token id) or, on want_logits_host, the full logits row copied to the
// pinned host stage for the caller to sample (temperature / top_k / top_p / seed, on the
// host; see gpu/c3_gpu_sampling.hpp).  The slot's Mamba-2 states and KV planes advance;
// kv_pos(slot) grows by one per step.  reset_slot(slot, stream) zeroes a slot's states and
// rewinds its position (a fresh engine has every slot reset already).
//
// The engine allocates everything in init (device scratch, the state pools, the KV
// cache, the expert pool, the pinned expert store and the pinned logits stage), so a
// step allocates nothing.  The weights attach separately (attach_weights) and are the
// caller's to keep alive.
class C3GpuEngine {
public:
    C3GpuEngine() = default;
    ~C3GpuEngine() { destroy(); }
    C3GpuEngine(const C3GpuEngine&) = delete;
    C3GpuEngine& operator=(const C3GpuEngine&) = delete;

    // Allocates the buffers, zeroes the state pools on `setup_stream` (a fresh slot's
    // states are all zeros), creates the cuBLAS handle and sizes the expert cache.
    // resident_expert_slots is the VRAM pool's slot count (the memory plan's
    // resident_experts; 0 is legal and leaves only the pinned store - a step that needs
    // a routed expert then fails).  On failure the engine is left destroyed and err
    // (when given) carries a one-line note.
    cudaError_t init(const C3GpuConfig& cfg, int resident_expert_slots, cudaStream_t setup_stream,
                     std::string& err);

    // Frees everything the engine owns; safe to call twice, and the destructor calls it.
    void destroy();

    void attach_weights(const C3GpuTrunkDeviceWeights& w) { weights_ = w; }
    const C3GpuTrunkDeviceWeights& weights() const { return weights_; }

    const C3GpuConfig& config() const { return cfg_; }
    const C3GpuExpertLru& expert_cache() const { return lru_; }

    size_t expert_bytes() const { return expert_bytes_; }
    // One pool slot's up matrix in bytes; the down matrix starts here (BF16: mi*hidden*2,
    // Q4G32: the packed up rows).  init() sizes it from the config's expert_dtype.
    size_t expert_up_bytes() const { return expert_up_bytes_; }
    int expert_gid(int moe_idx, int expert_id) const {
        return c3_gpu_expert_gid(moe_idx, expert_id, kExpertsPerBlock());
    }

    // ---- test-only hooks (the OOM-fallback test's controls; no flag, no env var) ----

    // Arm the next alloc_dev_ calls to fail: call numbers are 1-based from the arming
    // call, and a set bit (1 << (n-1)) fails call n.  Each trigger performs a REAL
    // impossible cudaMalloc first, so the sticky last-error is planted exactly as a real
    // OOM leaves it, and records what it planted (the test checks both).  Disarm with
    // test_fail_alloc_disarm() (mask 0); the planted records clear on every arm.
    void test_fail_alloc_calls(unsigned mask) {
        test_fail_alloc_mask_ = mask;
        test_fail_alloc_call_ = 0;
        test_fail_planted_count_ = 0;
        test_fail_planted_rc_ = cudaSuccess;
        test_fail_planted_peek_ = cudaSuccess;
    }
    void test_fail_alloc_disarm() { test_fail_alloc_mask_ = 0; }
    // Arm the KV-growth prefix copy to fail once: the next ensure_kv_capacity_ copy walk
    // fails its first memcpy the same planted way, then disarms itself.
    void test_fail_prefix_copy() { test_fail_prefix_copy_ = true; }
    // Arm the overlap road's first post-start_async site (the first miss copy) to fail
    // once with a plain invalid-value error - the early return the CPU-miss join guard
    // must survive (the recovery tests' red).  Self-disarming; the context stays alive.
    void test_fail_miss_copy() { test_fail_miss_copy_ = true; }
    // Arm the host-snapshot restore's KV-copy walk to fail at its first plane copy -
    // the half-restored shape the all-or-nothing wrapper (F4) must recover from.  Self-
    // disarming; a real invalid copy call, so the last error is left as a real failure leaves
    // it (the context stays alive).
    void test_fail_restore_kv_copy() { test_fail_restore_kv_copy_ = true; }
    // Plants the F5 flag as a non-finite row leaves it (the flag's own test).
    void test_set_logits_nonfinite() {
        if (h_stage_ != nullptr) h_stage_[C3MoeDims::kTopK + 1] = 1;
    }
    // The device bytes of one place in the expert pool (the table's own test reads them back).
    const uint8_t* test_expert_slot(int slot) const {
        return d_expert_pool_ + (size_t)slot * expert_bytes_;
    }
    // The CPU-miss pool's join probe (the guard test): true when the workers are joined.
    bool test_cpu_miss_idle() const { return cpu_pool_.idle(); }
    // The overlap road's direct entry (the guard test calls it with its own routing
    // staged - no decode step, no trunk weights beyond the MoE shared buffers).
    cudaError_t test_run_expert_section(int slot, int moe_idx, cudaStream_t stream) {
        return run_expert_section_(slot, moe_idx, stream);
    }
    // The pinned [top_k] routing-ids stage (the gate's D2H copy lands here on a real
    // decode; the guard test writes the ids it wants directly) and the pinned [d_model]
    // x_norm row the CPU-miss workers read.
    int* test_routing_ids() { return h_stage_; }
    float* test_x_norm() { return h_x_norm_; }
    int test_planted_count() const { return test_fail_planted_count_; }
    cudaError_t test_planted_rc() const { return test_fail_planted_rc_; }
    cudaError_t test_planted_peek() const { return test_fail_planted_peek_; }

    // The pinned store's writable bytes for one expert - the caller fills them from the
    // checkpoint (a plain memcpy; no CUDA call).  Null when out of range or not inited.
    uint8_t* pinned_expert_bytes(int gid);
    const uint8_t* pinned_expert_bytes(int gid) const;

    // The pinned logits stage: the lm_head row of the token decode_step just ran, valid
    // after a call with want_logits_host (the sampled path reads and samples it on the
    // host).  kC3GpuVocab floats; null when not inited.
    const float* host_logits() const { return h_logits_; }

    // Optional warm-up: makes one expert resident (async H2D on `stream`, then the
    // stream is synchronized so the caller knows the bytes are in place).  A miss that
    // finds no slot returns cudaErrorInvalidValue.
    cudaError_t preload_expert_vram(int gid, cudaStream_t stream);

    // Empties the expert table after a step that failed.  A step gives a missing expert its
    // place in the pool before the copy is enqueued, so an error in between leaves a place that
    // is marked as this expert's and holds another one's bytes: the next step would take it for
    // a hit and compute with the wrong weights, without an error.  Waits for both streams first,
    // because a prefill fills empty places on the caller's stream.  The pool keeps its memory
    // and its size; the next steps copy again what they need.
    void reset_expert_cache(cudaStream_t stream);

    // Zeroes one slot's Mamba-2 states (conv + SSM) on `stream` and rewinds its KV
    // position.  The KV planes are not zeroed: attention reads only the written prefix.
    cudaError_t reset_slot(int slot, cudaStream_t stream);

    // The prompt-prefix checkpoint's state half (the caller keeps the tokens and the
    // position bookkeeping; the buffers are the caller's device allocations of exactly
    // n_mamba x kConvStatePerSlot and n_mamba x kSsmStatePerSlot floats - the plan's
    // MAMBA2_STATE_BYTES_PER_SLOT).  save copies the slot's pools into the buffers and
    // synchronizes `stream`; restore copies them back (the serving loop's next decode_step
    // on the same stream then sees the restored states) and the caller rewinds the slot's
    // KV position to the checkpoint boundary with set_kv_pos.  Never rewinds anything by
    // itself: restore overwrites the whole per-slot state, wholesale.
    cudaError_t save_slot_states(int slot, float* dst_conv, float* dst_ssm, cudaStream_t stream);
    cudaError_t restore_slot_states(int slot, const float* src_conv, const float* src_ssm,
                                    cudaStream_t stream);
    void set_kv_pos(int slot, int pos);

    // The host-RAM conversation snapshot's copy halves (c3_host_snap_cache.hpp's callers): the
    // same per-slot ranges save_slot_states/restore_slot_states move, with the host kinds -
    // D2H on save, H2D on restore, the stream synchronized before the call returns (the
    // caller's bytes are plain host memory, pinned or pageable).  The KV half moves only the
    // planes' written prefix [0, kv_pos), plane by plane, into/out of the caller's host buffer
    // in c3_host_snap_cache.hpp's chunk order (24 chunks of kv_pos x kHeadDim BF16 elements,
    // capacity-independent); the full capacity never moves and no device memory is allocated.
    cudaError_t save_slot_states_host(int slot, float* dst_conv_host, float* dst_ssm_host,
                                      cudaStream_t stream);
    cudaError_t restore_slot_states_host(int slot, const float* src_conv_host,
                                         const float* src_ssm_host, cudaStream_t stream);
    // The host-snapshot restore's all-or-nothing wrapper (F4): 0 = restored; -1 = failed
    // but back at the reset state (the caller's full prefill from 0 is safe); >0 = the
    // re-zero failed too with this CUDA error (the caller fails the request and marks
    // the slot dirty).  The underlying first error rides *first_err.  Sits beside the
    // plain two-step restore, which stays working for its other callers.
    int restore_host_snap_slot(int slot, const float* src_conv_host, const float* src_ssm_host,
                               const void* src_kv_host, int kv_pos, cudaStream_t stream,
                               cudaError_t* first_err, int src_pos = 0);
    cudaError_t save_slot_kv_prefix(int slot, void* dst_host, int kv_pos, cudaStream_t stream);
    // src_pos: how many tokens the host copy holds, when that is more than the kv_pos restored
    // from it (a parked conversation gives back a shorter boundary of itself); 0 = the same.
    cudaError_t restore_slot_kv_prefix(int slot, const void* src_host, int kv_pos,
                                       cudaStream_t stream, int src_pos = 0);

    // The one entry point a serving loop calls.  See the class comment.
    // When need_logits is false (prompt prefill tokens 0..N-2), skips final_norm, lm_head, argmax,
    // and the D2H sync, advancing Mamba-2 state and KV planes only.
    // When want_logits_host is true (a request samples: temperature > 0), need_logits is implied:
    // after the lm_head GEMV the full logits row (kC3GpuVocab floats) is copied to the pinned
    // host buffer host_logits() and the argmax is skipped - *out_token is 0 and the caller
    // samples on the host.  Greedy (want_logits_host false) keeps the on-card argmax path.
    cudaError_t decode_step(int slot, int token, int* out_token, cudaStream_t stream,
                            bool need_logits = true, bool want_logits_host = false);

    // One decode whose sampling runs on the card (the sampled path's fast form; see the
    // class comment): the trunk and the lm_head GEMV run exactly as decode_step's, then
    // the three sampled-decode kernels answer from d_logits_ and ONLY 4 bytes come back
    // (the greedy readback's slot).  `params` carries the request's temperature / top_p /
    // top_k, `u` the host draw (c3_gpu_draw01 off the request's splitmix64 stream - the
    // caller draws exactly once and reuses it on the fallback).  *out_token is the picked
    // id, or -1: the card's candidate set could not answer exactly (an overflow past
    // kC3SampleMaxCand, or a nucleus reaching past the candidate cutoff) and the row has
    // been staged into host_logits() - the caller must then sample exactly on the host
    // with the SAME u (c3_gpu_sample_token_u) and no second draw.  The KV position
    // advances on every path, like decode_step's.
    cudaError_t decode_step_sample_gpu(int slot, int token, const C3SampleParams& params, float u,
                                       int* out_token, cudaStream_t stream);

    // The chunked prefill: n_tokens tokens (1..prefill_chunk_max()) through the whole
    // trunk for one slot, in order, on the caller's stream - what n_tokens sequential
    // decode_step calls compute, with the dense projections batched as GEMMs and each
    // MoE block's routed experts streamed once for the whole chunk.  The slot's Mamba-2
    // states and KV planes advance by n_tokens.  With need_logits the final norm, the
    // lm_head GEMV and the argmax run on the chunk's LAST token only (and the last
    // token's pre-final-norm residual stream lands in d_x_, where the debug read and a
    // following decode_step find it); without it they are skipped entirely.  out_last_token
    // receives the argmax id when need_logits and must be null otherwise.
    //
    // With sample != nullptr the lm_head tail is implied: after the GEMV the sampled-decode
    // kernels answer from d_logits_ (decode_step_sample_gpu's tail, the 001081 road) and ONLY
    // 4 bytes come back.  *out_last_token is the picked id, or -1: the card's candidate set
    // could not answer exactly (an overflow past kC3SampleMaxCand, or a nucleus reaching past
    // the candidate cutoff) and the row has been staged into host_logits() - the caller must
    // then sample exactly on the host with the SAME u (c3_gpu_sample_token_u) and no second
    // draw.  `u` is the host draw (c3_gpu_draw01 off the request's splitmix64 stream - the
    // caller draws exactly once and reuses it on the fallback).  A sample->temperature <= 0 is
    // a caller bug (greedy rides need_logits).
    cudaError_t prefill_chunk(int slot, const int* tokens, int n_tokens, int* out_last_token,
                              bool need_logits, cudaStream_t stream,
                              const C3SampleParams* sample = nullptr, float u = 0.0f);

    // The --path-parity mode's chunked-prefill readout (the parity check's machinery, not
    // part of the serving path): the trunk pass is prefill_chunk's own road over the chunk
    // (need_logits false - the slot's states and KV advance exactly as its do), then the
    // decode-shaped lm_head tail runs on EVERY position - per position the residual row
    // moves into d_x_, the final norm / bf16 convert / lm_head GEMV run as prefill_chunk's
    // own tail lines do, and the full logits row (kC3GpuVocab floats) is copied D2H into
    // out_rows[j * kC3GpuVocab].  No argmax kernels: the caller reads the rows on the host
    // (c3_path_parity.hpp) and compares them against the decode path's.  out_rows must be a
    // pinned host buffer of n_tokens * kC3GpuVocab floats; one sync at the end makes them
    // all ready.  d_x_ leaves holding the last position's residual stream, prefill_chunk's
    // own contract.
    cudaError_t prefill_chunk_rows(int slot, const int* tokens, int n_tokens, float* out_rows,
                                   cudaStream_t stream);

    // Arms (cap != nullptr) or disarms (nullptr) the parity block capture: the armed
    // prefill_chunk / decode-step walks copy the 53 residual-stream points (and the
    // prefill MoE routing ids) into the caller's C3BlockCapture buffers, stream-ordered.
    // Serving never arms; a null check per block is the whole serving-path cost.  The
    // decode walk's capture requires the direct road (STRATA_C3_CUDA_GRAPHS=0): a copy
    // inside a captured segment would be illegal, so arm only graphs-off engines.
    void arm_block_capture(C3BlockCapture* cap) { blk_cap_ = cap; }

    // What init allocated (the plan check's numbers).
    size_t vram_bytes_allocated() const { return vram_bytes_; }
    size_t pinned_bytes_allocated() const { return pinned_bytes_; }
    int kv_pos(int slot) const {
        return slot >= 0 && slot < (int)kv_pos_.size() ? kv_pos_[(size_t)slot] : -1;
    }

    // The KV cache's active geometry: the storage dtype, the ALLOCATED tier in tokens (the
    // tier ladder's current rung; == the ceiling when elastic is off), the ceiling itself,
    // and the active bytes per token per slot (6,144 bf16, 3,120 q8/fp8).
    C3KvDtype kv_dtype() const { return cfg_.kv_dtype; }
    int kv_tier() const { return kv_tier_; }
    int kv_ceiling() const { return cfg_.kv_capacity; }
    size_t kv_bytes_per_token() const { return c3_kv_bytes_per_token(cfg_.kv_dtype); }

    // The expert pool's slot count (the LRU's capacity): what resident_count can grow to
    // as requests warm the cache.  The startup log's "pool = N slots x one expert's
    // bytes" is this, never the (0 at start) resident count beside it.
    int pool_slots() const { return lru_.capacity(); }

    // The largest token count prefill_chunk accepts (init's chunk-scratch sizing).
    int prefill_chunk_max() const { return max_chunk_; }

    // The last failed KV growth's one-line note (empty when none): the tier step, the ask
    // vs the measured free bytes, the pool release and the token count reached - what the
    // caller's error line carries in parens.  Cleared at every growth attempt.
    const std::string& last_growth_note() const { return growth_note_; }

    // Debug readbacks for the chunked-vs-sequential parity check only - not part of the
    // serving path.  Each copies on `stream` and synchronizes so the host bytes are ready.
    // debug_read_hidden: d_x_'s d_model floats - both entry points leave the last token's
    // pre-final-norm residual stream there.  debug_read_states: the slot's whole Mamba-2
    // conv state (n_mamba * kConvStatePerSlot floats) and SSM state (n_mamba *
    // kSsmStatePerSlot floats); either host pointer may be null to skip that half.
    cudaError_t debug_read_hidden(int slot, float* host, cudaStream_t stream);
    cudaError_t debug_read_states(int slot, float* conv_host, float* ssm_host, cudaStream_t stream);

    // The step counters (C3GpuPerfStats) and their reset: a serving request clears them
    // at its prefill and reads them at its DONE, so the perf line reports the one
    // request's cache behavior, not the run's cumulative.
    C3GpuPerfStats perf_stats() const { return perf_; }
    void reset_perf_stats() { perf_ = C3GpuPerfStats{}; }

    // The decode-side CPU-miss MoE's activation state (the startup log reads it): false
    // (dormant) means the decode path is exactly the pre-CPU-miss one.
    bool cpu_miss_active() const { return cpu_miss_active_; }
    int cpu_miss_threads() const { return cpu_miss_threads_; }

    // The F5 flag, read by the caller right after the step's sync: the tail's row carried a
    // non-finite logit (the CPU road's non_finite_logits shape).  Fresh per step: every tail
    // road leaves exactly one value here (the device flag's copy beside the token, the host
    // scan on the staged-row road, or an explicit clear when no logits ran; a prefill chunk
    // clears it on entry).
    bool last_logits_nonfinite() const {
        return h_stage_ != nullptr && h_stage_[C3MoeDims::kTopK + 1] != 0;
    }

    // The prefill-side hybrid's threshold (0 = the prefill path dormant); the startup log
    // reads it beside the decode cpu-miss state.
    int cpu_prefill_max_tokens() const { return cpu_prefill_max_tokens_; }

private:
    static int kExpertsPerBlock() { return C3MoeDims::kNExperts; }

    // The parity block capture's one D2H copy (blk_cap_ armed; the parity paths only).
    cudaError_t capture_block_rows_(int point, const float* dev_src, cudaStream_t stream);
    C3BlockCapture* blk_cap_ = nullptr;

    // One cudaMalloc tracked into vram_bytes_; a 0-byte request lands as nullptr.
    cudaError_t alloc_dev_(void** dst, size_t bytes);
    // The growth path's alloc: alloc_dev_ plus the sticky last-error consumed on failure
    // (the error is this call's own; every caller checks rc).  The growth's allocations
    // all run through this, so a failed attempt cannot poison the next healthy launch.
    cudaError_t alloc_dev_clean_(void** dst, size_t bytes);
    // The growth path's inverse: frees a tracked allocation (vram_bytes_ follows).
    void free_dev_(void** dst, size_t bytes);

    // The elastic tier ladder's gate: when the slot's kv_pos + need would pass the ALLOCATED
    // tier, grow it (the design's evict-free / swap-KV / re-pool sequence) on the caller's
    // stream; past the CEILING it is today's full-slot error.  Static engines (elastic off)
    // run tier == ceiling and the gate only ever errors.
    cudaError_t ensure_kv_capacity_(int slot, int need, cudaStream_t stream);
    // The growth's step 2: the written prefixes move plane-by-plane D2D on the caller's
    // stream (the test-only hook may fail the first memcpy instead, the planted way).
    // The caller takes the shared unwind/rebuild exit on any failure.
    cudaError_t run_copy_walk_(cudaStream_t stream, int old_tier, int new_tier,
                               __nv_bfloat16* new_bf16, uint8_t* new_data, uint16_t* new_scale);

    // decode_step and decode_step_sample_gpu's shared body: the whole trunk, then the
    // tail the mode names.  The public wrappers keep every existing signature and
    // behavior; the SampleGpu tail is the only new road.
    cudaError_t decode_step_impl_(int slot, int token, int* out_token, cudaStream_t stream,
                                  bool need_logits, C3DecodeTail tail, const C3SampleParams* params,
                                  float u);

    // ---- the decode CUDA Graphs' pieces (STRATA_C3_CUDA_GRAPHS) ----
    //
    // The trunk's static stretches between the MoE routing syncs capture per slot and
    // replay with one cudaGraphLaunch each.  enqueue_segment_ is the walker: today's
    // exact launch sequence for one segment, with the kernels' _dev twins reading
    // d_step_scalars_ when scal is non-null (a captured graph cannot take per-token
    // kernel arguments, but it cannot stop a kernel loading memory either).  The
    // launch_*_graph_ forms replay a captured exec, capturing the walker's enqueues on
    // first use; any failure falls back to the direct road for good (graphs_fail_).  The
    // tail graph set is slot-independent (global scratch only) so one set serves every
    // slot; the per-slot segment set bakes the slot's state pointers.
    cudaError_t enqueue_segment_(int slot, int seg, int pos, int token,
                                 const C3StepScalars* scal, cudaStream_t stream);
    cudaError_t enqueue_tail_(int tail_idx, cudaStream_t stream);
    cudaError_t run_expert_section_(int slot, int moe_idx, cudaStream_t stream);
    cudaError_t launch_segment_graph_(int slot, int seg, int variant, int pos, int token,
                                      cudaStream_t stream);
    cudaError_t launch_tail_graph_(int tail_idx, cudaStream_t stream);
    void invalidate_graphs_();
    void graphs_fail_(cudaError_t rc);

    // A slot's state slices - the pool is [slot][mamba_idx][...], the layout the sibling
    // kernels' conv/ssm state pointers expect (c3_mamba2_ref.hpp's per-slot layout).
    float* conv_state_(int slot, int mamba_idx) {
        return d_mamba_conv_ +
               ((size_t)slot * (size_t)n_mamba_ + (size_t)mamba_idx) *
                   (size_t)C3Mamba2Dims::kConvStatePerSlot;
    }
    float* ssm_state_(int slot, int mamba_idx) {
        return d_mamba_ssm_ +
               ((size_t)slot * (size_t)n_mamba_ + (size_t)mamba_idx) *
                   (size_t)C3Mamba2Dims::kSsmStatePerSlot;
    }

    C3GpuConfig cfg_;
    C3GpuTrunkDeviceWeights weights_;
    C3GpuBlas blas_;
    C3GpuExpertLru lru_;
    C3GpuPerfStats perf_;
    std::string growth_note_;  // the failed KV growth's note; the OOM error line's parens

    // The test-only hooks' state (public setters above; zero when no test is running).
    unsigned test_fail_alloc_mask_ = 0;
    unsigned test_fail_alloc_call_ = 0;
    bool test_fail_prefix_copy_ = false;
    bool test_fail_miss_copy_ = false;
    bool test_fail_restore_kv_copy_ = false;
    int test_fail_planted_count_ = 0;
    cudaError_t test_fail_planted_rc_ = cudaSuccess;
    cudaError_t test_fail_planted_peek_ = cudaSuccess;

    // The decode-side CPU-miss MoE (Part 2): dormant unless c3_cpu_miss_active says
    // otherwise at init; when active, each MoE block dispatches its 0..6 missed experts
    // into the pool while the GPU runs the hits, the shared expert and the promote-path
    // misses.  The pinned staging is tiny (one x_norm row + kTopK output rows) and
    // init-allocated only when active; miss_count_ is the promote threshold's counters.
    C3CpuMoePool cpu_pool_;
    float* h_x_norm_ = nullptr;       // pinned [d_model], the D2H piggyback's landing zone
    float* h_cpu_moe_out_ = nullptr;  // pinned [kTopK * d_model], the pool's per-slot outputs
    std::vector<uint16_t> miss_count_;  // [total_experts_], the promote threshold's consecutive-miss counters
    bool cpu_miss_active_ = false;
    int cpu_miss_threads_ = 0;

    // The prefill-side hybrid (the same pool, the chunked prefill's low-count cold
    // experts): dormant unless cpu_miss_active_ and the STRATA_CPU_PREFILL_MAX_TOKENS
    // threshold is > 0 at init.  cpu_prefill_rows_ is the staging's row bound
    // min(max_chunk * top_k, n_experts * threshold) - exact, since a layer has at most one
    // group per expert gid and a light group is at most threshold slots - so ~2.75 MB per
    // buffer at the defaults, init-allocated only when active, reused across layers.
    int cpu_prefill_max_tokens_ = 0;  // 0: the prefill path dormant
    int cpu_prefill_rows_ = 0;        // the staging's row bound (0 when dormant)
    float* h_cpu_prefill_xn_ = nullptr;   // pinned [rows * d_model], the staged x_norm rows
    float* h_cpu_prefill_out_ = nullptr;  // pinned [rows * d_model], the pool's per-slot outputs
    float* d_moe_xg_cpu_ = nullptr;       // device [rows * d_model], the light gather's dst
    int* d_moe_light_perm_ = nullptr;     // device [rows], the light slots' perm rows
    cudaEvent_t ev_cpu_xn_ = nullptr;     // the staged rows' D2H-completion event

    int n_blocks_ = 0;
    int n_mamba_ = 0;
    int n_attn_ = 0;
    int n_moe_ = 0;
    int total_experts_ = 0;
    int resident_slots_ = 0;
    int argmax_blocks_ = 0;
    size_t expert_bytes_ = 0;
    size_t expert_up_bytes_ = 0;
    size_t vram_bytes_ = 0;
    size_t pinned_bytes_ = 0;
    bool inited_ = false;
    std::vector<int> kv_pos_;

    // The step's scratch (one token), allocated in init.
    float* d_x_ = nullptr;                   // [d_model]  the residual stream
    float* d_x_norm_ = nullptr;              // [d_model]  the block's pre-norm output
    float* d_m_out_ = nullptr;               // [d_model]  the mixer's contribution
    float* d_moe_shared_ = nullptr;          // [d_model]  the shared expert's output
    __nv_bfloat16* d_x_bf16_ = nullptr;      // [d_model]  x_norm as BF16 (the GEMVs' input)
    __nv_bfloat16* d_vec_bf16_ = nullptr;    // [q_dim]    the Mamba y / Attn heads as BF16
    float* d_ip_ = nullptr;                  // [kC3Mamba2DeviceScratchFloats]
    float* d_attn_q_ = nullptr;              // [q_dim]
    float* d_attn_heads_ = nullptr;          // [q_dim]
    float* d_attn_k_ = nullptr;              // [kv_dim]
    float* d_attn_v_ = nullptr;              // [kv_dim]
    float* d_gate_logits_ = nullptr;         // [n_experts]
    float* d_gate_scores_ = nullptr;         // [n_experts]
    int* d_expert_ids_ = nullptr;            // [top_k]
    float* d_expert_weights_ = nullptr;      // [top_k]
    float* d_moe_obuf_ = nullptr;            // [top_k * d_model]
    float* d_moe_h_ = nullptr;               // [shared_intermediate]
    __nv_bfloat16* d_moe_h_bf16_ = nullptr;  // [shared_intermediate]
    float* d_logits_ = nullptr;              // [kC3GpuVocab]
    C3GpuArgmaxPartial* d_argmax_partials_ = nullptr;  // [argmax_blocks_]
    int* d_argmax_out_ = nullptr;            // [1]
    int* d_logits_nonfinite_ = nullptr;      // [1]: the tail's row non-finite flag (F5),
                                             // overwritten by the final kernels every step

    // The sampled decode's scratch (the on-card sampler, decode_step_sample_gpu): the
    // step's scalars (one 16-byte struct: sum / count / zmax - the reset is one memset)
    // and the candidate pairs that passed the cutoff.
    C3GpuSampleState* d_sample_state_ = nullptr;  // [1]
    C3GpuSampleCand* d_sample_cand_ = nullptr;    // [kC3SampleMaxCand]

    // The slot-indexed state pools.
    float* d_mamba_conv_ = nullptr;   // [n_slots * n_mamba * kConvStatePerSlot] floats
    float* d_mamba_ssm_ = nullptr;    // [n_slots * n_mamba * kSsmStatePerSlot] floats
    __nv_bfloat16* d_kv_ = nullptr;   // c3_attn_kv_plane_base's layout, BF16
    // The quantized KV's two device regions (the dtype != BF16 allocation; d_kv_ stays null):
    // data planes (one byte per element) and scale planes (one uint16 per token row), both
    // addressed with the c3_kvq_*_plane_base formula at the ACTIVE tier.
    uint8_t* d_kvq_data_ = nullptr;    // [n_slots * 24 * kv_tier_ * 128] bytes
    uint16_t* d_kvq_scale_ = nullptr;  // [n_slots * 24 * kv_tier_] uint16
    int kv_tier_ = 0;                  // the ALLOCATED tier (the ladder's rung; == ceiling when static)
    size_t kv_rate_ = 0;               // the active bytes per token per slot (from the dtype)

    // The expert cache: the VRAM pool and the pinned backing store, plus the pinned
    // readback stage (top_k ids, then the argmax token) and the sampled path's pinned
    // logits row.
    uint8_t* d_expert_pool_ = nullptr;   // [resident_slots_ * expert_bytes_]
    uint8_t* h_expert_store_ = nullptr;  // pinned [total_experts_ * expert_bytes_]
    int* h_stage_ = nullptr;             // pinned [top_k + 1]

    // The chunked prefill's scratch (max_chunk_ tokens), allocated in init.  The chunk
    // runs block-major, so one block kind's buffers are dead by the next block's turn;
    // every buffer here is per-chunk scratch, never the decode step's - with ONE decode
    // alias: d_moe_h_chunk_'s first top_k * kMoeIntermediate floats hold the batched
    // Q4G32 decode's resident hits' up/relu2 activations (a prefill and a decode never
    // share the stream, so the two uses never overlap; max_chunk_ >= 1 keeps the rows
    // the hits' up pass needs always available - zero extra VRAM).
    int max_chunk_ = 0;                                  // init's derived cap (<= 256)
    int* d_tok_chunk_ = nullptr;                         // [max_chunk_] the token ids
    float* d_x_chunk_ = nullptr;                         // [max_chunk_ * d_model] the residual stream
    float* d_x_norm_chunk_ = nullptr;                    // [max_chunk_ * d_model]
    __nv_bfloat16* d_x_bf16_chunk_ = nullptr;            // [max_chunk_ * d_model]
    float* d_ip_chunk_ = nullptr;                        // [max_chunk_ * kInProjRows]
    float* d_conv_out_chunk_ = nullptr;                  // [max_chunk_ * kXBC]
    float* d_dt_chunk_ = nullptr;                        // [max_chunk_ * kDt]
    float* d_decay_chunk_ = nullptr;                     // [max_chunk_ * kDt]
    float* d_y_chunk_ = nullptr;                         // [max_chunk_ * kDInner]
    __nv_bfloat16* d_vec_bf16_chunk_ = nullptr;          // [max_chunk_ * kQDim]
    float* d_m_out_chunk_ = nullptr;                     // [max_chunk_ * d_model]
    float* d_attn_q_chunk_ = nullptr;                    // [max_chunk_ * kQDim]
    float* d_attn_k_chunk_ = nullptr;                    // [max_chunk_ * kKVDim]
    float* d_attn_v_chunk_ = nullptr;                    // [max_chunk_ * kKVDim]
    float* d_attn_heads_chunk_ = nullptr;                // [max_chunk_ * kQDim]
    float* d_gate_logits_chunk_ = nullptr;               // [max_chunk_ * n_experts]
    float* d_gate_scores_chunk_ = nullptr;               // [max_chunk_ * n_experts]
    int* d_expert_ids_chunk_ = nullptr;                  // [max_chunk_ * top_k]
    float* d_expert_weights_chunk_ = nullptr;            // [max_chunk_ * top_k]
    float* d_moe_obuf_chunk_ = nullptr;                  // [max_chunk_ * top_k * d_model], perm-ordered
    float* d_moe_h_chunk_ = nullptr;                     // [max_chunk_ * top_k * kMoeIntermediate]
                                                         //   (decode alias: the batched Q4G32
                                                         //   hits' activation rows)
    __nv_bfloat16* d_moe_h_bf16_chunk_ = nullptr;        // [max_chunk_ * top_k * kMoeIntermediate]
    __nv_bfloat16* d_moe_xg_chunk_ = nullptr;            // [max_chunk_ * top_k * d_model], perm-ordered
    int* d_moe_perm_chunk_ = nullptr;                    // [max_chunk_ * top_k]
    int* d_moe_perm_inv_chunk_ = nullptr;                // [max_chunk_ * top_k]
    float* d_moe_shared_chunk_ = nullptr;                // [max_chunk_ * d_model]
    int* h_stage_chunk_ = nullptr;  // pinned [max_chunk_ * (1 + 3 * top_k)]: tokens, ids, perm, perm_inv
    float* h_logits_ = nullptr;          // pinned [kC3GpuVocab], the sampled path's readback

    // Double-buffered cold-expert prefill scratch (scan-resistant: prefill misses never evict
    // the resident expert pool) + reusable BF16 dequant buffer for Tensor Core Q4G32 GEMM.
    uint8_t* d_prefill_scratch_[2] = {nullptr, nullptr};
    __nv_bfloat16* d_moe_dequant_up_ = nullptr;    // [kMoeIntermediate * d_model]
    __nv_bfloat16* d_moe_dequant_down_ = nullptr;  // [d_model * kMoeIntermediate]
    cudaStream_t h2d_stream_ = nullptr;
    cudaEvent_t ev_copy_done_[2] = {nullptr, nullptr};
    cudaEvent_t ev_comp_done_[2] = {nullptr, nullptr};

    // ---- the decode CUDA Graphs' state (STRATA_C3_CUDA_GRAPHS) ----
    cudaGraphExec_t* seg_exec_ = nullptr;   // [n_slots * n_moe_ * 2], slot-major then segment
    uint8_t* seg_live_ = nullptr;           // same shape; 1 = the (segment, variant) is captured
    cudaGraphExec_t tail_exec_[4] = {};     // 0 no-logits, 1 argmax, 2 host logits, 3 sampled
    C3StepScalars* d_step_scalars_ = nullptr;  // device [1], the per-token scalars
    C3StepScalars* h_step_stage_ = nullptr;    // pinned twin [1], the H2D's source
    void* cublas_ws_ = nullptr;                // the pre-set cuBLAS workspace (capture may not alloc)
    size_t cublas_ws_bytes_ = 0;
    bool graphs_wanted_ = false;  // the env's verdict at init
    bool graphs_live_ = false;    // capture has never failed; flips off at the first failure
    std::vector<int> seg_first_block_;  // [n_moe_] each segment's first block
    std::vector<int> seg_moe_block_;    // [n_moe_] the MoE block whose pre-part closes it
    std::vector<int16_t> blk_m_idx_;    // [n_blocks_] per-block Mamba-2 index (M blocks)
    std::vector<int16_t> blk_a_idx_;    // [n_blocks_] per-block attention index (A blocks)
};

#endif  // __CUDACC__


inline C3GpuConfig C3GpuConfig::cascade3_default() {
    C3GpuConfig c;
    c.n_slots = 1;
    c.kv_capacity = 131072;  // the config's context_length
    std::vector<BlockSpec> blocks;
    int nm = 0, na = 0, ne = 0;
    std::string parse_err;
    (void)parse_c3_pattern(DEFAULT_PATTERN, blocks, nm, na, ne, parse_err);  // the default is valid
    c.block_kinds.reserve(blocks.size());
    for (const BlockSpec& b : blocks) c.block_kinds.push_back(b.kind);
    return c;
}

}  // namespace strata::cascade3::gpu
