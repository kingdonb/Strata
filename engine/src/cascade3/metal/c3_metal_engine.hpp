// engine/src/cascade3/metal/c3_metal_engine.hpp - Cascade-3's Apple Silicon decode engine:
// the .c3q pack served from where it lies on the SSD, one token through the whole trunk on
// the Metal kernels, and the serve protocol's step on top.
//
// ---- the memory model: the pack stays on the SSD ----
//
// A Cascade-3 pack is about 19.5 GiB (15.4 GiB of routed experts as Q4G32, about 4.1 GiB of
// trunk); a 24 GB Mac cannot hold that beside its own work.  It does not have to: a token
// reads the whole trunk but only 6 of each MoE block's 128 routed experts.  So nothing is
// copied.  The pack is mmap'd read-only (shared - see open()) and every tensor the GPU reads is a no-copy
// MTLBuffer over its pages (Apple Silicon's unified memory: the page cache IS the GPU's
// memory).  macOS's page cache is then the expert cache - a warm expert is resident, a cold
// one is read from the SSD when first used, and under memory pressure the system drops the
// coldest file-backed pages without swapping anything.
//
// Two measured facts shape the layout (Apple M2, the internal SSD):
//   - Metal makes a bound no-copy buffer resident AS A WHOLE on first use (a kernel that
//     read 2.7 MiB of a 1 GiB buffer pulled in all of it), so every routed expert is its own
//     buffer - only the experts a token routes to are ever touched;
//   - a cold expert (5.35 MiB, up + down) cost about 4.5 ms against 0.9 ms warm, and about
//     1.6 ms when a read-ahead hint (madvise WILLNEED) went out 20 ms earlier.
// The routing decision is therefore a host turn: the GPU computes the router's 128 dots, the
// host picks the top 6 (the reference's selection, exactly), sends the read-ahead hints,
// and binds those experts' buffers into the next command buffer, whose first dispatches
// are the shared expert - work that overlaps the SSD read.
//
// ---- the forward ----
//
// The CPU reference's order (runtime/c3_forward.hpp): per block the pre-norm RMSNorm, the
// block's mixer, the residual add; then the final norm, the lm_head and the sampler.  The
// residual add of block b is fused into block b + 1's norm (c3_rmsnorm_add).  Dense trunk
// matrices are read in the form the pack stores them - BF16, FP32 or Q4G32 - with FP32
// accumulation.  The KV cache is BF16 (the plan's 6144 B/token) unless asked otherwise.
//
// Plain C++ over c3_metal_bridge.hpp.  The Mamba-2 and attention geometry is the fixed
// Cascade-3 one the kernels are written for (d_inner 4096, d_state 128, head_dim 128);
// hidden_size, vocab_size, the pattern and the MoE widths come from the C3Config, so the
// engine test runs a small synthetic model through this same code.
#pragma once

#include "c3_metal_bridge.hpp"

#include "../c3_config.hpp"
#include "../c3_prefix_cache.hpp"
// The sampler pulls in runtime/c3_forward.hpp, which keeps three flags only its asserts read:
// a build with NDEBUG would warn about them here.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-but-set-variable"
#endif
#include "../gpu/c3_gpu_sampling.hpp"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#include "../quant/c3_q4g32.hpp"
#include "../serve/c3_serve_proto.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::cascade3::metal {

// ---- the model: what the kernels read ----

// A matrix in the form its source stores it: dtype is the pack's code (kC3Q4DtypeFP32,
// kC3Q4DtypeBF16 or kC3Q4DtypeQ4G32), `off` its first byte inside the buffer.
struct C3MetalMatrix {
    C3MetalBuffer buf;
    size_t off = 0;
    int rows = 0;
    int cols = 0;
    uint8_t dtype = 0;
};

// One routed expert: up [moe_intermediate x hidden] and down [hidden x moe_intermediate],
// both Q4G32, and the host span of their pages (the read-ahead hint's target).
struct C3MetalExpert {
    C3MetalMatrix up;
    C3MetalMatrix down;
    void* host = nullptr;  // page-aligned
    int fd = -1;            // the pack's descriptor and the span's offset in the file
    uint64_t file_off = 0;
    size_t host_bytes = 0;
};

struct C3MetalMambaBlock {
    C3MetalMatrix in_proj;   // [10304 x hidden]
    C3MetalMatrix out_proj;  // [hidden x 4096]
    C3MetalBuffer conv_w;    // [6144 x 4] FP32
    C3MetalBuffer conv_b;    // [6144] FP32
    C3MetalBuffer a_log;     // [64] FP32
    C3MetalBuffer dt_bias;   // [64] FP32
    C3MetalBuffer d_skip;    // [64] FP32
    C3MetalBuffer norm_w;    // [4096] FP32
};

struct C3MetalAttnBlock {
    C3MetalMatrix wq;  // [4096 x hidden]
    C3MetalMatrix wk;  // [256 x hidden]
    C3MetalMatrix wv;  // [256 x hidden]
    C3MetalMatrix wo;  // [hidden x 4096]
};

struct C3MetalMoeBlock {
    C3MetalMatrix gate;         // [n_experts x hidden]
    std::vector<float> bias;    // [n_experts] e_score_correction_bias (the host routes)
    C3MetalMatrix shared_up;    // [shared_intermediate x hidden]
    C3MetalMatrix shared_down;  // [hidden x shared_intermediate]
    std::vector<C3MetalExpert> experts;  // [n_experts]
};

struct C3MetalModel {
    C3Config cfg;
    // The embedding table stays on the host: one row decodes per token, on the CPU.
    const uint8_t* embed = nullptr;  // [vocab x hidden], embed_dtype's bytes
    uint8_t embed_dtype = 0;
    C3MetalBuffer block_norms;  // [n_blocks x hidden] FP32, block-major
    C3MetalBuffer final_norm;   // [hidden] FP32
    C3MetalMatrix lm_head;      // [vocab x hidden]
    std::vector<C3MetalMambaBlock> mamba;
    std::vector<C3MetalAttnBlock> attn;
    std::vector<C3MetalMoeBlock> moe;
};

// ---- the pack, mmap'd ----

class C3MetalPack {
public:
    C3MetalPack() = default;
    ~C3MetalPack();
    C3MetalPack(const C3MetalPack&) = delete;
    C3MetalPack& operator=(const C3MetalPack&) = delete;

    // Maps the file read-only and strictly parses its header and table (quant/c3_q4g32.hpp's
    // parser, every entry bounded against the file).  No weight byte is read.
    bool open(const std::string& path, std::string& err);
    void close();

    // Builds the model over the mapping for `cfg`: every matrix a no-copy buffer over its
    // pages, the small FP32 vectors copied (a few hundred KB).  Shapes are checked per
    // tensor; a missing or misshapen tensor fails with its name.  The pack (and `ctx`) must
    // outlive the model.
    bool build_model(C3MetalContext& ctx, const C3Config& cfg, C3MetalModel& model, std::string& err);

    uint64_t file_bytes() const { return size_; }
    size_t n_tensors() const { return entries_.size(); }
    uint64_t expert_bytes() const { return expert_bytes_; }  // the routed experts' bytes, after build_model
    uint64_t trunk_bytes() const { return trunk_bytes_; }    // every other wrapped matrix
    // How many of the routed experts' bytes are in RAM right now (mincore over their spans).
    uint64_t expert_bytes_resident(const C3MetalModel& model) const;

private:
    const quant::C3Q4PackEntry* find(const std::string& name, std::string& err) const;
    bool matrix(C3MetalContext& ctx, const std::string& name, int rows, int cols, C3MetalMatrix& out,
                std::string& err, void** host = nullptr, size_t* host_bytes = nullptr);
    bool f32_values(const std::string& name, size_t numel, std::vector<float>& out, std::string& err) const;
    bool f32_buffer(C3MetalContext& ctx, const std::string& name, size_t numel, C3MetalBuffer& out, std::string& err) const;

    int fd_ = -1;
    uint8_t* map_ = nullptr;
    uint64_t size_ = 0;
    uint64_t expert_bytes_ = 0;
    uint64_t trunk_bytes_ = 0;
    std::vector<quant::C3Q4PackEntry> entries_;
    std::unordered_map<std::string, size_t> by_name_;
};

// ---- the engine ----

struct C3MetalEngineOptions {
    int n_slots = 1;
    int kv_capacity = 4096;                // tokens per slot the KV planes hold
    uint32_t kv_dtype = kC3MetalKvBF16;    // kC3MetalKvBF16 (the plan's rate) or kC3MetalKvF32
    bool prefetch = true;                  // madvise(WILLNEED) the routed experts at the routing turn
    bool count_cold = false;               // mincore the routed experts before use (the perf counters)
    // A decode step whose attention reads more cached tokens than this runs it in segments
    // of this many (c3_attn_decode_seg / _merge; 0: always one pass).  Measured on the real
    // pack at a 5,767-token context (Apple M2, 72 decode tokens): GPU time a token 164 ms one
    // pass, 133 ms in segments of 256, 134 ms in segments of 64.  The chunked prefill keeps
    // the one-pass sum per token, so past this many tokens a decode step and a prefill of
    // the same token agree within rounding (about 1e-6 on the attention's output), not bitwise.
    int attn_segment = 256;
    bool profile = false;                  // prefill_chunk ends a command buffer per phase and times it (C3MetalPerf::phase_seconds)
    // The most tokens prefill_chunk takes in one pass (0: no chunked prefill).  Large on
    // purpose: a big chunk reads nearly every routed expert once whatever its size, so the
    // pack's 15.5 GiB of experts are paid per chunk, not per token (measured on the real
    // pack: 64-token chunks 4.8 tok/s, 256 12.6, 1024 24.5 before the read-ahead and the
    // tiled GEMMs, 58.7 after).  The chunk's rows take about 300 MB at 1024.
    int prefill_chunk = 1024;
};

struct C3MetalPerf {
    uint64_t tokens = 0;
    uint64_t command_buffers = 0;
    uint64_t expert_uses = 0;   // routed-expert bindings (6 per MoE block per token)
    uint64_t expert_cold = 0;   // of those, not fully resident before use (count_cold only)
    double gpu_seconds = 0.0;   // the command buffers' GPUEndTime - GPUStartTime, summed
    double wall_seconds = 0.0;  // decode_step, wall
    // With C3MetalEngineOptions::profile, the chunked prefill's GPU seconds by phase.
    enum Phase { kNorm, kMambaProj, kMambaToken, kAttnProj, kAttnToken, kMoeGate, kMoeShared, kMoeExperts, kMoeCombine, kPhases };
    double phase_seconds[kPhases] = {};
};

class C3MetalEngine {
public:
    // The engine borrows ctx, kernels and model for its lifetime.  Allocates the per-slot
    // states (conv + SSM, zero), the KV planes and the scratch.
    bool init(C3MetalContext& ctx, const C3MetalKernels& kernels, const C3MetalModel& model,
              const C3MetalEngineOptions& opts, std::string& err);

    int n_slots() const { return opts_.n_slots; }
    int kv_capacity() const { return opts_.kv_capacity; }
    int kv_pos(int slot) const { return kv_pos_[static_cast<size_t>(slot)]; }
    void set_kv_pos(int slot, int pos) { kv_pos_[static_cast<size_t>(slot)] = pos; }
    // Zeroes the slot's Mamba-2 states and rewinds its KV position.
    void reset_slot(int slot);

    // One token through the trunk for one slot; the slot's states and KV advance.  With
    // need_logits the final norm, the lm_head and the greedy argmax run: logits() holds the
    // row and *argmax_out (when given) the first index of its largest value.  Without, they
    // are skipped (a prefill token whose logits nobody reads).
    bool decode_step(int slot, int token, bool need_logits, int* argmax_out, std::string& err);
    const float* logits() const { return logits_.as<float>(); }

    // The chunked prefill: n tokens (1 <= n <= prefill_chunk_capacity()) through the trunk in
    // one pass per matrix - every projection reads its weights once for the chunk
    // (c3_dense_gemm / c3_q4g32_gemm), a routed expert once for all the chunk's tokens that
    // picked it - while the per-token kernels (the norms, the Mamba-2 recurrence, the KV
    // append and the attention) run in token order.  No logits: the slot's states and KV
    // advance exactly as n decode_step(need_logits = false) calls would, bit for bit (the
    // GEMMs repeat the GEMVs' sums term for term; the engine test holds it to that).
    int prefill_chunk_capacity() const { return opts_.prefill_chunk; }
    bool prefill_chunk(int slot, const int* tokens, int n, std::string& err);

    // The slot's whole Mamba-2 state, host side: n_mamba x 18432 conv floats and n_mamba x
    // 524288 SSM floats (unified memory - a plain copy, no device round trip).
    size_t conv_floats_per_slot() const;
    size_t ssm_floats_per_slot() const;
    void save_slot_states(int slot, float* conv_dst, float* ssm_dst) const;
    void restore_slot_states(int slot, const float* conv_src, const float* ssm_src);

    // Debug: called with (block index, the residual stream after that block's residual add).
    // Setting it ends a command buffer at every block - slow, for parity checks only - and
    // makes every step compute the final norm.
    void set_capture(std::function<void(int, const float*)> capture) { capture_ = std::move(capture); }

    // Debug: called at every routing turn with (MoE block index, the routed expert ids, their
    // count) - a routing trace for cache studies.  Costs nothing when unset.
    void set_route_trace(std::function<void(int, const int*, int)> trace) { route_trace_ = std::move(trace); }

    const C3MetalPerf& perf() const { return perf_; }
    void reset_perf() { perf_ = C3MetalPerf(); }
    uint64_t state_bytes() const { return state_bytes_; }
    uint64_t kv_bytes() const { return kv_bytes_; }

private:
    C3MetalDispatch gemv(const C3MetalMatrix& m, const C3MetalArg& x, const C3MetalArg& y, bool squ_relu) const;
    C3MetalDispatch gemm(const C3MetalMatrix& m, const C3MetalArg& x, const C3MetalArg& y, const C3MetalArg& idx,
                         int n, int x_stride, int y_stride, bool squ_relu) const;
    void embed_row(int token, float* h) const;
    bool flush(std::vector<C3MetalDispatch>& seg, std::string& err);
    void embed_row(int token);

    C3MetalContext* ctx_ = nullptr;
    const C3MetalKernels* k_ = nullptr;
    const C3MetalModel* m_ = nullptr;
    C3MetalEngineOptions opts_;
    std::vector<int> kv_pos_;
    std::function<void(int, const float*)> capture_;
    std::function<void(int, const int*, int)> route_trace_;
    C3MetalPerf perf_;
    uint64_t state_bytes_ = 0;
    uint64_t kv_bytes_ = 0;

    // per-slot state
    C3MetalBuffer conv_state_;  // [slots][n_mamba][18432]
    C3MetalBuffer ssm_state_;   // [slots][n_mamba][524288]
    C3MetalBuffer kv_;          // c3_attn_kv_plane_base's layout, kv_dtype elements
    // scratch (one token at a time)
    C3MetalBuffer h_, xn_, delta_, ip_, conv_out_, dt_, decay_, y_, q_, kq_, vq_, heads_;
    C3MetalBuffer attn_pacc_, attn_pml_;  // the segmented attention's partials
    C3MetalBuffer scores_, smid_, sout_, mid_, routed_, wbuf_, logits_, part_val_, part_idx_, out_idx_;
    // the chunked prefill's rows, one per token of a chunk (c_ident_: the pairs (t, t); c_pairs_:
    // one MoE block's (x row, y row) lists, rewritten at every routing turn)
    C3MetalBuffer c_h_, c_xn_, c_delta_, c_ip_, c_y_, c_q_, c_kq_, c_vq_, c_heads_;
    C3MetalBuffer c_scores_, c_smid_, c_sout_, c_mid_, c_routed_, c_w_, c_ident_, c_pairs_;
    std::vector<int> c_ids_;
    std::vector<std::vector<uint32_t>> c_by_expert_;
    std::vector<int> ids_;
    std::vector<float> ws_;
    std::vector<char> mincore_;
};

// The host's routing, from the router's raw dots: c3_moe_route's steps 1-3 (the sigmoid
// scores, top_k by the biased score with ties to the lower id, the unbiased scores
// normalized and scaled).  Returns top_k, or 0 when a NaN empties a pass.
int c3_metal_route_from_dots(const float* dots, const float* bias, int n_experts, int top_k, float routed_scale,
                             int* out_expert, float* out_weight);

// ---- the serve protocol's step ----
//
// The CPU engine's request shape (c3_main.cpp's CpuEngine::step) over the Metal engine: the
// first call of a request picks the next slot round-robin, reuses the longest checkpointed
// strict prefix of the prompt (the per-slot ring of c3_prefix_cache.hpp, the Mamba-2 states
// copied host side) or resets the slot, prefills the rest and samples; every later call
// feeds the last generated token.  Greedy takes the kernels' argmax; temperature > 0 runs
// the shared host sampler over the logits where they lie.
// A prefill saves a checkpoint every this many prompt tokens (the last few the ring holds),
// besides the one at the prompt's end.
inline constexpr size_t kC3MetalCheckpointGrid = 1024;

class C3MetalServe {
public:
    C3MetalServe(C3MetalEngine& engine, const C3Config& cfg);

    bool step(const serve::C3GenRequest& req, const std::vector<int>& generated,
              std::vector<int>& next_ids, std::string& err);
    void set_prefill_hooks(std::function<bool()> stop,
                           std::function<void(size_t done, size_t total, double ms, double tok_s)> progress) {
        prefill_stop_ = std::move(stop);
        prefill_progress_ = std::move(progress);
    }
    // The last request's prefix-cache outcome: tokens reused out of the prompt's length.
    size_t last_reuse() const { return last_reuse_; }

private:
    struct CkptPool {
        std::vector<std::vector<float>> conv, ssm;
        std::vector<size_t> free_pairs;
    };
    size_t take_pair_();
    void save_checkpoint_(const std::vector<int>& tokens);
    bool run_token_(int token, bool need_logits, std::string& err);
    int sample_(const serve::C3GenRequest& req);

    C3MetalEngine& engine_;
    C3Config cfg_;
    int cur_slot_ = 0;
    uint64_t requests_ = 0;
    uint64_t rng_ = 0;
    int argmax_ = 0;
    size_t last_reuse_ = 0;
    std::vector<C3PrefixRing> rings_;
    std::vector<CkptPool> pools_;
    std::vector<float> prob_;
    std::vector<int> order_;
    std::function<bool()> prefill_stop_;
    std::function<void(size_t, size_t, double, double)> prefill_progress_;
};

}  // namespace strata::cascade3::metal
