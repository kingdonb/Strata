// engine/src/cascade3/metal/c3_metal_engine.cpp - see c3_metal_engine.hpp.
#include "c3_metal_engine.hpp"

#include "../attn/c3_attn_ref.hpp"
#include "../mamba2/c3_mamba2_ref.hpp"
#include "../moe/c3_moe_ref.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <limits>
#include <thread>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace strata::cascade3::metal {

namespace {

using MD = C3Mamba2Dims;
using AD = C3AttnDims;

// How many MoE blocks the chunked prefill's reader may run ahead of the GPU (688 MiB each
// in the real pack): far enough to hide the SSD, near enough that the pages are still
// resident when their block comes.
constexpr int kReadAheadBlocks = 3;
// One reader: measured on the real pack (Apple M2, 1024-token chunks), 1 reader gave 58.7
// tok/s, 4 gave 49.8 and 8 gave 47.1 - the extra threads take CPU from the encoder.
constexpr int kReadAheadThreads = 1;

// The read-ahead hint for one routed expert: the file's own advisory read of the expert's
// span (F_RDADVISE), which starts the SSD on it while the GPU runs the shared expert.
// Measured against madvise(MADV_WILLNEED) on the mapping (real pack, Apple M2, 92 decode
// tokens with 34-37 of 138 experts cold, two runs each): 258 and 259 ms a token against 282
// and 296.
void hint_expert(const C3MetalExpert& ex) {
    if (ex.host == nullptr) return;
    if (ex.fd >= 0) {
        struct radvisory ra;
        ra.ra_offset = static_cast<off_t>(ex.file_off);
        ra.ra_count = static_cast<int>(ex.host_bytes);
        if (fcntl(ex.fd, F_RDADVISE, &ra) == 0) return;
    }
    madvise(ex.host, ex.host_bytes, MADV_WILLNEED);
}

double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

float le_f32(const uint8_t* p) {
    float v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

float le_bf16(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, sizeof h);
    return c3_bf16_to_f32(h);
}

std::string block_name(int block, const char* leaf) { return "backbone.layers." + std::to_string(block) + leaf; }

}  // namespace

// ---- the pack ----

C3MetalPack::~C3MetalPack() { close(); }

void C3MetalPack::close() {
    if (map_ != nullptr) munmap(map_, static_cast<size_t>(size_));
    if (fd_ >= 0) ::close(fd_);
    map_ = nullptr;
    fd_ = -1;
    size_ = 0;
    entries_.clear();
    by_name_.clear();
}

bool C3MetalPack::open(const std::string& path, std::string& err) {
    close();
    err.clear();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        err = "cannot open the pack";
        return false;
    }
    struct stat st;
    if (fstat(fd_, &st) != 0 || st.st_size <= 0) {
        err = "cannot size the pack (empty or unreadable)";
        close();
        return false;
    }
    size_ = static_cast<uint64_t>(st.st_size);
    if (size_ < quant::kC3Q4HeaderBytes + quant::kC3Q4EntryBytes) {
        err = std::to_string(size_) + " bytes: smaller than a header and one entry";
        close();
        return false;
    }
    // Read-only and SHARED.  The mapping must not be private.  Measured back to back on the
    // real 19.5 GiB pack (Apple M2, 24 GB): private, the process grew by gigabytes of dirty
    // "mapped file" pages as the GPU read the weights (7 GB after 30 tokens) - memory the
    // system can only compress or swap, and it did; shared, the footprint stayed at 0.10 GiB
    // and the pages stayed the page cache's, clean, the system free to drop any of them.
    void* m = mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) {
        err = "cannot map the pack";
        map_ = nullptr;
        close();
        return false;
    }
    map_ = static_cast<uint8_t*>(m);
    quant::C3Q4PackHeader h;
    if (!quant::c3_q4g32_pack_header_parse(map_, static_cast<size_t>(size_), h, err)) {
        close();
        return false;
    }
    const uint64_t table_end = quant::kC3Q4HeaderBytes + static_cast<uint64_t>(h.n_tensors) * quant::kC3Q4EntryBytes;
    if (table_end > size_) {
        err = "the table of " + std::to_string(h.n_tensors) + " tensors does not fit in " + std::to_string(size_) +
              " bytes";
        close();
        return false;
    }
    entries_.reserve(h.n_tensors);
    for (uint32_t i = 0; i < h.n_tensors; ++i) {
        quant::C3Q4PackEntry e;
        std::string perr;
        if (!quant::c3_q4g32_pack_entry_parse(map_, static_cast<size_t>(table_end), i, e, perr)) {
            err = "tensor entry " + std::to_string(i) + ": " + perr;
            close();
            return false;
        }
        if (e.data_offset < table_end || e.data_offset > size_ || e.data_bytes > size_ - e.data_offset) {
            err = "tensor '" + e.name + "': its " + std::to_string(e.data_bytes) + " bytes at " +
                  std::to_string(e.data_offset) + " do not fit in the file";
            close();
            return false;
        }
        if (!by_name_.emplace(e.name, entries_.size()).second) {
            err = "tensor '" + e.name + "' appears twice in the table";
            close();
            return false;
        }
        entries_.push_back(std::move(e));
    }
    return true;
}

const quant::C3Q4PackEntry* C3MetalPack::find(const std::string& name, std::string& err) const {
    const auto it = by_name_.find(name);
    if (it == by_name_.end()) {
        err = "'" + name + "': no tensor in the pack";
        return nullptr;
    }
    return &entries_[it->second];
}

// A matrix as stored, wrapped without a copy.  A 2-D entry must be [rows x cols]; an exact
// entry is flat FP32 (rows = the element count, cols = 1) and matches when the counts agree.
bool C3MetalPack::matrix(C3MetalContext& ctx, const std::string& name, int rows, int cols, C3MetalMatrix& out,
                         std::string& err, void** host, size_t* host_bytes) {
    const quant::C3Q4PackEntry* e = find(name, err);
    if (e == nullptr) return false;
    const uint64_t numel = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    const bool flat = e->cols == 1 && cols != 1;
    if (flat ? (e->rows != numel || e->dtype == quant::kC3Q4DtypeQ4G32)
             : (e->rows != static_cast<uint32_t>(rows) || e->cols != static_cast<uint32_t>(cols))) {
        err = "'" + name + "' is [" + std::to_string(e->rows) + " x " + std::to_string(e->cols) + "]; the run needs [" +
              std::to_string(rows) + " x " + std::to_string(cols) + "]";
        return false;
    }
    if (numel > 0xFFFFFFFFull) {
        err = "'" + name + "': " + std::to_string(numel) + " elements do not fit the kernels' 32-bit index";
        return false;
    }
    if (e->dtype != quant::kC3Q4DtypeQ4G32 && (cols % 4 != 0 || e->data_offset % 4 != 0)) {
        err = "'" + name + "': a dense matrix needs a width that is a multiple of 4 and 4-byte aligned data";
        return false;
    }
    if (e->dtype == quant::kC3Q4DtypeQ4G32 && !quant::c3_q4g32_cols_ok(cols)) {
        err = "'" + name + "': a Q4G32 matrix needs a width that is a multiple of 32";
        return false;
    }
    const uint64_t page = C3MetalContext::page_size();
    const uint64_t lo = e->data_offset / page * page;
    // The mapping's last page is whole in memory even when the file ends inside it.
    const uint64_t hi = (e->data_offset + e->data_bytes + page - 1) / page * page;
    C3MetalBuffer b = ctx.wrap(map_ + lo, static_cast<size_t>(hi - lo));
    if (!b) {
        err = "'" + name + "': Metal refused the no-copy buffer over its " + std::to_string(hi - lo) + " bytes";
        return false;
    }
    out.buf = b;
    out.off = static_cast<size_t>(e->data_offset - lo);
    out.rows = rows;
    out.cols = cols;
    out.dtype = e->dtype;
    if (host != nullptr) *host = map_ + lo;
    if (host_bytes != nullptr) *host_bytes = static_cast<size_t>(hi - lo);
    return true;
}

// A small tensor as FP32 values, whatever form the pack holds it in.
bool C3MetalPack::f32_values(const std::string& name, size_t numel, std::vector<float>& out, std::string& err) const {
    const quant::C3Q4PackEntry* e = find(name, err);
    if (e == nullptr) return false;
    const uint64_t have = e->cols == 1 ? e->rows : static_cast<uint64_t>(e->rows) * e->cols;
    if (have != numel) {
        err = "'" + name + "' holds " + std::to_string(have) + " elements; the run needs " + std::to_string(numel);
        return false;
    }
    out.resize(numel);
    const uint8_t* p = map_ + e->data_offset;
    if (e->dtype == quant::kC3Q4DtypeFP32) {
        std::memcpy(out.data(), p, numel * sizeof(float));
    } else if (e->dtype == quant::kC3Q4DtypeBF16) {
        for (size_t i = 0; i < numel; ++i) out[i] = le_bf16(p + i * 2);
    } else {
        const int cols = static_cast<int>(e->cols);
        const size_t rb = quant::c3_q4g32_row_bytes(cols);
        for (uint32_t r = 0; r < e->rows; ++r)
            quant::c3_q4g32_dequant_row(p + static_cast<size_t>(r) * rb, cols, out.data() + static_cast<size_t>(r) * cols);
    }
    return true;
}

bool C3MetalPack::f32_buffer(C3MetalContext& ctx, const std::string& name, size_t numel, C3MetalBuffer& out,
                             std::string& err) const {
    std::vector<float> v;
    if (!f32_values(name, numel, v, err)) return false;
    out = ctx.alloc(numel * sizeof(float));
    if (!out) {
        err = "'" + name + "': no buffer for " + std::to_string(numel) + " floats";
        return false;
    }
    std::memcpy(out.ptr, v.data(), numel * sizeof(float));
    return true;
}

bool C3MetalPack::build_model(C3MetalContext& ctx, const C3Config& cfg, C3MetalModel& model, std::string& err) {
    err.clear();
    if (map_ == nullptr) {
        err = "build_model before open";
        return false;
    }
    model = C3MetalModel();
    model.cfg = cfg;
    const int d = cfg.hidden_size;
    const size_t dz = static_cast<size_t>(d);
    expert_bytes_ = 0;
    trunk_bytes_ = 0;
    auto trunk = [&](const std::string& name, int rows, int cols, C3MetalMatrix& out) {
        size_t hb = 0;
        if (!matrix(ctx, name, rows, cols, out, err, nullptr, &hb)) return false;
        trunk_bytes_ += hb;
        return true;
    };

    // The embedding table: read on the host, one row per token.
    {
        const quant::C3Q4PackEntry* e = find("backbone.embeddings.weight", err);
        if (e == nullptr) return false;
        if (e->rows != static_cast<uint32_t>(cfg.vocab_size) || e->cols != static_cast<uint32_t>(d)) {
            err = "'backbone.embeddings.weight' is [" + std::to_string(e->rows) + " x " + std::to_string(e->cols) +
                  "]; the run needs [" + std::to_string(cfg.vocab_size) + " x " + std::to_string(d) + "]";
            return false;
        }
        model.embed = map_ + e->data_offset;
        model.embed_dtype = e->dtype;
    }
    if (!f32_buffer(ctx, "backbone.norm_f.weight", dz, model.final_norm, err)) return false;
    if (!trunk("lm_head.weight", cfg.vocab_size, d, model.lm_head)) return false;

    model.block_norms = ctx.alloc(static_cast<size_t>(cfg.num_blocks()) * dz * sizeof(float));
    if (!model.block_norms) {
        err = "no buffer for the block norms";
        return false;
    }
    model.mamba.resize(static_cast<size_t>(cfg.num_mamba));
    model.attn.resize(static_cast<size_t>(cfg.num_attention));
    model.moe.resize(static_cast<size_t>(cfg.num_moe));
    std::vector<float> v;
    for (const BlockSpec& b : cfg.blocks) {
        const int bi = b.block_idx;
        if (!f32_values(block_name(bi, ".norm.weight"), dz, v, err)) return false;
        std::memcpy(model.block_norms.as<float>() + static_cast<size_t>(bi) * dz, v.data(), dz * sizeof(float));
        if (b.kind == BlockKind::MAMBA2) {
            C3MetalMambaBlock& mb = model.mamba[static_cast<size_t>(b.mamba_idx)];
            if (!trunk(block_name(bi, ".mixer.in_proj.weight"), MD::kInProjRows, d, mb.in_proj)) return false;
            if (!trunk(block_name(bi, ".mixer.out_proj.weight"), d, MD::kDInner, mb.out_proj)) return false;
            if (!f32_buffer(ctx, block_name(bi, ".mixer.conv1d.weight"), static_cast<size_t>(MD::kXBC) * MD::kDConv,
                            mb.conv_w, err))
                return false;
            if (!f32_buffer(ctx, block_name(bi, ".mixer.conv1d.bias"), MD::kXBC, mb.conv_b, err)) return false;
            if (!f32_buffer(ctx, block_name(bi, ".mixer.A_log"), MD::kNHeads, mb.a_log, err)) return false;
            if (!f32_buffer(ctx, block_name(bi, ".mixer.dt_bias"), MD::kNHeads, mb.dt_bias, err)) return false;
            if (!f32_buffer(ctx, block_name(bi, ".mixer.D"), MD::kNHeads, mb.d_skip, err)) return false;
            if (!f32_buffer(ctx, block_name(bi, ".mixer.norm.weight"), MD::kDInner, mb.norm_w, err)) return false;
        } else if (b.kind == BlockKind::ATTENTION) {
            C3MetalAttnBlock& ab = model.attn[static_cast<size_t>(b.attn_idx)];
            if (!trunk(block_name(bi, ".mixer.q_proj.weight"), AD::kQDim, d, ab.wq)) return false;
            if (!trunk(block_name(bi, ".mixer.k_proj.weight"), AD::kKVDim, d, ab.wk)) return false;
            if (!trunk(block_name(bi, ".mixer.v_proj.weight"), AD::kKVDim, d, ab.wv)) return false;
            if (!trunk(block_name(bi, ".mixer.o_proj.weight"), d, AD::kQDim, ab.wo)) return false;
        } else {
            C3MetalMoeBlock& eb = model.moe[static_cast<size_t>(b.moe_idx)];
            if (!trunk(block_name(bi, ".mixer.gate.weight"), cfg.n_experts, d, eb.gate)) return false;
            if (!f32_values(block_name(bi, ".mixer.gate.e_score_correction_bias"), static_cast<size_t>(cfg.n_experts),
                            eb.bias, err))
                return false;
            if (!trunk(block_name(bi, ".mixer.shared_experts.up_proj.weight"), cfg.shared_expert_intermediate, d,
                       eb.shared_up))
                return false;
            if (!trunk(block_name(bi, ".mixer.shared_experts.down_proj.weight"), d, cfg.shared_expert_intermediate,
                       eb.shared_down))
                return false;
            eb.experts.resize(static_cast<size_t>(cfg.n_experts));
            for (int e = 0; e < cfg.n_experts; ++e) {
                C3MetalExpert& ex = eb.experts[static_cast<size_t>(e)];
                const std::string base = block_name(bi, ".mixer.experts.") + std::to_string(e);
                void *hu = nullptr, *hd = nullptr;
                size_t bu = 0, bd = 0;
                if (!matrix(ctx, base + ".up_proj.weight", cfg.moe_intermediate, d, ex.up, err, &hu, &bu)) return false;
                if (!matrix(ctx, base + ".down_proj.weight", d, cfg.moe_intermediate, ex.down, err, &hd, &bd))
                    return false;
                if (ex.up.dtype != quant::kC3Q4DtypeQ4G32 || ex.down.dtype != quant::kC3Q4DtypeQ4G32) {
                    err = "'" + base + "': the Metal engine reads routed experts as Q4G32 (a c3_quantize pack)";
                    return false;
                }
                // One hint span over both halves (the pack stores an expert's down and up
                // back to back, so this is the expert's own ~5.35 MiB and nothing else).
                uint8_t* lo = std::min(static_cast<uint8_t*>(hu), static_cast<uint8_t*>(hd));
                uint8_t* hi = std::max(static_cast<uint8_t*>(hu) + bu, static_cast<uint8_t*>(hd) + bd);
                ex.host = lo;
                ex.fd = fd_;
                ex.file_off = static_cast<uint64_t>(static_cast<uint8_t*>(lo) - map_);
                ex.host_bytes = static_cast<size_t>(hi - lo);
                expert_bytes_ += bu + bd;
            }
        }
    }
    return true;
}

uint64_t C3MetalPack::expert_bytes_resident(const C3MetalModel& model) const {
    const size_t page = C3MetalContext::page_size();
    uint64_t resident = 0;
    std::vector<char> vec;
    for (const C3MetalMoeBlock& eb : model.moe)
        for (const C3MetalExpert& ex : eb.experts) {
            vec.assign(ex.host_bytes / page + 1, 0);
            if (mincore(ex.host, ex.host_bytes, vec.data()) != 0) continue;
            for (size_t i = 0; i < ex.host_bytes / page; ++i)
                if ((vec[i] & 1) != 0) resident += page;
        }
    return resident;
}

// ---- routing ----

int c3_metal_route_from_dots(const float* dots, const float* bias, int n_experts, int top_k, float routed_scale,
                             int* out_expert, float* out_weight) {
    const int E = n_experts, K = top_k;
    if (E <= 0 || K <= 0 || K > E || !dots || !out_expert || !out_weight) return 0;
    std::vector<float> scores(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) scores[static_cast<size_t>(e)] = c3_moe_sigmoid(dots[e]);
    std::vector<uint8_t> chosen(static_cast<size_t>(E), 0);
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int best = -1;
        float best_biased = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < E; ++e) {
            if (chosen[static_cast<size_t>(e)]) continue;
            const float b = scores[static_cast<size_t>(e)] + (bias ? bias[e] : 0.0f);
            if (b > best_biased) {
                best_biased = b;
                best = e;
            }
        }
        if (best < 0) return 0;
        chosen[static_cast<size_t>(best)] = 1;
        out_expert[k] = best;
        out_weight[k] = scores[static_cast<size_t>(best)];
        sum += out_weight[k];
    }
    if (sum > 0.0f) {
        for (int k = 0; k < K; ++k) out_weight[k] /= sum;
    } else {
        const float uniform = 1.0f / static_cast<float>(K);
        for (int k = 0; k < K; ++k) out_weight[k] = uniform;
    }
    for (int k = 0; k < K; ++k) out_weight[k] *= routed_scale;
    return K;
}

// ---- the engine ----

bool C3MetalEngine::init(C3MetalContext& ctx, const C3MetalKernels& kernels, const C3MetalModel& model,
                         const C3MetalEngineOptions& opts, std::string& err) {
    err.clear();
    const C3Config& cfg = model.cfg;
    if (cfg.mamba_d_inner() != MD::kDInner || cfg.mamba_d_state != MD::kDState || cfg.mamba_n_groups != MD::kNGroups ||
        cfg.mamba_d_conv != MD::kDConv || cfg.n_heads != AD::kNHeads || cfg.n_kv_heads != AD::kNKVHeads ||
        cfg.head_dim != AD::kHeadDim) {
        err = "the config's Mamba-2 or attention geometry is not the one the Metal kernels are written for";
        return false;
    }
    if (cfg.hidden_size <= 0 || cfg.hidden_size % 32 != 0 || cfg.moe_intermediate % 32 != 0 ||
        cfg.shared_expert_intermediate % 4 != 0 || cfg.n_expert_used <= 0 || cfg.n_expert_used > cfg.n_experts) {
        err = "the config's widths do not fit the kernels (hidden and the expert width multiples of 32)";
        return false;
    }
    if (opts.n_slots < 1 || opts.kv_capacity < 1) {
        err = "the engine needs at least one slot and a KV capacity of at least one token";
        return false;
    }
    const uint64_t kv_elems = static_cast<uint64_t>(opts.n_slots) * static_cast<uint64_t>(cfg.num_attention > 0 ? cfg.num_attention : 1) *
                              2u * AD::kNKVHeads * static_cast<uint64_t>(opts.kv_capacity) * AD::kHeadDim;
    if (kv_elems > 0xFFFFFFFFull) {
        err = "the KV planes (" + std::to_string(opts.n_slots) + " slots x " + std::to_string(opts.kv_capacity) +
              " tokens) pass the kernels' 32-bit element index";
        return false;
    }
    ctx_ = &ctx;
    k_ = &kernels;
    m_ = &model;
    opts_ = opts;
    kv_pos_.assign(static_cast<size_t>(opts.n_slots), 0);
    perf_ = C3MetalPerf();

    const size_t f = sizeof(float);
    const size_t d = static_cast<size_t>(cfg.hidden_size);
    const size_t K = static_cast<size_t>(cfg.n_expert_used);
    const size_t n_mamba = static_cast<size_t>(cfg.num_mamba > 0 ? cfg.num_mamba : 1);
    const size_t slots = static_cast<size_t>(opts.n_slots);
    const size_t kv_elem = opts.kv_dtype == kC3MetalKvF32 ? 4 : 2;
    struct Want {
        C3MetalBuffer* b;
        size_t bytes;
    };
    const size_t parts = static_cast<size_t>(c3_metal_argmax_parts(cfg.vocab_size));
    const Want wants[] = {
        {&conv_state_, slots * n_mamba * MD::kConvStatePerSlot * f},
        {&ssm_state_, slots * n_mamba * MD::kSsmStatePerSlot * f},
        {&kv_, static_cast<size_t>(kv_elems) * kv_elem},
        {&h_, d * f},
        {&xn_, d * f},
        {&delta_, d * f},
        {&ip_, static_cast<size_t>(MD::kInProjRows) * f},
        {&conv_out_, static_cast<size_t>(MD::kXBC) * f},
        {&dt_, static_cast<size_t>(MD::kDt) * f},
        {&decay_, static_cast<size_t>(MD::kDt) * f},
        {&y_, static_cast<size_t>(MD::kDInner) * f},
        {&q_, static_cast<size_t>(AD::kQDim) * f},
        {&kq_, static_cast<size_t>(AD::kKVDim) * f},
        {&vq_, static_cast<size_t>(AD::kKVDim) * f},
        {&heads_, static_cast<size_t>(AD::kQDim) * f},
        {&scores_, static_cast<size_t>(cfg.n_experts) * f},
        {&smid_, static_cast<size_t>(cfg.shared_expert_intermediate) * f},
        {&sout_, d * f},
        {&mid_, K * static_cast<size_t>(cfg.moe_intermediate) * f},
        {&routed_, K * d * f},
        {&wbuf_, K * f},
        {&logits_, static_cast<size_t>(cfg.vocab_size) * f},
        {&part_val_, parts * f},
        {&part_idx_, parts * sizeof(uint32_t)},
        {&out_idx_, sizeof(uint32_t)},
    };
    if (opts.attn_segment > 0) {
        const size_t segs = (static_cast<size_t>(opts.kv_capacity) + static_cast<size_t>(opts.attn_segment) - 1) /
                            static_cast<size_t>(opts.attn_segment);
        attn_pacc_ = ctx.alloc(static_cast<size_t>(AD::kNHeads) * segs * 128 * f);
        attn_pml_ = ctx.alloc(static_cast<size_t>(AD::kNHeads) * segs * 2 * f);
        if (!attn_pacc_ || !attn_pml_) {
            err = "no Metal buffer for the segmented attention's partials";
            return false;
        }
    }
    for (const Want& w : wants) {
        *w.b = ctx.alloc(w.bytes);
        if (!*w.b) {
            err = "no Metal buffer for " + std::to_string(w.bytes) + " bytes (the states, the KV planes or the scratch)";
            return false;
        }
    }
    if (opts.prefill_chunk > 0) {
        const size_t C = static_cast<size_t>(opts.prefill_chunk);
        const Want chunk_wants[] = {
            {&c_h_, C * d * f},
            {&c_xn_, C * d * f},
            {&c_delta_, C * d * f},
            {&c_ip_, C * static_cast<size_t>(MD::kInProjRows) * f},
            {&c_y_, C * static_cast<size_t>(MD::kDInner) * f},
            {&c_q_, C * static_cast<size_t>(AD::kQDim) * f},
            {&c_kq_, C * static_cast<size_t>(AD::kKVDim) * f},
            {&c_vq_, C * static_cast<size_t>(AD::kKVDim) * f},
            {&c_heads_, C * static_cast<size_t>(AD::kQDim) * f},
            {&c_scores_, C * static_cast<size_t>(cfg.n_experts) * f},
            {&c_smid_, C * static_cast<size_t>(cfg.shared_expert_intermediate) * f},
            {&c_sout_, C * d * f},
            {&c_mid_, C * K * static_cast<size_t>(cfg.moe_intermediate) * f},
            {&c_routed_, C * K * d * f},
            {&c_w_, C * K * f},
            {&c_ident_, C * 2 * sizeof(uint32_t)},
            {&c_pairs_, C * K * 4 * sizeof(uint32_t)},
        };
        for (const Want& w : chunk_wants) {
            *w.b = ctx.alloc(w.bytes);
            if (!*w.b) {
                err = "no Metal buffer for " + std::to_string(w.bytes) + " bytes (the chunked prefill's rows)";
                return false;
            }
        }
        for (size_t t = 0; t < C; ++t) c_ident_.as<uint32_t>()[2 * t] = c_ident_.as<uint32_t>()[2 * t + 1] = static_cast<uint32_t>(t);
        c_ids_.assign(C * K, 0);
        c_by_expert_.assign(static_cast<size_t>(cfg.n_experts), {});
    }
    state_bytes_ = conv_state_.bytes + ssm_state_.bytes;
    kv_bytes_ = kv_.bytes;
    ids_.assign(K, 0);
    ws_.assign(K, 0.0f);
    return true;
}

size_t C3MetalEngine::conv_floats_per_slot() const {
    return static_cast<size_t>(m_->cfg.num_mamba) * MD::kConvStatePerSlot;
}

size_t C3MetalEngine::ssm_floats_per_slot() const {
    return static_cast<size_t>(m_->cfg.num_mamba) * MD::kSsmStatePerSlot;
}

void C3MetalEngine::reset_slot(int slot) {
    const size_t s = static_cast<size_t>(slot);
    std::memset(conv_state_.as<float>() + s * conv_floats_per_slot(), 0, conv_floats_per_slot() * sizeof(float));
    std::memset(ssm_state_.as<float>() + s * ssm_floats_per_slot(), 0, ssm_floats_per_slot() * sizeof(float));
    kv_pos_[s] = 0;
}

void C3MetalEngine::save_slot_states(int slot, float* conv_dst, float* ssm_dst) const {
    const size_t s = static_cast<size_t>(slot);
    std::memcpy(conv_dst, conv_state_.as<float>() + s * conv_floats_per_slot(), conv_floats_per_slot() * sizeof(float));
    std::memcpy(ssm_dst, ssm_state_.as<float>() + s * ssm_floats_per_slot(), ssm_floats_per_slot() * sizeof(float));
}

void C3MetalEngine::restore_slot_states(int slot, const float* conv_src, const float* ssm_src) {
    const size_t s = static_cast<size_t>(slot);
    std::memcpy(conv_state_.as<float>() + s * conv_floats_per_slot(), conv_src, conv_floats_per_slot() * sizeof(float));
    std::memcpy(ssm_state_.as<float>() + s * ssm_floats_per_slot(), ssm_src, ssm_floats_per_slot() * sizeof(float));
}

C3MetalDispatch C3MetalEngine::gemv(const C3MetalMatrix& m, const C3MetalArg& x, const C3MetalArg& y,
                                    bool squ_relu) const {
    const C3MetalArg w(m.buf, m.off);
    if (m.dtype == quant::kC3Q4DtypeQ4G32) return c3_metal_q4g32_gemv(*k_, w, x, y, m.rows, m.cols, squ_relu);
    return c3_metal_dense_gemv(*k_, w, x, y, m.rows, m.cols,
                               m.dtype == quant::kC3Q4DtypeBF16 ? kC3MetalDenseBF16 : kC3MetalDenseF32, squ_relu);
}

C3MetalDispatch C3MetalEngine::gemm(const C3MetalMatrix& m, const C3MetalArg& x, const C3MetalArg& y,
                                    const C3MetalArg& idx, int n, int x_stride, int y_stride, bool squ_relu) const {
    const C3MetalArg w(m.buf, m.off);
    if (m.dtype == quant::kC3Q4DtypeQ4G32)
        return c3_metal_q4g32_gemm(*k_, w, x, y, idx, n, m.rows, m.cols, x_stride, y_stride, squ_relu);
    return c3_metal_dense_gemm(*k_, w, x, y, idx, n, m.rows, m.cols,
                               m.dtype == quant::kC3Q4DtypeBF16 ? kC3MetalDenseBF16 : kC3MetalDenseF32, x_stride,
                               y_stride, squ_relu);
}

bool C3MetalEngine::flush(std::vector<C3MetalDispatch>& seg, std::string& err) {
    if (seg.empty()) return true;
    double gpu = 0.0;
    const bool ok = ctx_->run(seg.data(), seg.size(), err, &gpu);
    perf_.gpu_seconds += gpu;
    ++perf_.command_buffers;
    seg.clear();
    return ok;
}

void C3MetalEngine::embed_row(int token) { embed_row(token, h_.as<float>()); }

void C3MetalEngine::embed_row(int token, float* h) const {
    const int d = m_->cfg.hidden_size;
    if (m_->embed_dtype == quant::kC3Q4DtypeBF16) {
        const uint8_t* p = m_->embed + static_cast<size_t>(token) * static_cast<size_t>(d) * 2;
        for (int i = 0; i < d; ++i) h[i] = le_bf16(p + static_cast<size_t>(i) * 2);
    } else if (m_->embed_dtype == quant::kC3Q4DtypeFP32) {
        const uint8_t* p = m_->embed + static_cast<size_t>(token) * static_cast<size_t>(d) * 4;
        for (int i = 0; i < d; ++i) h[i] = le_f32(p + static_cast<size_t>(i) * 4);
    } else {
        quant::c3_q4g32_dequant_row(m_->embed + static_cast<size_t>(token) * quant::c3_q4g32_row_bytes(d), d, h);
    }
}

bool C3MetalEngine::decode_step(int slot, int token, bool need_logits, int* argmax_out, std::string& err) {
    err.clear();
    const C3Config& cfg = m_->cfg;
    if (slot < 0 || slot >= opts_.n_slots) {
        err = "slot_out_of_range";
        return false;
    }
    if (token < 0 || token >= cfg.vocab_size) {
        err = "token_out_of_range";
        return false;
    }
    const int pos = kv_pos_[static_cast<size_t>(slot)];
    if (pos >= opts_.kv_capacity) {
        err = "context_full";
        return false;
    }
    const double t0 = now_seconds();
    const int d = cfg.hidden_size;
    const size_t f = sizeof(float);
    const size_t dz = static_cast<size_t>(d);
    const int K = cfg.n_expert_used;
    const size_t s = static_cast<size_t>(slot);
    const size_t n_mamba = static_cast<size_t>(cfg.num_mamba);
    const size_t page = C3MetalContext::page_size();
    const float eps = cfg.norm_eps;
    const bool want_final = need_logits || static_cast<bool>(capture_);

    embed_row(token);

    std::vector<C3MetalDispatch> seg;
    seg.reserve(64);
    bool pending = false;  // delta_ holds the previous block's output, not yet added to h_
    for (const BlockSpec& b : cfg.blocks) {
        const C3MetalArg norm_w(m_->block_norms, static_cast<size_t>(b.block_idx) * dz * f);
        if (pending)
            seg.push_back(c3_metal_rmsnorm_add(*k_, h_, delta_, norm_w, xn_, d, eps));
        else
            seg.push_back(c3_metal_rmsnorm(*k_, h_, norm_w, xn_, d, eps));
        if (capture_ && pending) {
            if (!flush(seg, err)) return false;
            capture_(b.block_idx - 1, h_.as<float>());
        }
        if (b.kind == BlockKind::MAMBA2) {
            const C3MetalMambaBlock& mb = m_->mamba[static_cast<size_t>(b.mamba_idx)];
            const size_t layer = s * n_mamba + static_cast<size_t>(b.mamba_idx);
            seg.push_back(gemv(mb.in_proj, xn_, ip_, false));
            seg.push_back(c3_metal_mamba2_conv1d_decode(*k_, mb.conv_w, mb.conv_b,
                                                        C3MetalArg(conv_state_, layer * MD::kConvStatePerSlot * f),
                                                        C3MetalArg(ip_, static_cast<size_t>(MD::kDInner) * f), conv_out_,
                                                        MD::kXBC));
            seg.push_back(c3_metal_mamba2_dt_decay(*k_, C3MetalArg(ip_, static_cast<size_t>(MD::kDInner + MD::kXBC) * f),
                                                   mb.dt_bias, mb.a_log, dt_, decay_, MD::kDt));
            seg.push_back(c3_metal_mamba2_ssm_decode(*k_, conv_out_, dt_, decay_, mb.d_skip,
                                                     C3MetalArg(ssm_state_, layer * MD::kSsmStatePerSlot * f), y_,
                                                     MD::kNHeads, MD::kHeadDim, MD::kNGroups));
            seg.push_back(c3_metal_mamba2_gated_norm(*k_, ip_, y_, mb.norm_w, y_, MD::kDInner, MD::kNormGroup, MD::kRmsEps));
            seg.push_back(gemv(mb.out_proj, y_, delta_, false));
        } else if (b.kind == BlockKind::ATTENTION) {
            const C3MetalAttnBlock& ab = m_->attn[static_cast<size_t>(b.attn_idx)];
            C3MetalKvPlanes pl;
            pl.k_base = static_cast<uint32_t>(c3_attn_kv_plane_base(slot, b.attn_idx, 0, 0, cfg.num_attention, AD::kNKVHeads,
                                                                    opts_.kv_capacity, AD::kHeadDim));
            pl.v_base = static_cast<uint32_t>(c3_attn_kv_plane_base(slot, b.attn_idx, 1, 0, cfg.num_attention, AD::kNKVHeads,
                                                                    opts_.kv_capacity, AD::kHeadDim));
            pl.kv_stride = static_cast<uint32_t>(opts_.kv_capacity) * AD::kHeadDim;
            pl.dtype = opts_.kv_dtype;
            seg.push_back(gemv(ab.wq, xn_, q_, false));
            seg.push_back(gemv(ab.wk, xn_, kq_, false));
            seg.push_back(gemv(ab.wv, xn_, vq_, false));
            seg.push_back(c3_metal_attn_kv_append(*k_, kq_, vq_, kv_, pl, pos, AD::kNKVHeads));
            if (opts_.attn_segment > 0 && pos + 1 > opts_.attn_segment) {
                C3MetalDispatch sd[2];
                c3_metal_attn_decode_segmented(*k_, q_, kv_, heads_, attn_pacc_, attn_pml_, pl, pos + 1, opts_.attn_segment,
                                               AD::kNHeads, AD::kQPerKV, c3_attn_softmax_scale(), sd);
                seg.push_back(sd[0]);
                seg.push_back(sd[1]);
            } else {
                seg.push_back(c3_metal_attn_decode(*k_, q_, kv_, heads_, pl, pos + 1, AD::kNHeads, AD::kQPerKV,
                                                   c3_attn_softmax_scale()));
            }
            seg.push_back(gemv(ab.wo, heads_, delta_, false));
        } else {
            const C3MetalMoeBlock& eb = m_->moe[static_cast<size_t>(b.moe_idx)];
            // The router's dots, then the host's turn: pick the experts, hint the SSD.
            seg.push_back(gemv(eb.gate, xn_, scores_, false));
            if (!flush(seg, err)) return false;
            if (c3_metal_route_from_dots(scores_.as<float>(), eb.bias.data(), cfg.n_experts, K, cfg.routed_scale,
                                         ids_.data(), ws_.data()) != K) {
                err = "non_finite_router_scores";
                return false;
            }
            std::memcpy(wbuf_.ptr, ws_.data(), static_cast<size_t>(K) * f);
            if (route_trace_) route_trace_(b.moe_idx, ids_.data(), K);
            for (int k = 0; k < K; ++k) {
                const C3MetalExpert& ex = eb.experts[static_cast<size_t>(ids_[static_cast<size_t>(k)])];
                if (opts_.count_cold && ex.host != nullptr) {
                    mincore_.assign(ex.host_bytes / page + 1, 0);
                    if (mincore(ex.host, ex.host_bytes, mincore_.data()) == 0) {
                        bool all = true;
                        for (size_t i = 0; i < ex.host_bytes / page; ++i) all = all && (mincore_[i] & 1) != 0;
                        if (!all) ++perf_.expert_cold;
                    }
                }
                if (opts_.prefetch) hint_expert(ex);
            }
            perf_.expert_uses += static_cast<uint64_t>(K);
            // The shared expert goes first: it reads resident trunk pages while the SSD
            // answers the hints above.
            seg.push_back(gemv(eb.shared_up, xn_, smid_, true));
            seg.push_back(gemv(eb.shared_down, smid_, sout_, false));
            for (int k = 0; k < K; ++k) {
                const C3MetalExpert& ex = eb.experts[static_cast<size_t>(ids_[static_cast<size_t>(k)])];
                const C3MetalArg mid_k(mid_, static_cast<size_t>(k) * static_cast<size_t>(cfg.moe_intermediate) * f);
                seg.push_back(gemv(ex.up, xn_, mid_k, true));
                seg.push_back(gemv(ex.down, mid_k, C3MetalArg(routed_, static_cast<size_t>(k) * dz * f), false));
            }
            seg.push_back(c3_metal_moe_combine(*k_, routed_, wbuf_, sout_, delta_, d, K));
        }
        pending = true;
    }
    if (want_final) {
        if (pending)
            seg.push_back(c3_metal_rmsnorm_add(*k_, h_, delta_, m_->final_norm, xn_, d, eps));
        else
            seg.push_back(c3_metal_rmsnorm(*k_, h_, m_->final_norm, xn_, d, eps));
        if (capture_ && pending) {
            if (!flush(seg, err)) return false;
            capture_(cfg.num_blocks() - 1, h_.as<float>());
        }
    }
    if (need_logits) {
        seg.push_back(gemv(m_->lm_head, xn_, logits_, false));
        C3MetalDispatch am[2];
        c3_metal_argmax(*k_, logits_, part_val_, part_idx_, out_idx_, cfg.vocab_size, am);
        seg.push_back(am[0]);
        seg.push_back(am[1]);
    }
    if (!flush(seg, err)) return false;
    if (need_logits && argmax_out != nullptr) *argmax_out = static_cast<int>(*out_idx_.as<uint32_t>());
    kv_pos_[s] = pos + 1;
    ++perf_.tokens;
    perf_.wall_seconds += now_seconds() - t0;
    return true;
}

bool C3MetalEngine::prefill_chunk(int slot, const int* tokens, int n, std::string& err) {
    err.clear();
    const C3Config& cfg = m_->cfg;
    if (slot < 0 || slot >= opts_.n_slots) {
        err = "slot_out_of_range";
        return false;
    }
    if (n < 1 || n > opts_.prefill_chunk) {
        err = "chunk_out_of_range";
        return false;
    }
    for (int t = 0; t < n; ++t)
        if (tokens[t] < 0 || tokens[t] >= cfg.vocab_size) {
            err = "token_out_of_range";
            return false;
        }
    const int pos = kv_pos_[static_cast<size_t>(slot)];
    if (pos + n > opts_.kv_capacity) {
        err = "context_full";
        return false;
    }
    const double t0 = now_seconds();
    const int d = cfg.hidden_size;
    const size_t f = sizeof(float);
    const size_t dz = static_cast<size_t>(d);
    const int K = cfg.n_expert_used;
    const int I = cfg.moe_intermediate;
    const int S = cfg.shared_expert_intermediate;
    const int E = cfg.n_experts;
    const size_t s = static_cast<size_t>(slot);
    const size_t n_mamba = static_cast<size_t>(cfg.num_mamba);
    const size_t page = C3MetalContext::page_size();
    const float eps = cfg.norm_eps;
    const size_t nz = static_cast<size_t>(n);

    for (int t = 0; t < n; ++t) embed_row(tokens[t], c_h_.as<float>() + static_cast<size_t>(t) * dz);

    // The read-ahead.  A large chunk routes to nearly every expert of every MoE block, and a
    // pack's experts lie in block order: the chunk is one sequential pass over them.  A
    // reader thread walks that pass a few blocks ahead of the GPU, so the SSD's time hides
    // behind the compute (measured on the real pack, 1024-token chunks: about 13 s of a
    // chunk's 39-44 s was the GPU waiting for cold pages).  It only touches pages - a byte
    // per page after the hint - so it cannot change a result.
    std::atomic<int> moe_reached{-1};
    std::atomic<bool> reader_stop{false};
    std::vector<std::thread> readers;
    if (opts_.prefetch && n * K >= 2 * E) {
        // kReadAheadThreads readers share the pass, expert e going to reader e % threads.
        for (int r = 0; r < kReadAheadThreads; ++r) {
            readers.emplace_back([&, r, this] {
                for (size_t mi = 0; mi < m_->moe.size() && !reader_stop.load(); ++mi) {
                    while (static_cast<int>(mi) > moe_reached.load() + kReadAheadBlocks && !reader_stop.load())
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    const std::vector<C3MetalExpert>& exs = m_->moe[mi].experts;
                    for (size_t e = static_cast<size_t>(r); e < exs.size(); e += kReadAheadThreads) {
                        const C3MetalExpert& ex = exs[e];
                        if (reader_stop.load()) break;
                        if (ex.host == nullptr) continue;
                        madvise(ex.host, ex.host_bytes, MADV_WILLNEED);
                        const volatile uint8_t* pg = static_cast<const uint8_t*>(ex.host);
                        uint8_t sink = 0;
                        for (size_t o = 0; o < ex.host_bytes; o += page) sink = static_cast<uint8_t>(sink ^ pg[o]);
                        (void)sink;
                    }
                }
            });
        }
    }
    struct Join {
        std::vector<std::thread>& ts;
        std::atomic<bool>& stop;
        ~Join() {
            stop.store(true);
            for (std::thread& t : ts)
                if (t.joinable()) t.join();
        }
    } join{readers, reader_stop};

    std::vector<C3MetalDispatch> seg;
    seg.reserve(nz * 8 + 16);
    bool pending = false;  // c_delta_ holds the previous block's output, not yet added to c_h_
    bool prof_ok = true;
    // Profiling: end the command buffer here and book its GPU time to `phase`.
    auto mark = [&](C3MetalPerf::Phase phase) {
        if (!opts_.profile || !prof_ok) return;
        const double before = perf_.gpu_seconds;
        prof_ok = flush(seg, err);
        perf_.phase_seconds[phase] += perf_.gpu_seconds - before;
    };
    for (const BlockSpec& b : cfg.blocks) {
        if (!prof_ok) return false;
        const C3MetalArg norm_w(m_->block_norms, static_cast<size_t>(b.block_idx) * dz * f);
        for (size_t t = 0; t < nz; ++t) {
            const C3MetalArg h_t(c_h_, t * dz * f), xn_t(c_xn_, t * dz * f);
            if (pending)
                seg.push_back(c3_metal_rmsnorm_add(*k_, h_t, C3MetalArg(c_delta_, t * dz * f), norm_w, xn_t, d, eps));
            else
                seg.push_back(c3_metal_rmsnorm(*k_, h_t, norm_w, xn_t, d, eps));
        }
        mark(C3MetalPerf::kNorm);
        if (b.kind == BlockKind::MAMBA2) {
            const C3MetalMambaBlock& mb = m_->mamba[static_cast<size_t>(b.mamba_idx)];
            const size_t layer = s * n_mamba + static_cast<size_t>(b.mamba_idx);
            const C3MetalArg conv_st(conv_state_, layer * MD::kConvStatePerSlot * f);
            const C3MetalArg ssm_st(ssm_state_, layer * MD::kSsmStatePerSlot * f);
            seg.push_back(gemm(mb.in_proj, c_xn_, c_ip_, c_ident_, n, d, MD::kInProjRows, false));
            mark(C3MetalPerf::kMambaProj);
            // The recurrence, in token order (the encoder is serial): the one-token scratch
            // (conv_out_, dt_, decay_) is reused, the states carry from token to token.
            for (size_t t = 0; t < nz; ++t) {
                const size_t ip_t = t * static_cast<size_t>(MD::kInProjRows) * f;
                const C3MetalArg y_t(c_y_, t * static_cast<size_t>(MD::kDInner) * f);
                seg.push_back(c3_metal_mamba2_conv1d_decode(
                    *k_, mb.conv_w, mb.conv_b, conv_st, C3MetalArg(c_ip_, ip_t + static_cast<size_t>(MD::kDInner) * f),
                    conv_out_, MD::kXBC));
                seg.push_back(c3_metal_mamba2_dt_decay(
                    *k_, C3MetalArg(c_ip_, ip_t + static_cast<size_t>(MD::kDInner + MD::kXBC) * f), mb.dt_bias, mb.a_log,
                    dt_, decay_, MD::kDt));
                seg.push_back(c3_metal_mamba2_ssm_decode(*k_, conv_out_, dt_, decay_, mb.d_skip, ssm_st, y_t, MD::kNHeads,
                                                         MD::kHeadDim, MD::kNGroups));
                seg.push_back(c3_metal_mamba2_gated_norm(*k_, C3MetalArg(c_ip_, ip_t), y_t, mb.norm_w, y_t, MD::kDInner,
                                                         MD::kNormGroup, MD::kRmsEps));
            }
            mark(C3MetalPerf::kMambaToken);
            seg.push_back(gemm(mb.out_proj, c_y_, c_delta_, c_ident_, n, MD::kDInner, d, false));
            mark(C3MetalPerf::kMambaProj);
        } else if (b.kind == BlockKind::ATTENTION) {
            const C3MetalAttnBlock& ab = m_->attn[static_cast<size_t>(b.attn_idx)];
            C3MetalKvPlanes pl;
            pl.k_base = static_cast<uint32_t>(c3_attn_kv_plane_base(slot, b.attn_idx, 0, 0, cfg.num_attention, AD::kNKVHeads,
                                                                    opts_.kv_capacity, AD::kHeadDim));
            pl.v_base = static_cast<uint32_t>(c3_attn_kv_plane_base(slot, b.attn_idx, 1, 0, cfg.num_attention, AD::kNKVHeads,
                                                                    opts_.kv_capacity, AD::kHeadDim));
            pl.kv_stride = static_cast<uint32_t>(opts_.kv_capacity) * AD::kHeadDim;
            pl.dtype = opts_.kv_dtype;
            seg.push_back(gemm(ab.wq, c_xn_, c_q_, c_ident_, n, d, AD::kQDim, false));
            seg.push_back(gemm(ab.wk, c_xn_, c_kq_, c_ident_, n, d, AD::kKVDim, false));
            seg.push_back(gemm(ab.wv, c_xn_, c_vq_, c_ident_, n, d, AD::kKVDim, false));
            mark(C3MetalPerf::kAttnProj);
            // Every token's K/V lands at pos + t first; then all tokens attend at once, token t
            // over its own causal prefix of pos + t + 1 tokens - the cache its decode step sees.
            for (size_t t = 0; t < nz; ++t)
                seg.push_back(c3_metal_attn_kv_append(*k_, C3MetalArg(c_kq_, t * static_cast<size_t>(AD::kKVDim) * f),
                                                      C3MetalArg(c_vq_, t * static_cast<size_t>(AD::kKVDim) * f), kv_, pl,
                                                      pos + static_cast<int>(t), AD::kNKVHeads));
            seg.push_back(c3_metal_attn_decode_chunk(*k_, c_q_, kv_, c_heads_, pl, pos + 1, n, AD::kNHeads, AD::kQPerKV,
                                                     c3_attn_softmax_scale()));
            mark(C3MetalPerf::kAttnToken);
            seg.push_back(gemm(ab.wo, c_heads_, c_delta_, c_ident_, n, AD::kQDim, d, false));
            mark(C3MetalPerf::kAttnProj);
        } else {
            const C3MetalMoeBlock& eb = m_->moe[static_cast<size_t>(b.moe_idx)];
            seg.push_back(gemm(eb.gate, c_xn_, c_scores_, c_ident_, n, d, E, false));
            {
                const double before = perf_.gpu_seconds;
                if (!flush(seg, err)) return false;
                perf_.phase_seconds[C3MetalPerf::kMoeGate] += perf_.gpu_seconds - before;
            }
            moe_reached.store(b.moe_idx);
            // The host's turn for the whole chunk: every token's experts, then the tokens
            // grouped by expert.  Row m = t * K + k of c_mid_ / c_routed_ is token t's k-th.
            for (auto& v : c_by_expert_) v.clear();
            for (size_t t = 0; t < nz; ++t) {
                int* ids = c_ids_.data() + t * static_cast<size_t>(K);
                if (c3_metal_route_from_dots(c_scores_.as<float>() + t * static_cast<size_t>(E), eb.bias.data(), E, K,
                                             cfg.routed_scale, ids, c_w_.as<float>() + t * static_cast<size_t>(K)) != K) {
                    err = "non_finite_router_scores";
                    return false;
                }
                if (route_trace_) route_trace_(b.moe_idx, ids, K);
                for (int k = 0; k < K; ++k)
                    c_by_expert_[static_cast<size_t>(ids[k])].push_back(static_cast<uint32_t>(t * static_cast<size_t>(K)) +
                                                                        static_cast<uint32_t>(k));
            }
            perf_.expert_uses += static_cast<uint64_t>(n) * static_cast<uint64_t>(K);
            for (int e = 0; e < E; ++e) {
                if (c_by_expert_[static_cast<size_t>(e)].empty()) continue;
                const C3MetalExpert& ex = eb.experts[static_cast<size_t>(e)];
                if (opts_.count_cold && ex.host != nullptr) {
                    mincore_.assign(ex.host_bytes / page + 1, 0);
                    if (mincore(ex.host, ex.host_bytes, mincore_.data()) == 0) {
                        bool all = true;
                        for (size_t i = 0; i < ex.host_bytes / page; ++i) all = all && (mincore_[i] & 1) != 0;
                        if (!all) perf_.expert_cold += c_by_expert_[static_cast<size_t>(e)].size();
                    }
                }
                if (opts_.prefetch) hint_expert(ex);
            }
            seg.push_back(gemm(eb.shared_up, c_xn_, c_smid_, c_ident_, n, d, S, true));
            seg.push_back(gemm(eb.shared_down, c_smid_, c_sout_, c_ident_, n, S, d, false));
            mark(C3MetalPerf::kMoeShared);
            // Per expert: the up pairs (token row of xn, row m of mid), then the down pairs
            // (m, m).  Both lists live in c_pairs_ until this segment has run.
            uint32_t* pairs = c_pairs_.as<uint32_t>();
            size_t at = 0;  // in pairs
            for (int e = 0; e < E; ++e) {
                const std::vector<uint32_t>& rows = c_by_expert_[static_cast<size_t>(e)];
                if (rows.empty()) continue;
                const C3MetalExpert& ex = eb.experts[static_cast<size_t>(e)];
                const int cnt = static_cast<int>(rows.size());
                const size_t up_at = at, down_at = at + rows.size();
                for (size_t i = 0; i < rows.size(); ++i) {
                    pairs[2 * (up_at + i)] = rows[i] / static_cast<uint32_t>(K);
                    pairs[2 * (up_at + i) + 1] = rows[i];
                    pairs[2 * (down_at + i)] = rows[i];
                    pairs[2 * (down_at + i) + 1] = rows[i];
                }
                at += 2 * rows.size();
                seg.push_back(gemm(ex.up, c_xn_, c_mid_, C3MetalArg(c_pairs_, up_at * 2 * sizeof(uint32_t)), cnt, d, I, true));
                seg.push_back(gemm(ex.down, c_mid_, c_routed_, C3MetalArg(c_pairs_, down_at * 2 * sizeof(uint32_t)), cnt, I, d,
                                   false));
            }
            mark(C3MetalPerf::kMoeExperts);
            for (size_t t = 0; t < nz; ++t)
                seg.push_back(c3_metal_moe_combine(*k_, C3MetalArg(c_routed_, t * static_cast<size_t>(K) * dz * f),
                                                   C3MetalArg(c_w_, t * static_cast<size_t>(K) * f),
                                                   C3MetalArg(c_sout_, t * dz * f), C3MetalArg(c_delta_, t * dz * f), d, K));
            mark(C3MetalPerf::kMoeCombine);
        }
        pending = true;
    }
    // The last block's output is never added: no token of a prefill chunk needs its final
    // residual (no logits), and the states and the KV planes are already advanced.
    if (!flush(seg, err)) return false;
    kv_pos_[s] = pos + n;
    perf_.tokens += static_cast<uint64_t>(n);
    perf_.wall_seconds += now_seconds() - t0;
    return true;
}

// ---- the serve step ----

C3MetalServe::C3MetalServe(C3MetalEngine& engine, const C3Config& cfg)
    : engine_(engine),
      cfg_(cfg),
      rings_(static_cast<size_t>(engine.n_slots())),
      pools_(static_cast<size_t>(engine.n_slots())),
      prob_(static_cast<size_t>(cfg.vocab_size), 0.0f) {}  // the sampler's scratch must hold the vocabulary

size_t C3MetalServe::take_pair_() {
    const size_t slot = static_cast<size_t>(cur_slot_);
    CkptPool& pool = pools_[slot];
    if (!pool.free_pairs.empty()) {
        const size_t pair = pool.free_pairs.back();
        pool.free_pairs.pop_back();
        return pair;
    }
    if (pool.conv.size() >= kC3PrefixRingCapacity) {
        size_t evicted = kC3PrefixRingNoTag;
        if (c3_ring_evict_lru(rings_[slot], &evicted)) return evicted;
    }
    pool.conv.emplace_back();
    pool.ssm.emplace_back();
    return pool.conv.size() - 1;
}

void C3MetalServe::save_checkpoint_(const std::vector<int>& tokens) {
    const size_t slot = static_cast<size_t>(cur_slot_);
    const size_t pair = take_pair_();
    std::vector<float>& conv = pools_[slot].conv[pair];
    std::vector<float>& ssm = pools_[slot].ssm[pair];
    conv.resize(engine_.conv_floats_per_slot());
    ssm.resize(engine_.ssm_floats_per_slot());
    engine_.save_slot_states(cur_slot_, conv.data(), ssm.data());
    size_t evicted = kC3PrefixRingNoTag;
    c3_ring_save(rings_[slot], tokens, engine_.kv_pos(cur_slot_), pair, &evicted);
    if (evicted != kC3PrefixRingNoTag) pools_[slot].free_pairs.push_back(evicted);
}

bool C3MetalServe::run_token_(int token, bool need_logits, std::string& err) {
    if (!engine_.decode_step(cur_slot_, token, need_logits, &argmax_, err)) return false;
    if (need_logits) {
        // The greedy answer came off the GPU; a non-finite row would still have produced an
        // index, so the row is checked where it lies (unified memory, no readback).
        const float* lg = engine_.logits();
        for (int i = 0; i < cfg_.vocab_size; ++i)
            if (!std::isfinite(lg[i])) {
                err = "non_finite_logits";
                return false;
            }
    }
    return true;
}

int C3MetalServe::sample_(const serve::C3GenRequest& req) {
    if (req.temperature <= 0.0f) return argmax_;
    const gpu::C3SampleParams p{req.temperature, req.top_p, req.top_k};
    return gpu::c3_gpu_sample_token(engine_.logits(), cfg_.vocab_size, p, rng_, prob_, order_);
}

bool C3MetalServe::step(const serve::C3GenRequest& req, const std::vector<int>& generated,
                        std::vector<int>& next_ids, std::string& err) {
    // The Metal road never speculates: exactly one id per step, the plain decode.
    if (!generated.empty()) {
        if (!run_token_(generated.back(), true, err)) return false;
        next_ids.assign(1, sample_(req));
        return true;
    }
    if (req.prompt.empty()) {
        err = "empty_prompt";
        return false;
    }
    cur_slot_ = static_cast<int>(requests_ % static_cast<uint64_t>(engine_.n_slots()));
    ++requests_;
    rng_ = gpu::c3_gpu_splitmix_seed(req.seed);
    const size_t n_prompt = req.prompt.size();
    if (n_prompt >= static_cast<size_t>(engine_.kv_capacity())) {
        err = "prompt_exceeds_context";
        return false;
    }
    const size_t slot = static_cast<size_t>(cur_slot_);
    C3PrefixRing& ring = rings_[slot];
    size_t reuse = 0, entry = 0, start = 0;
    if (c3_ring_hit(ring, req.prompt, reuse, &entry)) {
        const size_t pair = ring.entries[entry].tag;
        engine_.restore_slot_states(cur_slot_, pools_[slot].conv[pair].data(), pools_[slot].ssm[pair].data());
        engine_.set_kv_pos(cur_slot_, static_cast<int>(reuse));
        start = reuse;
        std::fprintf(stderr, "[c3] prefix_cache: hit %zu/%zu tokens\n", reuse, n_prompt);
    } else {
        size_t lcp = 0;
        for (const C3PrefixRingEntry& e : ring.entries)
            if (e.ck.valid) lcp = std::max(lcp, c3_prefix_lcp(e.ck.tokens, req.prompt));
        engine_.reset_slot(cur_slot_);
        std::fprintf(stderr, "[c3] prefix_cache: miss lcp=%zu/%zu tokens\n", lcp, n_prompt);
    }
    last_reuse_ = start;
    // The KV-plane provenance rule (c3_prefix_cache.hpp): this prefill rewrites the slot's
    // planes, so only checkpoints that are strict prefixes of the new prompt stay sound.
    std::vector<size_t> pruned;
    c3_ring_prune(ring, req.prompt, &pruned);
    for (const size_t tag : pruned) pools_[slot].free_pairs.push_back(tag);

    const auto t0 = std::chrono::steady_clock::now();
    auto fire = [&](size_t done) {
        if (!prefill_progress_) return;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const size_t computed = done > start ? done - start : 0;
        prefill_progress_(done, n_prompt, ms, ms > 0.0 ? static_cast<double>(computed) * 1000.0 / ms : 0.0);
    };
    size_t fired = start;
    // All but the prompt's last token go through the chunked prefill (no logits); the last
    // one is a decode step, which runs the final norm, the lm_head and the argmax.  A chunk
    // ends on the checkpoint grid, so a later prompt that shares only this one's beginning
    // (the same system preamble, another question) still finds a checkpoint to start from.
    const size_t cap = static_cast<size_t>(engine_.prefill_chunk_capacity());
    size_t i = start;
    std::vector<int> upto;
    while (i + 1 < n_prompt && cap > 0) {
        if (prefill_stop_ && prefill_stop_()) {
            err = serve::kC3StoppedErr;
            return false;
        }
        size_t n = std::min(cap, n_prompt - 1 - i);
        const size_t to_grid = kC3MetalCheckpointGrid - i % kC3MetalCheckpointGrid;
        n = std::min(n, to_grid);
        if (!engine_.prefill_chunk(cur_slot_, req.prompt.data() + i, static_cast<int>(n), err)) return false;
        i += n;
        if (i % kC3MetalCheckpointGrid == 0 && i + kC3MetalCheckpointGrid * (kC3PrefixRingCapacity - 1) >= n_prompt) {
            // Only the grid points the ring can still hold when the prompt ends are saved.
            upto.assign(req.prompt.begin(), req.prompt.begin() + static_cast<std::ptrdiff_t>(i));
            save_checkpoint_(upto);
        }
        fire(i);
        fired = i;
    }
    for (; i < n_prompt; ++i) {
        if (prefill_stop_ && prefill_stop_()) {
            err = serve::kC3StoppedErr;
            return false;
        }
        if (!run_token_(req.prompt[i], i + 1 == n_prompt, err)) return false;
    }
    if (fired != n_prompt) fire(n_prompt);
    save_checkpoint_(req.prompt);
    next_ids.assign(1, sample_(req));
    return true;
}

}  // namespace strata::cascade3::metal
