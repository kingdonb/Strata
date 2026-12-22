// engine/src/cascade3/metal/c3_metal_engine_test.cpp - the Metal decode engine end to end,
// against the CPU reference trunk, on a small synthetic model.  No real model, no download.
//
// The test writes a real .c3q pack to the temp directory (the container c3_quantize writes:
// routed experts Q4G32, the trunk BF16 / FP32 / Q4G32, the small tensors exact FP32), opens
// it through C3MetalPack (mmap + no-copy buffers, the serving path) and runs tokens through
// C3MetalEngine.  The reference is runtime/c3_forward.hpp's c3_forward_step over the three
// CPU block references, holding exactly the values the pack decodes to.
//
// The synthetic model keeps every width the kernels and the CPU references fix (hidden
// 2688, the Mamba-2 and attention geometry) and shrinks what is free: 6 blocks ("ME*M*E",
// two of each kind, so every per-layer index is exercised), 12 routed experts of width 64,
// a shared expert of width 128, a 4096-token vocabulary.  About 300 MB on disk for a moment.
//
// Gates: logits cosine >= 0.9999 and the same greedy token as the CPU reference; replays
// (reset, snapshot/restore, a prefill without logits) bitwise equal to the first run.
// Exit 0 pass, 1 fail, 77 no Metal device.
#include "c3_metal_engine.hpp"

#include "../attn/c3_attn_ref.hpp"
#include "../mamba2/c3_mamba2_ref.hpp"
#include "../moe/c3_moe_ref.hpp"
#include "../runtime/c3_forward.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>

namespace {

using namespace strata::cascade3;
namespace mt = strata::cascade3::metal;
using MD = C3Mamba2Dims;
using AD = C3AttnDims;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uni() { return static_cast<float>(next() >> 40) * (2.0f / 16777216.0f) - 1.0f; }
    float range(float lo, float hi) { return lo + (hi - lo) * 0.5f * (uni() + 1.0f); }
    std::vector<float> vec(size_t n, float amp) {
        std::vector<float> v(n);
        for (float& x : v) x = amp * uni();
        return v;
    }
    std::vector<float> vec_range(size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (float& x : v) x = range(lo, hi);
        return v;
    }
};

int g_checks = 0, g_failed = 0;

void report(bool ok, const std::string& name, const std::string& detail) {
    ++g_checks;
    if (!ok) ++g_failed;
    std::printf("[c3-metal-engine] %s  %-58s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    std::fflush(stdout);
}

struct Stats {
    double max_abs = 0.0, cos = 1.0;
    bool finite = true;
};

Stats compare(const float* got, const float* ref, size_t n) {
    Stats st;
    double dot = 0.0, gg = 0.0, rr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) st.finite = false;
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (d > st.max_abs) st.max_abs = d;
        dot += static_cast<double>(got[i]) * ref[i];
        gg += static_cast<double>(got[i]) * got[i];
        rr += static_cast<double>(ref[i]) * ref[i];
    }
    st.cos = (gg == 0.0 && rr == 0.0) ? 1.0 : (gg == 0.0 || rr == 0.0) ? 0.0 : dot / (std::sqrt(gg) * std::sqrt(rr));
    return st;
}

bool gate_cos(const std::string& name, const float* got, const float* ref, size_t n, bool extra = true,
              const std::string& note = "") {
    const Stats st = compare(got, ref, n);
    char buf[160];
    std::snprintf(buf, sizeof buf, "max_abs_diff=%.3e  cos=%.9f  gate: cos >= 0.9999%s%s", st.max_abs, st.cos,
                  note.empty() ? "" : "  ", note.c_str());
    const bool ok = st.finite && st.cos >= 0.9999 && extra;
    report(ok, name, buf);
    return ok;
}

// ---- the pack writer (the container of quant/c3_q4g32.hpp, written tensor by tensor) ----

class PackWriter {
public:
    bool open(const std::string& path, size_t n_tensors) {
        f_ = std::fopen(path.c_str(), "wb");
        if (!f_) return false;
        // Written past the page cache, so the engine's first reads of the pack are cold SSD
        // reads - the state a real pack is in.
        fcntl(fileno(f_), F_NOCACHE, 1);
        n_ = n_tensors;
        pos_ = quant::kC3Q4HeaderBytes + n_tensors * quant::kC3Q4EntryBytes;
        std::vector<uint8_t> zero(static_cast<size_t>(pos_), 0);
        return std::fwrite(zero.data(), 1, zero.size(), f_) == zero.size();
    }
    void add(const std::string& name, uint32_t rows, uint32_t cols, uint8_t dtype, const void* data, size_t bytes) {
        static const uint8_t pad[16] = {0};
        const size_t skip = static_cast<size_t>((16 - pos_ % 16) % 16);
        std::fwrite(pad, 1, skip, f_);
        pos_ += skip;
        quant::C3Q4PackEntry e;
        e.name = name;
        e.rows = rows;
        e.cols = cols;
        e.data_offset = pos_;
        e.data_bytes = bytes;
        e.dtype = dtype;
        entries_.push_back(e);
        std::fwrite(data, 1, bytes, f_);
        pos_ += bytes;
    }
    bool finish(std::string& err) {
        if (entries_.size() != n_) {
            err = "the writer was sized for " + std::to_string(n_) + " tensors and got " + std::to_string(entries_.size());
            return false;
        }
        std::vector<uint8_t> head;
        quant::c3_q4g32_pack_header_append(head, static_cast<uint32_t>(n_));
        for (const quant::C3Q4PackEntry& e : entries_)
            if (!quant::c3_q4g32_pack_entry_append(head, e, err)) return false;
        std::fseek(f_, 0, SEEK_SET);
        const bool ok = std::fwrite(head.data(), 1, head.size(), f_) == head.size();
        std::fclose(f_);
        f_ = nullptr;
        if (!ok) err = "writing the table failed";
        return ok;
    }

private:
    std::FILE* f_ = nullptr;
    size_t n_ = 0;
    uint64_t pos_ = 0;
    std::vector<quant::C3Q4PackEntry> entries_;
};

// ---- the synthetic model: the reference's FP32 values, and the same values in a pack ----

struct RefMambaLayer {
    std::vector<float> in_proj, out_proj, conv_w, conv_b, a_log, dt_bias, d_skip, norm_w;
};
struct RefMoeLayer {
    std::vector<float> gate, bias, shared_up, shared_down, routed_up, routed_down;
};

struct Synth {
    C3Config cfg;
    std::vector<float> embed, lm_head, block_norms, final_norm;
    std::vector<RefMambaLayer> mamba;
    std::vector<C3AttnWeights> attn;
    std::vector<RefMoeLayer> moe;
};

bool make_config(C3Config& cfg, std::string& err) {
    if (!make_default_c3_config(cfg, err)) return false;
    cfg.vocab_size = 4096;
    cfg.n_experts = 12;
    cfg.moe_intermediate = 64;
    cfg.shared_expert_intermediate = 128;
    cfg.hybrid_override_pattern = "ME*M*E";
    return parse_c3_pattern(cfg.hybrid_override_pattern, cfg.blocks, cfg.num_mamba, cfg.num_attention, cfg.num_moe, err);
}

// Stores a trunk matrix in `dtype` and leaves in `w` exactly the values a reader decodes.
void store_trunk(PackWriter& pw, const std::string& name, int rows, int cols, std::vector<float>& w, uint8_t dtype) {
    if (dtype == quant::kC3Q4DtypeFP32) {
        pw.add(name, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), dtype, w.data(), w.size() * 4);
    } else if (dtype == quant::kC3Q4DtypeBF16) {
        std::vector<uint16_t> bits(w.size());
        for (size_t i = 0; i < w.size(); ++i) {
            bits[i] = c3_f32_to_bf16_rne(w[i]);
            w[i] = c3_bf16_to_f32(bits[i]);
        }
        pw.add(name, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), dtype, bits.data(), bits.size() * 2);
    } else {
        const size_t rb = quant::c3_q4g32_row_bytes(cols);
        std::vector<uint8_t> packed(static_cast<size_t>(rows) * rb);
        for (int r = 0; r < rows; ++r) {
            float* row = w.data() + static_cast<size_t>(r) * cols;
            quant::c3_q4g32_pack_row(row, cols, packed.data() + static_cast<size_t>(r) * rb);
            quant::c3_q4g32_dequant_row(packed.data() + static_cast<size_t>(r) * rb, cols, row);
        }
        pw.add(name, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), dtype, packed.data(), packed.size());
    }
}

void store_exact(PackWriter& pw, const std::string& name, const std::vector<float>& w) {
    pw.add(name, static_cast<uint32_t>(w.size()), 1, quant::kC3Q4DtypeFP32, w.data(), w.size() * 4);
}

std::string bname(int b, const char* leaf) { return "backbone.layers." + std::to_string(b) + leaf; }

bool build_synth(const std::string& path, uint8_t trunk_dtype, uint64_t seed, Synth& sy, std::string& err) {
    if (!make_config(sy.cfg, err)) return false;
    const C3Config& cfg = sy.cfg;
    const int d = cfg.hidden_size, V = cfg.vocab_size, E = cfg.n_experts, I = cfg.moe_intermediate,
              S = cfg.shared_expert_intermediate;
    const size_t dz = static_cast<size_t>(d);
    const size_t n_tensors = 3 + static_cast<size_t>(cfg.num_blocks()) + 8u * cfg.num_mamba + 4u * cfg.num_attention +
                             (4u + 2u * static_cast<size_t>(E)) * cfg.num_moe;
    PackWriter pw;
    if (!pw.open(path, n_tensors)) {
        err = "cannot write " + path;
        return false;
    }
    Rng rng(seed);
    sy.embed = rng.vec(static_cast<size_t>(V) * dz, 1.0f);
    store_trunk(pw, "backbone.embeddings.weight", V, d, sy.embed, trunk_dtype);
    sy.final_norm = rng.vec_range(dz, 0.5f, 1.5f);
    store_exact(pw, "backbone.norm_f.weight", sy.final_norm);
    sy.lm_head = rng.vec(static_cast<size_t>(V) * dz, 0.05f);
    store_trunk(pw, "lm_head.weight", V, d, sy.lm_head, trunk_dtype);
    sy.block_norms.assign(static_cast<size_t>(cfg.num_blocks()) * dz, 0.0f);
    sy.mamba.resize(static_cast<size_t>(cfg.num_mamba));
    sy.attn.resize(static_cast<size_t>(cfg.num_attention));
    sy.moe.resize(static_cast<size_t>(cfg.num_moe));
    for (const BlockSpec& b : cfg.blocks) {
        const int bi = b.block_idx;
        const std::vector<float> nw = rng.vec_range(dz, 0.5f, 1.5f);
        std::memcpy(sy.block_norms.data() + static_cast<size_t>(bi) * dz, nw.data(), dz * sizeof(float));
        store_exact(pw, bname(bi, ".norm.weight"), nw);
        if (b.kind == BlockKind::MAMBA2) {
            RefMambaLayer& m = sy.mamba[static_cast<size_t>(b.mamba_idx)];
            m.in_proj = rng.vec(static_cast<size_t>(MD::kInProjRows) * dz, 0.02f);
            store_trunk(pw, bname(bi, ".mixer.in_proj.weight"), MD::kInProjRows, d, m.in_proj, trunk_dtype);
            m.out_proj = rng.vec(dz * MD::kDInner, 0.02f);
            store_trunk(pw, bname(bi, ".mixer.out_proj.weight"), d, MD::kDInner, m.out_proj, trunk_dtype);
            m.conv_w = rng.vec(static_cast<size_t>(MD::kXBC) * MD::kDConv, 0.5f);
            store_exact(pw, bname(bi, ".mixer.conv1d.weight"), m.conv_w);
            m.conv_b = rng.vec(MD::kXBC, 0.2f);
            store_exact(pw, bname(bi, ".mixer.conv1d.bias"), m.conv_b);
            m.a_log = rng.vec_range(MD::kNHeads, -3.0f, 1.0f);
            store_exact(pw, bname(bi, ".mixer.A_log"), m.a_log);
            m.dt_bias = rng.vec_range(MD::kNHeads, -1.0f, 1.0f);
            store_exact(pw, bname(bi, ".mixer.dt_bias"), m.dt_bias);
            m.d_skip = rng.vec_range(MD::kNHeads, 0.5f, 1.5f);
            store_exact(pw, bname(bi, ".mixer.D"), m.d_skip);
            m.norm_w = rng.vec_range(MD::kDInner, 0.5f, 1.5f);
            store_exact(pw, bname(bi, ".mixer.norm.weight"), m.norm_w);
        } else if (b.kind == BlockKind::ATTENTION) {
            C3AttnWeights& a = sy.attn[static_cast<size_t>(b.attn_idx)];
            a.wq = rng.vec(static_cast<size_t>(AD::kQDim) * dz, 0.06f);
            store_trunk(pw, bname(bi, ".mixer.q_proj.weight"), AD::kQDim, d, a.wq, trunk_dtype);
            a.wk = rng.vec(static_cast<size_t>(AD::kKVDim) * dz, 0.06f);
            store_trunk(pw, bname(bi, ".mixer.k_proj.weight"), AD::kKVDim, d, a.wk, trunk_dtype);
            a.wv = rng.vec(static_cast<size_t>(AD::kKVDim) * dz, 0.04f);
            store_trunk(pw, bname(bi, ".mixer.v_proj.weight"), AD::kKVDim, d, a.wv, trunk_dtype);
            a.wo = rng.vec(dz * AD::kQDim, 0.02f);
            store_trunk(pw, bname(bi, ".mixer.o_proj.weight"), d, AD::kQDim, a.wo, trunk_dtype);
        } else {
            RefMoeLayer& m = sy.moe[static_cast<size_t>(b.moe_idx)];
            m.gate = rng.vec(static_cast<size_t>(E) * dz, 0.03f);
            store_exact(pw, bname(bi, ".mixer.gate.weight"), m.gate);
            m.bias = rng.vec(static_cast<size_t>(E), 0.1f);
            store_exact(pw, bname(bi, ".mixer.gate.e_score_correction_bias"), m.bias);
            m.shared_up = rng.vec(static_cast<size_t>(S) * dz, 0.03f);
            store_trunk(pw, bname(bi, ".mixer.shared_experts.up_proj.weight"), S, d, m.shared_up, trunk_dtype);
            m.shared_down = rng.vec(dz * S, 0.08f);
            store_trunk(pw, bname(bi, ".mixer.shared_experts.down_proj.weight"), d, S, m.shared_down, trunk_dtype);
            const size_t up_n = static_cast<size_t>(I) * dz, down_n = dz * I;
            m.routed_up.resize(static_cast<size_t>(E) * up_n);
            m.routed_down.resize(static_cast<size_t>(E) * down_n);
            for (int e = 0; e < E; ++e) {
                // down before up: the real pack's natural-order table puts them that way.
                std::vector<float> down = rng.vec(down_n, 0.1f), up = rng.vec(up_n, 0.03f);
                const std::string base = bname(bi, ".mixer.experts.") + std::to_string(e);
                store_trunk(pw, base + ".down_proj.weight", d, I, down, quant::kC3Q4DtypeQ4G32);
                store_trunk(pw, base + ".up_proj.weight", I, d, up, quant::kC3Q4DtypeQ4G32);
                std::memcpy(m.routed_up.data() + static_cast<size_t>(e) * up_n, up.data(), up_n * sizeof(float));
                std::memcpy(m.routed_down.data() + static_cast<size_t>(e) * down_n, down.data(), down_n * sizeof(float));
            }
        }
    }
    return pw.finish(err);
}

// ---- the CPU reference trunk over the same values ----

struct RefMamba final : runtime::MambaFn {
    const Synth* sy = nullptr;
    std::vector<C3Mamba2States> states;
    C3Mamba2Scratch sc;
    int slot = 0;
    void operator()(int idx, const float* x, float* out) override {
        const RefMambaLayer& l = sy->mamba[static_cast<size_t>(idx)];
        C3Mamba2Weights w;
        w.d_model = sy->cfg.hidden_size;
        w.in_proj = l.in_proj.data();
        w.conv_weight = l.conv_w.data();
        w.conv_bias = l.conv_b.data();
        w.a_log = l.a_log.data();
        w.dt_bias = l.dt_bias.data();
        w.d_skip = l.d_skip.data();
        w.norm_weight = l.norm_w.data();
        w.out_proj = l.out_proj.data();
        c3_mamba2_decode_step(w, states[static_cast<size_t>(idx)], slot, x, out, sc);
    }
};

struct RefAttn final : runtime::AttnFn {
    const Synth* sy = nullptr;
    C3KVCache kv;
    int slot = 0, pos = 0;
    void operator()(int idx, const float* x, float* out) override {
        c3_attn_decode(sy->attn[static_cast<size_t>(idx)], kv, slot, idx, x, pos, nullptr, out);
    }
};

struct RefMoe final : runtime::MoeFn {
    const Synth* sy = nullptr;
    C3MoeDims dims;
    std::vector<float> scratch;
    void operator()(int idx, const float* x, float* out) override {
        const RefMoeLayer& l = sy->moe[static_cast<size_t>(idx)];
        C3MoeWeights w;
        w.gate = l.gate.data();
        w.routed_up = l.routed_up.data();
        w.routed_down = l.routed_down.data();
        w.shared_up = l.shared_up.data();
        w.shared_down = l.shared_down.data();
        w.e_score_correction_bias = l.bias.data();
        c3_moe_block(dims, w, x, out, scratch.data());
    }
};

struct Ref {
    const Synth& sy;
    RefMamba mamba;
    RefAttn attn;
    RefMoe moe;
    runtime::C3ForwardPlan plan;
    runtime::C3ForwardWeights w;
    runtime::C3Mixers mixers;
    std::vector<int> pos;
    std::vector<float> logits;

    Ref(const Synth& s, int slots, int cap, C3KVDType kv_dtype) : sy(s), pos(static_cast<size_t>(slots), 0) {
        mamba.sy = attn.sy = moe.sy = &s;
        for (int i = 0; i < s.cfg.num_mamba; ++i) mamba.states.emplace_back(slots);
        attn.kv.alloc(slots, cap, kv_dtype);
        moe.dims.hidden = s.cfg.hidden_size;
        moe.dims.n_experts = s.cfg.n_experts;
        moe.dims.top_k = s.cfg.n_expert_used;
        moe.dims.moe_intermediate = s.cfg.moe_intermediate;
        moe.dims.shared_intermediate = s.cfg.shared_expert_intermediate;
        moe.dims.routed_scale = s.cfg.routed_scale;
        // c3_moe_block lays its scratch out as [hidden | mid | mid] and writes each MLP's
        // hidden-wide output into the last part - sound when mid >= hidden (the real
        // model: 3712 against 2688), short when a synthetic model shrinks the intermediates
        // below the hidden size.  The test's model does, so the scratch gets the room the
        // write really takes: hidden + mid + hidden.
        moe.scratch.resize(c3_moe_scratch_floats(moe.dims) + static_cast<size_t>(moe.dims.hidden));
        plan = runtime::c3_forward_plan_from_config(s.cfg);
        w.block_norms = s.block_norms.data();
        w.final_norm = s.final_norm.data();
        w.lm_head = s.lm_head.data();
        mixers.mamba = &mamba;
        mixers.attn = &attn;
        mixers.moe = &moe;
        logits.resize(static_cast<size_t>(s.cfg.vocab_size));
    }
    void reset(int slot) {
        for (C3Mamba2States& st : mamba.states) st.reset(slot);
        pos[static_cast<size_t>(slot)] = 0;
    }
    void step(int slot, int token, const runtime::C3CaptureFn& capture = {}) {
        mamba.slot = attn.slot = slot;
        attn.pos = pos[static_cast<size_t>(slot)];
        const size_t d = static_cast<size_t>(sy.cfg.hidden_size);
        runtime::c3_forward_step(plan, w, mixers, sy.embed.data() + static_cast<size_t>(token) * d, logits.data(), capture);
        ++pos[static_cast<size_t>(slot)];
    }
    int greedy() const { return runtime::c3_argmax(logits.data(), sy.cfg.vocab_size); }
};

// ---- the tests ----

struct Gpu {
    mt::C3MetalContext ctx;
    mt::C3MetalKernels k;
};

int tok(Rng& rng, int vocab) { return static_cast<int>(rng.next() % static_cast<uint64_t>(vocab)); }

void die_if(bool bad, const std::string& what) {
    if (!bad) return;
    std::printf("[c3-metal-engine] error: %s\n", what.c_str());
    std::exit(1);
}

// Token-by-token logits parity for one pack / KV element type.
void parity_run(Gpu& g, const std::string& path, const Synth& sy, uint32_t kv_dtype, int n_tokens, bool full,
                const std::string& tag, int attn_segment = 256) {
    std::string err;
    mt::C3MetalPack pack;
    mt::C3MetalModel model;
    die_if(!pack.open(path, err), "pack open: " + err);
    die_if(!pack.build_model(g.ctx, sy.cfg, model, err), "build_model: " + err);
    mt::C3MetalEngineOptions opts;
    opts.n_slots = 2;
    opts.kv_capacity = 48;
    opts.attn_segment = attn_segment;
    opts.kv_dtype = kv_dtype;
    opts.count_cold = true;
    mt::C3MetalEngine eng;
    die_if(!eng.init(g.ctx, g.k, model, opts, err), "engine init: " + err);
    Ref ref(sy, 2, 48, kv_dtype == mt::kC3MetalKvF32 ? C3KVDType::F32 : C3KVDType::BF16);
    const int V = sy.cfg.vocab_size;
    const size_t Vz = static_cast<size_t>(V);
    const size_t d = static_cast<size_t>(sy.cfg.hidden_size);

    Rng trng(0x70CE45u);
    std::vector<int> seq_a, seq_b;
    for (int i = 0; i < n_tokens + 3; ++i) seq_a.push_back(tok(trng, V));
    for (int i = 0; i < 5; ++i) seq_b.push_back(tok(trng, V));
    std::vector<std::vector<float>> first(static_cast<size_t>(n_tokens));

    // A. slot 0, token by token; the first two tokens with the per-block capture on.
    for (int t = 0; t < n_tokens; ++t) {
        std::vector<std::vector<float>> ref_h, gpu_h;
        const bool cap = full && t < 2;
        if (cap) {
            eng.set_capture([&](int, const float* h) { gpu_h.emplace_back(h, h + d); });
            ref.step(0, seq_a[static_cast<size_t>(t)], [&](int, const float* h) { ref_h.emplace_back(h, h + d); });
        } else {
            eng.set_capture(nullptr);
            ref.step(0, seq_a[static_cast<size_t>(t)]);
        }
        int am = -1;
        die_if(!eng.decode_step(0, seq_a[static_cast<size_t>(t)], true, &am, err), "decode_step: " + err);
        eng.set_capture(nullptr);
        if (cap) {
            bool blocks_ok = gpu_h.size() == ref_h.size() && gpu_h.size() == static_cast<size_t>(sy.cfg.num_blocks());
            double worst = 1.0;
            for (size_t b = 0; blocks_ok && b < gpu_h.size(); ++b) {
                const Stats st = compare(gpu_h[b].data(), ref_h[b].data(), d);
                worst = std::min(worst, st.cos);
                blocks_ok = st.finite && st.cos >= 0.9999;
            }
            char buf[96];
            std::snprintf(buf, sizeof buf, "worst block cos=%.9f over %zu blocks  gate: cos >= 0.9999", worst, gpu_h.size());
            report(blocks_ok, tag + " residual stream per block, token " + std::to_string(t), buf);
        }
        const int want = ref.greedy();
        gate_cos(tag + " logits token " + std::to_string(t), eng.logits(), ref.logits.data(), Vz, am == want,
                 "argmax metal " + std::to_string(am) + " cpu " + std::to_string(want));
        first[static_cast<size_t>(t)].assign(eng.logits(), eng.logits() + V);
    }
    report(eng.perf().expert_uses == static_cast<uint64_t>(n_tokens) * sy.cfg.num_moe * sy.cfg.n_expert_used,
           tag + " routed-expert bindings counted", std::to_string(eng.perf().expert_uses) + " uses, " +
                                                        std::to_string(eng.perf().expert_cold) + " cold, " +
                                                        std::to_string(eng.perf().command_buffers) + " command buffers");
    if (!full) return;

    // B. slot isolation: another sequence on slot 1, then slot 0 goes on where it was.
    for (const int t : seq_b) {
        ref.step(1, t);
        int am = -1;
        die_if(!eng.decode_step(1, t, true, &am, err), "decode_step: " + err);
    }
    gate_cos(tag + " slot 1 logits after its own 5 tokens", eng.logits(), ref.logits.data(), Vz);
    for (int t = n_tokens; t < n_tokens + 3; ++t) {
        ref.step(0, seq_a[static_cast<size_t>(t)]);
        int am = -1;
        die_if(!eng.decode_step(0, seq_a[static_cast<size_t>(t)], true, &am, err), "decode_step: " + err);
        gate_cos(tag + " slot 0 goes on after slot 1 ran, token " + std::to_string(t), eng.logits(), ref.logits.data(),
                 Vz, am == ref.greedy());
    }

    // C. reset + replay is bitwise the first run.
    eng.reset_slot(0);
    bool same = true;
    for (int t = 0; t < 4; ++t) {
        die_if(!eng.decode_step(0, seq_a[static_cast<size_t>(t)], true, nullptr, err), "decode_step: " + err);
        same = same && std::memcmp(eng.logits(), first[static_cast<size_t>(t)].data(), Vz * sizeof(float)) == 0;
    }
    report(same, tag + " reset_slot + replay of 4 tokens", "gate: bitwise equal to the first run");

    // D. snapshot at token 4, run 3, restore, run the same 3: bitwise equal.
    std::vector<float> conv(eng.conv_floats_per_slot()), ssm(eng.ssm_floats_per_slot());
    eng.save_slot_states(0, conv.data(), ssm.data());
    const int at = eng.kv_pos(0);
    same = at == 4;
    for (int t = 4; t < 7; ++t) {
        die_if(!eng.decode_step(0, seq_a[static_cast<size_t>(t)], true, nullptr, err), "decode_step: " + err);
        same = same && std::memcmp(eng.logits(), first[static_cast<size_t>(t)].data(), Vz * sizeof(float)) == 0;
    }
    eng.restore_slot_states(0, conv.data(), ssm.data());
    eng.set_kv_pos(0, at);
    for (int t = 4; t < 7; ++t) {
        die_if(!eng.decode_step(0, seq_a[static_cast<size_t>(t)], true, nullptr, err), "decode_step: " + err);
        same = same && std::memcmp(eng.logits(), first[static_cast<size_t>(t)].data(), Vz * sizeof(float)) == 0;
    }
    report(same, tag + " state snapshot / restore at token 4", "gate: bitwise equal to the first run");

    // E. a prefill that skips the logits: tokens 0..3 without, token 4 with.
    eng.reset_slot(0);
    for (int t = 0; t < 4; ++t)
        die_if(!eng.decode_step(0, seq_a[static_cast<size_t>(t)], false, nullptr, err), "decode_step: " + err);
    int am = -1;
    die_if(!eng.decode_step(0, seq_a[4], true, &am, err), "decode_step: " + err);
    report(std::memcmp(eng.logits(), first[4].data(), Vz * sizeof(float)) == 0, tag + " prefill without logits, then token 4",
           "gate: bitwise equal to the first run");

    // F. the chunked prefill against the token-by-token one: the same states, KV planes and
    // next logits, bit for bit.  40 tokens cross the GEMM's 16-token groups (16 + 16 + 8);
    // the second pass splits them 1 + 23 + 16 so a chunk starts on a non-empty cache.
    {
        Rng rng(0xC40C0u);
        std::vector<int> seq(41);
        for (int& v : seq) v = tok(rng, V);
        eng.reset_slot(0);
        for (int t = 0; t < 40; ++t) die_if(!eng.decode_step(0, seq[static_cast<size_t>(t)], false, nullptr, err), err);
        std::vector<float> conv_a(eng.conv_floats_per_slot()), ssm_a(eng.ssm_floats_per_slot()), conv_b(conv_a.size()),
            ssm_b(ssm_a.size());
        eng.save_slot_states(0, conv_a.data(), ssm_a.data());
        die_if(!eng.decode_step(0, seq[40], true, nullptr, err), err);
        const std::vector<float> want(eng.logits(), eng.logits() + V);
        const int splits[2][3] = {{40, 0, 0}, {1, 23, 16}};
        for (const auto& sp : splits) {
            eng.reset_slot(0);
            int at_tok = 0;
            for (const int n : sp) {
                if (n == 0) continue;
                die_if(!eng.prefill_chunk(0, seq.data() + at_tok, n, err), "prefill_chunk: " + err);
                at_tok += n;
            }
            eng.save_slot_states(0, conv_b.data(), ssm_b.data());
            const bool states = eng.kv_pos(0) == 40 && conv_a == conv_b && ssm_a == ssm_b;
            die_if(!eng.decode_step(0, seq[40], true, nullptr, err), err);
            const bool logits = std::memcmp(eng.logits(), want.data(), Vz * sizeof(float)) == 0;
            report(states && logits,
                   tag + " chunked prefill of 40 tokens as " + std::to_string(sp[0]) + "+" + std::to_string(sp[1]) + "+" +
                       std::to_string(sp[2]),
                   std::string("gate: Mamba-2 states ") + (states ? "bitwise equal" : "DIFFER") + ", next logits " +
                       (logits ? "bitwise equal" : "DIFFER") + " to token-by-token");
        }
        report(!eng.prefill_chunk(0, seq.data(), eng.prefill_chunk_capacity() + 1, err) && err == "chunk_out_of_range",
               tag + " a chunk past the capacity refused", err);
        eng.set_kv_pos(0, opts.kv_capacity - 3);
        report(!eng.prefill_chunk(0, seq.data(), 4, err) && err == "context_full", tag + " a chunk past the context refused", err);
        eng.reset_slot(0);
    }

    // Guards.
    report(!eng.decode_step(0, V, true, nullptr, err) && err == "token_out_of_range", tag + " token past the vocabulary refused", err);
    report(!eng.decode_step(2, 0, true, nullptr, err) && err == "slot_out_of_range", tag + " slot past the pool refused", err);
    eng.set_kv_pos(1, opts.kv_capacity);
    report(!eng.decode_step(1, 0, true, nullptr, err) && err == "context_full", tag + " a full KV plane refused", err);
}

// The serve step: greedy generation equals the CPU reference's, the prefix cache reuses a
// checkpoint, sampling is repeatable.
void serve_run(Gpu& g, const std::string& path, const Synth& sy) {
    std::string err;
    mt::C3MetalPack pack;
    mt::C3MetalModel model;
    die_if(!pack.open(path, err), "pack open: " + err);
    die_if(!pack.build_model(g.ctx, sy.cfg, model, err), "build_model: " + err);
    mt::C3MetalEngineOptions opts;
    opts.n_slots = 1;
    opts.kv_capacity = 64;
    mt::C3MetalEngine eng;
    die_if(!eng.init(g.ctx, g.k, model, opts, err), "engine init: " + err);
    mt::C3MetalServe srv(eng, sy.cfg);
    Ref ref(sy, 1, 64, C3KVDType::BF16);
    const int V = sy.cfg.vocab_size;
    Rng trng(0x5E77E5u);

    auto generate = [&](const serve::C3GenRequest& req, int n, std::vector<int>& out) {
        out.clear();
        for (int i = 0; i < n; ++i) {
            int next = -1;
            if (!srv.step(req, out, next, err)) return false;
            out.push_back(next);
        }
        return true;
    };
    auto ref_generate = [&](const std::vector<int>& prompt, int n, std::vector<int>& out) {
        out.clear();
        ref.reset(0);
        for (const int t : prompt) ref.step(0, t);
        for (int i = 0; i < n; ++i) {
            out.push_back(ref.greedy());
            if (i + 1 < n) ref.step(0, out.back());
        }
    };
    auto show = [](const std::vector<int>& v) {
        std::string s;
        for (const int t : v) s += (s.empty() ? "" : " ") + std::to_string(t);
        return s;
    };

    serve::C3GenRequest r1;
    for (int i = 0; i < 6; ++i) r1.prompt.push_back(tok(trng, V));
    r1.max_new = 5;
    std::vector<int> got, want;
    die_if(!generate(r1, 5, got), "serve step: " + err);
    ref_generate(r1.prompt, 5, want);
    report(got == want && srv.last_reuse() == 0, "serve: greedy, 6-token prompt + 5 tokens", "metal [" + show(got) + "] cpu [" + show(want) + "]");

    // The next turn: the first prompt, what was generated, two new tokens.  The checkpoint
    // saved after the first prefill is a strict prefix: its 6 tokens are not run again.
    serve::C3GenRequest r2 = r1;
    for (const int t : got) r2.prompt.push_back(t);
    r2.prompt.push_back(tok(trng, V));
    r2.prompt.push_back(tok(trng, V));
    const uint64_t tokens_before = eng.perf().tokens;
    die_if(!generate(r2, 5, got), "serve step: " + err);
    const uint64_t ran = eng.perf().tokens - tokens_before;
    ref_generate(r2.prompt, 5, want);
    report(got == want && srv.last_reuse() == 6 && ran == r2.prompt.size() - 6 + 4,
           "serve: next turn reuses the 6-token checkpoint",
           "reused " + std::to_string(srv.last_reuse()) + ", ran " + std::to_string(ran) + " tokens; metal [" + show(got) +
               "] cpu [" + show(want) + "]");

    // A different prompt: a miss, the slot resets, the answer is still the reference's.
    serve::C3GenRequest r3;
    for (int i = 0; i < 4; ++i) r3.prompt.push_back(tok(trng, V));
    die_if(!generate(r3, 4, got), "serve step: " + err);
    ref_generate(r3.prompt, 4, want);
    report(got == want && srv.last_reuse() == 0, "serve: an unrelated prompt misses and resets the slot",
           "metal [" + show(got) + "] cpu [" + show(want) + "]");

    // Sampling: the same seed gives the same tokens, a different seed is allowed to differ;
    // every id is in range.
    serve::C3GenRequest rs;
    for (int i = 0; i < 5; ++i) rs.prompt.push_back(tok(trng, V));
    rs.temperature = 0.9f;
    rs.top_p = 0.95f;
    rs.top_k = 50;
    rs.seed = 1234;
    std::vector<int> s1, s2;
    die_if(!generate(rs, 6, s1), "serve step: " + err);
    serve::C3GenRequest rs2 = rs;  // an identical prompt is a miss (not a strict prefix): a clean rerun
    die_if(!generate(rs2, 6, s2), "serve step: " + err);
    bool in_range = true;
    for (const int t : s1) in_range = in_range && t >= 0 && t < V;
    report(s1 == s2 && in_range, "serve: temperature 0.9 sampling repeats under one seed", "[" + show(s1) + "]");

    // The prefill hooks: a stop before the first token ends the request with the reserved error.
    srv.set_prefill_hooks([] { return true; }, nullptr);
    int next = -1;
    std::vector<int> none;
    report(!srv.step(r3, none, next, err) && err == serve::kC3StoppedErr, "serve: the stop hook aborts a prefill", err);
}

// The process's physical footprint: the memory the system cannot simply drop.
uint64_t phys_footprint() {
    task_vm_info_data_t info;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &n) != KERN_SUCCESS) return 0;
    return info.phys_footprint;
}

// The memory model's own check: running tokens over the mapped pack must not grow the
// process's footprint by the weights it read.  This holds the gross case only.  The failure
// it was written after - a PRIVATE mapping, where Metal's use of the no-copy buffers left
// 7 GB of dirty private pages after 30 tokens of the real 19.5 GiB pack - does not show on
// this small pack (measured: 7.9 MiB of growth private, 5.0 MiB shared), so the mapping's
// kind is not what this check proves; open()'s comment carries that measurement.
void footprint_check(Gpu& g, const std::string& path, const Synth& sy) {
    std::string err;
    const uint64_t before = phys_footprint();
    mt::C3MetalPack pack;
    mt::C3MetalModel model;
    mt::C3MetalEngineOptions o;
    o.kv_capacity = 16;
    mt::C3MetalEngine eng;
    die_if(!pack.open(path, err) || !pack.build_model(g.ctx, sy.cfg, model, err) || !eng.init(g.ctx, g.k, model, o, err),
           "footprint check: " + err);
    Rng rng(0xF007u);
    for (int t = 0; t < 4; ++t) die_if(!eng.decode_step(0, tok(rng, sy.cfg.vocab_size), true, nullptr, err), err);
    const uint64_t after = phys_footprint();
    const uint64_t grew = after > before ? after - before : 0;
    // What the engine allocates for itself (states, KV, scratch) plus slack; the weights it
    // read (the whole trunk: most of the file) must not be in it.
    const uint64_t allowed = eng.state_bytes() + eng.kv_bytes() + (48ull << 20);
    char buf[200];
    std::snprintf(buf, sizeof buf, "footprint grew %.1f MiB over 4 tokens; allowed %.1f MiB; the pack is %.1f MiB",
                  static_cast<double>(grew) / 1048576.0, static_cast<double>(allowed) / 1048576.0,
                  static_cast<double>(pack.file_bytes()) / 1048576.0);
    report(before != 0 && grew <= allowed, "pack: the weights read stay out of the process footprint", buf);
}

void loader_errors(Gpu& g, const std::string& path, const Synth& sy) {
    std::string err;
    mt::C3MetalPack pack;
    mt::C3MetalModel model;
    report(!pack.open(path + ".missing", err), "pack: a missing file is refused", err);
    {
        const std::string bad = path + ".bad";
        std::FILE* f = std::fopen(bad.c_str(), "wb");
        for (int i = 0; i < 4096; ++i) std::fputc(i & 0xFF, f);
        std::fclose(f);
        report(!pack.open(bad, err), "pack: a file that is not a pack is refused", err);
        std::remove(bad.c_str());
    }
    die_if(!pack.open(path, err), "pack open: " + err);
    C3Config wrong = sy.cfg;
    wrong.vocab_size += 32;
    report(!pack.build_model(g.ctx, wrong, model, err) && err.find("embeddings") != std::string::npos,
           "pack: a config with another vocabulary is refused", err);
    wrong = sy.cfg;
    wrong.n_experts += 1;
    report(!pack.build_model(g.ctx, wrong, model, err), "pack: a config with another expert count is refused", err);
    wrong = sy.cfg;
    std::string perr;
    wrong.hybrid_override_pattern = "ME*M*EM";
    parse_c3_pattern(wrong.hybrid_override_pattern, wrong.blocks, wrong.num_mamba, wrong.num_attention, wrong.num_moe, perr);
    report(!pack.build_model(g.ctx, wrong, model, err) && err.find("no tensor") != std::string::npos,
           "pack: a config with a block the pack lacks is refused", err);
    // The routing helper against the reference's router, on the reference's own dots.
    const RefMoeLayer& l = sy.moe[0];
    const int E = sy.cfg.n_experts, K = sy.cfg.n_expert_used, H = sy.cfg.hidden_size;
    Rng rng(0x0207E5u);
    bool route_same = true;
    for (int trial = 0; trial < 50; ++trial) {
        const std::vector<float> x = rng.vec(static_cast<size_t>(H), 1.0f);
        C3MoeDims dims;
        dims.hidden = H;
        dims.n_experts = E;
        dims.top_k = K;
        C3MoeWeights w;
        w.gate = l.gate.data();
        w.e_score_correction_bias = l.bias.data();
        std::vector<int> ids_ref(static_cast<size_t>(K)), ids(static_cast<size_t>(K));
        std::vector<float> ws_ref(static_cast<size_t>(K)), ws(static_cast<size_t>(K)), dots(static_cast<size_t>(E));
        c3_moe_route(x.data(), dims, w, ids_ref.data(), ws_ref.data());
        for (int e = 0; e < E; ++e) dots[static_cast<size_t>(e)] = c3_moe_dot(x.data(), l.gate.data() + static_cast<size_t>(e) * H, H);
        mt::c3_metal_route_from_dots(dots.data(), l.bias.data(), E, K, dims.routed_scale, ids.data(), ws.data());
        route_same = route_same && ids == ids_ref && std::memcmp(ws.data(), ws_ref.data(), static_cast<size_t>(K) * sizeof(float)) == 0;
    }
    report(route_same, "host routing equals c3_moe_route on 50 inputs", "gate: same experts, bitwise weights");
}

}  // namespace

int main() {
    Gpu g;
    std::string err;
    if (!g.ctx.init(err)) {
        std::printf("[c3-metal-engine] SKIP: %s\n", err.c_str());
        return 77;
    }
    die_if(!g.ctx.compile_default(err), err);
    die_if(!mt::c3_metal_load_kernels(g.ctx, g.k, err), err);
    std::printf("[c3-metal-engine] device: %s; kernels: %s\n", g.ctx.device_name().c_str(), g.ctx.library_origin().c_str());

    const std::string path = (std::filesystem::temp_directory_path() /
                              ("c3_metal_engine_test_" + std::to_string(static_cast<long long>(getpid())) + ".c3q"))
                                 .string();
    struct Variant {
        uint8_t dtype;
        const char* name;
    };
    {
        Synth sy;
        die_if(!build_synth(path, quant::kC3Q4DtypeBF16, 0xC3BF16u, sy, err), "synthetic pack: " + err);
        std::printf("[c3-metal-engine] synthetic pack: %s, %.0f MB, pattern %s, trunk BF16\n", path.c_str(),
                    static_cast<double>(std::filesystem::file_size(path)) / 1e6, sy.cfg.hybrid_override_pattern.c_str());
        parity_run(g, path, sy, mt::kC3MetalKvBF16, 8, true, "BF16 trunk:");
        parity_run(g, path, sy, mt::kC3MetalKvF32, 3, false, "BF16 trunk, FP32 KV:");
        // The long-context decode attention, forced on from the third token: segments of 2.
        parity_run(g, path, sy, mt::kC3MetalKvBF16, 7, false, "BF16 trunk, attention in segments of 2:", 2);
        serve_run(g, path, sy);
        footprint_check(g, path, sy);
        loader_errors(g, path, sy);
        std::remove(path.c_str());
    }
    for (const Variant v : {Variant{quant::kC3Q4DtypeQ4G32, "Q4G32 trunk:"}, Variant{quant::kC3Q4DtypeFP32, "FP32 trunk:"}}) {
        Synth sy;
        die_if(!build_synth(path, v.dtype, 0xC30000u + v.dtype, sy, err), "synthetic pack: " + err);
        parity_run(g, path, sy, mt::kC3MetalKvBF16, 3, false, v.name);
        std::remove(path.c_str());
    }
    std::printf("[c3-metal-engine] %d checks, %d failed.  Synthetic weights only: no real .c3q pack was loaded.\n", g_checks,
                g_failed);
    return g_failed == 0 ? 0 : 1;
}
