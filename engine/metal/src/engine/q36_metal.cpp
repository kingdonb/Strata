// metal/src/engine/q36_metal.cpp - Metal execution engine for Qwen3.6-35B-A3B (qwen35moe).
#include "strata/qwen35/engine.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "mtl_rt.h"
#include "q36_prefix_plan.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::qwen35 {

namespace {

enum : int {
    T_F32 = 0,
    T_F16 = 1,
    T_Q8_0 = 8,
    T_Q2_K = 10,
    T_Q3_K = 11,
    T_Q4_K = 12,
    T_Q5_K = 13,
    T_Q6_K = 14,
    T_IQ2_XS = 17,
    T_IQ3_XXS = 18,
    T_IQ4_XS = 23,
    T_BF16 = 30
};

struct GemvParam {
    uint64_t row_bytes = 0;
    uint64_t expert_bytes = 0;
    int32_t n_in = 0;
    int32_t n_out = 0;
    uint64_t x_stride = 0;
};

struct Tensor {
    mtl::Buffer b;
    size_t offset = 0;
    int type = -1;
    std::vector<int64_t> shape;
    size_t row_bytes = 0;
};

size_t row_bytes_of(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!strata::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

float h2f_host(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) return (s ? -1.f : 1.f) * std::ldexp((float) m, -24);
    const uint32_t f = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}

struct Model {
    strata::core::ModelGeometry g;
    int64_t top_k = 8;
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64;
    std::map<std::string, Tensor> t;
    std::map<std::string, mtl::Buffer> f32;

    const Tensor& W(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) {
            std::fprintf(stderr, "q36_metal: missing tensor %s\n", n.c_str());
            std::exit(1);
        }
        return it->second;
    }
    const mtl::Buffer& F(const std::string& n) const {
        auto it = f32.find(n);
        if (it == f32.end()) {
            std::fprintf(stderr, "q36_metal: missing vector %s\n", n.c_str());
            std::exit(1);
        }
        return it->second;
    }
};

struct State {
    int ctx = 4096, pos = 0;
    mtl::Buffer x, h, y, qkv, z, alpha, beta, conv_out, gdn_out, qg, k, v, q, gate, att, router, eg, eu, eh, ey, sg, su, sh, sy, sgate, wts, logits;
    mtl::Buffer ids;
    mtl::Buffer sk_pacc, sk_pm, sk_pl;   // split-K attention partials (k_attn_sk_part / k_attn_sk_merge)
    mtl::Buffer gqa_scr;                 // GQA-folded scores, [head][cell] (k_attn_gqa_part / k_attn_gqa_merge)
    // prompt-chunk buffers (allocated when --prefill is on; CT = the chunk size)
    mtl::Buffer toks_c, xc, hc, yc, qkv_c, z_c, alpha_c, beta_c, conv_out_c, gdn_out_c, qg_c, k_c, v_c, q_c, gate_c, att_c;
    mtl::Buffer router_c, ids_c, wts_c, scr, srt_in_gu, srt_in_d, pos_c;
    mtl::Buffer eg_c, eu_c, eh_c, ey_c, sg_c, su_c, sh_c, sy_c, sgate_c;
    mtl::Buffer hg_c, ident_c;   // the gathered expert input rows ((t,k)-ordered) + the identity entry map
    // The chunk GDN's WY form's scratch (STRATA_Q36M_GDN_WY=1): the prep's normalized q/k, v and gates,
    // then cprep's U/W/lgo and cstate's delta - sized for this run's largest chunk, shared across layers
    // (one command buffer per layer orders the reuse).
    mtl::Buffer gqn_c, gkn_c, gvc_c, ggb_c, gU_c, gW_c, glgo_c, gdelta_c;
    // The MMA dense path's fp16 staging (STRATA_Q36M_DENSE_MMA=1): the chunk's X rows and one weight
    // arena reused per matrix (the per-layer graph's dispatches are barrier-ordered, so no ping-pong).
    mtl::Buffer xh_c, wh_c;
    std::vector<mtl::Buffer> conv_state, S, kc, vc;
    // MTP speculative decoding (--mtp N): the draft block's own KV cache (it is a full-attention
    // layer), the verify window's scratch recurrent states (copied from the real S/conv before each
    // window - the checkpoint - so the real states stay at the accept point whatever the window
    // accepts), and the draft/window scratch.
    mtl::Buffer mtp_kc, mtp_vc;
    std::vector<mtl::Buffer> S_win, conv_win;
    mtl::Buffer mtp_cat, hmtp, hlast, hmain_w, mtp_logits, logits_w;

    void reset() {
        pos = 0;
        for (auto& b : conv_state) if (b.ptr) std::memset(b.ptr, 0, b.bytes);
        for (auto& b : S) if (b.ptr) std::memset(b.ptr, 0, b.bytes);
        for (auto& b : kc) if (b.ptr) std::memset(b.ptr, 0, b.bytes);
        for (auto& b : vc) if (b.ptr) std::memset(b.ptr, 0, b.bytes);
        for (auto& b : conv_win) if (b.ptr) std::memset(b.ptr, 0, b.bytes);
        for (auto& b : S_win) if (b.ptr) std::memset(b.ptr, 0, b.bytes);
        if (mtp_kc.ptr) std::memset(mtp_kc.ptr, 0, mtp_kc.bytes);
        if (mtp_vc.ptr) std::memset(mtp_vc.ptr, 0, mtp_vc.bytes);
        if (hlast.ptr) std::memset(hlast.ptr, 0, hlast.bytes);
    }

    // STRATA_Q36M_ZERO_STATE / STRATA_Q36M_POISON_STATE diagnostics: fill every scratch buffer at
    // each request's start with 0x00 or 0xff.  Zeros: under the no-stale-read invariant a semantic
    // no-op; a ladder that becomes deterministic under it names the bug's class - some kernel reads
    // scratch nothing wrote this run (the 38-stage harness cannot see that class: its fresh buffers
    // read as zeros either way).  0xff: every float reads as a quiet NaN and every int as -1, so a
    // stale read poisons the state visibly - the trace's first NaN layer names the kernel.  ident_c
    // is excluded - the host writes its identity map once at load and nothing rewrites it.
    void fill_scratch(unsigned char byte) {
        for (mtl::Buffer* b : {&x, &h, &y, &qkv, &z, &alpha, &beta, &conv_out, &gdn_out, &qg, &k, &v, &q,
                               &gate, &att, &router, &eg, &eu, &eh, &ey, &sg, &su, &sh, &sy, &sgate, &wts,
                               &ids, &logits, &sk_pacc, &sk_pm, &sk_pl,
                               &toks_c, &xc, &hc, &yc, &qkv_c, &z_c, &alpha_c, &beta_c, &conv_out_c,
                               &gdn_out_c, &qg_c, &k_c, &v_c, &q_c, &gate_c, &att_c, &router_c, &ids_c,
                               &wts_c, &scr, &srt_in_gu, &srt_in_d, &pos_c, &eg_c, &eu_c, &eh_c, &ey_c,
                               &sg_c, &su_c, &sh_c, &sy_c, &sgate_c, &hg_c,
                               &mtp_cat, &hmtp, &hlast, &hmain_w, &mtp_logits, &logits_w})
            if (b->ptr) std::memset(b->ptr, 0, b->bytes);
        for (auto& b : S_win) if (b.ptr) std::memset(b.ptr, 0, b.bytes);
        for (auto& b : conv_win) if (b.ptr) std::memset(b.ptr, 0, b.bytes);
    }
};

std::string L(int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; }

bool env_flag(const char* name) {
    const char* e = std::getenv(name);
    return e && *e && std::atoi(e) != 0;
}

// The chunk GDN's WY form (STRATA_Q36M_GDN_WY=1): read once per process (the first caller initializes
// the static), so the MTP verify window and its commit re-run can never take different paths mid-run,
// and every dispatch site sees the same choice.  With the knob off, the released k_gdn_chunk runs.
bool q36_gdn_wy() {
    static const bool v = env_flag("STRATA_Q36M_GDN_WY");
    return v;
}

// The chunk's dense projections on the matrix units (STRATA_Q36M_DENSE_MMA=1): read once per process,
// same reasoning as the WY knob - verify windows and commits must not mix paths.
bool q36_dense_mma() {
    static const bool v = env_flag("STRATA_Q36M_DENSE_MMA");
    return v;
}

// The chunk path's split-K attention row blocking (STRATA_Q36M_ATTN_ROWS=B): B token rows per
// part/merge dispatch pair instead of one - the same row-blocked SK pair, dispatches / B per chunk.
// Read once per process (the WY/MMA pattern) so the MTP verify window never mixes row-block sizes.
// Unset or <= 0 keeps the released per-row dispatches.  The B * H <= SK_ROWS_MAX guard sits in run()
// beside the fold's guards (it needs the model's H).
int q36_attn_rows() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q36M_ATTN_ROWS");
        const int b = e && *e ? std::atoi(e) : 1;
        return b < 1 ? 1 : b;
    }();
    return v;
}

// The dispatch tally's stderr line (T13, folded into T9-r1): one line per chunk with the per-bucket
// counts the Context tallied at the encode choke point.  The env is read once here too (the Context
// reads the same process env once at startup); unset, nothing is counted and no line prints.
bool q36_dispatch_log() {
    static const bool v = env_flag("STRATA_Q36M_DISPATCH_LOG");
    return v;
}

// The chunk GDN's WY form's 32-token width (q36.metal's GDN_GC); the state size it assumes (128) is
// guarded at startup.
constexpr int WY_GC = 32;
constexpr int WY_S = 128;

// q36_dense.metal's DqArgs (constant buffer 2 of dq_f16_<type>) and GemmArgs (buffer 3 of gemm_f16),
// copied from dense_mm.metal / prompt_chain.inc's Pc structs; keep in step.
struct DqArgs {
    uint32_t n_in;
    uint32_t n_out;
    uint32_t row_bytes;
    uint32_t perm;
};
struct GemmArgs {
    int M, N, K;
    int pad;
};

// units per 128-wide chunk per format (prompt_chain.inc's pc_unit_of, narrowed to the types the q36
// dense matrices take; the dq_f16 grid divides by it - fmt<F>::UNIT in quant.metal)
int q36_unit_of(int t) {
    return t == T_F32 || t == T_BF16 || t == T_IQ2_XS || t == T_IQ3_XXS ? 16 : 32;
}

// Debug-trace sums (STRATA_Q36M_TRACE=1): rows summed in order, each row's sum accumulated in index order.
// The decode path prints one line per (token, cut); tools/qwen35/q36_trace_cmp.py sums those over the
// chunk's token range in token order, which reproduces the chunk path's accumulation exactly - so equal
// states print bit-equal doubles, and the first mismatching cut names the diverging dispatch.
static double trace_rows(const float* p, size_t rows, size_t width) {
    double s = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        double rs = 0.0;
        for (size_t i = 0; i < width; ++i) rs += p[r * width + i];
        s += rs;
    }
    return s;
}

// FNV-1a over the region's raw bytes: float SUMS absorb a 1-ulp change of one element below the
// sum's own ulp, so the TRACE D/C layer checksums are blind to exactly the ulp-scale perturbation
// the chunk path hunts (round 20's lesson: "LAYERS: all bit-identical" held while the tokens
// flipped).  The hash makes ulp-scale divergence visible, and per-token hashes localize it to
// (layer, token).  fnv_offset_basis = 0xcbf29ce484222325, prime = 0x100000001b3.
static unsigned long long trace_fnv(const float* p, size_t n) {
    unsigned long long h = 0xcbf29ce484222325ull;
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n * 4; ++i) {
        h ^= (unsigned long long) b[i];
        h *= 0x100000001b3ull;
    }
    return h;
}
// an entry-major buffer's rows in (token, slot) order through the placement table
static double trace_rows_pos(const float* p, const int* pos, int n_ent, size_t width) {
    double s = 0.0;
    for (int i = 0; i < n_ent; ++i) {
        const float* row = p + (size_t) pos[i] * width;
        double rs = 0.0;
        for (size_t j = 0; j < width; ++j) rs += row[j];
        s += rs;
    }
    return s;
}

// k_attn's scores are threadgroup memory, capped at 32 KB: 8,192 cells.  Above that (or forced by
// STRATA_Q36M_ATTN_SK, the parity knob) the split-K kernels take over; SK_HD must be the head_dim.
constexpr int SK_CELLS = 256;
constexpr int SK_HD = 256;         // the split-K (and folded) kernels' head_dim; the host refuses anything else
constexpr int SK_ROWS_MAX = 256;   // query rows per split-K dispatch (decode: n_head; prompt chunks row-block)
constexpr int SK_TG_CAP = 8192;    // the longest context the plain k_attn path serves

struct Pipelines {
    int lib = -1;
    mtl::Buffer dummy_ids;
    mtl::Pipeline p_rms, p_conv, p_gdn_gb, p_gdn, p_gated_norm, p_attn_prep, p_attn, p_swiglu, p_add, p_moe_sum, p_topk_router;
    mtl::Pipeline p_attn_sk_part, p_attn_sk_merge;
    mtl::Pipeline p_attn_gqa_part, p_attn_gqa_merge, p_attn_sk_part_gqa;   // the GQA-folded kernels
    // --kv-f16 (init_kv_f16): the same seven KV kernels from a second runtime compile with STRATA_KV_F16
    // defined - same names, same arity, half caches.  Only flagged runs pay the ~1-2 s compile; the
    // default lib and every pipeline above are untouched otherwise.
    bool kv_f16 = false;
    int lib_f16 = -1;
    mtl::Pipeline p_attn_prep_f16, p_attn_f16, p_attn_sk_part_f16;
    mtl::Pipeline p_attn_gqa_part_f16, p_attn_gqa_merge_f16, p_attn_sk_part_gqa_f16;
    mtl::Pipeline p_attn_prep_c_f16;
    // prompt-chunk pipelines (init_prompt, when --prefill is on)
    std::map<int, mtl::Pipeline> p_emb_c, p_gemv_c, p_expc;
    mtl::Pipeline p_route_c, p_tables, p_moe_sum_c, p_conv_c, p_gdn_c, p_gated_norm_c, p_attn_prep_c;
    mtl::Pipeline p_gdn_prep_c, p_gdn_cprep_c, p_gdn_cstate_c, p_gdn_cout_c;   // the WY form (STRATA_Q36M_GDN_WY=1)
    // --dense-mma (init_dense_mma): the chunk's dense projections dequantized to fp16 once per chunk
    // and multiplied on the matrix units (q36_dense.metal, the dense_mm.metal donor + three more dq
    // types).  A third runtime compile, paid only when the flag is set; types without a dq pipeline
    // fall back to k_gemv_c per matrix.
    bool dense_mma = false;
    int lib_mma = -1;
    std::map<int, mtl::Pipeline> p_dq_c;
    mtl::Pipeline p_act16, p_gemm_64_64, p_gemm_64_32;
    mtl::Pipeline p_gather_t;
    mtl::Buffer zero_ids;   // nt zeros: the decode lpr8's per-token dummy expert id (chunk dense products)
    std::map<int, mtl::Pipeline> p_gemv;
    std::map<int, mtl::Pipeline> p_gemv_lpr8;
    std::map<int, mtl::Pipeline> p_row;

    void init(mtl::Context& cx) {
        dummy_ids = cx.alloc(sizeof(int));
        *(dummy_ids.as<int>()) = 0;

        lib = cx.compile({"quant.metal", "q36.metal"});
        p_rms = cx.pipeline(lib, "k_rms");
        p_conv = cx.pipeline(lib, "k_conv");
        p_gdn_gb = cx.pipeline(lib, "k_gdn_gb");
        p_gdn = cx.pipeline(lib, "k_gdn");
        p_gated_norm = cx.pipeline(lib, "k_gated_norm");
        p_attn_prep = cx.pipeline(lib, "k_attn_prep");
        p_attn = cx.pipeline(lib, "k_attn");
        p_attn_sk_part = cx.pipeline(lib, "k_attn_sk_part");
        p_attn_sk_merge = cx.pipeline(lib, "k_attn_sk_merge");
        p_attn_gqa_part = cx.pipeline(lib, "k_attn_gqa_part");
        p_attn_gqa_merge = cx.pipeline(lib, "k_attn_gqa_merge");
        p_attn_sk_part_gqa = cx.pipeline(lib, "k_attn_sk_part_gqa");
        p_swiglu = cx.pipeline(lib, "k_swiglu");
        p_add = cx.pipeline(lib, "k_add");
        p_moe_sum = cx.pipeline(lib, "k_moe_sum");
        p_topk_router = cx.pipeline(lib, "k_topk_router");

        auto get_gemv = [&](int ty, const char* fn) {
            p_gemv[ty] = cx.pipeline(lib, fn, mtl::Constants().b(23, true));
        };
        auto get_gemv_lpr8 = [&](int ty, const char* fn) {
            p_gemv_lpr8[ty] = cx.pipeline(lib, fn, mtl::Constants().b(23, true));
        };
        auto get_row = [&](int ty, const char* fn) {
            p_row[ty] = cx.pipeline(lib, fn, mtl::Constants().b(23, true));
        };

        get_gemv(T_F32, "k_gemv_T_F32");
        get_gemv(T_BF16, "k_gemv_T_BF16");
        get_gemv(T_Q8_0, "k_gemv_T_Q8_0");
        get_gemv(T_Q2_K, "k_gemv_T_Q2_K");
        get_gemv(T_Q3_K, "k_gemv_T_Q3_K");
        get_gemv(T_Q4_K, "k_gemv_T_Q4_K");
        get_gemv(T_Q5_K, "k_gemv_T_Q5_K");
        get_gemv(T_Q6_K, "k_gemv_T_Q6_K");
        get_gemv(T_IQ2_XS, "k_gemv_T_IQ2_XS");
        get_gemv(T_IQ3_XXS, "k_gemv_T_IQ3_XXS");
        get_gemv(T_IQ4_XS, "k_gemv_T_IQ4_XS");

        get_gemv_lpr8(T_Q4_K, "k_gemv_lpr8_T_Q4_K");
        get_gemv_lpr8(T_Q5_K, "k_gemv_lpr8_T_Q5_K");
        get_gemv_lpr8(T_Q6_K, "k_gemv_lpr8_T_Q6_K");
        get_gemv_lpr8(T_IQ2_XS, "k_gemv_lpr8_T_IQ2_XS");

        get_row(T_F32, "k_row_T_F32");
        get_row(T_BF16, "k_row_T_BF16");
        get_row(T_Q8_0, "k_row_T_Q8_0");
        get_row(T_Q3_K, "k_row_T_Q3_K");
        get_row(T_Q4_K, "k_row_T_Q4_K");
        get_row(T_Q5_K, "k_row_T_Q5_K");
        get_row(T_Q6_K, "k_row_T_Q6_K");
        get_row(T_IQ2_XS, "k_row_T_IQ2_XS");
        get_row(T_IQ3_XXS, "k_row_T_IQ3_XXS");
        get_row(T_IQ4_XS, "k_row_T_IQ4_XS");
    }

    // The STRATA_KV_F16 lib: the second runtime compile that --kv-f16 runs pay (the prelude define goes
    // through the hole mtl_rt's compile already has), then the seven KV-kernel pipelines from it.
    // Called from run() right after init() and only when the flag is set - the no-flag startup does
    // nothing extra, and k_attn_sk_merge stays on the default lib (it reads the float partials, not K/V).
    void init_kv_f16(mtl::Context& cx) {
        kv_f16 = true;
        lib_f16 = cx.compile({"quant.metal", "q36.metal"}, "#define STRATA_KV_F16 1\n");
        p_attn_prep_f16 = cx.pipeline(lib_f16, "k_attn_prep");
        p_attn_f16 = cx.pipeline(lib_f16, "k_attn");
        p_attn_sk_part_f16 = cx.pipeline(lib_f16, "k_attn_sk_part");
        p_attn_gqa_part_f16 = cx.pipeline(lib_f16, "k_attn_gqa_part");
        p_attn_gqa_merge_f16 = cx.pipeline(lib_f16, "k_attn_gqa_merge");
        p_attn_sk_part_gqa_f16 = cx.pipeline(lib_f16, "k_attn_sk_part_gqa");
        p_attn_prep_c_f16 = cx.pipeline(lib_f16, "k_attn_prep_chunk");
    }

    // The MMA dense lib (STRATA_Q36M_DENSE_MMA=1): the donor set quant + units + mma (DW<F>'s home) plus
    // q36_dense.metal - the act/dq/gemm kernels and the type->dq pipeline map the eligible matrices pick
    // from.  Called from run() only when the flag is set and the chunk path is on.
    void init_dense_mma(mtl::Context& cx) {
        dense_mma = true;
        lib_mma = cx.compile({"quant.metal", "units.metal", "mma.metal", "q36_dense.metal"});
        p_act16 = cx.pipeline(lib_mma, "act_f16");
        p_gemm_64_64 = cx.pipeline(lib_mma, "gemm_f16_64_64_4");
        p_gemm_64_32 = cx.pipeline(lib_mma, "gemm_f16_64_32_4");
        for (int ty : {T_F32, T_BF16, T_Q8_0, T_Q2_K, T_Q3_K, T_Q4_K, T_Q5_K, T_Q6_K, T_IQ2_XS, T_IQ3_XXS, T_IQ4_XS})
            p_dq_c[ty] = cx.pipeline(lib_mma, ("dq_f16_" + std::to_string(ty)).c_str());
    }

    // The prompt-chunk kernels (k_*_chunk / k_gemv_c / k_expc): compiled and created only when --prefill
    // turns the chunk path on, so the plain engine's startup does less and its behavior is unchanged.
    void init_prompt(mtl::Context& cx, int ct) {
        zero_ids = cx.alloc((size_t) ct * sizeof(int));   // alloc zeroes it
        auto get_emb_c = [&](int ty, const char* fn) { p_emb_c[ty] = cx.pipeline(lib, fn); };
        auto get_gemv_c = [&](int ty, const char* fn) { p_gemv_c[ty] = cx.pipeline(lib, fn); };
        auto get_expc = [&](int ty, const char* fn) { p_expc[ty] = cx.pipeline(lib, fn); };

        get_emb_c(T_F32, "k_emb_chunk_T_F32");
        get_emb_c(T_BF16, "k_emb_chunk_T_BF16");
        get_emb_c(T_Q8_0, "k_emb_chunk_T_Q8_0");
        get_emb_c(T_Q3_K, "k_emb_chunk_T_Q3_K");
        get_emb_c(T_Q4_K, "k_emb_chunk_T_Q4_K");
        get_emb_c(T_Q5_K, "k_emb_chunk_T_Q5_K");
        get_emb_c(T_Q6_K, "k_emb_chunk_T_Q6_K");
        get_emb_c(T_IQ2_XS, "k_emb_chunk_T_IQ2_XS");
        get_emb_c(T_IQ3_XXS, "k_emb_chunk_T_IQ3_XXS");
        get_emb_c(T_IQ4_XS, "k_emb_chunk_T_IQ4_XS");

        get_gemv_c(T_F32, "k_gemv_c_T_F32");
        get_gemv_c(T_BF16, "k_gemv_c_T_BF16");
        get_gemv_c(T_Q8_0, "k_gemv_c_T_Q8_0");
        get_gemv_c(T_Q2_K, "k_gemv_c_T_Q2_K");
        get_gemv_c(T_Q3_K, "k_gemv_c_T_Q3_K");
        get_gemv_c(T_Q4_K, "k_gemv_c_T_Q4_K");
        get_gemv_c(T_Q5_K, "k_gemv_c_T_Q5_K");
        get_gemv_c(T_Q6_K, "k_gemv_c_T_Q6_K");
        get_gemv_c(T_IQ2_XS, "k_gemv_c_T_IQ2_XS");
        get_gemv_c(T_IQ3_XXS, "k_gemv_c_T_IQ3_XXS");
        get_gemv_c(T_IQ4_XS, "k_gemv_c_T_IQ4_XS");

        get_expc(T_F32, "k_expc_T_F32");
        get_expc(T_BF16, "k_expc_T_BF16");
        get_expc(T_Q8_0, "k_expc_T_Q8_0");
        get_expc(T_Q3_K, "k_expc_T_Q3_K");
        get_expc(T_Q4_K, "k_expc_T_Q4_K");
        get_expc(T_Q5_K, "k_expc_T_Q5_K");
        get_expc(T_Q6_K, "k_expc_T_Q6_K");
        get_expc(T_IQ2_XS, "k_expc_T_IQ2_XS");
        get_expc(T_IQ3_XXS, "k_expc_T_IQ3_XXS");
        get_expc(T_IQ4_XS, "k_expc_T_IQ4_XS");

        p_route_c = cx.pipeline(lib, "k_route_chunk");
        p_tables = cx.pipeline(lib, "k_tables");
        p_gather_t = cx.pipeline(lib, "k_gather_t");
        p_moe_sum_c = cx.pipeline(lib, "k_moe_sum_chunk");
        p_conv_c = cx.pipeline(lib, "k_conv_chunk");
        p_gdn_c = cx.pipeline(lib, "k_gdn_chunk");
        p_gated_norm_c = cx.pipeline(lib, "k_gated_norm_chunk");
        p_attn_prep_c = cx.pipeline(lib, "k_attn_prep_chunk");
        // The WY form's four kernels, only when the knob is on - the no-knob startup compiles and
        // creates nothing extra, and its behavior is unchanged.
        if (q36_gdn_wy()) {
            p_gdn_prep_c = cx.pipeline(lib, "k_gdn_prep_c");
            p_gdn_cprep_c = cx.pipeline(lib, "k_gdn_cprep_c");
            p_gdn_cstate_c = cx.pipeline(lib, "k_gdn_cstate_c");
            p_gdn_cout_c = cx.pipeline(lib, "k_gdn_cout_c");
        }
    }
};

void push_gemv(std::vector<mtl::Dispatch>& ds, const Pipelines& pipes, const Tensor& w, const mtl::Buffer& x, const mtl::Buffer& y,
               const mtl::Buffer* ids = nullptr, int n_sel = 1, size_t x_stride = 0, bool barrier = true) {
    const int n_in = (int) w.shape[0], n_out = (int) w.shape[1];
    const size_t eb = w.shape.size() == 3 ? w.row_bytes * (size_t) w.shape[1] : 0;
    auto it = pipes.p_gemv.find(w.type);
    if (it == pipes.p_gemv.end()) {
        std::fprintf(stderr, "q36_metal: unhandled GEMV type %d\n", w.type);
        std::exit(1);
    }
    GemvParam p;
    p.row_bytes = w.row_bytes;
    p.expert_bytes = eb;
    p.n_in = n_in;
    p.n_out = n_out;
    p.x_stride = x_stride;

    mtl::Dispatch d;
    auto it_lpr8 = (n_in == 2048) ? pipes.p_gemv_lpr8.find(w.type) : pipes.p_gemv_lpr8.end();
    if (it_lpr8 != pipes.p_gemv_lpr8.end()) {
        d.p = &it_lpr8->second;
        d.grid[0] = (n_out + 15) / 16;
        d.grid[1] = n_sel;
        d.tg[0] = 128;
    } else {
        d.p = &it->second;
        d.grid[0] = (n_out + 7) / 8;
        d.grid[1] = n_sel;
        d.tg[0] = 256;
    }
    d.barrier = barrier;
    d.args = {mtl::Arg::B(w.b, w.offset), mtl::Arg::B(x), mtl::Arg::B(y),
              mtl::Arg::B(ids ? *ids : pipes.dummy_ids), mtl::Arg::V(p)};
    ds.push_back(d);
}

// The QSA attention rows - the dispatch sequence the token-by-token path runs at that position:
// k_attn (the one-pass threadgroup softmax) while the row's n_pos fits the 8,192-cell threadgroup
// score cap, the split-K pair above it (the round-2-verified decode form).  Per query row, except
// that the split-K rows block STRATA_Q36M_ATTN_ROWS token rows per part/merge pair (the same
// kernels; the chunk path's dispatch-count lever).  The chunk's earlier row-blocked split-K
// computed the online-softmax order, which differs from k_attn's by ulps and diverged the ladder
// from layer 3 (the first full-attention layer) with reproducible greedy flips.  Shared by both
// paths so the parity is structural, not mirrored.
static void push_qsa_attention(std::vector<mtl::Dispatch>& ds, const Pipelines& pipes, const State& s,
                               const mtl::Buffer& q, const mtl::Buffer& gate, const mtl::Buffer& att,
                               const mtl::Buffer& kc, const mtl::Buffer& vc,
                               int H, int HKV, int D, bool sk_force, int rows, int64_t pos0) {
    const float scale = 1.0f / std::sqrt((float) D);
    // The GQA fold (STRATA_Q36M_ATTN_GQA=1) replaces whichever kernels this row's length selects: the
    // k_attn pair below the 8,192-cell cap, the split-K part above it (the merge is common).  Read at
    // the point of use like STRATA_Q36M_TRACE, so every push_qsa_attention caller - decode, chunk
    // rows, the MTP draft rows - gets the fold with no threading to miss; run() reads the same env
    // once for the startup guard and the score scratch.
    const bool gqa = env_flag("STRATA_Q36M_ATTN_GQA");
    const bool kf = pipes.kv_f16;   // --kv-f16: the reader pipelines come from the STRATA_KV_F16 lib
    const int HG = H / HKV;
    const int attn_rows = q36_attn_rows();   // read once per process: B token rows per SK dispatch
    int i = 0;
    while (i < rows) {
        const int n_pos = (int) pos0 + i + 1;
        if (sk_force || n_pos > SK_TG_CAP) {
            if (D != 256) {
                std::fprintf(stderr, "q36_metal: split-K attention needs head_dim 256, model has %d\n", D);
                std::exit(1);
            }
            // The row block (STRATA_Q36M_ATTN_ROWS, the knob's B): B consecutive SK-eligible token rows
            // per part/merge pair - the released per-row dispatches at B = 1.  Rows under the 8,192 cap
            // stay on k_attn, so a block ends at the cap boundary too; the block's n_chunk is its LAST
            // row's count (the part kernel skips chunks past each row's own npos and the merge folds
            // only c < nc, so the unchanged kernels see exactly the per-row forms' partials).
            int nb = 1;
            while (nb < attn_rows && i + nb < rows && (sk_force || pos0 + i + nb + 1 > SK_TG_CAP)) ++nb;
            const int n_chunk = ((int) pos0 + i + nb + SK_CELLS - 1) / SK_CELLS;
            mtl::Dispatch d;
            d.p = gqa ? (kf ? &pipes.p_attn_sk_part_gqa_f16 : &pipes.p_attn_sk_part_gqa)
                      : (kf ? &pipes.p_attn_sk_part_f16 : &pipes.p_attn_sk_part);
            d.args = {mtl::Arg::B(q), mtl::Arg::B(kc), mtl::Arg::B(vc),
                      mtl::Arg::V(H), mtl::Arg::V(HKV), mtl::Arg::V(s.ctx), mtl::Arg::V(scale),
                      mtl::Arg::V(n_chunk), mtl::Arg::V((int) pos0), mtl::Arg::V(i * H),
                      mtl::Arg::B(s.sk_pacc), mtl::Arg::B(s.sk_pm), mtl::Arg::B(s.sk_pl)};
            d.grid[0] = (uint32_t) n_chunk;
            if (gqa) {   // folded: one threadgroup per (KV-head group, token row); g.z is the token row
                d.grid[1] = (uint32_t) HKV;
                d.grid[2] = (uint32_t) nb;
                d.tg_mem = (uint32_t)((size_t) HG * (SK_HD + 8 + SK_CELLS) * sizeof(float));
            } else {     // unfolded: one threadgroup per (chunk, query row); row = row0 + g.y
                d.grid[1] = (uint32_t)(nb * H);
            }
            d.tg[0] = SK_CELLS;
            d.barrier = true;
            ds.push_back(d);
            mtl::Dispatch dm;
            dm.p = &pipes.p_attn_sk_merge;
            dm.args = {mtl::Arg::B(s.sk_pacc), mtl::Arg::B(s.sk_pm), mtl::Arg::B(s.sk_pl), mtl::Arg::B(gate),
                       mtl::Arg::B(att), mtl::Arg::V(H), mtl::Arg::V(n_chunk), mtl::Arg::V((int) pos0),
                       mtl::Arg::V(i * H)};
            dm.grid[0] = (uint32_t)(nb * H);
            dm.tg[0] = SK_CELLS;
            dm.barrier = true;
            ds.push_back(dm);
            i += nb;
        } else if (gqa) {
            // the folded k_attn pair: scores of the whole KV-head group to scratch (one K read),
            // then the per-head one-pass softmax + P.V against one V read - k_attn's exact
            // arithmetic per head, see the kernels' contract comment
            mtl::Dispatch d;
            d.p = kf ? &pipes.p_attn_gqa_part_f16 : &pipes.p_attn_gqa_part;
            d.args = {mtl::Arg::B(q, 4 * (size_t) i * H * D), mtl::Arg::B(kc), mtl::Arg::B(s.gqa_scr),
                      mtl::Arg::V(H), mtl::Arg::V(HKV), mtl::Arg::V(D), mtl::Arg::V(n_pos), mtl::Arg::V(s.ctx),
                      mtl::Arg::V(scale)};
            d.grid[0] = (uint32_t) HKV;
            d.grid[1] = (uint32_t)((n_pos + 127) / 128);   // one 128-cell tile per threadgroup
            d.tg[0] = 128;
            d.tg_mem = (uint32_t)((size_t) HG * D * sizeof(float));
            d.barrier = true;
            ds.push_back(d);
            mtl::Dispatch dm;
            dm.p = kf ? &pipes.p_attn_gqa_merge_f16 : &pipes.p_attn_gqa_merge;
            dm.args = {mtl::Arg::B(vc), mtl::Arg::B(gate, 4 * (size_t) i * H * D), mtl::Arg::B(s.gqa_scr),
                       mtl::Arg::B(att, 4 * (size_t) i * H * D), mtl::Arg::V(H), mtl::Arg::V(HKV),
                       mtl::Arg::V(D), mtl::Arg::V(n_pos), mtl::Arg::V(s.ctx)};
            dm.grid[0] = (uint32_t) HKV;
            dm.grid[1] = (uint32_t) HG;   // one threadgroup per (KV head, query head)
            dm.tg[0] = 128;
            dm.tg_mem = (uint32_t)(n_pos * sizeof(float));
            dm.barrier = true;
            ds.push_back(dm);
            ++i;
        } else {
            mtl::Dispatch d;
            d.p = kf ? &pipes.p_attn_f16 : &pipes.p_attn;
            d.args = {mtl::Arg::B(q, 4 * (size_t) i * H * D), mtl::Arg::B(kc), mtl::Arg::B(vc),
                      mtl::Arg::B(gate, 4 * (size_t) i * H * D), mtl::Arg::B(att, 4 * (size_t) i * H * D),
                      mtl::Arg::V(H), mtl::Arg::V(HKV), mtl::Arg::V(D), mtl::Arg::V(n_pos), mtl::Arg::V(s.ctx),
                      mtl::Arg::V(scale)};
            d.grid[0] = (uint32_t) H;
            d.tg[0] = 128;
            d.tg_mem = (uint32_t)(n_pos * sizeof(float));
            d.barrier = true;
            ds.push_back(d);
            ++i;
        }
    }
}

void forward_token(mtl::Context& cx, const Pipelines& pipes, const Model& m, State& s, int tok, std::vector<int>& ids_host, bool sk_force = false, bool prompt_step = false) {
    const auto& g = m.g;
    const int N = (int) g.n_embd, K = (int) m.top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
    const bool tr = prompt_step && env_flag("STRATA_Q36M_TRACE");   // debug: per-layer sub-graphs + checksums

    std::vector<mtl::Dispatch> ds;
    if (tr && s.pos == 0) std::fprintf(stderr, "TRACE BEGIN D\n");

    // Embedding lookup
    {
        const Tensor& e = m.W("token_embd.weight");
        auto it = pipes.p_row.find(e.type);
        if (it == pipes.p_row.end()) {
            std::fprintf(stderr, "q36_metal: unhandled token_embd type %d\n", e.type);
            std::exit(1);
        }
        const uint64_t rb = e.row_bytes;
        const int tok_row = tok;
        const int n_emb = N;
        mtl::Dispatch d;
        d.p = &it->second;
        d.args = {mtl::Arg::B(e.b, e.offset), mtl::Arg::B(s.x), mtl::Arg::V(rb), mtl::Arg::V(tok_row), mtl::Arg::V(n_emb)};
        d.grid[0] = 16;
        d.tg[0] = 128;
        ds.push_back(d);
    }
    if (tr) {   // debug cut G0: the embedding rows (type= prints the token_embd GGUF type id)
        cx.run_graph(ds);
        ds.clear();
        std::fprintf(stderr, "TRACE G0 pos=%d L=-1 x=%.17g embtype=%d\n", (int) s.pos,
                     trace_rows((const float*) s.x.ptr, 1, (size_t) N), (int) m.W("token_embd.weight").type);
    }

    for (int64_t l = 0; l < g.n_layers; ++l) {
        // RMSNorm
        {
            const int n_val = N;
            const float eps_val = m.eps;
            mtl::Dispatch d;
            d.p = &pipes.p_rms;
            d.args = {mtl::Arg::B(s.x), mtl::Arg::B(m.F(L(l, "attn_norm.weight"))), mtl::Arg::B(s.h), mtl::Arg::V(n_val), mtl::Arg::V(eps_val)};
            d.grid[0] = 1;
            d.tg[0] = 128;
            ds.push_back(d);
        }

        if (!strata::core::is_qsa_layer(g, l)) {
            const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, D = (int) g.ssm_state_size;
            const int C = (int) g.ssm_conv_channels;
            push_gemv(ds, pipes, m.W(L(l, "attn_qkv.weight")), s.h, s.qkv, nullptr, 1, 0, true);
            push_gemv(ds, pipes, m.W(L(l, "attn_gate.weight")), s.h, s.z, nullptr, 1, 0, false);
            push_gemv(ds, pipes, m.W(L(l, "ssm_beta.weight")), s.h, s.beta, nullptr, 1, 0, false);
            push_gemv(ds, pipes, m.W(L(l, "ssm_alpha.weight")), s.h, s.alpha, nullptr, 1, 0, false);
            if (tr && l == 0) {   // debug cut G1: the four projections
                cx.run_graph(ds);
                ds.clear();
                std::fprintf(stderr, "TRACE G1 pos=%d L=0 qkv=%.17g z=%.17g al=%.17g be=%.17g\n", (int) s.pos,
                             trace_rows((const float*) s.qkv.ptr, 1, (size_t) C),
                             trace_rows((const float*) s.z.ptr, 1, (size_t) g.ssm_value_dim),
                             trace_rows((const float*) s.alpha.ptr, 1, (size_t) HV),
                             trace_rows((const float*) s.beta.ptr, 1, (size_t) HV));
            }

            // Conv
            {
                const int C_val = C, K_val = (int) g.ssm_d_conv;
                mtl::Dispatch d;
                d.p = &pipes.p_conv;
                d.args = {mtl::Arg::B(s.qkv), mtl::Arg::B(s.conv_state[l]), mtl::Arg::B(m.F(L(l, "ssm_conv1d.weight"))),
                          mtl::Arg::B(s.conv_out), mtl::Arg::V(C_val), mtl::Arg::V(K_val)};
                d.grid[0] = (C + 127) / 128;
                d.tg[0] = 128;
                d.barrier = true;
                ds.push_back(d);
            }
            if (tr && l == 0) {   // debug cut G2: the conv outputs + the conv history it left
                cx.run_graph(ds);
                ds.clear();
                std::fprintf(stderr, "TRACE G2 pos=%d L=0 co=%.17g cst=%.17g\n", (int) s.pos,
                             trace_rows((const float*) s.conv_out.ptr, 1, (size_t) C),
                             trace_rows((const float*) s.conv_state[l].ptr, 1, s.conv_state[l].bytes / 4));
            }
            // GDN step
            {
                const int HK_val = HK, D_val = D;
                const float eps_val = m.eps;
                mtl::Dispatch d;
                d.p = &pipes.p_gdn;
                d.args = {mtl::Arg::B(s.conv_out), mtl::Arg::B(s.alpha), mtl::Arg::B(m.F(L(l, "ssm_dt.bias"))),
                          mtl::Arg::B(m.F(L(l, "ssm_a"))), mtl::Arg::B(s.beta), mtl::Arg::B(s.S[l]),
                          mtl::Arg::B(s.gdn_out), mtl::Arg::V(HK_val), mtl::Arg::V(D_val), mtl::Arg::V(eps_val)};
                d.grid[0] = HV;
                d.tg[0] = 128;
                d.barrier = true;
                ds.push_back(d);
            }
            if (tr && l == 0) {   // debug cut G3: the delta rule's outputs + the state it left
                cx.run_graph(ds);
                ds.clear();
                std::fprintf(stderr, "TRACE G3 pos=%d L=0 go=%.17g sst=%.17g\n", (int) s.pos,
                             trace_rows((const float*) s.gdn_out.ptr, 1, (size_t) g.ssm_value_dim),
                             trace_rows((const float*) s.S[l].ptr, 1, s.S[l].bytes / 4));
            }
            // Gated norm
            {
                const int D_val = D;
                const float eps_val = m.eps;
                mtl::Dispatch d;
                d.p = &pipes.p_gated_norm;
                d.args = {mtl::Arg::B(s.gdn_out), mtl::Arg::B(m.F(L(l, "ssm_norm.weight"))), mtl::Arg::B(s.z),
                          mtl::Arg::V(D_val), mtl::Arg::V(eps_val)};
                d.grid[0] = HV;
                d.tg[0] = 128;
                d.barrier = true;
                ds.push_back(d);
            }
            push_gemv(ds, pipes, m.W(L(l, "ssm_out.weight")), s.gdn_out, s.y, nullptr, 1, 0, true);
            if (tr && l == 0) {   // debug cut G4: the gated norm's z and the mixer output y
                cx.run_graph(ds);
                ds.clear();
                std::fprintf(stderr, "TRACE G4 pos=%d L=0 z=%.17g y=%.17g\n", (int) s.pos,
                             trace_rows((const float*) s.z.ptr, 1, (size_t) g.ssm_value_dim),
                             trace_rows((const float*) s.y.ptr, 1, (size_t) N));
            }
        } else {
            const int H = (int) g.n_head, HKV = (int) g.n_head_kv, D = (int) g.head_dim;
            push_gemv(ds, pipes, m.W(L(l, "attn_q.weight")), s.h, s.qg, nullptr, 1, 0, true);
            push_gemv(ds, pipes, m.W(L(l, "attn_k.weight")), s.h, s.k, nullptr, 1, 0, false);
            push_gemv(ds, pipes, m.W(L(l, "attn_v.weight")), s.h, s.v, nullptr, 1, 0, false);

            // Attn prep
            {
                const int H_val = H, D_val = D, n_rot_val = m.n_rot, pos_val = s.pos, ctx_val = s.ctx;
                const float base_val = m.rope_base, eps_val = m.eps;
                mtl::Dispatch d;
                d.p = pipes.kv_f16 ? &pipes.p_attn_prep_f16 : &pipes.p_attn_prep;
                d.args = {mtl::Arg::B(s.qg), mtl::Arg::B(s.k), mtl::Arg::B(s.v),
                          mtl::Arg::B(m.F(L(l, "attn_q_norm.weight"))), mtl::Arg::B(m.F(L(l, "attn_k_norm.weight"))),
                          mtl::Arg::B(s.q), mtl::Arg::B(s.gate), mtl::Arg::B(s.kc[l]), mtl::Arg::B(s.vc[l]),
                          mtl::Arg::V(H_val), mtl::Arg::V(D_val), mtl::Arg::V(n_rot_val), mtl::Arg::V(pos_val),
                          mtl::Arg::V(ctx_val), mtl::Arg::V(base_val), mtl::Arg::V(eps_val)};
                d.grid[0] = H + HKV;
                d.tg[0] = 128;
                d.barrier = true;
                ds.push_back(d);
            }
            // Attn: the decode's per-row dispatch sequence, shared with the chunk path via
            // push_qsa_attention (k_attn under the 8,192-cell ceiling, the split-K pair above it, or
            // forced by STRATA_Q36M_ATTN_SK=1, the parity knob)
            push_qsa_attention(ds, pipes, s, s.q, s.gate, s.att, s.kc[l], s.vc[l], H, HKV, D, sk_force, 1,
                               s.pos);
            push_gemv(ds, pipes, m.W(L(l, "attn_output.weight")), s.att, s.y, nullptr, 1, 0, true);
        }

        // Add
        {
            const int N_val = N;
            mtl::Dispatch d;
            d.p = &pipes.p_add;
            d.args = {mtl::Arg::B(s.x), mtl::Arg::B(s.y), mtl::Arg::V(N_val)};
            d.grid[0] = (N + 127) / 128;
            d.tg[0] = 128;
            d.barrier = true;
            ds.push_back(d);
        }
        if (tr && l == 0) {   // debug cut G5: the residual after the mixer's add
            cx.run_graph(ds);
            ds.clear();
            std::fprintf(stderr, "TRACE G5 pos=%d L=0 x=%.17g\n", (int) s.pos,
                         trace_rows((const float*) s.x.ptr, 1, (size_t) N));
        }

        // Post norm
        {
            const int n_val = N;
            const float eps_val = m.eps;
            mtl::Dispatch d;
            d.p = &pipes.p_rms;
            d.args = {mtl::Arg::B(s.x), mtl::Arg::B(m.F(L(l, "post_attention_norm.weight"))), mtl::Arg::B(s.h), mtl::Arg::V(n_val), mtl::Arg::V(eps_val)};
            d.grid[0] = 1;
            d.tg[0] = 128;
            d.barrier = true;
            ds.push_back(d);
        }
        if (tr && l == 0) {   // debug cut G6: the post-norm rows the MoE reads
            cx.run_graph(ds);
            ds.clear();
            std::fprintf(stderr, "TRACE G6 pos=%d L=0 h=%.17g\n", (int) s.pos,
                         trace_rows((const float*) s.h.ptr, 1, (size_t) N));
        }

        // Router
        push_gemv(ds, pipes, m.W(L(l, "ffn_gate_inp.weight")), s.h, s.router, nullptr, 1, 0, true);

        // Top-K routing on GPU
        {
            const int n_exp = (int) g.n_expert;
            const int K_val = K;
            mtl::Dispatch d;
            d.p = &pipes.p_topk_router;
            d.args = {mtl::Arg::B(s.router), mtl::Arg::B(s.ids), mtl::Arg::B(s.wts),
                      mtl::Arg::V(n_exp), mtl::Arg::V(K_val)};
            d.grid[0] = 1;
            d.tg[0] = 32;
            d.barrier = true;
            ds.push_back(d);
        }
        if (tr && l == 0) {   // debug cut G7: the router logits and the top-k pick
            cx.run_graph(ds);
            ds.clear();
            std::fprintf(stderr, "TRACE G7 pos=%d L=0 ro=%.17g ids=%.17g wts=%.17g\n", (int) s.pos,
                         trace_rows((const float*) s.router.ptr, 1, (size_t) g.n_expert),
                         trace_rows((const float*) s.ids.ptr, 1, (size_t) K),
                         trace_rows((const float*) s.wts.ptr, 1, (size_t) K));
        }

        // Routed experts + Shared expert
        push_gemv(ds, pipes, m.W(L(l, "ffn_gate_exps.weight")), s.h, s.eg, &s.ids, K, 0, true);
        push_gemv(ds, pipes, m.W(L(l, "ffn_up_exps.weight")), s.h, s.eu, &s.ids, K, 0, false);
        push_gemv(ds, pipes, m.W(L(l, "ffn_gate_shexp.weight")), s.h, s.sg, nullptr, 1, 0, false);
        push_gemv(ds, pipes, m.W(L(l, "ffn_up_shexp.weight")), s.h, s.su, nullptr, 1, 0, false);
        {
            const int n_val = K * FF;
            mtl::Dispatch d;
            d.p = &pipes.p_swiglu;
            d.args = {mtl::Arg::B(s.eg), mtl::Arg::B(s.eu), mtl::Arg::B(s.eh), mtl::Arg::V(n_val)};
            d.grid[0] = (n_val + 127) / 128;
            d.tg[0] = 128;
            d.barrier = true;
            ds.push_back(d);
        }
        if (tr && l == 0) {   // debug cut G8: the routed experts' swiglu output
            cx.run_graph(ds);
            ds.clear();
            std::fprintf(stderr, "TRACE G8 pos=%d L=0 eh=%.17g\n", (int) s.pos,
                         trace_rows((const float*) s.eh.ptr, (size_t) K, (size_t) FF));
        }
        {
            const int n_val = FS;
            mtl::Dispatch d;
            d.p = &pipes.p_swiglu;
            d.args = {mtl::Arg::B(s.sg), mtl::Arg::B(s.su), mtl::Arg::B(s.sh), mtl::Arg::V(n_val)};
            d.grid[0] = (n_val + 127) / 128;
            d.tg[0] = 128;
            d.barrier = false;
            ds.push_back(d);
        }
        push_gemv(ds, pipes, m.W(L(l, "ffn_down_exps.weight")), s.eh, s.ey, &s.ids, K, FF, true);
        push_gemv(ds, pipes, m.W(L(l, "ffn_down_shexp.weight")), s.sh, s.sy, nullptr, 1, 0, false);
        push_gemv(ds, pipes, m.W(L(l, "ffn_gate_inp_shexp.weight")), s.h, s.sgate, nullptr, 1, 0, false);
        if (tr && l == 0) {   // debug cut G9: the down projections + the shared expert + its gate
            cx.run_graph(ds);
            ds.clear();
            std::fprintf(stderr, "TRACE G9 pos=%d L=0 sh=%.17g sy=%.17g sgate=%.17g ey=%.17g\n", (int) s.pos,
                         trace_rows((const float*) s.sh.ptr, 1, (size_t) FS),
                         trace_rows((const float*) s.sy.ptr, 1, (size_t) N),
                         trace_rows((const float*) s.sgate.ptr, 1, 1),
                         trace_rows((const float*) s.ey.ptr, (size_t) K, (size_t) N));
        }

        // MoE sum
        {
            const int K_val = K, N_val = N;
            mtl::Dispatch d;
            d.p = &pipes.p_moe_sum;
            d.args = {mtl::Arg::B(s.x), mtl::Arg::B(s.ey), mtl::Arg::B(s.wts), mtl::Arg::B(s.sy), mtl::Arg::B(s.sgate),
                      mtl::Arg::V(K_val), mtl::Arg::V(N_val)};
            d.grid[0] = (N + 127) / 128;
            d.tg[0] = 128;
            d.barrier = true;
            ds.push_back(d);
        }
        if (tr && l == 0) {   // debug cut G10: the residual after the MoE add
            cx.run_graph(ds);
            ds.clear();
            std::fprintf(stderr, "TRACE G10 pos=%d L=0 x=%.17g\n", (int) s.pos,
                         trace_rows((const float*) s.x.ptr, 1, (size_t) N));
        }

        if (tr) {   // debug: run this layer alone and checksum the token's rows (row sums in index order;
                    // fx/fh = the bit hashes - the sums are blind to ulp-scale state differences)
            cx.run_graph(ds);
            ds.clear();
            double xs = 0.0, hs = 0.0;
            const float* xp = (const float*) s.x.ptr;
            for (int i = 0; i < N; ++i) xs += xp[i];
            const float* hp = (const float*) s.h.ptr;
            for (int i = 0; i < N; ++i) hs += hp[i];
            std::fprintf(stderr, "TRACE D pos=%d L=%d x=%.17g h=%.17g fx=%016llx fh=%016llx\n", (int) s.pos, (int) l,
                         xs, hs, trace_fnv(xp, (size_t) N), trace_fnv(hp, (size_t) N));
        }
    }

    // Output norm & LM head
    {
        const int n_val = N;
        const float eps_val = m.eps;
        mtl::Dispatch d;
        d.p = &pipes.p_rms;
        d.args = {mtl::Arg::B(s.x), mtl::Arg::B(m.F("output_norm.weight")), mtl::Arg::B(s.h), mtl::Arg::V(n_val), mtl::Arg::V(eps_val)};
        d.grid[0] = 1;
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
    }
    push_gemv(ds, pipes, m.W("output.weight"), s.h, s.logits, nullptr, 1, 0, true);
    double gpu_sec = cx.run_graph(ds);
    if (s.pos >= 9) {
        std::fprintf(stderr, "[step %d: gpu=%.1f ms] ", s.pos, gpu_sec * 1000.0);
    }
    ++s.pos;
}

// Dense projection of a chunk.  The n_in != 2048 products run through k_gemv_c: the tokens walked inside
// the threadgroup, each weight row read once, each (token, output) summed in the decode kernel's exact
// order.  The n_in == 2048 products run through the DECODE k_gemv_lpr8 with grid[1] = nt instead - its
// serial deq path compiles to different fma contraction inside a token loop (~1 ulp; the parity test), and
// greedy decoding turns a 1-ulp logit difference into different tokens - so the decode kernel's own shape
// is the exact one, and the re-read weights stay L2-resident across the chunk's tokens.
void push_c_gemv(std::vector<mtl::Dispatch>& ds, const Pipelines& pipes, const Tensor& w, const mtl::Buffer& x,
                 const mtl::Buffer& y, int nt, int x_stride) {
    const int n_in = (int) w.shape[0], n_out = (int) w.shape[1];
    if (n_in == 2048) {
        auto it_l = pipes.p_gemv_lpr8.find(w.type);
        if (it_l != pipes.p_gemv_lpr8.end()) {
            GemvParam prm;
            prm.row_bytes = w.row_bytes;
            prm.expert_bytes = 0;
            prm.n_in = n_in;
            prm.n_out = n_out;
            prm.x_stride = (uint64_t) x_stride;
            mtl::Dispatch d;
            d.p = &it_l->second;
            d.grid[0] = (uint32_t)((n_out + 15) / 16);
            d.grid[1] = (uint32_t) nt;
            d.tg[0] = 128;
            d.barrier = true;
            d.args = {mtl::Arg::B(w.b, w.offset), mtl::Arg::B(x), mtl::Arg::B(y), mtl::Arg::B(pipes.zero_ids),
                      mtl::Arg::V(prm)};
            ds.push_back(d);
            return;
        }
    }
    auto it_c = pipes.p_gemv_c.find(w.type);
    if (it_c == pipes.p_gemv_c.end()) {
        std::fprintf(stderr, "q36_metal: unhandled chunk GEMV type %d\n", w.type);
        std::exit(1);
    }
    const int tpb = (n_out >= 1024) ? nt : std::min(nt, 32);
    GemvParam prm;
    prm.row_bytes = w.row_bytes;
    prm.expert_bytes = 0;
    prm.n_in = n_in;
    prm.n_out = n_out;
    prm.x_stride = (uint64_t) x_stride;

    mtl::Dispatch d;
    d.p = &it_c->second;
    d.grid[0] = (uint32_t)((n_out + 7) / 8);
    d.grid[1] = (uint32_t)((nt + tpb - 1) / tpb);
    d.tg[0] = 256;   // 8 simdgroups: the kernel's row = tg.x * 8 + sgid
    d.barrier = true;
    d.args = {mtl::Arg::B(w.b, w.offset), mtl::Arg::B(x), mtl::Arg::B(y), mtl::Arg::V(prm),
              mtl::Arg::V(tpb), mtl::Arg::V(0), mtl::Arg::V(nt)};
    ds.push_back(d);
}

// The MMA dense projection of a chunk (STRATA_Q36M_DENSE_MMA=1): the weight dequantized to fp16 once
// per chunk (dq_f16_<type>), the X rows staged to half (act_f16), then the T x n_out x n_in product on
// the matrix units (MPP matmul2d, 64 x 64 tiles, fp32 out) - the dense_mm.metal donor's dispatch
// shapes (prompt_chain.inc's gemm/dq/act16 lambdas).  The per-layer graph's dispatches are
// barrier-ordered, so one weight arena is reused per matrix (no ping-pong to overlap into).
void push_c_gemm(std::vector<mtl::Dispatch>& ds, const Pipelines& pipes, State& s, const Tensor& w,
                 const mtl::Buffer& x, const mtl::Buffer& y, int nt, int x_stride) {
    const int n_in = (int) w.shape[0], n_out = (int) w.shape[1];
    {   // act_f16: the chunk's X rows to half (x rows are contiguous: x_stride == the row width)
        mtl::Dispatch d;
        d.p = &pipes.p_act16;
        d.args = {mtl::Arg::B(x), mtl::Arg::B(s.xh_c), mtl::Arg::V((uint32_t) ((size_t) nt * x_stride))};
        d.grid[0] = (uint32_t) (((size_t) nt * x_stride + 255) / 256);
        d.tg[0] = 256;
        d.barrier = true;
        ds.push_back(d);
    }
    {   // dq_f16: the whole matrix to half rows, once per chunk
        auto it_dq = pipes.p_dq_c.find(w.type);
        if (it_dq == pipes.p_dq_c.end()) {
            std::fprintf(stderr, "q36_metal: no dq_f16 pipeline for dense type %d\n", w.type);
            std::exit(1);
        }
        DqArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) w.row_bytes, 0};
        mtl::Dispatch d;
        d.p = &it_dq->second;
        d.args = {mtl::Arg::B(w.b, w.offset), mtl::Arg::B(s.wh_c), mtl::Arg::V(a)};
        d.grid[0] = (uint32_t) ((n_in / q36_unit_of(w.type) + 63) / 64);
        d.grid[1] = (uint32_t) n_out;
        d.tg[0] = 64;
        d.barrier = true;
        ds.push_back(d);
    }
    {   // gemm_f16: Y[t][n] = Xh[t] . Wh[n], fp32 out; the tensors carry the extents (ragged M/N/K clamp)
        const int tn = n_out <= 64 ? 32 : 64;
        GemmArgs g{nt, n_out, n_in, 0};
        mtl::Dispatch d;
        d.p = tn == 32 ? &pipes.p_gemm_64_32 : &pipes.p_gemm_64_64;
        d.args = {mtl::Arg::B(s.xh_c), mtl::Arg::B(s.wh_c), mtl::Arg::B(y), mtl::Arg::V(g)};
        d.grid[0] = (uint32_t) ((n_out + tn - 1) / tn);
        d.grid[1] = (uint32_t) ((nt + 63) / 64);
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
    }
}

// The chunk's dense projection, knob-dispatched: the MMA path where the flag is set and the type has a
// dq_f16 pipeline, the released k_gemv_c everywhere else (per matrix, so a mixed-quant model engages
// where it can and the parity path covers the rest).
void push_c_dense(std::vector<mtl::Dispatch>& ds, const Pipelines& pipes, State& s, const Tensor& w,
                  const mtl::Buffer& x, const mtl::Buffer& y, int nt, int x_stride) {
    if (q36_dense_mma() && pipes.p_dq_c.count(w.type) > 0) push_c_gemm(ds, pipes, s, w, x, y, nt, x_stride);
    else push_c_gemv(ds, pipes, w, x, y, nt, x_stride);
}

// Routed experts of a chunk: k_expc over the placed per-expert entry runs (every expert's weights read
// once per chunk); x rows are selected per entry through srt_in; off/cnt are byte offsets into the
// engine's small scratch (the k_tables results: counts at 0, offsets at 256 ints).
void push_c_expc(std::vector<mtl::Dispatch>& ds, const Pipelines& pipes, const Tensor& w, const mtl::Buffer& x,
                 const mtl::Buffer& srt_in, const mtl::Buffer& scr, size_t off_bytes, size_t cnt_bytes,
                 const mtl::Buffer& y, int x_stride) {
    const int n_in = (int) w.shape[0], n_out = (int) w.shape[1];
    const size_t eb = w.shape.size() == 3 ? w.row_bytes * (size_t) w.shape[1] : 0;
    auto it = pipes.p_expc.find(w.type);
    if (it == pipes.p_expc.end()) {
        std::fprintf(stderr, "q36_metal: unhandled chunk expert type %d\n", w.type);
        std::exit(1);
    }
    GemvParam prm;
    prm.row_bytes = w.row_bytes;
    prm.expert_bytes = eb;
    prm.n_in = n_in;
    prm.n_out = n_out;
    prm.x_stride = (uint64_t) x_stride;

    mtl::Dispatch d;
    d.p = &it->second;
    d.grid[0] = (uint32_t)((n_out + 7) / 8);
    d.grid[1] = (uint32_t)(w.shape.size() == 3 ? w.shape[2] : 1);
    d.tg[0] = 256;   // 8 simdgroups: the kernel's row = tg.x * 8 + sgid
    d.barrier = true;
    d.args = {mtl::Arg::B(w.b, w.offset), mtl::Arg::B(x), mtl::Arg::B(srt_in), mtl::Arg::B(scr, off_bytes),
              mtl::Arg::B(scr, cnt_bytes), mtl::Arg::B(y), mtl::Arg::V(prm)};
    ds.push_back(d);
}

// The DECODE k_gemv_lpr8 over the chunk's n_ent entries (grid[1] = n_ent): ids[entry] picks the expert,
// the x rows are (t, k)-ordered at x_stride, the outputs land entry-ordered.  This is the token-by-token
// path's exact arithmetic for the n_in = 2048 expert products - k_expc mirrors the plain gemv, whose
// order differs from lpr8's by ~1 ulp there, and greedy decoding turns that into different tokens.
void push_c_lpr8(std::vector<mtl::Dispatch>& ds, const Pipelines& pipes, const Tensor& w, const mtl::Buffer& x,
                 const mtl::Buffer& ids, const mtl::Buffer& y, int n_ent, int x_stride) {
    const int n_in = (int) w.shape[0], n_out = (int) w.shape[1];
    auto it = pipes.p_gemv_lpr8.find(w.type);
    if (it == pipes.p_gemv_lpr8.end()) {
        std::fprintf(stderr, "q36_metal: no lpr8 pipeline for chunk expert type %d\n", w.type);
        std::exit(1);
    }
    GemvParam prm;
    prm.row_bytes = w.row_bytes;
    prm.expert_bytes = w.shape.size() == 3 ? w.row_bytes * (size_t) w.shape[1] : 0;
    prm.n_in = n_in;
    prm.n_out = n_out;
    prm.x_stride = (uint64_t) x_stride;

    mtl::Dispatch d;
    d.p = &it->second;
    d.grid[0] = (uint32_t)((n_out + 15) / 16);
    d.grid[1] = (uint32_t) n_ent;
    d.tg[0] = 128;
    d.barrier = true;
    d.args = {mtl::Arg::B(w.b, w.offset), mtl::Arg::B(x), mtl::Arg::B(y), mtl::Arg::B(ids), mtl::Arg::V(prm)};
    ds.push_back(d);
}

// Runs the chunk's nt tokens (absolute positions pos0 + t) through the chunk kernels, updating the same
// recurrent states, conv histories and KV caches the decode path uses.  Every (token, output) is summed
// in the decode kernels' exact order, so the states match a token-by-token run bit for bit.  The prompt's
// LAST token is not chunked - the caller runs it as a decode window, which is also where the logits come
// from.  Returns the GPU seconds.
double forward_prompt_chunk(mtl::Context& cx, const Pipelines& pipes, const Model& m, State& s,
                            const int* toks, int nt, int64_t pos0,
                            const std::vector<mtl::Buffer>* S_use = nullptr,
                            const std::vector<mtl::Buffer>* conv_use = nullptr,
                            bool sk_force = false) {
    const auto& g = m.g;
    const int N = (int) g.n_embd, K = (int) m.top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
    const int C = (int) g.ssm_conv_channels, ZV = (int) g.ssm_value_dim;
    const int HV = (int) g.ssm_v_heads, HK = (int) g.ssm_k_heads, DS = (int) g.ssm_state_size;
    const int H = (int) g.n_head, HKV = (int) g.n_head_kv, D = (int) g.head_dim;
    const int n_ent = nt * K;
    const bool trc = env_flag("STRATA_Q36M_TRACE");   // debug: per-layer sub-graphs + cut checksums

    if (D != 256) {   // k_attn_prep_chunk's threadgroup buffer and the split-K kernels are 256-wide
        std::fprintf(stderr, "q36_metal: chunk prefill needs head_dim 256, model has %d\n", D);
        std::exit(1);
    }
    if (q36_dispatch_log()) cx.dispatch_tally_reset();   // count this chunk's dispatches only
    if (g.ssm_d_conv - 1 > 16) {   // k_conv_chunk's shift register
        std::fprintf(stderr, "q36_metal: chunk prefill needs ssm_d_conv <= 17, model has %d\n", (int) g.ssm_d_conv);
        std::exit(1);
    }
    if (g.n_expert > 256) {   // k_route_chunk's threadgroup score array
        std::fprintf(stderr, "q36_metal: chunk prefill needs n_expert <= 256, model has %d\n", (int) g.n_expert);
        std::exit(1);
    }

    std::vector<mtl::Dispatch> ds;
    double gpu_ms = 0.0;   // the per-layer/per-pair graphs' GPU time (the function's return value)
    std::memcpy(s.toks_c.as<int>(), toks, (size_t) nt * sizeof(int));

    // Embedding rows
    {
        const Tensor& e = m.W("token_embd.weight");
        auto it = pipes.p_emb_c.find(e.type);
        if (it == pipes.p_emb_c.end()) {
            std::fprintf(stderr, "q36_metal: unhandled token_embd type %d\n", e.type);
            std::exit(1);
        }
        mtl::Dispatch d;
        d.p = &it->second;
        d.args = {mtl::Arg::B(e.b, e.offset), mtl::Arg::B(s.toks_c), mtl::Arg::B(s.xc),
                  mtl::Arg::V(e.row_bytes), mtl::Arg::V(N), mtl::Arg::V(N)};
        d.grid[0] = (uint32_t) nt;
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
    }
    if (trc) {   // debug cut G0: the chunk's embedding rows (type= prints the token_embd GGUF type id;
                 // r0/rl = the first and last row's own sums, for the trace_cmp diagnostics)
        if (pos0 == 0) std::fprintf(stderr, "TRACE BEGIN C\n");
        cx.run_graph(ds);
        ds.clear();
        std::fprintf(stderr, "TRACE G0 pos0=%d L=-1 x=%.17g r0=%.17g rl=%.17g embtype=%d\n", (int) pos0,
                     trace_rows((const float*) s.xc.ptr, (size_t) nt, (size_t) N),
                     trace_rows((const float*) s.xc.ptr, 1, (size_t) N),
                     trace_rows((const float*) s.xc.ptr + (size_t)(nt - 1) * N, 1, (size_t) N),
                     (int) m.W("token_embd.weight").type);
    }

    for (int64_t l = 0; l < g.n_layers; ++l) {
        // RMSNorm (one threadgroup per token row)
        {
            mtl::Dispatch d;
            d.p = &pipes.p_rms;
            d.args = {mtl::Arg::B(s.xc), mtl::Arg::B(m.F(L(l, "attn_norm.weight"))), mtl::Arg::B(s.hc),
                      mtl::Arg::V(N), mtl::Arg::V(m.eps)};
            d.grid[0] = (uint32_t) nt;
            d.tg[0] = 128;
            d.barrier = true;
            ds.push_back(d);
        }

        if (!strata::core::is_qsa_layer(g, l)) {
            // the recurrent states this chunk's conv + delta rule write: the real ones, or the MTP
            // verify window's scratch copies (the real states stay at the accept point)
            const mtl::Buffer& Sst = S_use ? (*S_use)[(size_t) l] : s.S[(size_t) l];
            const mtl::Buffer& Cst = conv_use ? (*conv_use)[(size_t) l] : s.conv_state[(size_t) l];
            push_c_dense(ds, pipes, s, m.W(L(l, "attn_qkv.weight")), s.hc, s.qkv_c, nt, N);
            push_c_dense(ds, pipes, s, m.W(L(l, "attn_gate.weight")), s.hc, s.z_c, nt, N);
            push_c_gemv(ds, pipes, m.W(L(l, "ssm_beta.weight")), s.hc, s.beta_c, nt, N);
            push_c_gemv(ds, pipes, m.W(L(l, "ssm_alpha.weight")), s.hc, s.alpha_c, nt, N);
            if (trc && l == 0) {   // debug cut G1: the four projections
                cx.run_graph(ds);
                ds.clear();
                std::fprintf(stderr, "TRACE G1 pos0=%d L=0 qkv=%.17g z=%.17g al=%.17g be=%.17g\n", (int) pos0,
                             trace_rows((const float*) s.qkv_c.ptr, (size_t) nt, (size_t) C),
                             trace_rows((const float*) s.z_c.ptr, (size_t) nt, (size_t) ZV),
                             trace_rows((const float*) s.alpha_c.ptr, (size_t) nt, (size_t) HV),
                             trace_rows((const float*) s.beta_c.ptr, (size_t) nt, (size_t) HV));
            }
            {
                const int Kd = (int) g.ssm_d_conv;
                mtl::Dispatch d;
                d.p = &pipes.p_conv_c;
                d.args = {mtl::Arg::B(s.qkv_c), mtl::Arg::B(Cst), mtl::Arg::B(m.F(L(l, "ssm_conv1d.weight"))),
                          mtl::Arg::B(s.conv_out_c), mtl::Arg::V(C), mtl::Arg::V(Kd), mtl::Arg::V(nt)};
                d.grid[0] = (uint32_t)((C + 127) / 128);
                d.grid[1] = (uint32_t)((nt + 15) / 16);
                d.tg[0] = 128;
                d.barrier = true;
                ds.push_back(d);
            }
            if (trc && l == 0) {   // debug cut G2: the conv outputs + the conv history it left
                cx.run_graph(ds);
                ds.clear();
                std::fprintf(stderr, "TRACE G2 pos0=%d L=0 co=%.17g cst=%.17g\n", (int) pos0,
                             trace_rows((const float*) s.conv_out_c.ptr, (size_t) nt, (size_t) C),
                             trace_rows((const float*) Cst.ptr, 1, Cst.bytes / 4));
            }
            if (q36_gdn_wy()) {
                // The WY form: the prep computes the norms and gates k_gdn_chunk does inline, once per
                // (token, head) in parallel (bit-identical by construction); cprep/cstate/cout are the
                // reassociated scan - 3 dispatches, the state walked 32 tokens at a time instead of one
                // token at a time, everything else parallel over heads and chunks.  The final state and
                // the outputs match k_gdn_chunk's to rounding (the parity harness's rel bounds).
                {
                    mtl::Dispatch d;
                    d.p = &pipes.p_gdn_prep_c;
                    d.args = {mtl::Arg::B(s.conv_out_c), mtl::Arg::B(s.alpha_c), mtl::Arg::B(m.F(L(l, "ssm_dt.bias"))),
                              mtl::Arg::B(m.F(L(l, "ssm_a"))), mtl::Arg::B(s.beta_c), mtl::Arg::B(s.gqn_c),
                              mtl::Arg::B(s.gkn_c), mtl::Arg::B(s.gvc_c), mtl::Arg::B(s.ggb_c), mtl::Arg::V(HK),
                              mtl::Arg::V(DS), mtl::Arg::V(C), mtl::Arg::V(m.eps), mtl::Arg::V(nt)};
                    d.grid[0] = (uint32_t) HV;
                    d.grid[1] = (uint32_t) nt;
                    d.tg[0] = 128;
                    d.barrier = true;
                    ds.push_back(d);
                }
                {
                    const int nc = (nt + WY_GC - 1) / WY_GC;
                    mtl::Dispatch d;
                    d.p = &pipes.p_gdn_cprep_c;
                    d.args = {mtl::Arg::B(s.gqn_c), mtl::Arg::B(s.gkn_c), mtl::Arg::B(s.gvc_c), mtl::Arg::B(s.ggb_c),
                              mtl::Arg::B(s.gU_c), mtl::Arg::B(s.gW_c), mtl::Arg::B(s.glgo_c), mtl::Arg::V(HK),
                              mtl::Arg::V(HV), mtl::Arg::V(nt)};
                    d.grid[0] = (uint32_t) HV;
                    d.grid[1] = (uint32_t) nc;
                    d.tg[0] = 256;
                    d.barrier = true;
                    ds.push_back(d);
                }
                {
                    mtl::Dispatch d;
                    d.p = &pipes.p_gdn_cstate_c;
                    d.args = {mtl::Arg::B(Sst), mtl::Arg::B(s.gqn_c), mtl::Arg::B(s.gkn_c), mtl::Arg::B(s.gU_c),
                              mtl::Arg::B(s.gW_c), mtl::Arg::B(s.glgo_c), mtl::Arg::B(s.gdelta_c),
                              mtl::Arg::B(s.gdn_out_c), mtl::Arg::V(HK), mtl::Arg::V(HV), mtl::Arg::V(nt)};
                    d.grid[0] = (uint32_t) (HV * 4);
                    d.tg[0] = 256;
                    d.barrier = true;
                    ds.push_back(d);
                }
                {
                    const int nc = (nt + WY_GC - 1) / WY_GC;
                    mtl::Dispatch d;
                    d.p = &pipes.p_gdn_cout_c;
                    d.args = {mtl::Arg::B(s.gqn_c), mtl::Arg::B(s.gkn_c), mtl::Arg::B(s.gdelta_c),
                              mtl::Arg::B(s.glgo_c), mtl::Arg::B(s.gdn_out_c), mtl::Arg::V(HK), mtl::Arg::V(HV),
                              mtl::Arg::V(nt)};
                    d.grid[0] = (uint32_t) HV;
                    d.grid[1] = (uint32_t) nc;
                    d.tg[0] = 128;
                    d.barrier = true;
                    ds.push_back(d);
                }
            } else {
                mtl::Dispatch d;
                d.p = &pipes.p_gdn_c;
                d.args = {mtl::Arg::B(s.conv_out_c), mtl::Arg::B(s.alpha_c), mtl::Arg::B(m.F(L(l, "ssm_dt.bias"))),
                          mtl::Arg::B(m.F(L(l, "ssm_a"))), mtl::Arg::B(s.beta_c), mtl::Arg::B(Sst),
                          mtl::Arg::B(s.gdn_out_c), mtl::Arg::V(HK), mtl::Arg::V(DS), mtl::Arg::V(HV),
                          mtl::Arg::V(C), mtl::Arg::V(m.eps), mtl::Arg::V(nt)};
                d.grid[0] = (uint32_t) HV;
                d.tg[0] = 128;
                d.barrier = true;
                ds.push_back(d);
            }
            if (trc && l == 0) {   // debug cut G3: the delta rule's outputs + the state it left
                cx.run_graph(ds);
                ds.clear();
                std::fprintf(stderr, "TRACE G3 pos0=%d L=0 go=%.17g sst=%.17g\n", (int) pos0,
                             trace_rows((const float*) s.gdn_out_c.ptr, (size_t) nt, (size_t) ZV),
                             trace_rows((const float*) Sst.ptr, 1, Sst.bytes / 4));
            }
            {
                mtl::Dispatch d;
                d.p = &pipes.p_gated_norm_c;
                d.args = {mtl::Arg::B(s.gdn_out_c), mtl::Arg::B(m.F(L(l, "ssm_norm.weight"))), mtl::Arg::B(s.z_c),
                          mtl::Arg::V(DS), mtl::Arg::V(ZV), mtl::Arg::V(m.eps)};
                d.grid[0] = (uint32_t) nt;
                d.grid[1] = (uint32_t) HV;
                d.tg[0] = 128;
                d.barrier = true;
                ds.push_back(d);
            }
            push_c_dense(ds, pipes, s, m.W(L(l, "ssm_out.weight")), s.gdn_out_c, s.yc, nt, ZV);
            if (trc && l == 0) {   // debug cut G4: the gated norm's z and the mixer output y
                cx.run_graph(ds);
                ds.clear();
                std::fprintf(stderr, "TRACE G4 pos0=%d L=0 z=%.17g y=%.17g\n", (int) pos0,
                             trace_rows((const float*) s.z_c.ptr, (size_t) nt, (size_t) ZV),
                             trace_rows((const float*) s.yc.ptr, (size_t) nt, (size_t) N));
            }
        } else {
            push_c_dense(ds, pipes, s, m.W(L(l, "attn_q.weight")), s.hc, s.qg_c, nt, N);
            push_c_dense(ds, pipes, s, m.W(L(l, "attn_k.weight")), s.hc, s.k_c, nt, N);
            push_c_dense(ds, pipes, s, m.W(L(l, "attn_v.weight")), s.hc, s.v_c, nt, N);
            {
                mtl::Dispatch d;
                d.p = pipes.kv_f16 ? &pipes.p_attn_prep_c_f16 : &pipes.p_attn_prep_c;
                d.args = {mtl::Arg::B(s.qg_c), mtl::Arg::B(s.k_c), mtl::Arg::B(s.v_c),
                          mtl::Arg::B(m.F(L(l, "attn_q_norm.weight"))), mtl::Arg::B(m.F(L(l, "attn_k_norm.weight"))),
                          mtl::Arg::B(s.q_c), mtl::Arg::B(s.gate_c), mtl::Arg::B(s.kc[l]), mtl::Arg::B(s.vc[l]),
                          mtl::Arg::V(H), mtl::Arg::V(HKV), mtl::Arg::V(D), mtl::Arg::V(m.n_rot), mtl::Arg::V((int) pos0),
                          mtl::Arg::V(s.ctx), mtl::Arg::V(m.rope_base), mtl::Arg::V(m.eps)};
                d.grid[0] = (uint32_t) nt;
                d.grid[1] = (uint32_t)(H + HKV);
                d.tg[0] = 128;
                d.barrier = true;
                ds.push_back(d);
            }
            // Attention over the chunk's rows: the decode path's own per-row dispatch sequence (the
            // row-blocked split-K computed the online-softmax order, which differs from k_attn's
            // one-pass order by ulps and diverged the ladder from the first full-attention layer)
            push_qsa_attention(ds, pipes, s, s.q_c, s.gate_c, s.att_c, s.kc[l], s.vc[l], H, HKV, D, sk_force, nt,
                               pos0);
            push_c_dense(ds, pipes, s, m.W(L(l, "attn_output.weight")), s.att_c, s.yc, nt, H * D);
        }

        // Residual add + post norm
        {
            mtl::Dispatch d;
            d.p = &pipes.p_add;
            d.args = {mtl::Arg::B(s.xc), mtl::Arg::B(s.yc), mtl::Arg::V(nt * N)};
            d.grid[0] = (uint32_t)((nt * N + 127) / 128);
            d.tg[0] = 128;
            d.barrier = true;
            ds.push_back(d);
        }
        if (trc && l == 0) {   // debug cut G5: the residual after the mixer's add
            cx.run_graph(ds);
            ds.clear();
            std::fprintf(stderr, "TRACE G5 pos0=%d L=0 x=%.17g\n", (int) pos0,
                         trace_rows((const float*) s.xc.ptr, (size_t) nt, (size_t) N));
        }
        {
            mtl::Dispatch d;
            d.p = &pipes.p_rms;
            d.args = {mtl::Arg::B(s.xc), mtl::Arg::B(m.F(L(l, "post_attention_norm.weight"))), mtl::Arg::B(s.hc),
                      mtl::Arg::V(N), mtl::Arg::V(m.eps)};
            d.grid[0] = (uint32_t) nt;
            d.tg[0] = 128;
            d.barrier = true;
            ds.push_back(d);
        }
        if (trc && l == 0) {   // debug cut G6: the post-norm rows the MoE reads
            cx.run_graph(ds);
            ds.clear();
            std::fprintf(stderr, "TRACE G6 pos0=%d L=0 h=%.17g\n", (int) pos0,
                         trace_rows((const float*) s.hc.ptr, (size_t) nt, (size_t) N));
        }

        // Router + top-K
        push_c_gemv(ds, pipes, m.W(L(l, "ffn_gate_inp.weight")), s.hc, s.router_c, nt, N);
        {
            mtl::Dispatch d;
            d.p = &pipes.p_route_c;
            d.args = {mtl::Arg::B(s.router_c), mtl::Arg::B(s.ids_c), mtl::Arg::B(s.wts_c),
                      mtl::Arg::V((int) g.n_expert), mtl::Arg::V(K)};
            d.grid[0] = (uint32_t) nt;
            d.tg[0] = 256;
            d.barrier = true;
            ds.push_back(d);
        }
        if (trc && l == 0) {   // debug cut G7: the router logits and the top-k pick
            cx.run_graph(ds);
            ds.clear();
            std::fprintf(stderr, "TRACE G7 pos0=%d L=0 ro=%.17g ids=%.17g wts=%.17g\n", (int) pos0,
                         trace_rows((const float*) s.router_c.ptr, (size_t) nt, (size_t) g.n_expert),
                         trace_rows((const float*) s.ids_c.ptr, (size_t) nt, (size_t) K),
                         trace_rows((const float*) s.wts_c.ptr, (size_t) nt, (size_t) K));
        }

        // Routed experts.  The gate/up products at n_in = 2048 run the DECODE k_gemv_lpr8 per entry (after
        // k_gather_t copies each entry's token row): its deq_dot_block + butterfly is the token-by-token
        // path's exact arithmetic, and k_expc's plain-gemv order differs by ~1 ulp there (round 9's G8
        // cut).  Types without an lpr8 kernel keep k_expc - the decode runs the plain gemv for those too,
        // so they already match; their eh stays placed-ordered and the down expc reads it by placed row.
        const Tensor& wg = m.W(L(l, "ffn_gate_exps.weight"));
        const Tensor& wu = m.W(L(l, "ffn_up_exps.weight"));
        const Tensor& wd = m.W(L(l, "ffn_down_exps.weight"));
        const bool gu_lpr8 = (int) wg.shape[0] == 2048 && pipes.p_gemv_lpr8.count(wg.type) > 0;
        const bool dn_lpr8 = gu_lpr8 && (int) wd.shape[0] == 2048 && pipes.p_gemv_lpr8.count(wd.type) > 0;
        if (!dn_lpr8) {
            // Entry tables in one dispatch (k_tables: threadgroup atomics inside; plain stores out), then
            // the grouped experts read them across the ordinary barrier
            {
                mtl::Dispatch d;
                d.p = &pipes.p_tables;
                d.args = {mtl::Arg::B(s.ids_c), mtl::Arg::B(s.scr), mtl::Arg::B(s.srt_in_gu), mtl::Arg::B(s.srt_in_d),
                          mtl::Arg::B(s.pos_c), mtl::Arg::V((int) g.n_expert), mtl::Arg::V(K), mtl::Arg::V(n_ent)};
                d.grid[0] = 1;
                d.tg[0] = 256;
                d.barrier = true;
                ds.push_back(d);
            }
        }
        if (gu_lpr8) {
            {
                mtl::Dispatch d;
                d.p = &pipes.p_gather_t;
                d.args = {mtl::Arg::B(s.hc), mtl::Arg::B(s.hg_c), mtl::Arg::V(N), mtl::Arg::V(K),
                          mtl::Arg::V(n_ent * N)};
                d.grid[0] = (uint32_t) ((n_ent * N + 127) / 128);
                d.tg[0] = 128;
                d.barrier = true;
                ds.push_back(d);
            }
            push_c_lpr8(ds, pipes, wg, s.hg_c, s.ids_c, s.eg_c, n_ent, N);
            push_c_lpr8(ds, pipes, wu, s.hg_c, s.ids_c, s.eu_c, n_ent, N);
        } else {
            push_c_expc(ds, pipes, wg, s.hc, s.srt_in_gu, s.scr, 256 * sizeof(int), 0, s.eg_c, N);
            push_c_expc(ds, pipes, wu, s.hc, s.srt_in_gu, s.scr, 256 * sizeof(int), 0, s.eu_c, N);
        }
        {
            const int n_val = n_ent * FF;
            mtl::Dispatch d;
            d.p = &pipes.p_swiglu;
            d.args = {mtl::Arg::B(s.eg_c), mtl::Arg::B(s.eu_c), mtl::Arg::B(s.eh_c), mtl::Arg::V(n_val)};
            d.grid[0] = (uint32_t)((n_val + 127) / 128);
            d.tg[0] = 128;
            d.barrier = true;
            ds.push_back(d);
        }
        if (trc && l == 0) {   // debug cut G8: the routed experts' swiglu output ((t,k)-ordered rows when
                               // the gate/up went per-entry, placed-ordered rows otherwise)
            cx.run_graph(ds);
            ds.clear();
            std::fprintf(stderr, "TRACE G8 pos0=%d L=0 eh=%.17g\n", (int) pos0,
                         gu_lpr8 ? trace_rows((const float*) s.eh_c.ptr, n_ent, (size_t) FF)
                                 : trace_rows_pos((const float*) s.eh_c.ptr, s.pos_c.as<int>(), n_ent, (size_t) FF));
        }
        push_c_dense(ds, pipes, s, m.W(L(l, "ffn_gate_shexp.weight")), s.hc, s.sg_c, nt, N);
        push_c_dense(ds, pipes, s, m.W(L(l, "ffn_up_shexp.weight")), s.hc, s.su_c, nt, N);
        {
            const int n_val = nt * FS;
            mtl::Dispatch d;
            d.p = &pipes.p_swiglu;
            d.args = {mtl::Arg::B(s.sg_c), mtl::Arg::B(s.su_c), mtl::Arg::B(s.sh_c), mtl::Arg::V(n_val)};
            d.grid[0] = (uint32_t)((n_val + 127) / 128);
            d.tg[0] = 128;
            d.barrier = true;
            ds.push_back(d);
        }
        if (dn_lpr8) {   // eh is (t,k)-ordered here: the per-entry lpr8 reads it directly
            push_c_lpr8(ds, pipes, wd, s.eh_c, s.ids_c, s.ey_c, n_ent, FF);
        } else {
            push_c_expc(ds, pipes, wd, s.eh_c, gu_lpr8 ? s.srt_in_d : s.ident_c, s.scr, 256 * sizeof(int), 0,
                        s.ey_c, FF);
        }
        push_c_dense(ds, pipes, s, m.W(L(l, "ffn_down_shexp.weight")), s.sh_c, s.sy_c, nt, FS);
        push_c_gemv(ds, pipes, m.W(L(l, "ffn_gate_inp_shexp.weight")), s.hc, s.sgate_c, nt, N);
        if (trc && l == 0) {   // debug cut G9: the down projections + the shared expert + its gate
                               // ((t,k)-ordered ey when the down went per-entry, placed-ordered otherwise)
            cx.run_graph(ds);
            ds.clear();
            std::fprintf(stderr, "TRACE G9 pos0=%d L=0 sh=%.17g sy=%.17g sgate=%.17g ey=%.17g\n", (int) pos0,
                         trace_rows((const float*) s.sh_c.ptr, (size_t) nt, (size_t) FS),
                         trace_rows((const float*) s.sy_c.ptr, (size_t) nt, (size_t) N),
                         trace_rows((const float*) s.sgate_c.ptr, (size_t) nt, 1),
                         dn_lpr8 ? trace_rows((const float*) s.ey_c.ptr, n_ent, (size_t) N)
                                 : trace_rows_pos((const float*) s.ey_c.ptr, s.pos_c.as<int>(), n_ent, (size_t) N));
        }
        {
            mtl::Dispatch d;
            d.p = &pipes.p_moe_sum_c;
            d.args = {mtl::Arg::B(s.xc), mtl::Arg::B(s.ey_c), mtl::Arg::B(s.wts_c), mtl::Arg::B(s.sy_c),
                      mtl::Arg::B(s.sgate_c), mtl::Arg::B(dn_lpr8 ? s.ident_c : s.pos_c), mtl::Arg::V(K),
                      mtl::Arg::V(N), mtl::Arg::V(N)};
            d.grid[0] = (uint32_t) nt;
            d.grid[1] = (uint32_t)((N + 127) / 128);
            d.tg[0] = 128;
            d.barrier = true;
            ds.push_back(d);
        }
        if (trc && l == 0) {   // debug cut G10: the residual after the MoE add
            cx.run_graph(ds);
            ds.clear();
            std::fprintf(stderr, "TRACE G10 pos0=%d L=0 x=%.17g\n", (int) pos0,
                         trace_rows((const float*) s.xc.ptr, (size_t) nt, (size_t) N));
        }

        if (trc) {   // debug: run this layer alone and checksum every row (fx/fh = whole-layer bit
                    // hashes, fx0/fh0 = per-token lists - the float sums are blind to ulp-scale
                    // state differences, round 20's lesson)
            cx.run_graph(ds);
            ds.clear();
            double xs = 0.0, hs = 0.0;
            std::string tx, th;
            char buf[32];
            const float* xp = (const float*) s.xc.ptr;
            const float* hp = (const float*) s.hc.ptr;
            for (int t = 0; t < nt; ++t) {
                double rx = 0.0, rh = 0.0;
                for (int i = 0; i < N; ++i) rx += xp[(size_t) t * N + i];
                for (int i = 0; i < N; ++i) rh += hp[(size_t) t * N + i];
                xs += rx;
                hs += rh;
                std::snprintf(buf, sizeof buf, ",%016llx", trace_fnv(xp + (size_t) t * N, (size_t) N));
                tx += buf;
                std::snprintf(buf, sizeof buf, ",%016llx", trace_fnv(hp + (size_t) t * N, (size_t) N));
                th += buf;
            }
            std::fprintf(stderr, "TRACE C nt=%d pos0=%lld L=%lld x=%.17g h=%.17g fx=%016llx fh=%016llx\n",
                         nt, (long long) pos0, (long long) l, xs, hs, trace_fnv(xp, (size_t) nt * N),
                         trace_fnv(hp, (size_t) nt * N));
            std::fprintf(stderr, "TRACE CT pos0=%lld L=%lld fx=%s\n", (long long) pos0, (long long) l,
                         tx.c_str() + 1);
            std::fprintf(stderr, "TRACE CT pos0=%lld L=%lld fh=%s\n", (long long) pos0, (long long) l,
                         th.c_str() + 1);
        } else {   // one command buffer per layer: the accumulated whole-chunk graph (~600 barrier'd
                   // dispatches) raced nondeterministically on the M2 (rounds 8b/14 - the ladder's
                   // failing set and depths changed between runs); every intra-layer dependency is
                   // the barrier'd pattern the parity harness verifies stage by stage, and
                   // cross-command-buffer work is queue-ordered
            gpu_ms += cx.run_graph(ds);
            ds.clear();
        }
    }

    const double tail = trc ? 0.0 : cx.run_graph(ds);
    if (q36_dispatch_log()) {   // one line per chunk: the encode choke point's counts, per bucket
        const mtl::DispatchTally t = cx.dispatch_tally();
        std::fprintf(stderr, "q36 dispatches: pos0=%lld nt=%d attn=%llu gemv=%llu other=%llu total=%llu\n",
                     (long long) pos0, nt, (unsigned long long) t.attn, (unsigned long long) t.gemv,
                     (unsigned long long) t.other, (unsigned long long) t.total);
    }
    if (trc) return 0.0;   // the per-layer sub-graphs already ran
    return gpu_ms + tail;
}

// ------------------------------------------------------------------------------------------------- MTP
// Speculative decoding through the GGUF's own MTP block (blk.<n_layers>), the CUDA engine's
// spec_step (src/qwen35/q36_engine.cu: forward_mtp L2133, spec_step L2688, commit L2149) mirrored:
// a redo-row draft call, a chained draft seeded by the block's own output, a verify window over the
// main model, and a commit that re-runs the kept rows' conv + recurrence into the real states.
// Greedy only: the window's picks are argmaxes, so the kept text is the plain greedy text whatever
// the drafts proposed.

// First-max argmax (sample_next's greedy rule: NaN skipped, ties keep the first).
static int mtp_argmax(const float* lg, int n) {
    int best = 0;
    float bv = -1e30f;
    for (int i = 0; i < n; ++i) {
        if (std::isnan(lg[i])) continue;
        if (lg[i] > bv) {
            bv = lg[i];
            best = i;
        }
    }
    return best;
}

// One row through the draft block: the embedding normed by enorm and the seed hidden normed by
// hnorm concatenated (s.mtp_cat), eh_proj, the block's attn_norm, then the block itself - a
// full-attention layer, the decode path's exact QSA dispatch sequence against the block's own KV
// cache at `pos` - and the shared_head_norm.  The block's normed output lands in s.hmtp (the
// chained drafts' seed); nothing here touches s.pos.
static void push_mtp_block_row(std::vector<mtl::Dispatch>& ds, const Pipelines& pipes, const Model& m,
                               State& s, const mtl::Buffer& seed, size_t seed_off, int tok, int64_t pos,
                               bool sk_force) {
    const auto& g = m.g;
    const int64_t l = g.n_layers;
    const int N = (int) g.n_embd;
    const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
    const int K = (int) m.top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;

    {   // the embedding row (the decode k_row)
        const Tensor& e = m.W("token_embd.weight");
        auto it = pipes.p_row.find(e.type);
        if (it == pipes.p_row.end()) {
            std::fprintf(stderr, "q36_metal: unhandled token_embd type %d\n", e.type);
            std::exit(1);
        }
        mtl::Dispatch d;
        d.p = &it->second;
        d.args = {mtl::Arg::B(e.b, e.offset), mtl::Arg::B(s.x), mtl::Arg::V(e.row_bytes), mtl::Arg::V(tok),
                  mtl::Arg::V(N)};
        d.grid[0] = 16;
        d.tg[0] = 128;
        ds.push_back(d);
    }
    {   // s.mtp_cat = [enorm(embedding) | hnorm(seed)]
        mtl::Dispatch d;
        d.p = &pipes.p_rms;
        d.args = {mtl::Arg::B(s.x), mtl::Arg::B(m.F(L(l, "nextn.enorm.weight"))), mtl::Arg::B(s.mtp_cat, 0),
                  mtl::Arg::V(N), mtl::Arg::V(m.eps)};
        d.grid[0] = 1;
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
    }
    {
        mtl::Dispatch d;
        d.p = &pipes.p_rms;
        d.args = {mtl::Arg::B(seed, seed_off), mtl::Arg::B(m.F(L(l, "nextn.hnorm.weight"))),
                  mtl::Arg::B(s.mtp_cat, (size_t) N * 4), mtl::Arg::V(N), mtl::Arg::V(m.eps)};
        d.grid[0] = 1;
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
    }
    push_gemv(ds, pipes, m.W(L(l, "nextn.eh_proj.weight")), s.mtp_cat, s.x, nullptr, 1, 0, true);
    {
        mtl::Dispatch d;   // the block's attn_norm
        d.p = &pipes.p_rms;
        d.args = {mtl::Arg::B(s.x), mtl::Arg::B(m.F(L(l, "attn_norm.weight"))), mtl::Arg::B(s.h),
                  mtl::Arg::V(N), mtl::Arg::V(m.eps)};
        d.grid[0] = 1;
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
    }
    push_gemv(ds, pipes, m.W(L(l, "attn_q.weight")), s.h, s.qg, nullptr, 1, 0, true);
    push_gemv(ds, pipes, m.W(L(l, "attn_k.weight")), s.h, s.k, nullptr, 1, 0, false);
    push_gemv(ds, pipes, m.W(L(l, "attn_v.weight")), s.h, s.v, nullptr, 1, 0, false);
    {
        mtl::Dispatch d;
        d.p = pipes.kv_f16 ? &pipes.p_attn_prep_f16 : &pipes.p_attn_prep;
        d.args = {mtl::Arg::B(s.qg), mtl::Arg::B(s.k), mtl::Arg::B(s.v),
                  mtl::Arg::B(m.F(L(l, "attn_q_norm.weight"))), mtl::Arg::B(m.F(L(l, "attn_k_norm.weight"))),
                  mtl::Arg::B(s.q), mtl::Arg::B(s.gate), mtl::Arg::B(s.mtp_kc), mtl::Arg::B(s.mtp_vc),
                  mtl::Arg::V(H), mtl::Arg::V(HD), mtl::Arg::V(m.n_rot), mtl::Arg::V((int) pos),
                  mtl::Arg::V(s.ctx), mtl::Arg::V(m.rope_base), mtl::Arg::V(m.eps)};
        d.grid[0] = (uint32_t) (H + HKV);
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
    }
    push_qsa_attention(ds, pipes, s, s.q, s.gate, s.att, s.mtp_kc, s.mtp_vc, H, HKV, HD, sk_force, 1, pos);
    push_gemv(ds, pipes, m.W(L(l, "attn_output.weight")), s.att, s.y, nullptr, 1, 0, true);
    {   // residual add + post norm
        mtl::Dispatch d;
        d.p = &pipes.p_add;
        d.args = {mtl::Arg::B(s.x), mtl::Arg::B(s.y), mtl::Arg::V(N)};
        d.grid[0] = (uint32_t) ((N + 127) / 128);
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
    }
    {
        mtl::Dispatch d;
        d.p = &pipes.p_rms;
        d.args = {mtl::Arg::B(s.x), mtl::Arg::B(m.F(L(l, "post_attention_norm.weight"))), mtl::Arg::B(s.h),
                  mtl::Arg::V(N), mtl::Arg::V(m.eps)};
        d.grid[0] = 1;
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
    }
    // the MoE (the block routes like any layer)
    push_gemv(ds, pipes, m.W(L(l, "ffn_gate_inp.weight")), s.h, s.router, nullptr, 1, 0, true);
    {
        mtl::Dispatch d;
        d.p = &pipes.p_topk_router;
        d.args = {mtl::Arg::B(s.router), mtl::Arg::B(s.ids), mtl::Arg::B(s.wts), mtl::Arg::V((int) g.n_expert),
                  mtl::Arg::V(K)};
        d.grid[0] = 1;
        d.tg[0] = 32;
        d.barrier = true;
        ds.push_back(d);
    }
    push_gemv(ds, pipes, m.W(L(l, "ffn_gate_exps.weight")), s.h, s.eg, &s.ids, K, 0, true);
    push_gemv(ds, pipes, m.W(L(l, "ffn_up_exps.weight")), s.h, s.eu, &s.ids, K, 0, false);
    push_gemv(ds, pipes, m.W(L(l, "ffn_gate_shexp.weight")), s.h, s.sg, nullptr, 1, 0, false);
    push_gemv(ds, pipes, m.W(L(l, "ffn_up_shexp.weight")), s.h, s.su, nullptr, 1, 0, false);
    {
        mtl::Dispatch d;
        d.p = &pipes.p_swiglu;
        d.args = {mtl::Arg::B(s.eg), mtl::Arg::B(s.eu), mtl::Arg::B(s.eh), mtl::Arg::V(K * FF)};
        d.grid[0] = (uint32_t) ((K * FF + 127) / 128);
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
    }
    {
        mtl::Dispatch d;
        d.p = &pipes.p_swiglu;
        d.args = {mtl::Arg::B(s.sg), mtl::Arg::B(s.su), mtl::Arg::B(s.sh), mtl::Arg::V(FS)};
        d.grid[0] = (uint32_t) ((FS + 127) / 128);
        d.tg[0] = 128;
        d.barrier = false;
        ds.push_back(d);
    }
    push_gemv(ds, pipes, m.W(L(l, "ffn_down_exps.weight")), s.eh, s.ey, &s.ids, K, FF, true);
    push_gemv(ds, pipes, m.W(L(l, "ffn_down_shexp.weight")), s.sh, s.sy, nullptr, 1, 0, false);
    push_gemv(ds, pipes, m.W(L(l, "ffn_gate_inp_shexp.weight")), s.h, s.sgate, nullptr, 1, 0, false);
    {
        mtl::Dispatch d;
        d.p = &pipes.p_moe_sum;
        d.args = {mtl::Arg::B(s.x), mtl::Arg::B(s.ey), mtl::Arg::B(s.wts), mtl::Arg::B(s.sy), mtl::Arg::B(s.sgate),
                  mtl::Arg::V(K), mtl::Arg::V(N)};
        d.grid[0] = (uint32_t) ((N + 127) / 128);
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
    }
    {
        mtl::Dispatch d;   // the block's normed output
        d.p = &pipes.p_rms;
        d.args = {mtl::Arg::B(s.x), mtl::Arg::B(m.F(L(l, "nextn.shared_head_norm.weight"))), mtl::Arg::B(s.hmtp),
                  mtl::Arg::V(N), mtl::Arg::V(m.eps)};
        d.grid[0] = 1;
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
    }
}

// The draft call: the rows the last window accepted re-run through the block at their positions
// (seeded by that window's main-model hidden rows, s.hmain_w), then the row of the next token `nx`
// (seeded by s.hlast) - the last row's head argmax is draft d1; the chained drafts d2.. seed from
// the block's own output (s.hmtp).  s.pos is not touched; the block's KV cache takes the rows.
static void mtp_draft(mtl::Context& cx, const Pipelines& pipes, const Model& m, State& s, bool sk_force,
                      int nx, const std::vector<int32_t>& fix, int D, int draft_n, std::vector<int32_t>& drafts) {
    const int64_t p = s.pos;
    const size_t N = (size_t) m.g.n_embd;
    const int V = (int) m.g.n_vocab;
    drafts.assign((size_t) D, 0);
    // The draft head over the first draft_n rows only (--draft-vocab, the CUDA engine's
    // STRATA_Q36_DRAFT_VOCAB): a shrunken view of the same tensor - rows [0, draft_n) read in place,
    // row i is token id i, no remap.  A draft only proposes: the verify window's full-head pick
    // decides, so a token past draft_n is a rejected draft and nothing else - the kept text is the
    // same greedy text whatever draft_n is.
    Tensor head_v = m.W("output.weight");
    const int nv = draft_n > 0 && draft_n < V ? draft_n : V;
    if (nv != V) head_v.shape[1] = nv;
    {
        std::vector<mtl::Dispatch> ds;
        for (size_t i = 0; i < fix.size(); ++i)
            push_mtp_block_row(ds, pipes, m, s, s.hmain_w, i * N * 4, fix[i],
                               p - (int64_t) fix.size() + (int64_t) i, sk_force);
        push_mtp_block_row(ds, pipes, m, s, s.hlast, 0, nx, p, sk_force);
        push_gemv(ds, pipes, head_v, s.hmtp, s.mtp_logits, nullptr, 1, 0, true);
        cx.run_graph(ds);
    }
    drafts[0] = mtp_argmax(s.mtp_logits.as<float>(), nv);
    for (int d = 1; d < D; ++d) {   // chained: (the block's own output, the last draft) at the next position
        std::vector<mtl::Dispatch> ds;
        push_mtp_block_row(ds, pipes, m, s, s.hmtp, 0, drafts[(size_t) d - 1], p + d, sk_force);
        push_gemv(ds, pipes, head_v, s.hmtp, s.mtp_logits, nullptr, 1, 0, true);
        cx.run_graph(ds);
        drafts[(size_t) d] = mtp_argmax(s.mtp_logits.as<float>(), nv);
    }
}

// The verify window: [x, d1..dD] through the main model as one T-wide chunk pass.  The GDN/conv
// dispatches run against the window's scratch states, copied from the real ones first (the
// checkpoint - the real states stay at the accept point whatever the window accepts); the KV
// caches take the rows as usual (a rejected row's cells are overwritten before any later row or
// step reads them).  Then every row's out-normed hidden (s.hmain_w: the next draft call's seeds)
// and head logits, and the host argmax per row into picks.
static void mtp_verify(mtl::Context& cx, const Pipelines& pipes, const Model& m, State& s, bool sk_force,
                       int nx, const std::vector<int32_t>& drafts, int D, std::vector<int32_t>& picks) {
    const auto& g = m.g;
    const int N = (int) g.n_embd, V = (int) g.n_vocab;
    const int T = D + 1;
    const int HV = (int) g.ssm_v_heads, DS = (int) g.ssm_state_size;
    const int C = (int) g.ssm_conv_channels;
    {
        std::vector<mtl::Dispatch> ds;   // the checkpoint: the real S/conv into the window's scratch
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (strata::core::is_qsa_layer(g, l)) continue;
            const int s_cnt = HV * DS * DS;
            mtl::Dispatch d;
            d.p = &pipes.p_gather_t;
            d.args = {mtl::Arg::B(s.S[(size_t) l]), mtl::Arg::B(s.S_win[(size_t) l]), mtl::Arg::V(s_cnt),
                      mtl::Arg::V(1), mtl::Arg::V(s_cnt)};
            d.grid[0] = (uint32_t) ((s_cnt + 127) / 128);
            d.tg[0] = 128;
            d.barrier = true;
            ds.push_back(d);
            const int c_cnt = (int) (g.ssm_d_conv - 1) * C;
            mtl::Dispatch dc;
            dc.p = &pipes.p_gather_t;
            dc.args = {mtl::Arg::B(s.conv_state[(size_t) l]), mtl::Arg::B(s.conv_win[(size_t) l]),
                       mtl::Arg::V(c_cnt), mtl::Arg::V(1), mtl::Arg::V(c_cnt)};
            dc.grid[0] = (uint32_t) ((c_cnt + 127) / 128);
            dc.tg[0] = 128;
            dc.barrier = true;
            ds.push_back(dc);
        }
        cx.run_graph(ds);
    }
    std::vector<int32_t> toks((size_t) T);
    toks[0] = nx;
    for (int d = 0; d < D; ++d) toks[(size_t) (d + 1)] = drafts[(size_t) d];
    forward_prompt_chunk(cx, pipes, m, s, toks.data(), T, s.pos, &s.S_win, &s.conv_win, sk_force);
    {
        std::vector<mtl::Dispatch> ds;   // every row's out-normed hidden and head logits
        mtl::Dispatch d;
        d.p = &pipes.p_rms;
        d.args = {mtl::Arg::B(s.xc), mtl::Arg::B(m.F("output_norm.weight")), mtl::Arg::B(s.hmain_w),
                  mtl::Arg::V(N), mtl::Arg::V(m.eps)};
        d.grid[0] = (uint32_t) T;
        d.tg[0] = 128;
        d.barrier = true;
        ds.push_back(d);
        push_c_gemv(ds, pipes, m.W("output.weight"), s.hmain_w, s.logits_w, T, N);
        cx.run_graph(ds);
    }
    picks.assign((size_t) T, 0);
    for (int r = 0; r < T; ++r)
        picks[(size_t) r] = mtp_argmax((const float*) s.logits_w.ptr + (size_t) r * V, V);
}

// After a verify window kept its first n_keep rows (row 0 = the token the caller emitted, then the
// accepted drafts): the GDN state takes those rows.  If all T rows were accepted, the window scratch
// states already hold the result - copy them to real states.  If partially accepted (n_keep < T),
// the real states (which stayed untouched at accept point) take the kept rows through the chunk path.
static void mtp_commit(mtl::Context& cx, const Pipelines& pipes, const Model& m, State& s,
                       const int32_t* toks, int n_keep, int T, bool sk_force) {
    const auto& g = m.g;
    std::memcpy(s.hlast.ptr, (const float*) s.hmain_w.ptr + (size_t) (n_keep - 1) * (size_t) g.n_embd,
                (size_t) g.n_embd * sizeof(float));
    if (n_keep == T) {
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (strata::core::is_qsa_layer(g, l)) continue;
            std::memcpy(s.S[(size_t) l].ptr, s.S_win[(size_t) l].ptr, s.S[(size_t) l].bytes);
            std::memcpy(s.conv_state[(size_t) l].ptr, s.conv_win[(size_t) l].ptr, s.conv_state[(size_t) l].bytes);
        }
    } else {
        forward_prompt_chunk(cx, pipes, m, s, toks, n_keep, s.pos, nullptr, nullptr, sk_force);
    }
    s.pos += n_keep;
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n' || s[i] == '\r')) ++i;
        if (i >= s.size()) break;
        v.push_back(std::atoi(s.c_str() + i));
        while (i < s.size() && s[i] != ',' && s[i] != ' ' && s[i] != '\n') ++i;
    }
    return v;
}

}  // namespace

int run(int argc, char** argv) {
    std::string model_path;
    std::string tokens_str;
    int n_gen = 64;
    int ctx = 4096;
    int prefill_chunk = 0;   // --prefill N: the prompt-chunk size (0 = token-by-token, as before)
    bool prefill_given = false;
    bool serve_mode = false;
    int mtp_d = 0;           // --mtp N: MTP draft tokens per speculative step (0 = off, as before)
    int draft_vocab = -1;    // --draft-vocab N: the MTP drafts pick among the first N rows of the head (-1 = unset)
    bool kv_f16 = false;     // --kv-f16: the QSA KV caches (and the MTP draft cache) store fp16

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--serve") {
            serve_mode = true;
        } else if ((a == "--native" || a == "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--tokens" && i + 1 < argc) {
            tokens_str = argv[++i];
        } else if ((a == "--n" || a == "--max-new") && i + 1 < argc) {
            n_gen = std::atoi(argv[++i]);
        } else if ((a == "--ctx" || a == "--max-context") && i + 1 < argc) {
            ctx = std::atoi(argv[++i]);
        } else if (a == "--prefill" && i + 1 < argc) {
            prefill_given = true;
            const std::string pv = argv[++i];
            // "auto" is what setup writes for this family and what the CUDA engine takes as pick-for-me; here it
            // used to fall into atoi (0) and silently disable the chunk path - a 4K prompt then read token-by-token
            // with no PP progress lines (round 23).  auto = the parity-verified chunk.
            if (pv.rfind("auto", 0) == 0) {
                prefill_chunk = 512;
                std::fprintf(stderr, "strata metal q36: --prefill auto: chunk 512\n");
            } else {
                prefill_chunk = std::atoi(pv.c_str());
            }
        } else if (a == "--mtp" && i + 1 < argc) {
            // a number of drafts; Flash-Next's "--mtp <draft layer dir>" means nothing for this family
            // (the CUDA engine, src/qwen35/q36_engine.cu, takes the same integer here)
            const std::string mv = argv[++i];
            if (!mv.empty() && mv[0] >= '0' && mv[0] <= '9') {
                mtp_d = std::atoi(mv.c_str());
                if (mtp_d > 16) {
                    std::fprintf(stderr, "strata metal q36: --mtp %d is past the 16-draft cap\n", mtp_d);
                    return 2;
                }
            } else {
                std::fprintf(stderr, "strata metal q36: ignoring --mtp %s (this family's MTP is the GGUF's own "
                                     "block: --mtp N drafts)\n", mv.c_str());
            }
        } else if (a == "--draft-vocab" && i + 1 < argc) {
            // a number of rows: the drafts pick among the first N rows of output.weight (the CUDA engine,
            // src/qwen35/q36_engine.cu, takes the same integer here; a subset FILE is Flash-Next's
            // --mtp-draft-vocab, a different name)
            draft_vocab = std::atoi(argv[++i]);
        } else if (a == "--kv-f16") {
            kv_f16 = true;
            std::fprintf(stderr, "strata metal q36: --kv-f16: the QSA KV caches (and the MTP draft cache) store "
                                 "fp16, unpacked to fp32 in the attention kernels\n");
        }
    }
    if (prefill_chunk < 0) prefill_chunk = 0;
    if (prefill_chunk == 0 && env_flag("STRATA_Q36M_PREFILL")) prefill_chunk = 512;
    // The no-flag default.  0 = token-by-token, the released behavior, until the M2 chunk-size benchmark
    // (docs/QWEN36_METAL.md) measures the chunk path >= 5x faster on every size; then this becomes the
    // parity-verified winner (512 unless a larger chunk passes the 10-prompt gate).  An explicit
    // `--prefill 0` always gives the old token-by-token path; the defaulted chunk must also pass the
    // startup memory gate (a chunk the working set cannot fit downgrades instead of refusing).
    const int default_prefill_chunk = 0;
    if (prefill_chunk == 0 && !prefill_given) prefill_chunk = default_prefill_chunk;

    if (model_path.empty()) {
        std::fprintf(stderr, "strata metal q36: specify --model <path.gguf>\n");
        return 2;
    }

    mtl::Context cx;
    cx.set_serial_graphs(true);   // the Qwen3.6 graphs need the Serial dispatch type (mtl_rt.h)
    std::fprintf(stderr, "strata metal q36: GPU %s (recommended working set: %.1f GB)\n",
                 cx.device_name().c_str(), cx.recommended_working_set() / (1024.0 * 1024.0 * 1024.0));

    Pipelines pipes;
    pipes.init(cx);
    if (kv_f16) pipes.init_kv_f16(cx);   // the second runtime compile + the seven f16 pipelines, flagged runs only

    Model m;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const strata::GgufModel gm = strata::GgufModel::open(model_path);
    if (!strata::core::geometry_from_gguf(gm.meta(), m.g, m.top_k, err)) {
        std::fprintf(stderr, "strata metal q36: geometry error: %s\n", err.c_str());
        return 1;
    }
    if (m.g.family != strata::ModelFamily::Qwen35Moe) {
        std::fprintf(stderr, "strata metal q36: expected qwen35moe architecture\n");
        return 1;
    }
    if (mtp_d > 0 && m.g.n_mtp_layers <= 0) {
        std::fprintf(stderr, "strata metal q36: --mtp %d needs the GGUF's own MTP block "
                             "(qwen35moe.nextn_predict_layers); this file has none\n", mtp_d);
        return 1;
    }

    // The draft-vocab subset (the CUDA engine's STRATA_Q36_DRAFT_VOCAB, q36_engine.cu): the flag wins,
    // the env is the fallback, and 0 = the whole vocabulary, as before.
    int draft_n = draft_vocab;
    if (draft_n < 0)
        if (const char* e = std::getenv("STRATA_Q36_DRAFT_VOCAB")) draft_n = std::atoi(e);
    if (draft_n < 0) draft_n = 0;
    if (draft_vocab >= 0 && mtp_d == 0)
        std::fprintf(stderr, "strata metal q36: --draft-vocab %d has no effect without --mtp N\n", draft_vocab);
    if (draft_n > 0 && draft_n >= m.g.n_vocab) {
        std::fprintf(stderr, "strata metal q36: --draft-vocab %d covers all %lld rows: the full head stays\n",
                     draft_n, (long long) m.g.n_vocab);
        draft_n = 0;
    }

    const std::string p = "qwen35moe.";
    if (const strata::MetaValue* v = gm.meta().get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.dimension_count")) m.n_rot = (int) v->u;
    const bool sk_force = env_flag("STRATA_Q36M_ATTN_SK");
    const bool gqa_fold = env_flag("STRATA_Q36M_ATTN_GQA");
    const int attn_rows = q36_attn_rows();
    if (attn_rows > 1 && (long long) attn_rows * m.g.n_head > SK_ROWS_MAX) {
        std::fprintf(stderr, "strata metal q36: STRATA_Q36M_ATTN_ROWS=%d takes %d x H %lld = %lld query "
                             "rows per split-K dispatch, past the SK_ROWS_MAX %d scratch bound (max B %d "
                             "at H %lld)\n",
                     attn_rows, attn_rows, (long long) m.g.n_head, (long long) attn_rows * m.g.n_head,
                     SK_ROWS_MAX, SK_ROWS_MAX / (int) m.g.n_head, (long long) m.g.n_head);
        return 1;
    }
    if (attn_rows > 1)
        std::fprintf(stderr, "strata metal q36: STRATA_Q36M_ATTN_ROWS=%d: the split-K pair dispatches %d "
                             "token rows (%d query rows) per part/merge dispatch\n",
                     attn_rows, attn_rows, attn_rows * (int) m.g.n_head);
    if (gqa_fold) {
        // the fold is a no-op at one query head per KV head, and its threadgroup staging is bounded:
        // the folded split-K part takes HG * (SK_HD + 8 + SK_CELLS) floats, the folded k_attn part
        // HG * D - both must fit the 32 KB threadgroup ceiling.  Refuse with the numbers; no fallback.
        const long long hg = (long long)(m.g.n_head / m.g.n_head_kv);
        const size_t tg_sk = (size_t) hg * (SK_HD + 8 + SK_CELLS) * sizeof(float);
        const size_t tg_a = (size_t) hg * (size_t) m.g.head_dim * sizeof(float);
        if (hg < 2 || tg_sk > 32768 || tg_a > 32768) {
            std::fprintf(stderr, "strata metal q36: STRATA_Q36M_ATTN_GQA cannot fold H/HKV = %lld "
                                 "(H %lld, HKV %lld, head_dim %lld): %s; threadgroup staging %zu B (split-K) / "
                                 "%zu B (k_attn) vs the 32768 B ceiling\n",
                         hg, (long long) m.g.n_head, (long long) m.g.n_head_kv,
                         (long long) m.g.head_dim, hg < 2 ? "folding is a no-op" : "staging past the ceiling",
                         tg_sk, tg_a);
            return 1;
        }
    }

    // Wrap GGUF tensors no-copy directly into Metal buffers
    uint64_t total_weight_bytes = 0;
    std::vector<mtl::Buffer> wrapped_shards;
    for (size_t s = 0; s < gm.size(); ++s) {
        const strata::GgufFile& f = gm.shard(s);
        // Each shard is already mmapped; wrap the mapped region no-copy
        mtl::Buffer sb = cx.wrap((void*) f.data(), f.file_size(), cx.max_buffer_length());
        wrapped_shards.push_back(sb);

        for (const strata::TensorInfo& ti : f.tensors()) {
            if (mtp_d <= 0 && ti.name.rfind("blk." + std::to_string(m.g.n_layers) + ".", 0) == 0)
                continue;   // the MTP block: wrapped only when drafts are on (--mtp N)
            const uint64_t nb = strata::tensor_payload_bytes(ti);
            const uint8_t* src = f.tensor_data(ti);
            const bool conv = ti.name.size() > 17 && ti.name.compare(ti.name.size() - 17, 17, "ssm_conv1d.weight") == 0;

            if (ti.shape.size() == 1 || conv) {
                // Convert 1D vectors to F32 in Metal shared buffer
                std::vector<float> h(ti.elements());
                if (ti.type == T_F32) std::memcpy(h.data(), src, h.size() * 4);
                else if (ti.type == T_BF16)
                    for (size_t i = 0; i < h.size(); ++i) {
                        const uint32_t u = (uint32_t) (src[2 * i] | (src[2 * i + 1] << 8)) << 16;
                        std::memcpy(&h[i], &u, 4);
                    }
                else if (ti.type == T_F16)
                    for (size_t i = 0; i < h.size(); ++i) h[i] = h2f_host((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));

                mtl::Buffer b = cx.alloc(h.size() * sizeof(float));
                std::memcpy(b.ptr, h.data(), h.size() * sizeof(float));
                m.f32[ti.name] = b;
                total_weight_bytes += h.size() * 4;

                if (ti.name.find("ffn_gate_inp_shexp.weight") != std::string::npos) {
                    Tensor w;
                    w.type = T_F32;
                    w.shape = {(int64_t) h.size(), 1};
                    w.row_bytes = h.size() * 4;
                    w.b = b;
                    w.offset = 0;
                    m.t[ti.name] = w;
                }
            } else {
                Tensor w;
                w.type = (int) ti.type;
                for (uint64_t d : ti.shape) w.shape.push_back((int64_t) d);
                w.row_bytes = row_bytes_of(w.type, w.shape[0]);
                w.b = sb;
                w.offset = (size_t) (src - f.data());
                m.t[ti.name] = w;
                total_weight_bytes += nb;
            }
        }
    }

    std::fprintf(stderr, "strata metal q36: model loaded in %.2f s (%.2f GB weights wrapped no-copy)\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                 total_weight_bytes / (1024.0 * 1024.0 * 1024.0));
    if (mtp_d > 0)
        std::fprintf(stderr, "strata metal q36: --mtp %d: the draft block (blk.%lld) is loaded\n",
                     mtp_d, (long long) m.g.n_layers);
    if (mtp_d > 0 && draft_n > 0) {
        const size_t rb = m.W("output.weight").row_bytes;
        std::fprintf(stderr, "strata metal q36: --draft-vocab %d: the draft pick reads the head's first %d rows "
                             "(%.1f MB per draft step against the full head's %.0f MB)\n",
                     draft_n, draft_n, (double) draft_n * rb / 1e6, (double) m.g.n_vocab * rb / 1e6);
    }

    // Allocate runtime state buffers
    State s;
    s.ctx = ctx;
    const auto& g = m.g;
    const int N = (int) g.n_embd, FF = (int) g.n_ff, K = (int) m.top_k;
    s.x = cx.alloc(N * sizeof(float));
    s.h = cx.alloc(N * sizeof(float));
    s.y = cx.alloc(N * sizeof(float));
    s.qkv = cx.alloc(g.ssm_conv_channels * sizeof(float));
    s.z = cx.alloc(g.ssm_value_dim * sizeof(float));
    s.alpha = cx.alloc(g.ssm_v_heads * sizeof(float));
    s.beta = cx.alloc(g.ssm_v_heads * sizeof(float));
    s.conv_out = cx.alloc(g.ssm_conv_channels * sizeof(float));
    s.gdn_out = cx.alloc(g.ssm_value_dim * sizeof(float));
    s.qg = cx.alloc(2 * g.n_head * g.head_dim * sizeof(float));
    s.k = cx.alloc(g.n_head_kv * g.head_dim * sizeof(float));
    s.v = cx.alloc(g.n_head_kv * g.head_dim * sizeof(float));
    s.q = cx.alloc(g.n_head * g.head_dim * sizeof(float));
    s.gate = cx.alloc(g.n_head * g.head_dim * sizeof(float));
    s.att = cx.alloc(g.n_head * g.head_dim * sizeof(float));
    s.router = cx.alloc(g.n_expert * sizeof(float));
    s.eg = cx.alloc((size_t) K * FF * sizeof(float));
    s.eu = cx.alloc((size_t) K * FF * sizeof(float));
    s.eh = cx.alloc((size_t) K * FF * sizeof(float));
    s.ey = cx.alloc((size_t) K * N * sizeof(float));
    s.sg = cx.alloc(g.n_ff_shexp * sizeof(float));
    s.su = cx.alloc(g.n_ff_shexp * sizeof(float));
    s.sh = cx.alloc(g.n_ff_shexp * sizeof(float));
    s.sy = cx.alloc(N * sizeof(float));
    s.sgate = cx.alloc(sizeof(float));
    s.wts = cx.alloc(K * sizeof(float));
    s.logits = cx.alloc(g.n_vocab * sizeof(float));
    s.ids = cx.alloc(K * sizeof(int));

    // Split-K attention scratch: one partial per (query row, 256-cell chunk), up to SK_ROWS_MAX rows per
    // dispatch (decode uses n_head of them; the prompt chunks row-block to the same bound).
    {
        const int n_chunk_max = (ctx + SK_CELLS - 1) / SK_CELLS;
        s.sk_pacc = cx.alloc((size_t) SK_ROWS_MAX * n_chunk_max * SK_CELLS * sizeof(float));
        s.sk_pm = cx.alloc((size_t) SK_ROWS_MAX * n_chunk_max * sizeof(float));
        s.sk_pl = cx.alloc((size_t) SK_ROWS_MAX * n_chunk_max * sizeof(float));
    }

    // GQA-folded score scratch (STRATA_Q36M_ATTN_GQA=1): one row's scores for every head,
    // [head][cell] with the dispatch's n_pos as the row stride, reused per row (dispatch barriers
    // separate rows).
    if (gqa_fold)
        s.gqa_scr = cx.alloc((size_t) g.n_head * (size_t) ctx * sizeof(float));

    // Prompt-chunk buffers (--prefill N), and the same scratch for the MTP verify window (--mtp N:
    // the window is a chunk of mtp_d + 1 rows through the chunk kernels).  Sized for this run's
    // largest chunk/window; the prompt's last token is never chunked - it runs as a decode window,
    // which is also where the logits come from.
    const int ct = (prefill_chunk > 0 || mtp_d > 0) ? std::max(prefill_chunk, mtp_d + 1) : 0;
    if (ct > 0) {
        const size_t CT = (size_t) ct;
        s.toks_c = cx.alloc(CT * sizeof(int));
        s.xc = cx.alloc(CT * N * sizeof(float));
        s.hc = cx.alloc(CT * N * sizeof(float));
        s.yc = cx.alloc(CT * N * sizeof(float));
        s.qkv_c = cx.alloc(CT * g.ssm_conv_channels * sizeof(float));
        s.conv_out_c = cx.alloc(CT * g.ssm_conv_channels * sizeof(float));
        s.z_c = cx.alloc(CT * g.ssm_value_dim * sizeof(float));
        s.gdn_out_c = cx.alloc(CT * g.ssm_value_dim * sizeof(float));
        s.alpha_c = cx.alloc(CT * g.ssm_v_heads * sizeof(float));
        s.beta_c = cx.alloc(CT * g.ssm_v_heads * sizeof(float));
        s.qg_c = cx.alloc(CT * 2 * g.n_head * g.head_dim * sizeof(float));
        s.k_c = cx.alloc(CT * g.n_head_kv * g.head_dim * sizeof(float));
        s.v_c = cx.alloc(CT * g.n_head_kv * g.head_dim * sizeof(float));
        s.q_c = cx.alloc(CT * g.n_head * g.head_dim * sizeof(float));
        s.gate_c = cx.alloc(CT * g.n_head * g.head_dim * sizeof(float));
        s.att_c = cx.alloc(CT * g.n_head * g.head_dim * sizeof(float));
        s.router_c = cx.alloc(CT * g.n_expert * sizeof(float));
        s.ids_c = cx.alloc(CT * K * sizeof(int));
        s.wts_c = cx.alloc(CT * K * sizeof(float));
        s.scr = cx.alloc(2 * 256 * sizeof(int));
        s.srt_in_gu = cx.alloc(CT * K * sizeof(int));
        s.srt_in_d = cx.alloc(CT * K * sizeof(int));
        s.pos_c = cx.alloc(CT * K * sizeof(int));
        s.eg_c = cx.alloc(CT * K * FF * sizeof(float));
        s.eu_c = cx.alloc(CT * K * FF * sizeof(float));
        s.eh_c = cx.alloc(CT * K * FF * sizeof(float));
        s.ey_c = cx.alloc(CT * K * N * sizeof(float));
        s.sg_c = cx.alloc(CT * g.n_ff_shexp * sizeof(float));
        s.su_c = cx.alloc(CT * g.n_ff_shexp * sizeof(float));
        s.sh_c = cx.alloc(CT * g.n_ff_shexp * sizeof(float));
        s.sy_c = cx.alloc(CT * N * sizeof(float));
        s.sgate_c = cx.alloc(CT * sizeof(float));
        s.hg_c = cx.alloc((size_t) CT * K * N * sizeof(float));
        s.ident_c = cx.alloc(CT * K * sizeof(int));
        for (int i = 0; i < CT * K; ++i) s.ident_c.as<int>()[i] = i;
        // The WY form's scratch (STRATA_Q36M_GDN_WY=1), allocated before the working-set refusal below
        // so cx.allocated() counts it.  The kernels assume the 128-wide state and 32-token chunks.
        if (q36_gdn_wy()) {
            if (g.ssm_state_size != WY_S) {
                std::fprintf(stderr, "q36_metal: the WY chunk GDN needs ssm_state_size %d, model has %d\n", WY_S,
                             (int) g.ssm_state_size);
                std::exit(1);
            }
            const size_t NC = (CT + WY_GC - 1) / WY_GC;
            s.gqn_c = cx.alloc(CT * g.ssm_k_heads * WY_S * sizeof(float));
            s.gkn_c = cx.alloc(CT * g.ssm_k_heads * WY_S * sizeof(float));
            s.gvc_c = cx.alloc(CT * g.ssm_v_heads * WY_S * sizeof(float));
            s.ggb_c = cx.alloc(CT * g.ssm_v_heads * 2 * sizeof(float));
            s.gU_c = cx.alloc(g.ssm_v_heads * NC * WY_GC * WY_S * sizeof(float));
            s.gW_c = cx.alloc(g.ssm_v_heads * NC * WY_GC * WY_S * sizeof(float));
            s.glgo_c = cx.alloc(g.ssm_v_heads * NC * WY_GC * sizeof(float));
            s.gdelta_c = cx.alloc(g.ssm_v_heads * NC * WY_GC * WY_S * sizeof(float));
            std::fprintf(stderr,
                         "strata metal q36: the chunk GDN runs the WY form (STRATA_Q36M_GDN_WY=1), scratch %.2f MB\n",
                         (double) (CT * (2 * (size_t) g.ssm_k_heads + g.ssm_v_heads) * WY_S + CT * g.ssm_v_heads * 2
                                   + (size_t) g.ssm_v_heads * NC * WY_GC * (3 * WY_S + 1))
                             * 4 / (1024.0 * 1024.0));
        }
        // The MMA dense path (STRATA_Q36M_DENSE_MMA=1): the fp16 staging (the chunk's X rows) and one
        // fp16 weight arena reused per matrix, sized from the model's actual dense matrices whose type
        // has a dq_f16 pipeline; allocated before the working-set refusal so cx.allocated() counts it.
        if (q36_dense_mma()) {
            pipes.init_dense_mma(cx);
            static const char* const dense_names[] = {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
                                                      "attn_q.weight",   "attn_k.weight",    "attn_v.weight",
                                                      "attn_output.weight", "ffn_gate_shexp.weight",
                                                      "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
            size_t wh_half = 0, xh_half = 0;
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (const char* nm : dense_names) {
                    if (m.t.count(L(l, nm)) == 0) continue;   // the layer kind that has no such matrix
                    const Tensor& w = m.t.at(L(l, nm));
                    if (pipes.p_dq_c.count(w.type) == 0) continue;   // falls back to k_gemv_c, needs no arena
                    const size_t nin = (size_t) w.shape[0], nout = (size_t) w.shape[1];
                    wh_half = std::max(wh_half, nin * nout);
                    xh_half = std::max(xh_half, nin);
                }
            if (wh_half == 0) {
                std::fprintf(stderr, "q36_metal: STRATA_Q36M_DENSE_MMA=1 but no dense matrix has a dq_f16 pipeline\n");
                std::exit(1);
            }
            s.xh_c = cx.alloc(xh_half * CT * sizeof(uint16_t));
            s.wh_c = cx.alloc(wh_half * sizeof(uint16_t));
            std::fprintf(stderr,
                         "strata metal q36: the chunk's dense projections run on the matrix units "
                         "(STRATA_Q36M_DENSE_MMA=1), fp16 staging %.2f MB\n",
                         (double) (xh_half * CT + wh_half) * 2 / (1024.0 * 1024.0));
        }
        if ((int) g.n_ff == 2048 && pipes.p_gemv_lpr8.count(m.W(L(0, "ffn_down_exps.weight")).type) > 0
            && !((int) g.n_embd == 2048 && pipes.p_gemv_lpr8.count(m.W(L(0, "ffn_gate_exps.weight")).type) > 0)) {
            std::fprintf(stderr, "q36_metal: chunk prefill cannot reproduce the decode experts for this quant "
                                 "mix (n_ff 2048, lpr8-typed down, non-lpr8 gate/up)\n");
            std::exit(1);
        }
        std::fprintf(stderr,
                     "strata metal q36: chunk expert kernels: gate/up lpr8=%d down lpr8=%d (the entry tables and "
                     "their placement atomics %s)\n",
                     (int) ((int) g.n_embd == 2048 && pipes.p_gemv_lpr8.count(m.W(L(0, "ffn_gate_exps.weight")).type) > 0),
                     (int) ((int) g.n_ff == 2048 && pipes.p_gemv_lpr8.count(m.W(L(0, "ffn_down_exps.weight")).type) > 0),
                     ((int) g.n_embd == 2048 && pipes.p_gemv_lpr8.count(m.W(L(0, "ffn_gate_exps.weight")).type) > 0
                      && (int) g.n_ff == 2048 && pipes.p_gemv_lpr8.count(m.W(L(0, "ffn_down_exps.weight")).type) > 0)
                         ? "are skipped"
                         : "are in play");
        pipes.init_prompt(cx, ct);
        if (prefill_chunk > 0)
            std::fprintf(stderr,
                         "strata metal q36: prompt chunks of %d tokens on (chunk buffers %.2f GB)\n",
                         prefill_chunk, (double) (CT * K * (size_t) (3 * FF + 2 * N + 5)) / (1024.0 * 1024.0 * 1024.0)
                             + (double) (CT * (size_t) (6 * N + 2 * g.ssm_conv_channels + 2 * g.ssm_value_dim
                                                        + 2 * g.ssm_v_heads + 2 * g.n_head * g.head_dim + 2 * g.n_head_kv * g.head_dim
                                                        + 3 * g.n_head * g.head_dim + g.n_expert + 3 * g.n_ff_shexp + 1) * 4
                                        + CT * K * 16 + 3 * 256 * 4) / (1024.0 * 1024.0 * 1024.0));
    }

    // Working-set refusal with the numbers (the CUDA engine refuses a count that cannot fit, with the
    // numbers): everything allocated above (weights, KV cache, recurrent state, split-K and chunk scratch)
    // plus a reserve for sampling and transients.  Only enforced above the 8,192-token context the
    // threadgroup attention could reach - at or below it every setup runs exactly as before - and
    // STRATA_Q36M_MEM_OK=1 overrides it.
    {
        uint64_t mtp_bytes = 0;
        if (mtp_d > 0) {
            int64_t n_gdn = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) if (!strata::core::is_qsa_layer(g, l)) ++n_gdn;
            mtp_bytes = 2 * (uint64_t) g.n_head_kv * (size_t) ctx * g.head_dim * (kv_f16 ? 2 : 4)   // the draft block's cache
                        + (uint64_t) n_gdn * ((g.ssm_d_conv - 1) * g.ssm_conv_channels
                                              + g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size) * 4
                        + (2 * (size_t) g.n_embd + 3 * (size_t) g.n_embd + g.n_vocab
                           + (size_t) (mtp_d + 1) * (g.n_embd + g.n_vocab)) * 4;   // the draft/window scratch
        }
        // --kv-f16: est also counts the main KV caches it is about to allocate (they halve under the flag,
        // so a bigger ctx can fit).  The default path's est stays exactly as it has always been - it has
        // never counted the per-layer KV (they allocate below this gate), and the fp32 refusal behavior
        // is frozen (requirements OQ1).
        uint64_t kv_est = 0;
        if (kv_f16) {
            int64_t n_qsa = 0;
            for (int64_t l = 0; l < g.n_layers; ++l) if (strata::core::is_qsa_layer(g, l)) ++n_qsa;
            kv_est = (uint64_t) n_qsa * 2 * (uint64_t) g.n_head_kv * (uint64_t) ctx * (uint64_t) g.head_dim * 2;
        }
        const uint64_t est = cx.allocated() + mtp_bytes + kv_est + (256ull << 20);
        const uint64_t rec = cx.recommended_working_set();
        if ((ctx > SK_TG_CAP || prefill_chunk > 0 || mtp_d > 0) && est > rec && !env_flag("STRATA_Q36M_MEM_OK")) {
            std::fprintf(stderr,
                         "strata metal q36: ctx %d takes ~%.2f GB allocated (+0.25 reserve) past the "
                         "recommended working set %.2f GB - lower --ctx (or --prefill, or --mtp) or set "
                         "STRATA_Q36M_MEM_OK=1\n",
                         ctx, est / 1e9, rec / 1e9);
            return 1;
        }
    }

    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (strata::core::is_qsa_layer(g, l)) {
            s.conv_state.push_back({});
            s.S.push_back({});
            const size_t cache_bytes =
                (size_t) g.n_head_kv * s.ctx * g.head_dim * (kv_f16 ? 2 : 4);   // fp16 KV: 2 B/elem (the host
                // never reads or writes KV values - the memsets only; zero bytes are zero half)
            s.kc.push_back(cx.alloc(cache_bytes));
            s.vc.push_back(cx.alloc(cache_bytes));
            std::memset(s.kc.back().ptr, 0, cache_bytes);
            std::memset(s.vc.back().ptr, 0, cache_bytes);
        } else {
            const size_t conv_bytes = (size_t) (g.ssm_d_conv - 1) * g.ssm_conv_channels * sizeof(float);
            const size_t s_bytes = (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * sizeof(float);
            s.conv_state.push_back(cx.alloc(conv_bytes));
            s.S.push_back(cx.alloc(s_bytes));
            std::memset(s.conv_state.back().ptr, 0, conv_bytes);
            std::memset(s.S.back().ptr, 0, s_bytes);
            s.kc.push_back({});
            s.vc.push_back({});
        }
    }

    // MTP speculative decoding (--mtp N): the draft block's own KV cache (it is a full-attention
    // layer), the verify window's scratch recurrent states, and the draft/window scratch.
    if (mtp_d > 0) {
        const size_t cache_bytes = (size_t) g.n_head_kv * s.ctx * g.head_dim * (kv_f16 ? 2 : 4);   // fp16 KV: 2 B/elem
        s.mtp_kc = cx.alloc(cache_bytes);
        s.mtp_vc = cx.alloc(cache_bytes);
        std::memset(s.mtp_kc.ptr, 0, cache_bytes);
        std::memset(s.mtp_vc.ptr, 0, cache_bytes);
        s.S_win.assign((size_t) g.n_layers, {});
        s.conv_win.assign((size_t) g.n_layers, {});
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (strata::core::is_qsa_layer(g, l)) continue;
            const size_t conv_bytes = (size_t) (g.ssm_d_conv - 1) * g.ssm_conv_channels * sizeof(float);
            const size_t st_bytes = (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * sizeof(float);
            s.conv_win[(size_t) l] = cx.alloc(conv_bytes);
            s.S_win[(size_t) l] = cx.alloc(st_bytes);
            std::memset(s.conv_win[(size_t) l].ptr, 0, conv_bytes);
            std::memset(s.S_win[(size_t) l].ptr, 0, st_bytes);
        }
        s.mtp_cat = cx.alloc(2 * (size_t) N * sizeof(float));
        s.hmtp = cx.alloc((size_t) N * sizeof(float));   // the block's last row's output: the chained drafts' seed
        s.hlast = cx.alloc((size_t) N * sizeof(float));
        s.hmain_w = cx.alloc((size_t) (mtp_d + 1) * N * sizeof(float));   // the window's per-row normed hiddens
        s.mtp_logits = cx.alloc((size_t) g.n_vocab * sizeof(float));
        s.logits_w = cx.alloc((size_t) (mtp_d + 1) * g.n_vocab * sizeof(float));
        std::fprintf(stderr, "strata metal q36: mtp %d drafts: the draft block's cache and the window's "
                             "scratch states are up\n", mtp_d);
    }

    // --kv-f16: the real KV numbers (gate 5's measurement - the memory table in docs/QWEN36_METAL.md §9
    // reads off this line).
    if (kv_f16) {
        int64_t n_qsa = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) if (strata::core::is_qsa_layer(g, l)) ++n_qsa;
        const uint64_t kv16 = (uint64_t) n_qsa * 2 * (uint64_t) g.n_head_kv * (uint64_t) s.ctx * (uint64_t) g.head_dim * 2;
        if (mtp_d > 0) {
            const uint64_t d16 = 2 * (uint64_t) g.n_head_kv * (uint64_t) s.ctx * (uint64_t) g.head_dim * 2;
            std::fprintf(stderr,
                         "strata metal q36: --kv-f16: KV caches fp16: %lld QSA layers x 2 (K,V) x %lld KV heads x "
                         "%d ctx x %d dims x 2 B = %.2f GB (fp32: %.2f GB); draft block %.2f GB (fp32: %.2f GB)\n",
                         (long long) n_qsa, (long long) g.n_head_kv, s.ctx, (int) g.head_dim,
                         kv16 / 1e9, kv16 * 2.0 / 1e9, d16 / 1e9, d16 * 2.0 / 1e9);
        } else {
            std::fprintf(stderr,
                         "strata metal q36: --kv-f16: KV caches fp16: %lld QSA layers x 2 (K,V) x %lld KV heads x "
                         "%d ctx x %d dims x 2 B = %.2f GB (fp32: %.2f GB)\n",
                         (long long) n_qsa, (long long) g.n_head_kv, s.ctx, (int) g.head_dim,
                         kv16 / 1e9, kv16 * 2.0 / 1e9);
        }
    }

    auto sample_next = [&](float temp, float top_p) -> int {
        const float* lg = s.logits.as<float>();
        const int V = (int) g.n_vocab;
        if (temp <= 0.01f) {
            int best_id = 0;
            float best_val = -1e30f;
            for (int i = 0; i < V; ++i) {
                if (std::isnan(lg[i])) continue;
                if (lg[i] > best_val) {
                    best_val = lg[i];
                    best_id = i;
                }
            }
            return best_id;
        }
        float mx = -1e30f;
        for (int i = 0; i < V; ++i) if (!std::isnan(lg[i]) && lg[i] > mx) mx = lg[i];
        std::vector<std::pair<float, int>> probs;
        probs.reserve(V);
        float sum = 0.0f;
        for (int i = 0; i < V; ++i) {
            if (std::isnan(lg[i])) continue;
            float p = std::exp((lg[i] - mx) / temp);
            probs.push_back({p, i});
            sum += p;
        }
        if (sum <= 0.0f || probs.empty()) return 0;
        for (auto& pr : probs) pr.first /= sum;
        if (top_p < 1.0f) {
            std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            float cum = 0.0f;
            size_t cutoff = 0;
            for (; cutoff < probs.size(); ++cutoff) {
                cum += probs[cutoff].first;
                if (cum >= top_p) { ++cutoff; break; }
            }
            probs.resize(std::min(cutoff, probs.size()));
            float nsum = 0.0f;
            for (const auto& pr : probs) nsum += pr.first;
            for (auto& pr : probs) pr.first /= nsum;
        }
        float r = ((float) std::rand()) / (float) RAND_MAX;
        for (const auto& pr : probs) {
            r -= pr.first;
            if (r <= 0.0f) return pr.second;
        }
        return probs.back().second;
    };

    std::vector<int> ids_host(K);

    const bool zero_state = env_flag("STRATA_Q36M_ZERO_STATE");     // zero scratch at request start
    const bool poison_state = env_flag("STRATA_Q36M_POISON_STATE"); // NaN/-1 fill wins when both set
    const bool prefix_reset = env_flag("STRATA_Q36M_PREFIX_RESET"); // T8-r1 A/B: force the old full reset

    if (serve_mode) {
        std::printf("READY %d stop\n", s.ctx);
        std::fflush(stdout);

        std::atomic<bool> stop_flag{false};
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> lines;
        bool eof = false;

        std::thread reader([&] {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") {
                    stop_flag.store(true);
                    continue;
                }
                std::lock_guard<std::mutex> lk(mu);
                lines.push_back(l);
                cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        });
        reader.detach();

        // Exactly the tokens the model has read: live_tokens.size() == s.pos whenever a request is planned.  A
        // sampled token enters when it is fed, not when it is shown, so a reply's last token (shown, never fed)
        // stays out and the next request that contains it reads it.
        std::vector<int> live_tokens;

        // T8-r1: the divergence restore.  A request that diverges from live_tokens resumes from the deepest
        // prompt-end checkpoint that still prefixes it instead of re-reading everything.  The chain holds the
        // last two prompt ends; each entry's S/conv/logits/hlast copies live in slot `entry.slot` of the fixed
        // sets below, allocated at the first checkpoint and reused in place (the Context owns its buffers and
        // never frees until exit, so per-entry allocations would grow the footprint monotonically).  KV is
        // never copied: it is position-indexed, rolling s.pos back is the whole rewind.
        std::vector<PrefixCheckpoint> prefix_chain;
        std::vector<std::vector<mtl::Buffer>> cp_S, cp_conv;   // [slot][non-QSA layer]
        std::vector<mtl::Buffer> cp_logits, cp_hlast;          // [slot]
        auto restore_prefix = [&](const PrefixCheckpoint& cp) {
            size_t nl = 0;
            for (int64_t l = 0; l < m.g.n_layers; ++l) {
                if (strata::core::is_qsa_layer(m.g, l)) continue;
                std::memcpy(s.S[(size_t) l].ptr, cp_S[(size_t) cp.slot][(size_t) nl].ptr, s.S[(size_t) l].bytes);
                std::memcpy(s.conv_state[(size_t) l].ptr, cp_conv[(size_t) cp.slot][(size_t) nl].ptr,
                            s.conv_state[(size_t) l].bytes);
                ++nl;
            }
            std::memcpy(s.logits.ptr, cp_logits[(size_t) cp.slot].ptr, s.logits.bytes);
            if (mtp_d > 0) std::memcpy(s.hlast.ptr, cp_hlast[(size_t) cp.slot].ptr, s.hlast.bytes);
            s.pos = (int) cp.pos;
        };

        for (;;) {
            std::string line;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return eof || !lines.empty(); });
                if (lines.empty() && eof) break;
                line = lines.front();
                lines.pop_front();
            }

            if (line.empty()) continue;
            if (line.rfind("GEN", 0) != 0) {
                std::printf("ERR expected GEN <max_new> [key=value ...] <ids>\n");
                std::fflush(stdout);
                continue;
            }

            stop_flag.store(false);
            const char* p = line.c_str() + 3;
            while (*p == ' ') ++p;
            int max_new = std::atoi(p);
            while (*p && *p != ' ') ++p;

            float temperature = 0.0f;
            float top_p = 1.0f;
            for (;;) {
                while (*p == ' ') ++p;
                const char* st0 = p;
                while (*p && *p != ' ') ++p;
                std::string tk(st0, (size_t)(p - st0));
                size_t eq = tk.find('=');
                if (tk.empty() || eq == std::string::npos) {
                    p = st0;
                    break;
                }
                std::string key = tk.substr(0, eq);
                std::string val = tk.substr(eq + 1);
                if (key == "temperature") temperature = std::strtof(val.c_str(), nullptr);
                else if (key == "top_p") top_p = std::strtof(val.c_str(), nullptr);
            }

            std::vector<int> ids = parse_ids(p);
            if (ids.empty() || max_new < 1) {
                std::printf("ERR bad request: max_new or ids\n");
                std::fflush(stdout);
                continue;
            }

            // Prefix matching.  A request that continues live_tokens evaluates only its delta (T0).  One that
            // diverges resumes from the deepest prompt-end checkpoint that still prefixes it (T8-r1): the
            // state as of that point is restored and only the divergent tail is read - the shared part
            // between the checkpoint and the divergence point is re-evaluated, which rebuilds exact state.
            PrefixPlan plan;
            plan.reuse = match_len(live_tokens, ids);
            if (prefix_reset) {
                if (plan.reuse < live_tokens.size() || plan.reuse == 0 || plan.reuse == ids.size())
                    plan.full_reset = true;
                else plan.eval_start = plan.reuse;
            } else {
                plan = plan_prefix(live_tokens, prefix_chain, ids);
            }
            const size_t eval_start = plan.eval_start;

            if (plan.full_reset) {
                s.reset();
                live_tokens.clear();
                prefix_chain.clear();
            }
            if (zero_state || poison_state) s.fill_scratch(poison_state ? 0xff : 0x00);
            if (plan.restore_idx >= 0) {   // after the fill: it poisons logits/hlast, which a restore reinstates
                const PrefixCheckpoint& cp = prefix_chain[(size_t) plan.restore_idx];
                restore_prefix(cp);
                drop_deeper_than(prefix_chain, cp.pos);
                std::fprintf(stderr, "strata metal q36: divergence at %zu of %zu live tokens: resume from the "
                                     "checkpoint at %zu, %zu of %zu prompt tokens to read\n",
                             plan.reuse, live_tokens.size(), cp.pos, ids.size() - cp.pos, ids.size());
                std::fflush(stderr);
            }

            const auto t_prompt0 = std::chrono::steady_clock::now();
            // The serve protocol's prompt progress (the same four fields the CUDA q36 engine sends: <read> <total>
            // <ms> <fresh tok/s>, both counting the request's fresh tokens; the server drops a line within 64 of the
            // end).  Without these the server's prompt percent never moves and a long read has no watchdog beat.
            auto pp_line = [&](size_t done_fresh) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prompt0).count();
                std::printf("PP %lld %lld %.0f %.1f\n", (long long) done_fresh, (long long) (ids.size() - eval_start), ms,
                            ms > 0.0 ? 1000.0 * (double) done_fresh / ms : 0.0);
                std::fflush(stdout);
            };
            const size_t read_to = read_prompt(
                ids, eval_start, prefill_chunk, live_tokens, [&] { return stop_flag.load(); },
                [&](size_t pi, int nt) {
                    forward_prompt_chunk(cx, pipes, m, s, ids.data() + pi, nt, s.pos, nullptr, nullptr, sk_force);
                    s.pos += nt;
                    // one line per chunk: the percent steps, the read beats the watchdog
                    pp_line(pi + (size_t) nt - eval_start);
                },
                [&](size_t pi) {
                    forward_token(cx, pipes, m, s, ids[pi], ids_host, sk_force, true);
                    if ((pi + 1 - eval_start) % 512 == 0) pp_line(pi + 1 - eval_start);   // the token-by-token path beats too
                });
            const double prompt_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prompt0).count() * 1000.0;
            if (read_to < ids.size()) {
                // STOP while the prompt was read (the CUDA q36 engine's answer: no token, `cancel`, the tokens actually
                // read).  live_tokens and s.pos end at read_to, and a next request that continues them reads on from
                // there.  A chunk leaves s.logits and s.hlast as they were, so nothing is sampled and no checkpoint
                // is saved here.
                std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %zu 0\n",
                            ids.size(), prompt_ms, eval_start, read_to - eval_start);
                std::fflush(stdout);
                continue;
            }
            if (mtp_d > 0 && !(plan.restore_idx >= 0 && eval_start == ids.size()))
                // the draft chain's seed: this request's last prompt row's normed hidden.  A restored request
                // that read nothing keeps the checkpoint's seed - it is already this prompt's last row's
                // hidden, and the copy would clobber it with stale s.h (the re-roll's reproduction).
                std::memcpy(s.hlast.ptr, s.h.ptr, (size_t) m.g.n_embd * sizeof(float));

            if (!prefix_reset) {
                // T8-r1: this prompt end is the session's newest restore point - the state here is exactly the
                // eval of this prompt, generation has not touched anything yet.
                if (cp_S.empty()) {   // first checkpoint: allocate both slots' snapshot buffers once
                    size_t n_nl = 0;
                    for (int64_t l = 0; l < m.g.n_layers; ++l) if (!strata::core::is_qsa_layer(m.g, l)) ++n_nl;
                    const size_t conv_b = (size_t) (m.g.ssm_d_conv - 1) * m.g.ssm_conv_channels * sizeof(float);
                    const size_t st_b = (size_t) m.g.ssm_v_heads * m.g.ssm_state_size * m.g.ssm_state_size * sizeof(float);
                    cp_S.assign(2, {});
                    cp_conv.assign(2, {});
                    cp_logits.assign(2, {});
                    cp_hlast.assign(2, {});
                    for (size_t slot = 0; slot < 2; ++slot) {
                        cp_S[slot].reserve(n_nl);
                        cp_conv[slot].reserve(n_nl);
                        for (int64_t l = 0; l < m.g.n_layers; ++l) {
                            if (strata::core::is_qsa_layer(m.g, l)) continue;
                            cp_S[slot].push_back(cx.alloc(st_b));
                            cp_conv[slot].push_back(cx.alloc(conv_b));
                        }
                        cp_logits[slot] = cx.alloc((size_t) m.g.n_vocab * sizeof(float));
                        if (mtp_d > 0) cp_hlast[slot] = cx.alloc((size_t) m.g.n_embd * sizeof(float));
                    }
                    std::fprintf(stderr, "strata metal q36: prefix checkpoints: 2 slots, %.1f MB each (S+conv+logits%s)\n",
                                 (double) (n_nl * (conv_b + st_b) + (size_t) m.g.n_vocab * sizeof(float) +
                                           (mtp_d > 0 ? (size_t) m.g.n_embd * sizeof(float) : 0)) / 1e6,
                                 mtp_d > 0 ? "+hlast" : "");
                    std::fflush(stderr);
                }
                const int cp_slot = push_checkpoint(prefix_chain, 2, ids.size(), ids);
                if (cp_slot >= 0) {
                    size_t nl = 0;
                    for (int64_t l = 0; l < m.g.n_layers; ++l) {
                        if (strata::core::is_qsa_layer(m.g, l)) continue;
                        std::memcpy(cp_S[(size_t) cp_slot][(size_t) nl].ptr, s.S[(size_t) l].ptr, s.S[(size_t) l].bytes);
                        std::memcpy(cp_conv[(size_t) cp_slot][(size_t) nl].ptr, s.conv_state[(size_t) l].ptr,
                                    s.conv_state[(size_t) l].bytes);
                        ++nl;
                    }
                    std::memcpy(cp_logits[(size_t) cp_slot].ptr, s.logits.ptr, s.logits.bytes);
                    if (mtp_d > 0) std::memcpy(cp_hlast[(size_t) cp_slot].ptr, s.hlast.ptr, s.hlast.bytes);
                }
            }

            const auto t_dec0 = std::chrono::steady_clock::now();
            long long produced = 0;
            const char* finish = "length";
            // the MTP speculative state of this request: the redo rows the last window accepted, its
            // drafts and the window's per-row picks (fresh per request - a new sequence drafts anew)
            std::vector<int32_t> fix, drafts, picks;
            long long mtp_offered = 0, mtp_accepted = 0;

            int cur_tok = sample_next(temperature, top_p);
            for (;;) {
                std::printf("T %d\n", cur_tok);
                std::fflush(stdout);
                ++produced;

                if (cur_tok == 248046 || cur_tok == 248044 || cur_tok == 151645 || cur_tok == 151643) {
                    finish = "stop";
                    break;
                }
                if (produced >= max_new) {
                    finish = "length";
                    break;
                }
                if (stop_flag.load()) {
                    finish = "cancel";
                    break;
                }
                if (s.pos + 1 >= s.ctx) {
                    finish = "length";
                    break;
                }

                if (mtp_d > 0 && temperature <= 0.01f && s.pos + mtp_d + 1 <= s.ctx) {
                    // the window: draft mtp_d tokens, verify them against the main model, and emit
                    // what it confirms.  The kept rows are the ones actually shown - a window cut
                    // short by a stop rule commits only its shown prefix, so the state ends where
                    // the shown tokens end (the prefix cache's contract) and the DONE line stays
                    // byte-for-byte what it was.
                    mtp_draft(cx, pipes, m, s, sk_force, cur_tok, fix, mtp_d, draft_n, drafts);
                    mtp_offered += mtp_d;
                    mtp_verify(cx, pipes, m, s, sk_force, cur_tok, drafts, mtp_d, picks);
                    int a = 0;
                    while (a < mtp_d && picks[(size_t) a] == drafts[(size_t) a]) ++a;
                    mtp_accepted += a;
                    live_tokens.push_back(cur_tok);   // the window's row 0: the commit below always keeps it
                    int shown = 0;   // the window's draft rows whose tokens were shown
                    bool stopped = false;
                    for (int i = 0; i < a; ++i) {
                        std::printf("T %d\n", drafts[(size_t) i]);
                        std::fflush(stdout);
                        ++produced;
                        live_tokens.push_back(drafts[(size_t) i]);
                        ++shown;
                        if (drafts[(size_t) i] == 248046 || drafts[(size_t) i] == 248044 ||
                            drafts[(size_t) i] == 151645 || drafts[(size_t) i] == 151643) {
                            finish = "stop"; stopped = true; break;
                        }
                        if (produced >= max_new) { finish = "length"; stopped = true; break; }
                        if (stop_flag.load()) { finish = "cancel"; stopped = true; break; }
                        if (s.pos + shown + 1 >= s.ctx) { finish = "length"; stopped = true; break; }
                    }
                    std::vector<int32_t> win_toks((size_t) (mtp_d + 1));
                    win_toks[0] = cur_tok;
                    for (int d = 0; d < mtp_d; ++d) win_toks[(size_t) (d + 1)] = drafts[(size_t) d];
                    mtp_commit(cx, pipes, m, s, win_toks.data(), 1 + shown, mtp_d + 1, sk_force);
                    fix.assign(drafts.begin(), drafts.begin() + shown);
                    cur_tok = picks[(size_t) shown];
                    if (stopped) break;
                    continue;
                }

                forward_token(cx, pipes, m, s, cur_tok, ids_host, sk_force);
                live_tokens.push_back(cur_tok);
                cur_tok = sample_next(temperature, top_p);
            }
            if (mtp_offered > 0)
                std::fprintf(stderr, "strata metal q36: MTP %d drafts: %lld of %lld accepted (%.0f%%)\n",
                             mtp_d, mtp_accepted, mtp_offered,
                             100.0 * (double) mtp_accepted / (double) mtp_offered);

            const double decode_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count() * 1000.0;
            std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %zu 0\n",
                        produced, ids.size(), prompt_ms, decode_ms, finish, eval_start, ids.size() - eval_start);
            std::fflush(stdout);
        }
        return 0;
    }

    // Measure kernel breakdown for layer 0
    {
        std::fprintf(stderr, "strata metal q36: profiling layer 0 kernel breakdown (20 reps):\n");
        auto bench = [&](const char* tag, auto fn) {
            std::vector<mtl::Dispatch> ds;
            fn(ds);
            double t = (cx.run(ds, 20, false, false) / 20.0) * 1e6;
            std::fprintf(stderr, "  %-25s: %7.1f us\n", tag, t);
        };
        bench("attn_qkv (Q5_K)", [&](auto& ds) { push_gemv(ds, pipes, m.W(L(0, "attn_qkv.weight")), s.h, s.qkv); });
        bench("attn_gate (Q5_K)", [&](auto& ds) { push_gemv(ds, pipes, m.W(L(0, "attn_gate.weight")), s.h, s.z); });
        bench("ssm_out (Q6_K)", [&](auto& ds) { push_gemv(ds, pipes, m.W(L(0, "ssm_out.weight")), s.gdn_out, s.y); });
        bench("router (F32)", [&](auto& ds) { push_gemv(ds, pipes, m.W(L(0, "ffn_gate_inp.weight")), s.h, s.router); });
        bench("topk_router", [&](auto& ds) {
            const int n_exp = (int)g.n_expert, K_val = K;
            mtl::Dispatch d;
            d.p = &pipes.p_topk_router;
            d.args = {mtl::Arg::B(s.router), mtl::Arg::B(s.ids), mtl::Arg::B(s.wts), mtl::Arg::V(n_exp), mtl::Arg::V(K_val)};
            d.grid[0] = 1; d.tg[0] = 32; ds.push_back(d);
        });
        bench("ffn_gate_exps (IQ2_XS)", [&](auto& ds) { push_gemv(ds, pipes, m.W(L(0, "ffn_gate_exps.weight")), s.h, s.eg, &s.ids, K, 0); });
        bench("ffn_up_exps (IQ2_XS)", [&](auto& ds) { push_gemv(ds, pipes, m.W(L(0, "ffn_up_exps.weight")), s.h, s.eu, &s.ids, K, 0); });
        bench("swiglu", [&](auto& ds) {
            const int n_val = K * FF;
            mtl::Dispatch d;
            d.p = &pipes.p_swiglu;
            d.args = {mtl::Arg::B(s.eg), mtl::Arg::B(s.eu), mtl::Arg::B(s.eh), mtl::Arg::V(n_val)};
            d.grid[0] = (n_val + 127) / 128; d.tg[0] = 128; ds.push_back(d);
        });
        bench("ffn_down_exps (IQ3_XXS)", [&](auto& ds) { push_gemv(ds, pipes, m.W(L(0, "ffn_down_exps.weight")), s.eh, s.ey, &s.ids, K, FF); });
        bench("ffn_shexp_down (Q6_K)", [&](auto& ds) { push_gemv(ds, pipes, m.W(L(0, "ffn_down_shexp.weight")), s.sh, s.sy); });
        bench("output.weight (Q4_K)", [&](auto& ds) { push_gemv(ds, pipes, m.W("output.weight"), s.h, s.logits); });
    }

    std::vector<int> prompt = parse_ids(tokens_str);
    if (prompt.empty()) prompt = {248045, 846, 198, 9419, 248046, 198, 248045, 74455, 198}; // Default Qwen 3.6 ChatML prompt

    std::fprintf(stderr, "strata metal q36: evaluating prompt (%zu tokens) ...\n", prompt.size());
    if (zero_state || poison_state) s.fill_scratch(poison_state ? 0xff : 0x00);
    const auto t_prompt0 = std::chrono::steady_clock::now();
    {
        size_t pi = 0;
        if (prefill_chunk > 0 && prompt.size() >= 2) {
            const size_t last = prompt.size() - 1;   // the last prompt token runs as a decode window
            while (pi < last) {
                const int nt = (int) std::min<size_t>((size_t) prefill_chunk, last - pi);
                forward_prompt_chunk(cx, pipes, m, s, prompt.data() + pi, nt, s.pos, nullptr, nullptr, sk_force);
                s.pos += nt;
                pi += nt;
            }
        }
        for (; pi < prompt.size(); ++pi) {
            forward_token(cx, pipes, m, s, prompt[pi], ids_host, sk_force, true);
        }
    }
    const double prompt_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prompt0).count();
    std::fprintf(stderr, "strata metal q36: prompt evaluated in %.2f s (%.1f tok/s)\n",
                 prompt_time, prompt.size() / prompt_time);
    if (mtp_d > 0)   // the draft chain's seed: the prompt's last row's normed hidden
        std::memcpy(s.hlast.ptr, s.h.ptr, (size_t) m.g.n_embd * sizeof(float));

    std::fprintf(stderr, "strata metal q36: generating %d tokens (greedy) ...\n", n_gen);
    std::printf("gen:");
    std::fflush(stdout);

    const auto t_gen0 = std::chrono::steady_clock::now();
    if (mtp_d > 0) {
        // the CUDA engine's CLI loop (q36_engine.cu L3932): emit the decided token, then the
        // speculative step whose window re-verifies it and offers the drafts; the last commit's
        // rows past n_gen stay unemitted (the process ends here)
        std::vector<int> gen;
        std::vector<int32_t> fix, drafts, picks;
        long long offered = 0, accepted = 0;
        int nx = sample_next(0.0f, 1.0f);
        while ((int) gen.size() < n_gen) {
            gen.push_back(nx);
            std::printf(" %d", nx);
            if ((int) gen.size() >= n_gen) break;
            if (s.pos + mtp_d + 1 <= s.ctx) {
                mtp_draft(cx, pipes, m, s, sk_force, nx, fix, mtp_d, draft_n, drafts);
                offered += mtp_d;
                mtp_verify(cx, pipes, m, s, sk_force, nx, drafts, mtp_d, picks);
                int a = 0;
                while (a < mtp_d && picks[(size_t) a] == drafts[(size_t) a]) ++a;
                accepted += a;
                std::vector<int32_t> win_toks((size_t) (mtp_d + 1));
                win_toks[0] = nx;
                for (int d = 0; d < mtp_d; ++d) win_toks[(size_t) (d + 1)] = drafts[(size_t) d];
                mtp_commit(cx, pipes, m, s, win_toks.data(), a + 1, mtp_d + 1, sk_force);
                fix.assign(drafts.begin(), drafts.begin() + a);
                for (int i = 0; i < a && (int) gen.size() < n_gen; ++i) {
                    gen.push_back(drafts[(size_t) i]);
                    std::printf(" %d", drafts[(size_t) i]);
                }
                nx = picks[(size_t) a];
            } else {   // the window no longer fits: the plain decode step for what is left
                forward_token(cx, pipes, m, s, nx, ids_host, sk_force);
                nx = sample_next(0.0f, 1.0f);
            }
        }
        std::fflush(stdout);
        const double gen_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();
        std::fprintf(stderr, "strata metal q36: generated %zu tokens in %.2f s (%.1f tok/s decode), MTP %d drafts: "
                             "%lld of %lld accepted (%.0f%%)\n", gen.size(), gen_time,
                     (double) gen.size() / gen_time, mtp_d, accepted, offered,
                     offered ? 100.0 * (double) accepted / (double) offered : 0.0);
        return 0;
    }
    int cur_tok = sample_next(0.0f, 1.0f);
    std::printf(" %d", cur_tok);
    std::fflush(stdout);

    for (int step = 1; step < n_gen; ++step) {
        forward_token(cx, pipes, m, s, cur_tok, ids_host, sk_force);
        cur_tok = sample_next(0.0f, 1.0f);
        std::printf(" %d", cur_tok);
        std::fflush(stdout);
    }
    std::printf("\n");
    const double gen_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();
    std::fprintf(stderr, "strata metal q36: generated %d tokens in %.2f s (%.1f tok/s decode)\n",
                 n_gen, gen_time, n_gen / gen_time);

    return 0;
}

}  // namespace strata::qwen35
