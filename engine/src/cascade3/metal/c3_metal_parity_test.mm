// engine/src/cascade3/metal/c3_metal_parity_test.mm - every kernel of c3_metal.metal, run on
// the Metal device and held to its CPU reference.  Synthetic deterministic weights only: no
// model, no .c3q pack, no download.
//
// What is compared against what:
//   c3_rmsnorm, c3_rmsnorm_add     runtime/c3_forward.hpp  c3_rmsnorm
//   c3_q4g32_gemv                  quant/c3_q4g32.hpp      c3_q4g32_dot_row_fp32 (rows packed by
//                                  c3_q4g32_pack_row), and moe/c3_moe_ref.hpp c3_moe_squ_relu_mlp
//                                  over the dequantized matrices for the fused expert MLP
//   c3_dense_gemv                  a plain FP32 row dot over the stored values (FP32, or BF16
//                                  widened exactly), the squared ReLU when asked
//   c3_mamba2_*                    mamba2/c3_mamba2_ref.hpp  c3_conv1d_step, c3_dt_decay,
//                                  c3_ssm_row_step, c3_gated_rmsnorm
//   c3_attn_decode, _kv_append     attn/c3_attn_ref.hpp    c3_attn_attend_one, c3_attn_cache_append
//   c3_moe_combine                 moe/c3_moe_ref.hpp      the routed + shared accumulation of
//                                  c3_moe_block, with c3_moe_route's weights
//   c3_argmax_stage1/2             runtime/c3_forward.hpp  c3_argmax
//
// Every check prints max_abs_diff and the cosine similarity.  The gates:
//   abs    max_abs_diff < 1e-4                      the norms, conv1d, dt/decay, moe_combine
//   cos    cosine >= 0.9999                         q4g32_gemv, dense_gemv, ssm_decode, attn_decode
//          (GEMV rows are also held to |diff| <= 1e-4 * sum|w x|, the reordering bound - the
//          cosine alone would let a single wrong row of a 2688-row output through)
//   exact  bitwise / the same index                 argmax, the conv window, the residual add,
//                                                   the KV append
// The kernel library is the bridge's default: the embedded source compiled at run time, or
// the offline-compiled .metallib when STRATA_C3_METAL_LIB names one (the second ctest entry).
// Exit 0 when every check passes, 1 when one fails, 77 when the machine has no Metal device
// (ctest reports that as skipped).  Written as plain C++ against c3_metal_bridge.hpp.
#include "c3_metal_bridge.hpp"

#include "attn/c3_attn_ref.hpp"
#include "mamba2/c3_mamba2_ref.hpp"
#include "moe/c3_moe_ref.hpp"
#include "quant/c3_q4g32.hpp"
// c3_forward.hpp keeps three flags only its asserts read; a Release build (NDEBUG) would warn here.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-but-set-variable"
#include "runtime/c3_forward.hpp"
#pragma clang diagnostic pop

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace strata::cascade3;
namespace mt = strata::cascade3::metal;

constexpr double kAbsTol = 1e-4;
constexpr double kCosMin = 0.9999;

// ---- deterministic synthetic values ----

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uni() { return static_cast<float>(next() >> 40) * (2.0f / 16777216.0f) - 1.0f; }  // [-1, 1)
    float range(float lo, float hi) { return lo + (hi - lo) * 0.5f * (uni() + 1.0f); }
    void fill(float* p, size_t n, float amp) {
        for (size_t i = 0; i < n; ++i) p[i] = amp * uni();
    }
};

// ---- the report ----

int g_checks = 0;
int g_failed = 0;

struct Stats {
    double max_abs = 0.0;
    double cos = 1.0;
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
    if (gg == 0.0 && rr == 0.0) {
        st.cos = 1.0;  // two zero vectors agree
    } else if (gg == 0.0 || rr == 0.0) {
        st.cos = 0.0;
    } else {
        st.cos = dot / (std::sqrt(gg) * std::sqrt(rr));
    }
    return st;
}

void line(bool ok, const std::string& name, const Stats& st, const char* gate, const std::string& note = "") {
    ++g_checks;
    if (!ok) ++g_failed;
    std::printf("[c3-metal] %s  %-46s max_abs_diff=%.3e  cos=%.9f  gate: %s%s%s\n", ok ? "PASS" : "FAIL",
                name.c_str(), st.max_abs, st.cos, gate, note.empty() ? "" : "  ", note.c_str());
}

bool gate_abs(const std::string& name, const float* got, const float* ref, size_t n) {
    const Stats st = compare(got, ref, n);
    const bool ok = st.finite && st.max_abs < kAbsTol;
    line(ok, name, st, "max_abs_diff < 1e-4");
    return ok;
}

bool gate_cos(const std::string& name, const float* got, const float* ref, size_t n, bool extra_ok = true,
              const std::string& note = "") {
    const Stats st = compare(got, ref, n);
    const bool ok = st.finite && st.cos >= kCosMin && extra_ok;
    line(ok, name, st, "cos >= 0.9999", note);
    return ok;
}

bool gate_exact(const std::string& name, bool same, const std::string& note = "") {
    Stats st;
    st.max_abs = same ? 0.0 : INFINITY;
    st.cos = same ? 1.0 : 0.0;
    line(same, name, st, "exact", note);
    return same;
}

// ---- the fixture ----

struct Fx {
    mt::C3MetalContext ctx;
    mt::C3MetalKernels k;

    mt::C3MetalBuffer buf(size_t bytes) {
        mt::C3MetalBuffer b = ctx.alloc(bytes);
        if (!b) {
            std::printf("[c3-metal] error: a %zu-byte buffer could not be allocated\n", bytes);
            std::exit(1);
        }
        return b;
    }
    mt::C3MetalBuffer floats(size_t n) { return buf(n * sizeof(float)); }
    mt::C3MetalBuffer floats(const std::vector<float>& v) {
        mt::C3MetalBuffer b = floats(v.size());
        std::memcpy(b.ptr, v.data(), v.size() * sizeof(float));
        return b;
    }
    void run(const mt::C3MetalDispatch* ds, size_t n) {
        std::string err;
        if (!ctx.run(ds, n, err)) {
            std::printf("[c3-metal] error: %s\n", err.c_str());
            std::exit(1);
        }
    }
    void run(const mt::C3MetalDispatch& d) { run(&d, 1); }
};

// ---- rmsnorm / rmsnorm_add ----

void test_rmsnorm(Fx& fx) {
    const float eps = 1e-5f;
    struct Case {
        const char* name;
        int n;
        int tg;
        float amp;
    };
    const Case cases[] = {
        {"rmsnorm n=2688 tg=256", 2688, 256, 1.0f},  {"rmsnorm n=2688 tg=32", 2688, 32, 1.0f},
        {"rmsnorm n=2688 tg=1024", 2688, 1024, 1.0f}, {"rmsnorm n=2048 tg=256", 2048, 256, 1.0f},
        {"rmsnorm n=37 tg=256 (odd)", 37, 256, 1.0f}, {"rmsnorm n=1 tg=32", 1, 32, 1.0f},
        {"rmsnorm n=2688 zero input", 2688, 256, 0.0f}, {"rmsnorm n=2688 large (1e3)", 2688, 256, 1e3f},
        {"rmsnorm n=2688 tiny (1e-6)", 2688, 256, 1e-6f},
    };
    Rng rng(0xC3A11CE5u);
    for (const Case& c : cases) {
        if (c.tg > fx.k.rmsnorm.max_threads) {
            std::printf("[c3-metal] note  %s: the pipeline allows %d threads, case not run\n", c.name,
                        fx.k.rmsnorm.max_threads);
            continue;
        }
        const size_t n = static_cast<size_t>(c.n);
        std::vector<float> x(n), w(n), ref(n);
        rng.fill(x.data(), n, c.amp);
        for (size_t i = 0; i < n; ++i) w[i] = rng.range(0.5f, 1.5f);
        runtime::c3_rmsnorm(x.data(), w.data(), c.n, eps, ref.data());
        mt::C3MetalBuffer bx = fx.floats(x), bw = fx.floats(w), bo = fx.floats(n);
        fx.run(mt::c3_metal_rmsnorm(fx.k, bx, bw, bo, c.n, eps, c.tg));
        gate_abs(c.name, bo.as<float>(), ref.data(), n);
        fx.ctx.release(bx);
        fx.ctx.release(bw);
        fx.ctx.release(bo);
    }

    // The fused add: h += delta, then the norm of the sum.  The add is one FP32 addition per
    // element on both sides, so the residual stream itself must come back bitwise.
    for (const int tg : {256, 32}) {
        const int n = 2688;
        std::vector<float> h(n), delta(n), w(n), sum(n), ref(n);
        rng.fill(h.data(), n, 2.0f);
        rng.fill(delta.data(), n, 0.7f);
        for (int i = 0; i < n; ++i) w[static_cast<size_t>(i)] = rng.range(0.5f, 1.5f);
        for (int i = 0; i < n; ++i) sum[static_cast<size_t>(i)] = h[static_cast<size_t>(i)] + delta[static_cast<size_t>(i)];
        runtime::c3_rmsnorm(sum.data(), w.data(), n, eps, ref.data());
        mt::C3MetalBuffer bh = fx.floats(h), bd = fx.floats(delta), bw = fx.floats(w), bo = fx.floats(n);
        fx.run(mt::c3_metal_rmsnorm_add(fx.k, bh, bd, bw, bo, n, eps, tg));
        const std::string tag = " n=2688 tg=" + std::to_string(tg);
        gate_exact("rmsnorm_add residual sum" + tag, std::memcmp(bh.ptr, sum.data(), sizeof(float) * n) == 0);
        gate_abs("rmsnorm_add norm" + tag, bo.as<float>(), ref.data(), n);
        fx.ctx.release(bh);
        fx.ctx.release(bd);
        fx.ctx.release(bw);
        fx.ctx.release(bo);
    }
}

// ---- dense_gemv ----

// The dense trunk GEMV over a matrix stored as FP32 or BF16, against a plain FP32 row dot of
// the same stored values (a BF16 weight widens exactly) with the q4g32 check's per-row bound.
void test_dense_gemv(Fx& fx) {
    Rng rng(0xD3A5E001u);
    struct Shape { int rows, cols; };
    // in_proj's and the shared expert's widths, and small shapes around the 128-column step.
    const Shape shapes[] = {{10304, 2688}, {2688, 3712}, {37, 4}, {5, 124}, {3, 128}, {7, 132}};
    for (const Shape& sh : shapes) {
        const size_t n = static_cast<size_t>(sh.rows) * static_cast<size_t>(sh.cols);
        std::vector<float> w(n), x(static_cast<size_t>(sh.cols));
        rng.fill(w.data(), n, 0.05f);
        rng.fill(x.data(), x.size(), 1.0f);
        for (int dtype = 0; dtype < 2; ++dtype) {
            const bool bf16 = dtype == 1;
            mt::C3MetalBuffer bw = fx.buf(bf16 ? (n * 2 + 3) / 4 * 4 : n * 4);
            std::vector<float> stored(n);
            if (bf16) {
                for (size_t i = 0; i < n; ++i) {
                    uint32_t bits;
                    std::memcpy(&bits, &w[i], 4);
                    const uint16_t h = static_cast<uint16_t>(bits >> 16);
                    bw.as<uint16_t>()[i] = h;
                    bits = static_cast<uint32_t>(h) << 16;
                    std::memcpy(&stored[i], &bits, 4);
                }
            } else {
                std::memcpy(bw.ptr, w.data(), n * 4);
                stored = w;
            }
            for (int squ = 0; squ < 2; ++squ) {
                std::vector<float> ref(static_cast<size_t>(sh.rows));
                std::vector<double> bound(static_cast<size_t>(sh.rows));
                for (int r = 0; r < sh.rows; ++r) {
                    const float* wr = stored.data() + static_cast<size_t>(r) * static_cast<size_t>(sh.cols);
                    float v = 0.0f;
                    double a = 0.0;
                    for (int c = 0; c < sh.cols; ++c) {
                        v += wr[c] * x[static_cast<size_t>(c)];
                        a += std::fabs(static_cast<double>(wr[c]) * static_cast<double>(x[static_cast<size_t>(c)]));
                    }
                    bound[static_cast<size_t>(r)] = squ ? 1e-4 * a * 2.0001 * a : 1e-4 * a;
                    ref[static_cast<size_t>(r)] = squ ? c3_moe_squ_relu(v) : v;
                }
                mt::C3MetalBuffer bx = fx.floats(x), by = fx.floats(static_cast<size_t>(sh.rows));
                for (int r = 0; r < sh.rows; ++r) by.as<float>()[r] = NAN;
                fx.run(mt::c3_metal_dense_gemv(fx.k, bw, bx, by, sh.rows, sh.cols,
                                               bf16 ? mt::kC3MetalDenseBF16 : mt::kC3MetalDenseF32, squ != 0));
                int bad_rows = 0;
                for (int r = 0; r < sh.rows; ++r) {
                    const double d = std::fabs(static_cast<double>(by.as<float>()[r]) -
                                               static_cast<double>(ref[static_cast<size_t>(r)]));
                    if (!(d <= bound[static_cast<size_t>(r)])) ++bad_rows;
                }
                gate_cos(std::string("dense_gemv ") + (bf16 ? "BF16 " : "FP32 ") + std::to_string(sh.rows) + "x" +
                             std::to_string(sh.cols) + (squ ? " + squared ReLU" : ""),
                         by.as<float>(), ref.data(), static_cast<size_t>(sh.rows), bad_rows == 0,
                         "rows over the 1e-4*sum|wx| bound: " + std::to_string(bad_rows));
                fx.ctx.release(bx);
                fx.ctx.release(by);
            }
            fx.ctx.release(bw);
        }
    }
}

// ---- q4g32_gemv ----

// rows x cols random weights (uniform, +-amp), packed row by row the way c3_quantize does.
std::vector<uint8_t> pack_matrix(int rows, int cols, Rng& rng, float amp) {
    const size_t rb = quant::c3_q4g32_row_bytes(cols);
    std::vector<uint8_t> packed(static_cast<size_t>(rows) * rb);
    std::vector<float> row(static_cast<size_t>(cols));
    for (int r = 0; r < rows; ++r) {
        rng.fill(row.data(), row.size(), amp);
        quant::c3_q4g32_pack_row(row.data(), cols, packed.data() + static_cast<size_t>(r) * rb);
    }
    return packed;
}

// The CPU GEMV (c3_q4g32_dot_row_fp32 per row, the squared ReLU when asked) and, per row, the
// bound a correct kernel's reordered sum must stay inside: 1e-4 * sum|w x| before the
// activation; after squaring, |a^2 - b^2| = |a - b| * |a + b| <= 1e-4 * A * 2.0001 * A.
void cpu_gemv(const uint8_t* packed, int rows, int cols, const float* x, bool squ_relu, std::vector<float>& ref,
              std::vector<double>& bound) {
    const size_t rb = quant::c3_q4g32_row_bytes(cols);
    ref.assign(static_cast<size_t>(rows), 0.0f);
    bound.assign(static_cast<size_t>(rows), 0.0);
    std::vector<float> wrow(static_cast<size_t>(cols));
    for (int r = 0; r < rows; ++r) {
        const uint8_t* pr = packed + static_cast<size_t>(r) * rb;
        float v = quant::c3_q4g32_dot_row_fp32(pr, x, cols);
        quant::c3_q4g32_dequant_row(pr, cols, wrow.data());
        double a = 0.0;
        for (int c = 0; c < cols; ++c)
            a += std::fabs(static_cast<double>(wrow[static_cast<size_t>(c)]) * static_cast<double>(x[c]));
        if (squ_relu) {
            v = c3_moe_squ_relu(v);
            bound[static_cast<size_t>(r)] = 1e-4 * a * 2.0001 * a;
        } else {
            bound[static_cast<size_t>(r)] = 1e-4 * a;
        }
        ref[static_cast<size_t>(r)] = v;
    }
}

// Runs the kernel over `packed` (already in a Metal buffer at w_arg) and gates it.
void gemv_check(Fx& fx, const std::string& name, const mt::C3MetalArg& w_arg, const uint8_t* packed, int rows,
                int cols, const std::vector<float>& x, bool squ_relu) {
    std::vector<float> ref;
    std::vector<double> bound;
    cpu_gemv(packed, rows, cols, x.data(), squ_relu, ref, bound);
    mt::C3MetalBuffer bx = fx.floats(x), by = fx.floats(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) by.as<float>()[r] = NAN;  // a row the kernel skips stays NaN and fails
    fx.run(mt::c3_metal_q4g32_gemv(fx.k, w_arg, bx, by, rows, cols, squ_relu));
    int bad_rows = 0;
    for (int r = 0; r < rows; ++r) {
        const double d = std::fabs(static_cast<double>(by.as<float>()[r]) - static_cast<double>(ref[static_cast<size_t>(r)]));
        if (!(d <= bound[static_cast<size_t>(r)])) ++bad_rows;
    }
    gate_cos(name, by.as<float>(), ref.data(), static_cast<size_t>(rows), bad_rows == 0,
             "rows over the 1e-4*sum|wx| bound: " + std::to_string(bad_rows));
    fx.ctx.release(bx);
    fx.ctx.release(by);
}

void test_q4g32_gemv(Fx& fx) {
    const int H = C3MoeDims::kHidden;           // 2688
    const int I = C3MoeDims::kMoeIntermediate;  // 1856
    Rng rng(0x51D0C0DEu);

    // One routed expert in the engine's slot layout: the up projection's packed rows, then
    // the down projection's, in ONE page-aligned host allocation handed to the GPU without a
    // copy - the shape an mmap'd pack has.  The down GEMV binds the same buffer at an offset.
    const size_t up_bytes = static_cast<size_t>(quant::c3_q4g32_expert_up_bytes(H, I));
    const size_t expert_bytes = static_cast<size_t>(quant::c3_q4g32_expert_bytes(H, I));
    const size_t page = mt::C3MetalContext::page_size();
    const size_t wrapped_bytes = (expert_bytes + page - 1) / page * page;
    void* host = nullptr;
    if (posix_memalign(&host, page, wrapped_bytes) != 0 || host == nullptr) {
        std::printf("[c3-metal] error: posix_memalign(%zu) failed\n", wrapped_bytes);
        std::exit(1);
    }
    std::memset(host, 0, wrapped_bytes);
    uint8_t* slot = static_cast<uint8_t*>(host);
    {
        const std::vector<uint8_t> up = pack_matrix(I, H, rng, 0.05f);
        const std::vector<uint8_t> down = pack_matrix(H, I, rng, 0.05f);
        std::memcpy(slot, up.data(), up.size());
        std::memcpy(slot + up_bytes, down.data(), down.size());
    }
    mt::C3MetalBuffer bslot = fx.ctx.wrap(host, wrapped_bytes);
    gate_exact("q4g32 expert slot wrapped without a copy", static_cast<bool>(bslot) && bslot.ptr == host);
    if (!bslot) {
        bslot = fx.buf(wrapped_bytes);
        std::memcpy(bslot.ptr, host, wrapped_bytes);
    }

    std::vector<float> xh(static_cast<size_t>(H)), xi(static_cast<size_t>(I));
    rng.fill(xh.data(), xh.size(), 1.0f);
    rng.fill(xi.data(), xi.size(), 1.0f);
    gemv_check(fx, "q4g32_gemv up 1856x2688", bslot, slot, I, H, xh, false);
    gemv_check(fx, "q4g32_gemv up 1856x2688 + squared ReLU", bslot, slot, I, H, xh, true);
    gemv_check(fx, "q4g32_gemv down 2688x1856 (offset bind)", mt::C3MetalArg(bslot, up_bytes), slot + up_bytes, H, I,
               xi, false);

    // The fused expert MLP, both GEMVs in one command buffer, against the moe reference's
    // c3_moe_squ_relu_mlp over the dequantized FP32 matrices.
    {
        std::vector<float> up_f(static_cast<size_t>(I) * H), down_f(static_cast<size_t>(H) * I);
        const size_t rb_h = quant::c3_q4g32_row_bytes(H), rb_i = quant::c3_q4g32_row_bytes(I);
        for (int r = 0; r < I; ++r)
            quant::c3_q4g32_dequant_row(slot + static_cast<size_t>(r) * rb_h, H, up_f.data() + static_cast<size_t>(r) * H);
        for (int r = 0; r < H; ++r)
            quant::c3_q4g32_dequant_row(slot + up_bytes + static_cast<size_t>(r) * rb_i, I,
                                        down_f.data() + static_cast<size_t>(r) * I);
        std::vector<float> ref(static_cast<size_t>(H)), scratch(static_cast<size_t>(I));
        c3_moe_squ_relu_mlp(xh.data(), up_f.data(), down_f.data(), H, I, ref.data(), scratch.data());
        mt::C3MetalBuffer bx = fx.floats(xh), bmid = fx.floats(static_cast<size_t>(I)), bout = fx.floats(static_cast<size_t>(H));
        const mt::C3MetalDispatch ds[2] = {
            mt::c3_metal_q4g32_gemv(fx.k, bslot, bx, bmid, I, H, true),
            mt::c3_metal_q4g32_gemv(fx.k, mt::C3MetalArg(bslot, up_bytes), bmid, bout, H, I, false),
        };
        fx.run(ds, 2);
        gate_cos("q4g32 expert MLP down(squ_relu(up x)) vs moe ref", bout.as<float>(), ref.data(), static_cast<size_t>(H));
        fx.ctx.release(bx);
        fx.ctx.release(bmid);
        fx.ctx.release(bout);
    }
    fx.ctx.release(bslot);
    std::free(host);

    // Odd row counts and small widths.
    struct Shape {
        int rows, cols;
    };
    for (const Shape s : {Shape{1, 32}, Shape{3, 96}, Shape{37, 2688}, Shape{129, 1856}}) {
        const std::vector<uint8_t> packed = pack_matrix(s.rows, s.cols, rng, 0.3f);
        std::vector<float> x(static_cast<size_t>(s.cols));
        rng.fill(x.data(), x.size(), 1.0f);
        mt::C3MetalBuffer bw = fx.buf(packed.size());
        std::memcpy(bw.ptr, packed.data(), packed.size());
        const std::string shape = std::to_string(s.rows) + "x" + std::to_string(s.cols);
        gemv_check(fx, "q4g32_gemv " + shape + " (odd rows)", bw, packed.data(), s.rows, s.cols, x, false);
        gemv_check(fx, "q4g32_gemv " + shape + " + squared ReLU", bw, packed.data(), s.rows, s.cols, x, true);
        fx.ctx.release(bw);
    }

    // Hand-built rows: the FP16 scales a writer can emit at the edges of the format, and
    // every nibble pattern (the bytes are random, so the INT4 value -8 the quantizer never
    // writes is in there too - a reader dequants it as -8 * scale).
    {
        struct ScaleRow {
            uint16_t bits;
            const char* what;
        };
        const ScaleRow scales[] = {
            {0x0000, "zero"},        {0x8000, "negative zero"},  {0x0001, "smallest subnormal"},
            {0x03FF, "largest subnormal"}, {0x0400, "smallest normal"}, {0x7BFF, "largest finite (65504)"},
            {0xBC00, "-1.0"},        {0x3C00, "1.0"},            {0x3555, "~1/3"},
        };
        const int cols = 96;
        const size_t rb = quant::c3_q4g32_row_bytes(cols);
        std::vector<float> x(static_cast<size_t>(cols));
        rng.fill(x.data(), x.size(), 1.0f);
        for (const ScaleRow& sr : scales) {
            const int rows = 5;  // odd on purpose
            std::vector<uint8_t> packed(static_cast<size_t>(rows) * rb);
            for (size_t i = 0; i < packed.size(); ++i) packed[i] = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (int r = 0; r < rows; ++r)
                for (int g = 0; g < cols / 32; ++g) {
                    uint8_t* grp = packed.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(g) * 18;
                    grp[0] = static_cast<uint8_t>(sr.bits & 0xFFu);
                    grp[1] = static_cast<uint8_t>(sr.bits >> 8);
                }
            mt::C3MetalBuffer bw = fx.buf(packed.size());
            std::memcpy(bw.ptr, packed.data(), packed.size());
            gemv_check(fx, std::string("q4g32_gemv scale ") + sr.what, bw, packed.data(), rows, cols, x, false);
            fx.ctx.release(bw);
        }
        // One matrix whose rows mix all of those scales group by group, with the activation.
        const int rows = 9;
        std::vector<uint8_t> packed(static_cast<size_t>(rows) * rb);
        for (size_t i = 0; i < packed.size(); ++i) packed[i] = static_cast<uint8_t>(rng.next() & 0xFFu);
        for (int r = 0; r < rows; ++r)
            for (int g = 0; g < cols / 32; ++g) {
                const uint16_t bits = scales[(static_cast<size_t>(r) + static_cast<size_t>(g) * 2) % 9].bits;
                uint8_t* grp = packed.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(g) * 18;
                grp[0] = static_cast<uint8_t>(bits & 0xFFu);
                grp[1] = static_cast<uint8_t>(bits >> 8);
            }
        mt::C3MetalBuffer bw = fx.buf(packed.size());
        std::memcpy(bw.ptr, packed.data(), packed.size());
        gemv_check(fx, "q4g32_gemv mixed scales", bw, packed.data(), rows, cols, x, false);
        gemv_check(fx, "q4g32_gemv mixed scales + squared ReLU", bw, packed.data(), rows, cols, x, true);
        fx.ctx.release(bw);
    }

    // Code -8 against positive and negative scales, on hand-packed rows, against hand-worked
    // values: the searched packs (--q4-search) hold both, and this case is the proof the
    // Metal kernel decodes them.  Every product is an exact dyadic (a small int times a
    // power of two), so the CPU reference itself must land on the hand sum exactly, and the
    // kernel must stay inside its bound (on these bytes, on it).
    {
        const int cols = 64;
        const int rows = 2;
        const int qc[32] = {-8, 7,  -7, 1,  0, -1, 3,  -3, -8, -8, 2,  -2, 5, -5, 6, -6,
                            4,  -4, 7,  -8, -1, 1,  0,  0,  -8, 7,  -7, -8, 3, -3, 6, -6};
        const uint16_t bits[2][2] = {{0x3800, 0xB400}, {0x3C00, 0xC000}};  // +0.5/-0.25, +1/-2
        const size_t rb = quant::c3_q4g32_row_bytes(cols);
        std::vector<uint8_t> packed(static_cast<size_t>(rows) * rb, 0);
        for (int r = 0; r < rows; ++r)
            for (int g = 0; g < 2; ++g) {
                uint8_t* grp = packed.data() + static_cast<size_t>(r) * rb +
                               static_cast<size_t>(g) * quant::kC3Q4GroupBytes;
                grp[0] = static_cast<uint8_t>(bits[r][g] & 0xFFu);
                grp[1] = static_cast<uint8_t>(bits[r][g] >> 8);
                for (int k = 0; k < quant::kC3Q4NibbleBytes; ++k)
                    grp[2 + k] = static_cast<uint8_t>(
                        (static_cast<unsigned>(qc[2 * k]) & 0xFu) |
                        ((static_cast<unsigned>(qc[2 * k + 1]) & 0xFu) << 4));
            }
        std::vector<float> x(static_cast<size_t>(cols), 0.0f);
        x[0] = 2.0f;
        x[8] = -1.0f;
        x[24] = 0.5f;  // group 0's codes on x: sum = -12
        for (int i = 0; i < 8; ++i) x[32 + static_cast<size_t>(i)] = 1.0f;  // group 1's: sum = -8
        // the hand sums: (-12) x scale0 + (-8) x scale1 -> -4.0 and 4.0
        gate_exact("q4g32 -8 row 0 CPU dot is the hand sum (-4.0)",
                   quant::c3_q4g32_dot_row_fp32(packed.data(), x.data(), cols) == -4.0f);
        gate_exact("q4g32 -8 row 1 CPU dot is the hand sum (4.0)",
                   quant::c3_q4g32_dot_row_fp32(packed.data() + rb, x.data(), cols) == 4.0f);
        mt::C3MetalBuffer bw = fx.buf(packed.size());
        std::memcpy(bw.ptr, packed.data(), packed.size());
        gemv_check(fx, "q4g32_gemv code -8, positive and negative scales", bw, packed.data(), rows,
                   cols, x, false);
        fx.ctx.release(bw);
    }
}

// ---- mamba2 ----

struct MambaWeights {
    std::vector<float> conv_w, conv_b, a_log, dt_bias, d_skip, norm_w;
    explicit MambaWeights(Rng& rng) {
        using D = C3Mamba2Dims;
        conv_w.resize(static_cast<size_t>(D::kXBC) * D::kDConv);
        conv_b.resize(D::kXBC);
        a_log.resize(D::kNHeads);
        dt_bias.resize(D::kNHeads);
        d_skip.resize(D::kNHeads);
        norm_w.resize(D::kDInner);
        rng.fill(conv_w.data(), conv_w.size(), 0.6f);
        rng.fill(conv_b.data(), conv_b.size(), 0.2f);
        for (float& v : a_log) v = rng.range(-3.0f, 1.5f);
        for (float& v : dt_bias) v = rng.range(-1.0f, 1.0f);
        for (float& v : d_skip) v = rng.range(0.5f, 1.5f);
        for (float& v : norm_w) v = rng.range(0.5f, 1.5f);
    }
};

// One token's in_proj output (z | xBC | dt), synthetic: the dense in_proj GEMV is not one of
// these kernels.  A few dt rows sit at the softplus edges.
void synth_in_proj(Rng& rng, std::vector<float>& ip, const MambaWeights& w) {
    using D = C3Mamba2Dims;
    ip.resize(D::kInProjRows);
    rng.fill(ip.data(), static_cast<size_t>(D::kDInner), 2.0f);          // z
    rng.fill(ip.data() + D::kDInner, static_cast<size_t>(D::kXBC), 1.5f);  // xBC
    float* dt = ip.data() + D::kDInner + D::kXBC;
    for (int h = 0; h < D::kDt; ++h) dt[h] = rng.range(-6.0f, 6.0f);
    dt[0] = 30.0f;                 // above the threshold of 20: passes through
    dt[1] = -40.0f;                // exp underflows towards 0: log1p's small-argument branch
    dt[2] = 20.0f - w.dt_bias[2];  // the threshold itself
    dt[3] = -12.0f;                // 1 + exp(x) rounds: the corrected log
}

// Steps 2-6 of c3_mamba2_decode_step on the CPU, from the reference's own pieces.
void cpu_mamba_mid(const MambaWeights& w, C3Mamba2States& st, const std::vector<float>& ip, std::vector<float>& conv_out,
                   std::vector<float>& dt, std::vector<float>& decay, std::vector<float>& y, std::vector<float>& normed) {
    using D = C3Mamba2Dims;
    conv_out.resize(D::kXBC);
    dt.resize(D::kDt);
    decay.resize(D::kDt);
    y.resize(D::kDInner);
    normed.resize(D::kDInner);
    const float* xbc_raw = ip.data() + D::kDInner;
    for (int c = 0; c < D::kXBC; ++c)
        conv_out[static_cast<size_t>(c)] =
            c3_conv1d_step(w.conv_w.data() + c * D::kDConv, w.conv_b[static_cast<size_t>(c)],
                           st.conv(0) + static_cast<size_t>(c) * (D::kDConv - 1), xbc_raw[c]);
    const float* dt_raw = ip.data() + D::kDInner + D::kXBC;
    for (int h = 0; h < D::kDt; ++h) {
        const C3DtDecay dd = c3_dt_decay(dt_raw[h], w.dt_bias[static_cast<size_t>(h)], w.a_log[static_cast<size_t>(h)]);
        dt[static_cast<size_t>(h)] = dd.dt;
        decay[static_cast<size_t>(h)] = dd.decay;
    }
    const int heads_per_group = D::kNHeads / D::kNGroups;
    float* ssm = st.ssm(0);
    for (int h = 0; h < D::kNHeads; ++h) {
        const int g = h / heads_per_group;
        const float* b_row = conv_out.data() + D::kDInner + static_cast<size_t>(g) * D::kDState;
        const float* c_row = conv_out.data() + D::kDInner + D::kBC + static_cast<size_t>(g) * D::kDState;
        for (int d = 0; d < D::kHeadDim; ++d)
            y[static_cast<size_t>(h) * D::kHeadDim + d] = c3_ssm_row_step(
                dt[static_cast<size_t>(h)], decay[static_cast<size_t>(h)], b_row, c_row,
                conv_out[static_cast<size_t>(h) * D::kHeadDim + d], w.d_skip[static_cast<size_t>(h)],
                ssm + (static_cast<size_t>(h) * D::kHeadDim + d) * D::kDState, D::kDState);
    }
    c3_gated_rmsnorm(ip.data(), y.data(), w.norm_w.data(), normed.data(), D::kDInner, D::kNormGroup, D::kRmsEps);
}

void test_mamba2(Fx& fx) {
    using D = C3Mamba2Dims;
    Rng rng(0x3A3BA2u);
    const MambaWeights w(rng);
    mt::C3MetalBuffer b_conv_w = fx.floats(w.conv_w), b_conv_b = fx.floats(w.conv_b);
    mt::C3MetalBuffer b_a_log = fx.floats(w.a_log), b_dt_bias = fx.floats(w.dt_bias);
    mt::C3MetalBuffer b_d_skip = fx.floats(w.d_skip), b_norm_w = fx.floats(w.norm_w);
    const size_t f = sizeof(float);
    const size_t off_xbc = static_cast<size_t>(D::kDInner) * f;            // xBC inside the in_proj vector
    const size_t off_dt = static_cast<size_t>(D::kDInner + D::kXBC) * f;  // dt inside the in_proj vector

    // --- each kernel alone: its inputs are the CPU reference's values, its recurrent state
    //     its own, over three tokens so the conv window and the SSM state carry over ---
    {
        C3Mamba2States st(1);
        mt::C3MetalBuffer b_ip = fx.floats(D::kInProjRows), b_conv_state = fx.floats(D::kConvStatePerSlot);
        mt::C3MetalBuffer b_conv_out = fx.floats(D::kXBC), b_dt = fx.floats(D::kDt), b_decay = fx.floats(D::kDt);
        mt::C3MetalBuffer b_xbc_ref = fx.floats(D::kXBC), b_dt_ref = fx.floats(D::kDt), b_decay_ref = fx.floats(D::kDt);
        mt::C3MetalBuffer b_ssm = fx.floats(D::kSsmStatePerSlot), b_y = fx.floats(D::kDInner);
        mt::C3MetalBuffer b_y_ref = fx.floats(D::kDInner), b_normed = fx.floats(D::kDInner);
        std::vector<float> ip, conv_out, dt, decay, y, normed;
        for (int tok = 0; tok < 3; ++tok) {
            const std::string tag = " token " + std::to_string(tok);
            synth_in_proj(rng, ip, w);
            cpu_mamba_mid(w, st, ip, conv_out, dt, decay, y, normed);
            std::memcpy(b_ip.ptr, ip.data(), ip.size() * f);
            std::memcpy(b_xbc_ref.ptr, conv_out.data(), conv_out.size() * f);
            std::memcpy(b_dt_ref.ptr, dt.data(), dt.size() * f);
            std::memcpy(b_decay_ref.ptr, decay.data(), decay.size() * f);
            std::memcpy(b_y_ref.ptr, y.data(), y.size() * f);

            fx.run(mt::c3_metal_mamba2_conv1d_decode(fx.k, b_conv_w, b_conv_b, b_conv_state, mt::C3MetalArg(b_ip, off_xbc),
                                                     b_conv_out, D::kXBC));
            gate_abs("mamba2_conv1d_decode out" + tag, b_conv_out.as<float>(), conv_out.data(), D::kXBC);
            gate_exact("mamba2_conv1d_decode window" + tag,
                       std::memcmp(b_conv_state.ptr, st.conv(0), static_cast<size_t>(D::kConvStatePerSlot) * f) == 0);

            fx.run(mt::c3_metal_mamba2_dt_decay(fx.k, mt::C3MetalArg(b_ip, off_dt), b_dt_bias, b_a_log, b_dt, b_decay,
                                                D::kDt));
            gate_abs("mamba2_dt_decay dt" + tag, b_dt.as<float>(), dt.data(), D::kDt);
            gate_abs("mamba2_dt_decay decay" + tag, b_decay.as<float>(), decay.data(), D::kDt);

            fx.run(mt::c3_metal_mamba2_ssm_decode(fx.k, b_xbc_ref, b_dt_ref, b_decay_ref, b_d_skip, b_ssm, b_y,
                                                  D::kNHeads, D::kHeadDim, D::kNGroups));
            gate_cos("mamba2_ssm_decode y" + tag, b_y.as<float>(), y.data(), D::kDInner);
            gate_cos("mamba2_ssm_decode state" + tag, b_ssm.as<float>(), st.ssm(0), D::kSsmStatePerSlot);

            fx.run(mt::c3_metal_mamba2_gated_norm(fx.k, b_ip, b_y_ref, b_norm_w, b_normed, D::kDInner, D::kNormGroup,
                                                  D::kRmsEps));
            gate_abs("mamba2_gated_norm" + tag, b_normed.as<float>(), normed.data(), D::kDInner);
            // out aliasing y, the way the reference's decode step calls it
            fx.run(mt::c3_metal_mamba2_gated_norm(fx.k, b_ip, b_y_ref, b_norm_w, b_y_ref, D::kDInner, D::kNormGroup,
                                                  D::kRmsEps, 128));
            gate_abs("mamba2_gated_norm in place tg=128" + tag, b_y_ref.as<float>(), normed.data(), D::kDInner);
        }
    }

    // --- the four kernels chained in one command buffer per token, each reading the one
    //     before it on the GPU, over four tokens from a fresh slot ---
    {
        C3Mamba2States st(1);
        mt::C3MetalBuffer b_ip = fx.floats(D::kInProjRows), b_conv_state = fx.floats(D::kConvStatePerSlot);
        mt::C3MetalBuffer b_conv_out = fx.floats(D::kXBC), b_dt = fx.floats(D::kDt), b_decay = fx.floats(D::kDt);
        mt::C3MetalBuffer b_ssm = fx.floats(D::kSsmStatePerSlot), b_y = fx.floats(D::kDInner);
        std::vector<float> ip, conv_out, dt, decay, y, normed;
        for (int tok = 0; tok < 4; ++tok) {
            synth_in_proj(rng, ip, w);
            cpu_mamba_mid(w, st, ip, conv_out, dt, decay, y, normed);
            std::memcpy(b_ip.ptr, ip.data(), ip.size() * f);
            const mt::C3MetalDispatch ds[4] = {
                mt::c3_metal_mamba2_conv1d_decode(fx.k, b_conv_w, b_conv_b, b_conv_state, mt::C3MetalArg(b_ip, off_xbc),
                                                  b_conv_out, D::kXBC),
                mt::c3_metal_mamba2_dt_decay(fx.k, mt::C3MetalArg(b_ip, off_dt), b_dt_bias, b_a_log, b_dt, b_decay, D::kDt),
                mt::c3_metal_mamba2_ssm_decode(fx.k, b_conv_out, b_dt, b_decay, b_d_skip, b_ssm, b_y, D::kNHeads,
                                               D::kHeadDim, D::kNGroups),
                mt::c3_metal_mamba2_gated_norm(fx.k, b_ip, b_y, b_norm_w, b_y, D::kDInner, D::kNormGroup, D::kRmsEps),
            };
            fx.run(ds, 4);
            gate_cos("mamba2 chain conv>dt>ssm>norm token " + std::to_string(tok), b_y.as<float>(), normed.data(),
                     D::kDInner);
        }
        gate_cos("mamba2 chain SSM state after 4 tokens", b_ssm.as<float>(), st.ssm(0), D::kSsmStatePerSlot);
        gate_exact("mamba2 chain conv window after 4 tokens",
                   std::memcmp(b_conv_state.ptr, st.conv(0), static_cast<size_t>(D::kConvStatePerSlot) * f) == 0);
    }
}

// ---- attention ----

void attn_case(Fx& fx, Rng& rng, C3KVDType dtype, int n, float q_amp, const char* extra) {
    using A = C3AttnDims;
    const int slots = 2, slot = 1, layer = 3;
    const int cap = n + 3;
    C3KVCache cache;
    cache.alloc(slots, cap, dtype);
    // Poison every element first (every slot, layer and position): a kernel that reads a
    // token past the causal prefix, or the wrong plane, sums 1e30s and leaves no finite answer.
    for (int s = 0; s < slots; ++s)
        for (int l = 0; l < A::kNLayers; ++l)
            for (int kv = 0; kv < 2; ++kv)
                for (int h = 0; h < A::kNKVHeads; ++h)
                    for (int t = 0; t < cap; ++t)
                        for (int d = 0; d < A::kHeadDim; ++d) cache.set(s, l, kv, h, t, d, 1e30f);
    std::vector<float> k(A::kKVDim), v(A::kKVDim);
    for (int t = 0; t < n - 1; ++t) {
        rng.fill(k.data(), k.size(), 1.0f);
        rng.fill(v.data(), v.size(), 1.0f);
        c3_attn_cache_append(cache, slot, layer, t, k.data(), v.data());
    }
    // The GPU's copy is taken BEFORE the newest token lands: the append kernel writes it.
    mt::C3MetalBuffer b_kv = fx.buf(cache.data.size());
    std::memcpy(b_kv.ptr, cache.data.data(), cache.data.size());
    rng.fill(k.data(), k.size(), 1.0f);
    rng.fill(v.data(), v.size(), 1.0f);
    c3_attn_cache_append(cache, slot, layer, n - 1, k.data(), v.data());

    std::vector<float> q(A::kQDim), ref(A::kQDim);
    rng.fill(q.data(), q.size(), q_amp);
    for (int h = 0; h < A::kNHeads; ++h)
        c3_attn_attend_one(cache, slot, layer, h, q.data() + static_cast<size_t>(h) * A::kHeadDim, n,
                           ref.data() + static_cast<size_t>(h) * A::kHeadDim);

    mt::C3MetalKvPlanes pl;
    pl.k_base = static_cast<uint32_t>(cache.plane_base(slot, layer, 0, 0));
    pl.v_base = static_cast<uint32_t>(cache.plane_base(slot, layer, 1, 0));
    pl.kv_stride = static_cast<uint32_t>(cache.plane_elems());
    pl.dtype = dtype == C3KVDType::F32 ? mt::kC3MetalKvF32 : mt::kC3MetalKvBF16;
    mt::C3MetalBuffer b_k = fx.floats(k), b_v = fx.floats(v), b_q = fx.floats(q), b_out = fx.floats(A::kQDim);
    const mt::C3MetalDispatch ds[2] = {
        mt::c3_metal_attn_kv_append(fx.k, b_k, b_v, b_kv, pl, n - 1, A::kNKVHeads),
        mt::c3_metal_attn_decode(fx.k, b_q, b_kv, b_out, pl, n, A::kNHeads, A::kQPerKV, c3_attn_softmax_scale()),
    };
    fx.run(ds, 2);
    const std::string tag = std::string(dtype == C3KVDType::F32 ? " F32" : " BF16") + " kv_len=" + std::to_string(n) + extra;
    gate_exact("attn_kv_append cache bytes" + tag, std::memcmp(b_kv.ptr, cache.data.data(), cache.data.size()) == 0);
    gate_cos("attn_decode" + tag, b_out.as<float>(), ref.data(), A::kQDim);
    // The segmented form over the same cache: segments of 64 and of 100 cached tokens (a
    // ragged last one), against the same reference and against the one-pass kernel.
    for (const int seg : {64, 100}) {
        if (n <= seg) continue;
        const size_t n_segs = (static_cast<size_t>(n) + static_cast<size_t>(seg) - 1) / static_cast<size_t>(seg);
        mt::C3MetalBuffer b_pacc = fx.floats(static_cast<size_t>(A::kNHeads) * n_segs * 128),
                          b_pml = fx.floats(static_cast<size_t>(A::kNHeads) * n_segs * 2), b_o2 = fx.floats(A::kQDim);
        mt::C3MetalDispatch sd[2];
        mt::c3_metal_attn_decode_segmented(fx.k, b_q, b_kv, b_o2, b_pacc, b_pml, pl, n, seg, A::kNHeads, A::kQPerKV,
                                           c3_attn_softmax_scale(), sd);
        fx.run(sd, 2);
        gate_cos("attn_decode in segments of " + std::to_string(seg) + tag, b_o2.as<float>(), ref.data(), A::kQDim);
        gate_abs("attn_decode in segments of " + std::to_string(seg) + " vs one pass" + tag, b_o2.as<float>(),
                 b_out.as<float>(), A::kQDim);
        fx.ctx.release(b_pacc);
        fx.ctx.release(b_pml);
        fx.ctx.release(b_o2);
    }
    fx.ctx.release(b_kv);
    fx.ctx.release(b_k);
    fx.ctx.release(b_v);
    fx.ctx.release(b_q);
    fx.ctx.release(b_out);
}

void test_attn(Fx& fx) {
    Rng rng(0xA77E17u);
    for (const C3KVDType dtype : {C3KVDType::F32, C3KVDType::BF16}) {
        for (const int n : {1, 17, 129, 513}) attn_case(fx, rng, dtype, n, 3.0f, "");
        attn_case(fx, rng, dtype, 513, 20.0f, " sharp");  // scores spread over ~+-20: the rescaling path
    }
}

// ---- moe_combine ----

void test_moe(Fx& fx) {
    const int H = C3MoeDims::kHidden, I = C3MoeDims::kMoeIntermediate;
    const int E = C3MoeDims::kNExperts, K = C3MoeDims::kTopK;
    Rng rng(0x30E5EEDu);
    // The weights come from the reference router over a synthetic gate.
    std::vector<float> gate(static_cast<size_t>(E) * H), x(static_cast<size_t>(H)), bias(static_cast<size_t>(E));
    rng.fill(gate.data(), gate.size(), 0.04f);
    rng.fill(x.data(), x.size(), 1.0f);
    rng.fill(bias.data(), bias.size(), 0.1f);
    C3MoeDims dims;
    C3MoeWeights mw;
    mw.gate = gate.data();
    mw.e_score_correction_bias = bias.data();
    std::vector<int> ids(static_cast<size_t>(K));
    std::vector<float> ws(static_cast<size_t>(K));
    if (c3_moe_route(x.data(), dims, mw, ids.data(), ws.data()) != K) {
        gate_exact("moe reference routing returned top-6", false);
        return;
    }

    // The combination alone: synthetic routed outputs and a synthetic shared-expert output.
    {
        std::vector<float> routed(static_cast<size_t>(K) * H), shared(static_cast<size_t>(H)), ref(static_cast<size_t>(H));
        rng.fill(routed.data(), routed.size(), 2.0f);
        rng.fill(shared.data(), shared.size(), 2.0f);
        for (int h = 0; h < H; ++h) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += ws[static_cast<size_t>(k)] * routed[static_cast<size_t>(k) * H + h];
            ref[static_cast<size_t>(h)] = acc + shared[static_cast<size_t>(h)];
        }
        mt::C3MetalBuffer b_r = fx.floats(routed), b_w = fx.floats(ws), b_s = fx.floats(shared), b_o = fx.floats(static_cast<size_t>(H));
        fx.run(mt::c3_metal_moe_combine(fx.k, b_r, b_w, b_s, b_o, H, K));
        gate_abs("moe_combine top-6 + shared, 2688", b_o.as<float>(), ref.data(), static_cast<size_t>(H));
        fx.ctx.release(b_r);
        fx.ctx.release(b_w);
        fx.ctx.release(b_s);
        fx.ctx.release(b_o);
    }

    // The routed path end to end in ONE command buffer: the six chosen experts' packed
    // Q4G32 up (+ squared ReLU) and down GEMVs, then the combination - against the same
    // steps on the CPU (c3_q4g32_dot_row_fp32, c3_moe_squ_relu, the reference's accumulation
    // order).  The shared expert's output is synthetic: its dense GEMVs are not these kernels.
    {
        const size_t up_bytes = static_cast<size_t>(quant::c3_q4g32_expert_up_bytes(H, I));
        const size_t expert_bytes = static_cast<size_t>(quant::c3_q4g32_expert_bytes(H, I));
        mt::C3MetalBuffer b_pool = fx.buf(expert_bytes * static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) {
            Rng er(0xE0000000ull + static_cast<uint64_t>(ids[static_cast<size_t>(k)]));
            const std::vector<uint8_t> up = pack_matrix(I, H, er, 0.05f);
            const std::vector<uint8_t> down = pack_matrix(H, I, er, 0.05f);
            uint8_t* slot = b_pool.as<uint8_t>() + static_cast<size_t>(k) * expert_bytes;
            std::memcpy(slot, up.data(), up.size());
            std::memcpy(slot + up_bytes, down.data(), down.size());
        }
        std::vector<float> shared(static_cast<size_t>(H));
        rng.fill(shared.data(), shared.size(), 0.5f);

        std::vector<float> acc(static_cast<size_t>(H), 0.0f), ref(static_cast<size_t>(H));
        std::vector<float> mid, obuf;
        std::vector<double> unused;
        for (int k = 0; k < K; ++k) {
            const uint8_t* slot = b_pool.as<uint8_t>() + static_cast<size_t>(k) * expert_bytes;
            cpu_gemv(slot, I, H, x.data(), true, mid, unused);
            cpu_gemv(slot + up_bytes, H, I, mid.data(), false, obuf, unused);
            for (int h = 0; h < H; ++h) acc[static_cast<size_t>(h)] += ws[static_cast<size_t>(k)] * obuf[static_cast<size_t>(h)];
        }
        for (int h = 0; h < H; ++h) ref[static_cast<size_t>(h)] = acc[static_cast<size_t>(h)] + shared[static_cast<size_t>(h)];

        mt::C3MetalBuffer b_x = fx.floats(x), b_mid = fx.floats(static_cast<size_t>(K) * I);
        mt::C3MetalBuffer b_routed = fx.floats(static_cast<size_t>(K) * H), b_w = fx.floats(ws);
        mt::C3MetalBuffer b_s = fx.floats(shared), b_o = fx.floats(static_cast<size_t>(H));
        std::vector<mt::C3MetalDispatch> ds;
        for (int k = 0; k < K; ++k) {
            const size_t base = static_cast<size_t>(k) * expert_bytes;
            const mt::C3MetalArg mid_k(b_mid, static_cast<size_t>(k) * I * sizeof(float));
            ds.push_back(mt::c3_metal_q4g32_gemv(fx.k, mt::C3MetalArg(b_pool, base), b_x, mid_k, I, H, true));
            ds.push_back(mt::c3_metal_q4g32_gemv(fx.k, mt::C3MetalArg(b_pool, base + up_bytes), mid_k,
                                                 mt::C3MetalArg(b_routed, static_cast<size_t>(k) * H * sizeof(float)), H,
                                                 I, false));
        }
        ds.push_back(mt::c3_metal_moe_combine(fx.k, b_routed, b_w, b_s, b_o, H, K));
        fx.run(ds.data(), ds.size());
        gate_cos("moe routed path: 6 x (up, down) + combine", b_o.as<float>(), ref.data(), static_cast<size_t>(H));
    }
}

// ---- argmax ----

void test_argmax(Fx& fx) {
    const int vocab = 131072;  // Cascade-3's vocabulary
    Rng rng(0xA26A11u);
    // One element past the largest n stays +1e30: a kernel that reads past n picks it.
    mt::C3MetalBuffer b_logits = fx.floats(static_cast<size_t>(vocab) + 1);
    const int parts_max = mt::c3_metal_argmax_parts(vocab);
    mt::C3MetalBuffer b_pv = fx.floats(static_cast<size_t>(parts_max));
    mt::C3MetalBuffer b_pi = fx.buf(static_cast<size_t>(parts_max) * sizeof(uint32_t));
    mt::C3MetalBuffer b_out = fx.buf(sizeof(uint32_t));
    float* lg = b_logits.as<float>();

    auto check = [&](const std::string& name, int n) {
        const float keep = lg[n];
        lg[n] = 1e30f;
        const int ref = runtime::c3_argmax(lg, n);
        *b_out.as<uint32_t>() = 0xDEADBEEFu;
        mt::C3MetalDispatch ds[2];
        mt::c3_metal_argmax(fx.k, b_logits, b_pv, b_pi, b_out, n, ds);
        fx.run(ds, 2);
        const uint32_t got = *b_out.as<uint32_t>();
        gate_exact("argmax " + name, got == static_cast<uint32_t>(ref),
                   "metal " + std::to_string(got) + ", cpu " + std::to_string(ref));
        lg[n] = keep;
    };
    auto randomize = [&](float amp) { rng.fill(lg, static_cast<size_t>(vocab) + 1, amp); };

    randomize(10.0f);
    check("random n=131072", vocab);
    check("random n=131071 (not a multiple of the chunk)", vocab - 1);
    check("random n=1025", 1025);
    check("random n=5", 5);
    check("random n=1", 1);

    // Ties: the lower token id wins, whichever chunks and lanes the copies sit in.
    randomize(10.0f);
    for (const int i : {130000, 77777, 4099, 4097, 70000}) lg[i] = 50.0f;
    check("tie across chunks (lowest of 5 copies is 4097)", vocab);
    randomize(10.0f);
    for (const int i : {2048 + 33, 2048 + 1, 2048 + 65, 2048 + 1023}) lg[i] = 50.0f;
    check("tie inside one chunk, same and different lanes", vocab);
    randomize(10.0f);
    lg[1023] = 50.0f;
    lg[1024] = 50.0f;
    check("tie on a chunk boundary (1023 vs 1024)", vocab);
    randomize(10.0f);
    lg[vocab - 1] = 50.0f;
    check("maximum at the last token", vocab);
    randomize(10.0f);
    lg[0] = 50.0f;
    lg[vocab - 1] = 50.0f;
    check("tie between the first and the last token", vocab);
    for (int i = 0; i < vocab; ++i) lg[i] = 1.25f;
    check("all logits equal (token 0)", vocab);
    for (int i = 0; i < vocab; ++i) lg[i] = -5.0f - static_cast<float>(i % 7);
    check("all negative, repeating maxima", vocab);
    for (int i = 0; i < vocab; ++i) lg[i] = -INFINITY;
    check("all -inf (token 0)", vocab);
    lg[90001] = -1e30f;
    check("one finite logit among -inf", vocab);
    for (int i = 0; i < vocab; ++i) lg[i] = (i % 2 == 0) ? -0.0f : 0.0f;
    check("+0 and -0 compare equal (token 0)", vocab);
}

}  // namespace

int main() {
    Fx fx;
    std::string err;
    if (!fx.ctx.init(err)) {
        std::printf("[c3-metal] SKIP: %s\n", err.c_str());
        return 77;
    }
    std::printf("[c3-metal] device: %s\n", fx.ctx.device_name().c_str());
    if (!fx.ctx.compile_default(err)) {
        std::printf("[c3-metal] FAIL  kernel library: %s\n", err.c_str());
        return 1;
    }
    if (!mt::c3_metal_load_kernels(fx.ctx, fx.k, err)) {
        std::printf("[c3-metal] FAIL  pipelines: %s\n", err.c_str());
        return 1;
    }
    std::printf("[c3-metal] kernels: %s; safe math; every pipeline built; simdgroup %d threads, up to %d threads "
                "per threadgroup\n",
                fx.ctx.library_origin().c_str(), fx.k.rmsnorm.simd_width, fx.k.rmsnorm.max_threads);

    test_rmsnorm(fx);
    test_q4g32_gemv(fx);
    test_dense_gemv(fx);
    test_mamba2(fx);
    test_attn(fx);
    test_moe(fx);
    test_argmax(fx);

    std::printf("[c3-metal] %d checks, %d failed.  Synthetic weights only: no .c3q pack was loaded.\n", g_checks,
                g_failed);
    return g_failed == 0 ? 0 : 1;
}
