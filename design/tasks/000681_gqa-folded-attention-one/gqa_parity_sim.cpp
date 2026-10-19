// gqa_parity_sim.cpp - host-side bit-parity simulation of the GQA-folded Metal attention kernels
// (metal/kernels/q36.metal: k_attn_gqa_part/k_attn_gqa_merge, k_attn_sk_part_gqa) against the
// kernels they replace (k_attn, k_attn_sk_part + the shared k_attn_sk_merge).  Both sides are
// literal transcriptions of the MSL loop structures and share only the reduction primitives
// (max is exact; the sum trees are fixed pairwise and called identically by both sides), so any
// value difference pinpoints a structural divergence in the fold.  Build + run:
//   g++ -O2 -o gqa_parity_sim gqa_parity_sim.cpp && ./gqa_parity_sim
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static const int H = 16, HKV = 2, HG = H / HKV, D = 256;
static const int SK_CELLS = 256, SK_HD = 256;

static float sigm(float v) { return 1.0f / (1.0f + std::exp(-v)); }

// ---- shared reduction primitives.  simd_* = fixed pairwise tree over a simdgroup's lanes;
// ---- block_sum / sk_max / sk_sum transcribe the MSL helpers (128 / 256 threads).
static float simd_max32(const float* v) {
    float t[32];
    memcpy(t, v, sizeof(t));
    for (int span = 16; span > 0; span /= 2)
        for (int i = 0; i < span; ++i) t[i] = std::max(t[i], t[i + span]);
    return t[0];
}
static float simd_sum32(const float* v) {
    float t[32];
    memcpy(t, v, sizeof(t));
    for (int span = 16; span > 0; span /= 2)
        for (int i = 0; i < span; ++i) t[i] = t[i] + t[i + span];
    return t[0];
}
struct Sh4 { float s[4]; };
struct Sh8 { float s[8]; };

// 128 threads / 4 simdgroups.  Takes the per-thread partials; returns the reduced value.
static float block_sum(const float partial[128]) {
    Sh4 sh = {{0, 0, 0, 0}};
    float sg[4][32];
    for (int sgid = 0; sgid < 4; ++sgid)
        for (int l = 0; l < 32; ++l) sg[sgid][l] = partial[sgid * 32 + l];
    for (int sgid = 0; sgid < 4; ++sgid)
        sh.s[sgid] = simd_sum32(sg[sgid]);
    float l4[32];
    for (int i = 0; i < 32; ++i) l4[i] = (i < 4) ? sh.s[i] : 0.0f;
    return simd_sum32(l4);
}
// 256 threads / 8 simdgroups.
static float sk_max(const float perthread[256]) {
    Sh8 sh = {{0, 0, 0, 0, 0, 0, 0, 0}};
    float sg[8][32];
    for (int sgid = 0; sgid < 8; ++sgid)
        for (int l = 0; l < 32; ++l) sg[sgid][l] = perthread[sgid * 32 + l];
    for (int sgid = 0; sgid < 8; ++sgid)
        sh.s[sgid] = simd_max32(sg[sgid]);
    float l8[32];
    for (int i = 0; i < 32; ++i) l8[i] = (i < 8) ? sh.s[i] : -INFINITY;
    return simd_max32(l8);
}
static float sk_sum(const float perthread[256]) {
    Sh8 sh = {{0, 0, 0, 0, 0, 0, 0, 0}};
    float sg[8][32];
    for (int sgid = 0; sgid < 8; ++sgid)
        for (int l = 0; l < 32; ++l) sg[sgid][l] = perthread[sgid * 32 + l];
    for (int sgid = 0; sgid < 8; ++sgid)
        sh.s[sgid] = simd_sum32(sg[sgid]);
    float l8[32];
    for (int i = 0; i < 32; ++i) l8[i] = (i < 8) ? sh.s[i] : 0.0f;
    return simd_sum32(l8);
}

struct Data {
    std::vector<float> q, kc, vc, gate;
    enum { QROWS = 128 };   // row = t*H + h; the deepest sim shape reaches row 127
    Data(int ctx, std::mt19937& rng, float gain = 1.0f)
        : q((size_t)QROWS * D), kc((size_t)HKV * ctx * D), vc((size_t)HKV * ctx * D), gate((size_t)QROWS * D) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& x : q) x = nd(rng) * gain;
        for (auto& x : kc) x = nd(rng) * gain;
        for (auto& x : vc) x = nd(rng);
        for (auto& x : gate) x = nd(rng);
    }
};

static bool beq(float a, float b) {
    uint32_t x, y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    return x == y;
}

// ---------------------------------------------------------------------- path A: k_attn (reference)
static void ref_k_attn(const Data& d, int n_pos, int ctx, float scale, std::vector<float>& out) {
    out.assign((size_t)H * D, 0.0f);
    std::vector<float> sc((size_t)n_pos);
    for (int h = 0; h < H; ++h) {
        const int kvh = h / HG;
        // score pass: thread tid handles p = tid (mod 128); the chain per (h, p) is what parity needs
        for (int tid = 0; tid < 128; ++tid)
            for (int p = tid; p < n_pos; p += 128) {
                const float* kp = &d.kc[((size_t)kvh * ctx + p) * D];
                const float* qh = &d.q[(size_t)h * D];
                float s = 0.0f;
                for (int i = 0; i < D; ++i) s += qh[i] * kp[i];
                sc[p] = s * scale;
            }
        // global max (exact, tree-free here)
        float mx = -INFINITY;
        for (int p = 0; p < n_pos; ++p) mx = std::max(mx, sc[p]);
        // exp + per-thread partial sums in k_attn's map, then block_sum
        float partial[128];
        for (int tid = 0; tid < 128; ++tid) {
            float sum = 0.0f;
            for (int p = tid; p < n_pos; p += 128) {
                float e = std::exp(sc[p] - mx);
                sc[p] = e;
                sum += e;
            }
            partial[tid] = sum;
        }
        const float inv_sum = 1.0f / block_sum(partial);
        // P.V: one chain per (h, i), p ascending
        for (int i = 0; i < D; ++i) {
            float acc = 0.0f;
            for (int p = 0; p < n_pos; ++p) acc += sc[p] * d.vc[((size_t)kvh * ctx + p) * D + i];
            out[(size_t)h * D + i] = (acc * inv_sum) * sigm(d.gate[(size_t)h * D + i]);
        }
    }
}

// ---------------------------------------------------------------------- path A: the folded pair
static void fold_k_attn(const Data& d, int n_pos, int ctx, float scale, std::vector<float>& out) {
    out.assign((size_t)H * D, 0.0f);
    // k_attn_gqa_part (v2): grid (HKV, ceil(n_pos/128)); one cell per thread, the group's q rows
    // staged per threadgroup; scores to scratch [head][cell] (global head index, row stride n_pos)
    std::vector<float> scr((size_t)H * n_pos);
    std::vector<float> qs((size_t)HG * D);
    for (int kvh = 0; kvh < HKV; ++kvh) {
        for (int j = 0; j < HG * D; ++j) qs[j] = d.q[((size_t)(kvh * HG) * D) + j];
        const int tiles = (n_pos + 127) / 128;
        for (int pt = 0; pt < tiles; ++pt)
            for (int tid = 0; tid < 128; ++tid) {
                const int p = pt * 128 + tid;
                if (p >= n_pos) continue;
                const float* kp = &d.kc[((size_t)kvh * ctx + p) * D];
                for (int hh = 0; hh < HG; ++hh) {
                    const float* qh = &qs[(size_t)hh * D];
                    float s = 0.0f;
                    for (int i = 0; i < D; ++i) s += qh[i] * kp[i];
                    scr[(size_t)(kvh * HG + hh) * n_pos + p] = s * scale;
                }
            }
    }
    // k_attn_gqa_merge (v2): grid (HKV, HG) - the same per-head one-pass body, the head loop now
    // hoisted into the grid; max (tree-free), exp into the tile, block_sum, P.V per head
    std::vector<float> et((size_t)n_pos);
    for (int kvh = 0; kvh < HKV; ++kvh) {
        for (int hh = 0; hh < HG; ++hh) {
            const int h = kvh * HG + hh;
            const float* sr = &scr[(size_t)h * n_pos];
            float mx = -INFINITY;
            for (int p = 0; p < n_pos; ++p) mx = std::max(mx, sr[p]);
            float partial[128];
            for (int tid = 0; tid < 128; ++tid) {
                float sum = 0.0f;
                for (int p = tid; p < n_pos; p += 128) {
                    float e = std::exp(sr[p] - mx);
                    et[p] = e;
                    sum += e;
                }
                partial[tid] = sum;
            }
            const float inv_sum = 1.0f / block_sum(partial);
            for (int i = 0; i < D; ++i) {
                float acc = 0.0f;
                for (int p = 0; p < n_pos; ++p) acc += et[p] * d.vc[((size_t)kvh * ctx + p) * D + i];
                out[(size_t)h * D + i] = (acc * inv_sum) * sigm(d.gate[(size_t)h * D + i]);
            }
        }
    }
}

// ------------------------------------------------- path B: k_attn_sk_part/merge (reference, folded part)
struct SkPartials {
    std::vector<float> pacc, pm, pl;
};

// one dispatch: chunks x rows threadgroups of 256; the reference covers rows row0 + [0, H)
static void sk_part_reference(const Data& d, int n_chunk, int64_t pos0, int row0, int ctx, float scale,
                              SkPartials& p) {
    const size_t blocks = (size_t)H * n_chunk;
    p.pacc.assign(blocks * SK_HD, 0.0f);
    p.pm.assign(blocks, 0.0f);
    p.pl.assign(blocks, 0.0f);
    for (int c = 0; c < n_chunk; ++c)
        for (int gy = 0; gy < H; ++gy) {
            const int row = row0 + gy;
            const int t = row / H, h = row - t * H, kvh = h / HG;
            const int npos = (int)pos0 + t + 1;
            const int p0 = c * SK_CELLS;
            if (p0 >= npos) continue;
            float per[256];
            std::vector<float> qs(SK_HD), sc(SK_CELLS);
            for (int j = 0; j < SK_HD; ++j) qs[j] = d.q[(size_t)row * SK_HD + j];
            for (int j2 = 0; j2 < 256; ++j2) {
                const int p = p0 + j2;
                float s = -INFINITY;
                if (p < npos) {
                    const float* kp = &d.kc[((size_t)kvh * ctx + p) * SK_HD];
                    float a = 0.0f;
                    for (int i = 0; i < SK_HD; ++i) a += qs[i] * kp[i];
                    s = a * scale;
                }
                per[j2] = s;
            }
            const float m = sk_max(per);
            float e[256];
            for (int j2 = 0; j2 < 256; ++j2) {
                const int p = p0 + j2;
                e[j2] = (p < npos) ? std::exp(per[j2] - m) : 0.0f;
                sc[j2] = e[j2];
            }
            const float l = sk_sum(e);
            const int n = std::min(SK_CELLS, npos - p0);
            for (int j2 = 0; j2 < 256; ++j2) {
                float acc = 0.0f;
                for (int k = 0; k < n; ++k) acc += sc[k] * d.vc[((size_t)kvh * ctx + p0) * SK_HD + (size_t)j2 + (size_t)k * SK_HD];
                const size_t o = ((size_t)(row - row0) * n_chunk + c) * SK_HD + j2;
                p.pacc[o] = acc;
                if (j2 == 0) {
                    p.pm[(size_t)(row - row0) * n_chunk + c] = m;
                    p.pl[(size_t)(row - row0) * n_chunk + c] = l;
                }
            }
        }
}

// the folded part: one threadgroup per (chunk, kvh) covering the group's HG rows
static void sk_part_folded(const Data& d, int n_chunk, int64_t pos0, int row0, int ctx, float scale,
                           SkPartials& p) {
    const size_t blocks = (size_t)H * n_chunk;
    p.pacc.assign(blocks * SK_HD, 0.0f);
    p.pm.assign(blocks, 0.0f);
    p.pl.assign(blocks, 0.0f);
    for (int c = 0; c < n_chunk; ++c)
        for (int kvh = 0; kvh < HKV; ++kvh) {
            const int row_base = row0 + kvh * HG;
            const int t = row_base / H;
            const int npos = (int)pos0 + t + 1;
            const int p0 = c * SK_CELLS;
            if (p0 >= npos) continue;
            std::vector<float> qs((size_t)HG * SK_HD), scs((size_t)HG * SK_CELLS);
            for (int hh = 0; hh < HG; ++hh)
                for (int j = 0; j < SK_HD; ++j) qs[(size_t)hh * SK_HD + j] = d.q[(size_t)(row_base + hh) * SK_HD + j];
            for (int hh = 0; hh < HG; ++hh) {
                const size_t o = ((size_t)(kvh * HG + hh) * n_chunk + c);
                float per[256];
                for (int j = 0; j < 256; ++j) {
                    const int p = p0 + j;
                    float s = -INFINITY;
                    if (p < npos) {
                        const float* kp = &d.kc[((size_t)kvh * ctx + p) * SK_HD];
                        float a = 0.0f;
                        for (int i = 0; i < SK_HD; ++i) a += qs[(size_t)hh * SK_HD + i] * kp[i];
                        s = a * scale;
                    }
                    per[j] = s;
                }
                const float m = sk_max(per);
                float e[256];
                for (int j = 0; j < 256; ++j) {
                    const int p = p0 + j;
                    e[j] = (p < npos) ? std::exp(per[j] - m) : 0.0f;
                    scs[(size_t)hh * SK_CELLS + j] = e[j];
                }
                const float l = sk_sum(e);
                const int n = std::min(SK_CELLS, npos - p0);
                for (int j = 0; j < 256; ++j) {
                    float acc = 0.0f;
                    for (int k = 0; k < n; ++k)
                        acc += scs[(size_t)hh * SK_CELLS + k] * d.vc[((size_t)kvh * ctx + p0) * SK_HD + (size_t)j + (size_t)k * SK_HD];
                    p.pacc[o * SK_HD + j] = acc;
                    if (j == 0) {
                        p.pm[o] = m;
                        p.pl[o] = l;
                    }
                }
            }
        }
}

// k_attn_sk_merge (shared by both sides; transcribed for completeness)
static void sk_merge(const SkPartials& p, const Data& d, int n_chunk, int64_t pos0, int row0,
                     std::vector<float>& out) {
    out.assign((size_t)(row0 + H) * SK_HD, 0.0f);   // absolute-row writes (the engine's att buffer)
    for (int r = 0; r < H; ++r) {
        const int grow = row0 + r;
        const int t = grow / H;
        const int npos = (int)pos0 + t + 1;
        const int nc = (npos + SK_CELLS - 1) / SK_CELLS;
        float M = -INFINITY;
        for (int c = 0; c < nc; ++c) M = std::max(M, p.pm[(size_t)r * n_chunk + c]);
        for (int tid = 0; tid < SK_HD; ++tid) {
            float num = 0.0f, den = 0.0f;
            for (int c = 0; c < nc; ++c) {
                const size_t o = ((size_t)r * n_chunk + c);
                const float w = std::exp(p.pm[o] - M);
                num += w * p.pacc[o * SK_HD + tid];
                den += w * p.pl[o];
            }
            const size_t gi = (size_t)grow * SK_HD + tid;
            out[gi] = num / den * sigm(d.gate[gi]);
        }
    }
}

static int fails = 0;
static void compare(const char* what, const std::vector<float>& a, const std::vector<float>& b) {
    size_t bad = SIZE_MAX;
    for (size_t i = 0; i < a.size(); ++i)
        if (!beq(a[i], b[i])) {
            bad = i;
            break;
        }
    if (bad != SIZE_MAX) {
        ++fails;
        std::printf("FAIL %s: first mismatch at %zu (%.9g vs %.9g)\n", what, bad, a[bad], b[bad]);
    } else {
        std::printf("ok   %s (%zu floats bit-identical)\n", what, a.size());
    }
}

int main(int argc, char** argv) {
    const unsigned base_seed = argc > 1 ? (unsigned) std::atoi(argv[1]) : 12345;
    const int ctx = 8192;
    for (int variant = 0; variant < 2; ++variant) {
        const float gain = variant == 0 ? 1.0f : 40.0f;   // variant 1: large scores, exercises exp(s - mx) near the top
        std::mt19937 rng(base_seed + variant * 7919);
        Data d(ctx, rng, gain);
        const float scale = 1.0f / std::sqrt((float)D);

    const int npos_list[] = {1, 2, 127, 128, 129, 255, 256, 257, 1000, 4097, 8191, 8192};
    for (int n_pos : npos_list) {
        std::vector<float> a, b;
        char what[128];
        ref_k_attn(d, n_pos, ctx, scale, a);
        fold_k_attn(d, n_pos, ctx, scale, b);
        snprintf(what, sizeof(what), "path A fold vs k_attn at n_pos=%d", n_pos);
        compare(what, a, b);
    }

    // path B: reference part vs folded part at several shapes (row0 = 0 decode; row0 = i*H chunk rows)
    const struct {
        int n_chunk;
        int64_t pos0;
        int row0;
    } sk_shapes[] = {
        {4, 0, 0},         // decode, 1024 cells
        {4, 1000, 1 * H},  // chunk row t=1
        {16, 3840, 7 * H}, // deep chunk row, 4096 cells
        {33, 8192, 0},     // decode row at pos 8192 (n_chunk = ceil(8193/256))
        {33, 8192, 3 * H}  // chunk row t=3 at depth (n_chunk = ceil(8196/256))
    };
    for (const auto& sh : sk_shapes) {
        SkPartials a, b;
        char what[128];
        sk_part_reference(d, sh.n_chunk, sh.pos0, sh.row0, ctx, scale, a);
        sk_part_folded(d, sh.n_chunk, sh.pos0, sh.row0, ctx, scale, b);
        snprintf(what, sizeof(what), "path B partials fold vs k_attn_sk_part (n_chunk=%d pos0=%lld row0=%d)",
                 sh.n_chunk, (long long)sh.pos0, sh.row0);
        compare(what, a.pacc, b.pacc);
        compare(what, a.pm, b.pm);
        compare(what, a.pl, b.pl);
        std::vector<float> oa, ob;
        sk_merge(a, d, sh.n_chunk, sh.pos0, sh.row0, oa);
        sk_merge(b, d, sh.n_chunk, sh.pos0, sh.row0, ob);
        snprintf(what, sizeof(what), "path B merge out (shared merge) n_chunk=%d pos0=%lld row0=%d",
                 sh.n_chunk, (long long)sh.pos0, sh.row0);
        compare(what, oa, ob);
    }

    }   // variants
    std::printf(fails == 0 ? "ALL BIT-IDENTICAL\n" : "%d COMPARISONS FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}
