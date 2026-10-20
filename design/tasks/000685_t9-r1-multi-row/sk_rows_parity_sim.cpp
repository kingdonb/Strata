// sk_rows_parity_sim.cpp - host-side bit-parity simulation of the multi-row split-K row blocking
// (metal/src/engine/q36_metal.cpp push_qsa_attention's SK branch, STRATA_Q36M_ATTN_ROWS) against the
// released per-row dispatch sequence, through literal transcriptions of metal/kernels/q36.metal's
// k_attn_sk_part (unfolded), k_attn_sk_part_gqa (folded, the grid.z token-row form) and the shared
// k_attn_sk_merge.  Both sides run the SAME kernel transcriptions - only the host dispatch sequence
// differs (per token row vs blocks of B token rows) - and they share only the reduction primitives
// (the max is exact, any tree; the sum trees are fixed pairwise and called identically by both
// sides), so any value difference pinpoints a structural divergence in the blocking.  k_attn (the
// sub-cap path, unchanged code) is not simulated: its dispatch records are compared instead.
//
//   Build + run:  g++ -O2 -o sk_rows_parity_sim sk_rows_parity_sim.cpp && ./sk_rows_parity_sim
//
// What this proves: the row blocking changes nothing in the per-(row, chunk) arithmetic - partials,
// merges and outputs are bit-identical to the per-row forms at every shape below.  What it cannot
// prove: the MSL compile, the barrier placement (a Metal-only concern - the sim's reductions are
// pure functions), and the host code being read correctly (both sequences are transcribed from the
// same reading; the B=1 dispatch-record equality is the check that the new loop degenerates to the
// released one).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static const int H = 16, HKV = 2, HG = H / HKV;   // the model's geometry (qwen35moe: 16 Q / 2 KV)
static const int SK_CELLS = 256, SK_HD = 256, SK_TG_CAP = 8192, SK_ROWS_MAX = 256;

static float sigm(float v) { return 1.0f / (1.0f + std::exp(-v)); }

// ---- shared reduction primitives.  simd_* = fixed pairwise tree over a simdgroup's lanes;
// ---- sk_max / sk_sum transcribe the MSL helpers (256 threads, 8 simdgroups) and are the ONLY code
// ---- shared between the two sides' kernel transcriptions.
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
struct Sh8 { float s[8]; };
static float sk_max(const float perthread[SK_CELLS]) {
    Sh8 sh = {{0, 0, 0, 0, 0, 0, 0, 0}};
    float sg[8][32];
    for (int sgid = 0; sgid < 8; ++sgid)
        for (int l = 0; l < 32; ++l) sg[sgid][l] = perthread[sgid * 32 + l];
    for (int sgid = 0; sgid < 8; ++sgid) sh.s[sgid] = simd_max32(sg[sgid]);
    float l8[32];
    for (int i = 0; i < 32; ++i) l8[i] = (i < 8) ? sh.s[i] : -INFINITY;
    return simd_max32(l8);
}
static float sk_sum(const float perthread[SK_CELLS]) {
    Sh8 sh = {{0, 0, 0, 0, 0, 0, 0, 0}};
    float sg[8][32];
    for (int sgid = 0; sgid < 8; ++sgid)
        for (int l = 0; l < 32; ++l) sg[sgid][l] = perthread[sgid * 32 + l];
    for (int sgid = 0; sgid < 8; ++sgid) sh.s[sgid] = simd_sum32(sg[sgid]);
    float l8[32];
    for (int i = 0; i < 32; ++i) l8[i] = (i < 8) ? sh.s[i] : 0.0f;
    return simd_sum32(l8);
}

// ---- kernel transcriptions (metal/kernels/q36.metal).  One call = one dispatch; the loops over
// ---- grid coordinates stand in for the threadgroups, per-thread arrays for threadgroup memory.

// k_attn_sk_part: grid (n_chunk, grid_y = nb*H).  row = row0 + g.y.
static void sk_part(const float* q, const float* kc, const float* vc, int ctx, float scale,
                    int n_chunk, int pos0, int row0, int grid_y,
                    float* pacc, float* pm, float* pl) {
    for (int c = 0; c < n_chunk; ++c) {
        for (int gy = 0; gy < grid_y; ++gy) {
            const int row = row0 + gy;
            const int t = row / H, h = row - t * H, kvh = h / HG;
            const int npos = pos0 + t + 1;   // this query row sees the cells [0, pos0 + t]
            const int p0 = c * SK_CELLS;
            if (p0 >= npos) continue;        // whole threadgroup exits together
            float s_th[SK_CELLS];
            for (int j = 0; j < SK_CELLS; ++j) {   // thread j
                const int p = p0 + j;
                float s = -INFINITY;
                if (p < npos) {
                    const float* kp = kc + ((size_t) kvh * ctx + p) * SK_HD;
                    float a = 0.0f;
                    for (int ii = 0; ii < SK_HD; ++ii) a += q[(size_t) row * SK_HD + ii] * kp[ii];
                    s = a * scale;
                }
                s_th[j] = s;
            }
            const float m = sk_max(s_th);
            float sc[SK_CELLS];
            for (int j = 0; j < SK_CELLS; ++j)
                sc[j] = (p0 + j < npos) ? std::exp(s_th[j] - m) : 0.0f;
            const float l = sk_sum(sc);
            const int n = std::min(SK_CELLS, npos - p0);
            for (int j = 0; j < SK_CELLS; ++j) {   // thread j owns output dim j
                const float* vp = vc + ((size_t) kvh * ctx + p0) * SK_HD + j;
                float acc = 0.0f;
                for (int k = 0; k < n; ++k) acc += sc[k] * vp[(size_t) k * SK_HD];
                const size_t o = (size_t)(row - row0) * (size_t) n_chunk + (size_t) c;
                pacc[o * SK_HD + j] = acc;
                if (j == 0) { pm[o] = m; pl[o] = l; }
            }
        }
    }
}

// k_attn_sk_part_gqa: grid (n_chunk, grid_y = HKV, grid_z = nb).  row_base = row0 + tl*H + kvh*HG.
static void sk_part_gqa(const float* q, const float* kc, const float* vc, int ctx, float scale,
                        int n_chunk, int pos0, int row0, int grid_y, int grid_z,
                        float* pacc, float* pm, float* pl) {
    for (int c = 0; c < n_chunk; ++c) {
        for (int gy = 0; gy < grid_y; ++gy) {
            for (int gz = 0; gz < grid_z; ++gz) {
                const int kvh = gy, tl = gz;
                const int row_base = row0 + tl * H + kvh * HG;
                const int t = row_base / H;   // = row0 / H + tl (row0 is token-aligned)
                const int npos = pos0 + t + 1;
                const int p0 = c * SK_CELLS;
                if (p0 >= npos) continue;
                const int n = std::min(SK_CELLS, npos - p0);
                for (int hh = 0; hh < HG; ++hh) {
                    float s_th[SK_CELLS];
                    for (int j = 0; j < SK_CELLS; ++j) {   // thread j; q staged = q's own values
                        const int p = p0 + j;
                        float s = -INFINITY;
                        if (p < npos) {
                            const float* kp = kc + ((size_t) kvh * ctx + p) * SK_HD;
                            float a = 0.0f;
                            for (int ii = 0; ii < SK_HD; ++ii)
                                a += q[(size_t)(row_base + hh) * SK_HD + ii] * kp[ii];
                            s = a * scale;
                        }
                        s_th[j] = s;
                    }
                    const float m = sk_max(s_th);
                    float scs[SK_CELLS];
                    for (int j = 0; j < SK_CELLS; ++j)
                        scs[j] = (p0 + j < npos) ? std::exp(s_th[j] - m) : 0.0f;
                    const float l = sk_sum(scs);
                    for (int j = 0; j < SK_CELLS; ++j) {
                        const float* vp = vc + ((size_t) kvh * ctx + p0) * SK_HD + j;
                        float acc = 0.0f;
                        for (int k = 0; k < n; ++k) acc += scs[k] * vp[(size_t) k * SK_HD];
                        const size_t o = (size_t)(tl * H + kvh * HG + hh) * (size_t) n_chunk + (size_t) c;
                        pacc[o * SK_HD + j] = acc;
                        if (j == 0) { pm[o] = m; pl[o] = l; }
                    }
                }
            }
        }
    }
}

// k_attn_sk_merge: grid (grid_x = nb*H).  grow = row0 + row; block-local partial slots at row.
static void sk_merge(const float* pacc, const float* pm, const float* pl, const float* gate, float* out,
                     int n_chunk, int pos0, int row0, int grid_x) {
    for (int row = 0; row < grid_x; ++row) {
        const int grow = row0 + row;
        const int t = grow / H;
        const int npos = pos0 + t + 1;
        const int nc = (npos + SK_CELLS - 1) / SK_CELLS;
        float M = -INFINITY;
        for (int c = 0; c < nc; ++c) M = std::max(M, pm[(size_t) row * (size_t) n_chunk + c]);
        for (int tid = 0; tid < SK_CELLS; ++tid) {   // thread tid owns output dim tid
            float num = 0.0f, den = 0.0f;
            for (int c = 0; c < nc; ++c) {
                const size_t o = (size_t) row * (size_t) n_chunk + (size_t) c;
                const float w = std::exp(pm[o] - M);
                num += w * pacc[o * SK_HD + tid];
                den += w * pl[o];
            }
            const size_t gi = (size_t) grow * SK_HD + tid;
            out[gi] = num / den * sigm(gate[gi]);
        }
    }
}

// ---- dispatch records: the fields the kernels' math consumes (buffers are shared per side).

struct Rec {
    int k;                      // 0 = sk_part, 1 = sk_part_gqa, 2 = sk_merge, 3 = k_attn (not simulated)
    int gx, gy, gz;             // threadgroup grid
    int n_chunk, pos0, row0;
    int row_i;                  // the leading token row (k_attn records: the row it evaluates)
};

// The released host sequence (q36_metal.cpp push_qsa_attention before this change): one part+merge
// pair per token row, row0 = i * H, n_chunk = the row's own count.
static std::vector<Rec> ref_seq(int rows, int64_t pos0, bool sk_force, bool gqa) {
    std::vector<Rec> v;
    for (int i = 0; i < rows; ++i) {
        const int n_pos = (int) pos0 + i + 1;
        if (sk_force || n_pos > SK_TG_CAP) {
            const int n_chunk = (n_pos + SK_CELLS - 1) / SK_CELLS;
            if (gqa) v.push_back({1, n_chunk, HKV, 1, n_chunk, (int) pos0, i * H, i});
            else     v.push_back({0, n_chunk, H, 1, n_chunk, (int) pos0, i * H, i});
            v.push_back({2, H, 1, 1, n_chunk, (int) pos0, i * H, i});
        } else {
            v.push_back({3, H, 1, 1, 0, 0, 0, i});   // k_attn, q offset 4*i*H*D
        }
    }
    return v;
}

// The new host sequence (push_qsa_attention's SK branch after this change): blocks of B consecutive
// SK-eligible token rows; the block's n_chunk is its LAST row's count.  Transcribed line for line.
static std::vector<Rec> cand_seq(int rows, int64_t pos0, bool sk_force, bool gqa, int attn_rows) {
    std::vector<Rec> v;
    int i = 0;
    while (i < rows) {
        const int n_pos = (int) pos0 + i + 1;
        if (sk_force || n_pos > SK_TG_CAP) {
            int nb = 1;
            while (nb < attn_rows && i + nb < rows && (sk_force || pos0 + i + nb + 1 > SK_TG_CAP)) ++nb;
            const int n_chunk = ((int) pos0 + i + nb + SK_CELLS - 1) / SK_CELLS;
            if (gqa) v.push_back({1, n_chunk, HKV, nb, n_chunk, (int) pos0, i * H, i});
            else     v.push_back({0, n_chunk, nb * H, 1, n_chunk, (int) pos0, i * H, i});
            v.push_back({2, nb * H, 1, 1, n_chunk, (int) pos0, i * H, i});
            i += nb;
        } else {
            v.push_back({3, H, 1, 1, 0, 0, 0, i});
            ++i;
        }
    }
    return v;
}

static bool rec_equal(const Rec& a, const Rec& b) {
    return a.k == b.k && a.gx == b.gx && a.gy == b.gy && a.gz == b.gz && a.n_chunk == b.n_chunk &&
           a.pos0 == b.pos0 && a.row0 == b.row0 && a.row_i == b.row_i;
}

static void run_seq(const std::vector<Rec>& seq, const float* q, const float* kc, const float* vc,
                    int ctx, float scale, float* gate, float* att, float* pacc, float* pm, float* pl) {
    for (const Rec& r : seq) {
        if (r.k == 3) continue;   // k_attn: unchanged code on both sides; records are compared instead
        if (r.k == 0)
            sk_part(q, kc, vc, ctx, scale, r.n_chunk, r.pos0, r.row0, r.gy, pacc, pm, pl);
        else if (r.k == 1)
            sk_part_gqa(q, kc, vc, ctx, scale, r.n_chunk, r.pos0, r.row0, r.gy, r.gz, pacc, pm, pl);
        else
            sk_merge(pacc, pm, pl, gate, att, r.n_chunk, r.pos0, r.row0, r.gx);
    }
}

static int g_fails = 0;

static void check(const char* what, const void* a, const void* b, size_t bytes) {
    const float* x = (const float*) a;
    const float* y = (const float*) b;
    const size_t n = bytes / 4;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(x + i, y + i, 4) != 0) {
            std::printf("  %-34s FAIL at %zu of %zu (%.9g vs %.9g)\n", what, i, n, x[i], y[i]);
            ++g_fails;
            return;
        }
    }
    std::printf("  %-34s OK\n", what);
}

struct Data {
    std::vector<float> q, kc, vc, gate, att, pacc, pm, pl, att_ref;
    int ctx, nt;
    size_t nq, nkv, npacc, npmv;
    Data(int ctx_, int nt_) : ctx(ctx_), nt(nt_) {
        nq = (size_t) nt * H * SK_HD;
        nkv = (size_t) HKV * ctx * SK_HD;
        const int n_chunk_max = (ctx + SK_CELLS - 1) / SK_CELLS;
        npacc = (size_t) SK_ROWS_MAX * n_chunk_max * SK_CELLS;
        npmv = (size_t) SK_ROWS_MAX * n_chunk_max;
        q.resize(nq); gate.resize(nq); att.resize(nq); att_ref.resize(nq);
        kc.resize(nkv); vc.resize(nkv);
        pacc.resize(npacc); pm.resize(npmv); pl.resize(npmv);
        std::mt19937 rng(20260717);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t i = 0; i < nq; ++i) { q[i] = nd(rng); gate[i] = nd(rng); }
        for (size_t i = 0; i < nkv; ++i) { kc[i] = nd(rng); vc[i] = nd(rng); }
    }
    // NaN everywhere the kernels may or may not write: a stale-slot read or an out-of-place write
    // propagates (or differs bit-wise) and the memcmp catches it; untouched regions stay equal.
    void poison() {
        const float nan = std::nanf("");
        std::fill(att.begin(), att.end(), nan);
        std::fill(pacc.begin(), pacc.end(), nan);
        std::fill(pm.begin(), pm.end(), nan);
        std::fill(pl.begin(), pl.end(), nan);
    }
};

static const float SCALE = 1.0f / std::sqrt((float) SK_HD);

static void run_case(const char* tag, int pos0, int nt, int ctx, bool sk_force, bool gqa,
                     const int* bs, int n_bs) {
    Data d(ctx, nt);
    const std::vector<Rec> ref = ref_seq(nt, pos0, sk_force, gqa);
    // the released form, simulated once (poisoned scratch: stale slots must never be read)
    d.poison();
    run_seq(ref, d.q.data(), d.kc.data(), d.vc.data(), ctx, SCALE, d.gate.data(), d.att.data(),
            d.pacc.data(), d.pm.data(), d.pl.data());
    d.att_ref = d.att;

    char what[96];
    // the B = 1 arm: the new loop must degenerate to the released dispatch records, field for field
    const std::vector<Rec> cand1 = cand_seq(nt, pos0, sk_force, gqa, 1);
    bool rec_ok = cand1.size() == ref.size();
    for (size_t i = 0; i < cand1.size() && rec_ok; ++i) rec_ok = rec_equal(cand1[i], ref[i]);
    std::snprintf(what, sizeof what, "%s pos0=%d nt=%d B=1 records%s", tag, pos0, nt,
                  gqa ? " folded" : "");
    if (rec_ok) std::printf("  %-34s OK\n", what);
    else {
        std::printf("  %-34s FAIL (record mismatch)\n", what);
        ++g_fails;
    }

    // the B > 1 arms: same att bytes, bit for bit
    for (int bi = 0; bi < n_bs; ++bi) {
        const int B = bs[bi];
        const std::vector<Rec> cand = cand_seq(nt, pos0, sk_force, gqa, B);
        d.poison();
        run_seq(cand, d.q.data(), d.kc.data(), d.vc.data(), ctx, SCALE, d.gate.data(), d.att.data(),
                d.pacc.data(), d.pm.data(), d.pl.data());
        std::snprintf(what, sizeof what, "%s pos0=%d nt=%d B=%d att%s", tag, pos0, nt, B,
                      gqa ? " folded" : "");
        check(what, d.att_ref.data(), d.att.data(), d.nq * 4);
    }
}

int main() {
    std::printf("sk_rows_parity_sim: H=%d HKV=%d HG=%d SK_CELLS=%d (att bytes compared bit for bit;\n"
                " k_attn rows compare as dispatch records; scratch is NaN-poisoned per run)\n", H, HKV, HG,
                SK_CELLS);
    if (HG < 1 || H % HKV != 0) { std::printf("bad geometry\n"); return 2; }

    // the small/chunk-boundary matrix: both SK forces, both part kernels, every B
    const int small_ctx = 1024;
    const int bs_all[3] = {2, 3, 16};
    const int bs_cap[2] = {2, 16};   // the deep-context shapes: trim the B set (the folded ones cost HG x)
    struct S { int pos0, nt, ctx; bool force; const int* bs; int n_bs; };
    const std::vector<S> shapes = {
        {0, 1, small_ctx, 1, bs_all, 3},      // the decode shape: one row, one block either way
        {0, 2, small_ctx, 1, bs_all, 3},
        {0, 16, small_ctx, 1, bs_all, 3},     // exactly one full block at B=16
        {1, 15, small_ctx, 1, bs_all, 3},     // a partial tail block
        {1, 17, small_ctx, 1, bs_all, 3},     // one full block + a tail of 1
        {255, 17, small_ctx, 1, bs_all, 3},   // the 256-cell boundary falls mid-chunk, per row
        {256, 31, small_ctx, 1, bs_all, 3},
        {0, 512, small_ctx, 1, bs_all, 3},    // a full 512-token chunk, forced SK
        {257, 512, small_ctx, 1, bs_all, 3},  // an odd pos0: every row's chunk count can differ
        {0, 512, small_ctx, 0, bs_all, 3},    // unforced below the cap: all k_attn, records only
        {8190, 200, 8704, 0, bs_cap, 2},      // the straddle: k_attn rows then SK blocks (+tail)
        {8191, 17, 8704, 0, bs_cap, 2},       // the cap cell itself (8192) is still k_attn
        {8192, 17, 8704, 0, bs_cap, 2},       // all rows past the cap: pure SK blocks
        {8193, 2, 8704, 0, bs_cap, 2},
        {8190, 200, 8704, 1, bs_cap, 2},      // forced SK at depth: every row SK, 13 blocks at B=16
        {8192, 512, 8704, 1, bs_cap, 2},      // the deep chunk: 32 blocks at B=16
    };
    for (const S& sh : shapes) {
        for (int variant = 0; variant < 2; ++variant) {
            run_case("sk", sh.pos0, sh.nt, sh.ctx, sh.force != 0, variant == 1, sh.bs, sh.n_bs);
        }
    }

    if (g_fails == 0) {
        std::printf("ALL BIT-IDENTICAL (16 shapes x 2 part kernels x the B set, records + att)\n");
        return 0;
    }
    std::printf("FAILED: %d check(s)\n", g_fails);
    return 1;
}
