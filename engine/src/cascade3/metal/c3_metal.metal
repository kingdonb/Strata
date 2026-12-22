// engine/src/cascade3/metal/c3_metal.metal - Cascade-3's Apple Silicon kernels (Metal Shading Language).
//
// Written for this engine from the CPU references next door, which are the spec:
//   runtime/c3_forward.hpp      c3_rmsnorm, c3_argmax
//   quant/c3_q4g32.hpp          the Q4G32 row format and c3_q4g32_dot_row_fp32
//   mamba2/c3_mamba2_ref.hpp    conv1d, dt/decay, the SSM row step, the gated RMSNorm
//   attn/c3_attn_ref.hpp        the KV cache layout and c3_attn_attend_one (online softmax)
//   moe/c3_moe_ref.hpp          the squared ReLU and the routed + shared combination
// Each kernel keeps the reference's per-element math and differs only in the FP32 addition
// order of its reductions (a simdgroup sum instead of a serial sum), so parity with the CPU
// files is by tolerance, not bitwise.  c3_metal_parity_test.mm holds every kernel to its
// reference on synthetic weights.
//
// The source is compiled at run time (the Command Line Tools ship no offline compiler) with
// safe math: no reassociation, and the contractions the kernels want are written as fma.
//
// Shapes the kernels rely on (the host side, c3_metal_bridge.hpp, builds every dispatch and
// checks them):
//   - a simdgroup is 32 threads (threadExecutionWidth == 32, true of every Apple Silicon GPU;
//     the bridge refuses to load the kernels on a device where it is not);
//   - the "simdgroup per row" kernels (q4g32_gemv, ssm_decode, attn_decode, argmax) run with
//     threadgroups of exactly 32 threads, so one threadgroup is one simdgroup is one row;
//   - the norm kernels run one threadgroup of tg_threads (a multiple of 32, at most 1024)
//     per normalized group.
// The parameter structs below are mirrored field for field in c3_metal_bridge.hpp.

#include <metal_stdlib>
using namespace metal;

#define C3_LANES 32u
#define C3_MAX_SIMDGROUPS 32u
#define C3_NO_INDEX 0xFFFFFFFFu

// ---- scalar pieces (the mamba2 reference's, same branches) ----

static inline float c3_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + exp(-x));
    const float e = exp(x);
    return e / (1.0f + e);
}

static inline float c3_silu(float x) { return x * c3_sigmoid(x); }

// softplus with the threshold of 20 the reference uses.  The reference calls log1p(exp(x));
// MSL has no log1p, so this is the classic exact form: with u = 1 + e, log(u) * e / (u - 1)
// cancels the rounding of u, and u == 1 means log1p(e) is e to FP32 precision.
static inline float c3_softplus(float x) {
    if (x > 20.0f) return x;
    const float e = exp(x);
    const float u = 1.0f + e;
    if (u == 1.0f) return e;
    return log(u) * (e / (u - 1.0f));
}

// ---- RMSNorm ----

struct C3NormParams {
    uint n;           // elements
    float eps;        // inside the sqrt, added to the mean of the squares
    uint tg_threads;  // threads of the one threadgroup (a multiple of 32, <= 1024)
    uint pad;
};

// out = w * (x * rsqrt(mean(x^2) + eps)).  One threadgroup; each thread owns the elements
// tid, tid + tg_threads, ...
kernel void c3_rmsnorm(device const float* x [[buffer(0)]],
                       device const float* w [[buffer(1)]],
                       device float* out [[buffer(2)]],
                       constant C3NormParams& p [[buffer(3)]],
                       ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[C3_MAX_SIMDGROUPS];
    float ss = 0.0f;
    for (uint i = tid; i < p.n; i += p.tg_threads) {
        const float v = x[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = p.tg_threads / C3_LANES;
    float total = 0.0f;
    for (uint s = 0; s < nsg; ++s) total += part[s];
    const float inv = 1.0f / sqrt(total / float(p.n) + p.eps);
    for (uint i = tid; i < p.n; i += p.tg_threads) out[i] = w[i] * (x[i] * inv);
}

// The fused residual add + RMSNorm: h += delta (in place, the residual stream), then
// out = w * (h * rsqrt(mean(h^2) + eps)) - one pass over the stream instead of two kernels.
kernel void c3_rmsnorm_add(device float* h [[buffer(0)]],
                           device const float* delta [[buffer(1)]],
                           device const float* w [[buffer(2)]],
                           device float* out [[buffer(3)]],
                           constant C3NormParams& p [[buffer(4)]],
                           ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[C3_MAX_SIMDGROUPS];
    float ss = 0.0f;
    for (uint i = tid; i < p.n; i += p.tg_threads) {
        const float v = h[i] + delta[i];
        h[i] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = p.tg_threads / C3_LANES;
    float total = 0.0f;
    for (uint s = 0; s < nsg; ++s) total += part[s];
    const float inv = 1.0f / sqrt(total / float(p.n) + p.eps);
    for (uint i = tid; i < p.n; i += p.tg_threads) out[i] = w[i] * (h[i] * inv);
}

// ---- Q4G32 GEMV ----

struct C3GemvParams {
    uint rows;
    uint groups;  // cols / 32
    uint flags;   // bit 0: the fused squared ReLU (y = v > 0 ? v * v : 0)
    uint pad;
};

// y = W x over packed Q4G32 rows, read where they lie (18 bytes per 32 weights: the FP16
// scale, low byte first, then 16 bytes of two nibbles each, lo = the even column).  One
// simdgroup per row; lane c owns column c of every group, so the 32 lanes cover one group
// of 32 weights per step.  Per element: fma(q * scale, x, acc), q = (nibble ^ 8) - 8 and
// q * scale exact - the reference's math; the lanes' sums meet in one simd_sum.
kernel void c3_q4g32_gemv(device const uchar* w [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          constant C3GemvParams& p [[buffer(3)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x;
    device const uchar* g = w + ulong(row) * ulong(p.groups) * 18ul;
    const uint nib_at = 2u + (uint(lane) >> 1);
    const uint shift = (uint(lane) & 1u) * 4u;
    float acc = 0.0f;
    for (uint gi = 0; gi < p.groups; ++gi) {
        const ushort sbits = ushort(uint(g[0]) | (uint(g[1]) << 8));
        const float s = float(as_type<half>(sbits));
        const int q = int(((uint(g[nib_at]) >> shift) & 0xFu) ^ 8u) - 8;
        acc = fma(float(q) * s, x[gi * C3_LANES + uint(lane)], acc);
        g += 18;
    }
    float v = simd_sum(acc);
    if ((p.flags & 1u) != 0u) v = v > 0.0f ? v * v : 0.0f;
    if (lane == 0) y[row] = v;
}

// ---- dense GEMV (the trunk's projections as they are stored) ----

// One row-major element of a dense matrix bound as raw 32-bit words: dtype 0 is FP32 (one
// word per element), dtype 1 is BF16 (two elements per word, the lower one in the low half).
// e is a multiple of 4.
static inline float4 c3_dense_load4(device const uint* w, uint e, uint dtype) {
    if (dtype == 0u) return as_type<float4>(uint4(w[e], w[e + 1u], w[e + 2u], w[e + 3u]));
    const uint w0 = w[e >> 1];
    const uint w1 = w[(e >> 1) + 1u];
    return as_type<float4>(uint4(w0 << 16, w0 & 0xFFFF0000u, w1 << 16, w1 & 0xFFFF0000u));
}

struct C3DenseParams {
    uint rows;
    uint cols;   // a multiple of 4
    uint dtype;  // 0 FP32, 1 BF16
    uint flags;  // bit 0: the fused squared ReLU
};

// y = W x for a dense row-major FP32 or BF16 matrix (BF16 widens exactly; the accumulation
// is FP32).  One simdgroup per row: lane l owns the float4 at columns 4l, 4l + 128, ..., so
// the 32 lanes read 128 contiguous columns per step and their sums meet in one simd_sum.
kernel void c3_dense_gemv(device const uint* w [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          constant C3DenseParams& p [[buffer(3)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x;
    const uint base = row * p.cols;
    float acc = 0.0f;
    for (uint c = uint(lane) * 4u; c < p.cols; c += 128u) {
        const float4 w4 = c3_dense_load4(w, base + c, p.dtype);
        const float4 x4 = float4(x[c], x[c + 1u], x[c + 2u], x[c + 3u]);
        acc += dot(w4, x4);
    }
    float v = simd_sum(acc);
    if ((p.flags & 1u) != 0u) v = v > 0.0f ? v * v : 0.0f;
    if (lane == 0) y[row] = v;
}

// ---- the chunked GEMMs (the prefill: one pass over a matrix for a chunk of tokens) ----

struct C3GemmParams {
    uint rows;
    uint cols;      // a multiple of 4 (dense) or of 32 (Q4G32)
    uint dtype;     // dense only: 0 FP32, 1 BF16
    uint flags;     // bit 0: the fused squared ReLU
    uint n;         // the (x row, y row) pairs in idx
    uint x_stride;  // floats between two tokens' rows of x
    uint y_stride;  // floats between two tokens' rows of y
    uint pad;
};

// One simdgroup takes a tile: C3_GEMM_R rows x C3_GEMM_B (x row, y row) pairs.  The sizes are
// measured, not derived (Apple M2, 256 tokens): the dense kernel ran 10304x2688 BF16 at
// 0.080 ms/token with 4 x 4 against 0.099 (2 x 8), 0.25 (4 x 6) and 0.57 (8 x 4) - past 16
// scalar accumulators a thread the time jumps; the Q4G32 kernel ran 1856x2688 at 0.019
// ms/token with 8 pairs against 0.058 (10) and 0.075 (16).  One GEMV per token: 0.66 and 0.097.
#define C3_GEMM_R 4u
#define C3_GEMM_B 4u
#define C3_QGEMM_B 8u

// Y[iy_j] = W X[ix_j] for j < n, idx holding the n pairs (ix_j, iy_j): c3_dense_gemv for a
// list of tokens.  The grid is (ceil(rows / C3_GEMM_R), ceil(n / C3_GEMM_B)); a simdgroup
// loads R weight vectors and B input vectors per step and forms all R x B products from
// them, so the weights are read once per B tokens and a token's inputs once per R rows.
// Per (row, token) the sum is c3_dense_gemv's, term for term and in its order (lane l owns
// the float4 at columns 4l + 128k), so a result is the same bits whichever kernel ran it.
// A short last tile repeats its last row / pair and writes it once.
kernel void c3_dense_gemm(device const uint* w [[buffer(0)]],
                          device const packed_float4* x [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          device const uint* idx [[buffer(3)]],
                          constant C3GemmParams& p [[buffer(4)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = tg.x * C3_GEMM_R;
    const uint nr = min(C3_GEMM_R, p.rows - r0);
    const uint j0 = tg.y * C3_GEMM_B;
    const uint nb = min(C3_GEMM_B, p.n - j0);
    uint xo[C3_GEMM_B];
    uint wo[C3_GEMM_R];
    float acc[C3_GEMM_R * C3_GEMM_B];
    for (uint j = 0; j < C3_GEMM_B; ++j) xo[j] = (idx[2u * (j0 + min(j, nb - 1u))] * p.x_stride) >> 2;
    for (uint r = 0; r < C3_GEMM_R; ++r) wo[r] = (r0 + min(r, nr - 1u)) * p.cols;
    for (uint i = 0; i < C3_GEMM_R * C3_GEMM_B; ++i) acc[i] = 0.0f;
    for (uint c = uint(lane) * 4u; c < p.cols; c += 128u) {
        float4 w4[C3_GEMM_R];
        for (uint r = 0; r < C3_GEMM_R; ++r) w4[r] = c3_dense_load4(w, wo[r] + c, p.dtype);
        for (uint j = 0; j < C3_GEMM_B; ++j) {
            const float4 x4 = float4(x[xo[j] + (c >> 2)]);
            for (uint r = 0; r < C3_GEMM_R; ++r) acc[r * C3_GEMM_B + j] += dot(w4[r], x4);
        }
    }
    for (uint r = 0; r < nr; ++r) {
        for (uint j = 0; j < nb; ++j) {
            float v = simd_sum(acc[r * C3_GEMM_B + j]);
            if ((p.flags & 1u) != 0u) v = v > 0.0f ? v * v : 0.0f;
            if (lane == 0) y[idx[2u * (j0 + j) + 1u] * p.y_stride + r0 + r] = v;
        }
    }
}

// The same for packed Q4G32 rows: c3_q4g32_gemv's sum per (row, token), term for term (lane c
// owns column c of every group).  The grid is (ceil(rows / 4), ceil(n / C3_QGEMM_B)); the
// four rows of a tile ride one float4, so a step is 4 decoded weights, B inputs and B
// vector fmas.
kernel void c3_q4g32_gemm(device const uchar* w [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          device const uint* idx [[buffer(3)]],
                          constant C3GemmParams& p [[buffer(4)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = tg.x * 4u;
    const uint nr = min(4u, p.rows - r0);
    const uint j0 = tg.y * C3_QGEMM_B;
    const uint nb = min(C3_QGEMM_B, p.n - j0);
    uint xo[C3_QGEMM_B];
    float4 acc[C3_QGEMM_B];
    for (uint j = 0; j < C3_QGEMM_B; ++j) {
        xo[j] = idx[2u * (j0 + min(j, nb - 1u))] * p.x_stride + uint(lane);
        acc[j] = float4(0.0f);
    }
    const uint groups = p.cols / C3_LANES;
    const ulong row_bytes = ulong(groups) * 18ul;
    device const uchar* g0 = w + ulong(r0) * row_bytes;
    device const uchar* g1 = w + ulong(r0 + min(1u, nr - 1u)) * row_bytes;
    device const uchar* g2 = w + ulong(r0 + min(2u, nr - 1u)) * row_bytes;
    device const uchar* g3 = w + ulong(r0 + min(3u, nr - 1u)) * row_bytes;
    const uint nib_at = 2u + (uint(lane) >> 1);
    const uint shift = (uint(lane) & 1u) * 4u;
    for (uint gi = 0; gi < groups; ++gi) {
        const float4 s = float4(float(as_type<half>(ushort(uint(g0[0]) | (uint(g0[1]) << 8)))),
                                float(as_type<half>(ushort(uint(g1[0]) | (uint(g1[1]) << 8)))),
                                float(as_type<half>(ushort(uint(g2[0]) | (uint(g2[1]) << 8)))),
                                float(as_type<half>(ushort(uint(g3[0]) | (uint(g3[1]) << 8)))));
        const uint4 nib = (uint4(g0[nib_at], g1[nib_at], g2[nib_at], g3[nib_at]) >> shift) & 0xFu;
        const float4 ws = float4(int4(nib ^ 8u) - 8) * s;
        const uint c = gi * C3_LANES;
        for (uint j = 0; j < C3_QGEMM_B; ++j) acc[j] = fma(ws, float4(x[xo[j] + c]), acc[j]);
        g0 += 18;
        g1 += 18;
        g2 += 18;
        g3 += 18;
    }
    for (uint j = 0; j < nb; ++j) {
        float4 v = float4(simd_sum(acc[j].x), simd_sum(acc[j].y), simd_sum(acc[j].z), simd_sum(acc[j].w));
        if ((p.flags & 1u) != 0u) v = select(float4(0.0f), v * v, v > 0.0f);
        if (lane == 0) {
            device float* out = y + idx[2u * (j0 + j) + 1u] * p.y_stride + r0;
            for (uint r = 0; r < nr; ++r) out[r] = v[r];
        }
    }
}

// ---- Mamba-2 ----

struct C3CountParams {
    uint n;
    uint pad0;
    uint pad1;
    uint pad2;
};

// The causal conv1d step, one thread per channel: the state holds the last 3 raw inputs,
// oldest first; out = silu(bias + w . window) with the new input on tap 3, and the state
// shifts to keep the window for the next token.
kernel void c3_mamba2_conv1d_decode(device const float* conv_w [[buffer(0)]],
                                    device const float* conv_b [[buffer(1)]],
                                    device float* state [[buffer(2)]],
                                    device const float* x_new [[buffer(3)]],
                                    device float* out [[buffer(4)]],
                                    constant C3CountParams& p [[buffer(5)]],
                                    uint c [[thread_position_in_grid]]) {
    if (c >= p.n) return;
    device const float* cw = conv_w + c * 4u;
    device float* st = state + c * 3u;
    const float s0 = st[0], s1 = st[1], s2 = st[2];
    const float xn = x_new[c];
    float acc = conv_b[c] + cw[0] * s0;
    acc = acc + cw[1] * s1;
    acc = acc + cw[2] * s2;
    acc = acc + cw[3] * xn;
    st[0] = s1;
    st[1] = s2;
    st[2] = xn;
    out[c] = c3_silu(acc);
}

// dt = softplus(dt_raw + dt_bias), decay = exp(dt * (-exp(a_log))), one thread per head.
kernel void c3_mamba2_dt_decay(device const float* dt_raw [[buffer(0)]],
                               device const float* dt_bias [[buffer(1)]],
                               device const float* a_log [[buffer(2)]],
                               device float* dt_out [[buffer(3)]],
                               device float* decay_out [[buffer(4)]],
                               constant C3CountParams& p [[buffer(5)]],
                               uint h [[thread_position_in_grid]]) {
    if (h >= p.n) return;
    const float dt = c3_softplus(dt_raw[h] + dt_bias[h]);
    const float a = -exp(a_log[h]);
    dt_out[h] = dt;
    decay_out[h] = exp(dt * a);
}

struct C3SsmParams {
    uint head_dim;         // 64
    uint heads_per_group;  // n_heads / n_groups = 8
    uint b_off;            // B's first element inside xbc (d_inner)
    uint c_off;            // C's first element inside xbc (d_inner + n_groups * d_state)
};

// The SSM row step, one simdgroup per (head, dim) row.  d_state is 128 = 32 lanes x 4, so
// each lane sweeps one float4 of the row's state: h = decay * h + (dt * B) * x, written
// back in place, and y = sum(C * h) + D * x with the 32 lane dots meeting in one simd_sum.
// xbc is the post-conv post-SiLU vector (x | B | C); the row's B and C are its head's group.
kernel void c3_mamba2_ssm_decode(device const float* xbc [[buffer(0)]],
                                 device const float* dt [[buffer(1)]],
                                 device const float* decay [[buffer(2)]],
                                 device const float* d_skip [[buffer(3)]],
                                 device packed_float4* ssm [[buffer(4)]],
                                 device float* y [[buffer(5)]],
                                 constant C3SsmParams& p [[buffer(6)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x;
    const uint head = row / p.head_dim;
    const uint group = head / p.heads_per_group;
    const float xv = xbc[row];
    const uint s0 = group * 128u + uint(lane) * 4u;
    device const float* bp = xbc + p.b_off + s0;
    device const float* cp = xbc + p.c_off + s0;
    const float4 b4 = float4(bp[0], bp[1], bp[2], bp[3]);
    const float4 c4 = float4(cp[0], cp[1], cp[2], cp[3]);
    const uint at = row * C3_LANES + uint(lane);
    float4 hv = float4(ssm[at]);
    hv = decay[head] * hv + (dt[head] * b4) * xv;
    ssm[at] = hv;
    const float acc = simd_sum(dot(c4, hv));
    if (lane == 0) y[row] = acc + d_skip[head] * xv;
}

struct C3GatedNormParams {
    uint n;           // elements (d_inner)
    uint group;       // the norm's group size (512)
    float eps;
    uint tg_threads;  // threads of each threadgroup (a multiple of 32, <= 1024)
};

// The gated RMSNorm, one threadgroup per group of `group` elements: g = y * silu(z),
// out = g * (rsqrt(mean(g^2) + eps) * norm_w).  out may be y's buffer: a thread reads and
// writes only its own elements, and every read of the first pass is done before the barrier.
kernel void c3_mamba2_gated_norm(device const float* z [[buffer(0)]],
                                 device const float* y [[buffer(1)]],
                                 device const float* norm_w [[buffer(2)]],
                                 device float* out [[buffer(3)]],
                                 constant C3GatedNormParams& p [[buffer(4)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[C3_MAX_SIMDGROUPS];
    const uint g0 = tg.x * p.group;
    float ss = 0.0f;
    for (uint i = tid; i < p.group; i += p.tg_threads) {
        const float gv = y[g0 + i] * c3_silu(z[g0 + i]);
        ss = fma(gv, gv, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = p.tg_threads / C3_LANES;
    float total = 0.0f;
    for (uint s = 0; s < nsg; ++s) total += part[s];
    const float rstd = 1.0f / sqrt(total / float(p.group) + p.eps);
    for (uint i = tid; i < p.group; i += p.tg_threads) {
        const float gv = y[g0 + i] * c3_silu(z[g0 + i]);
        out[g0 + i] = gv * (rstd * norm_w[g0 + i]);
    }
}

// ---- attention (NoPE GQA, causal) ----

// The KV cache is bound as raw 32-bit words so one binding serves both element types:
// dtype 0 is FP32 (one word per element), dtype 1 is BF16 (two elements per word, the lower
// element in the low half).  Element indexes follow c3_attn_kv_plane_base:
// [slot][layer][K|V][kv_head][token][head_dim], head_dim = 128.

static inline float4 c3_kv_load4(device const uint* kv, uint e, uint dtype) {
    if (dtype == 0u) return as_type<float4>(uint4(kv[e], kv[e + 1u], kv[e + 2u], kv[e + 3u]));
    const uint w0 = kv[e >> 1];
    const uint w1 = kv[(e >> 1) + 1u];
    return as_type<float4>(uint4(w0 << 16, w0 & 0xFFFF0000u, w1 << 16, w1 & 0xFFFF0000u));
}

// FP32 -> BF16 bits, round to nearest even, NaN kept NaN (c3_f32_to_bf16_rne's math).
static inline uint c3_bf16_bits(float v) {
    const uint u = as_type<uint>(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return (u >> 16) | 0x0040u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

struct C3AttnParams {
    uint n_cached;   // the causal prefix: tokens [0, n_cached) are read, nothing past them
    uint k_base;     // element index of the (slot, layer, K, kv_head 0) plane
    uint v_base;     // element index of the (slot, layer, V, kv_head 0) plane
    uint kv_stride;  // elements between two kv_head planes (capacity * 128)
    uint q_per_kv;   // 16: Q head h reads KV head h / 16
    uint dtype;      // 0 FP32, 1 BF16
    float scale;     // 1 / sqrt(128)
    uint pad;
};

// One simdgroup per Q head; lane l holds elements [4l, 4l + 4) of the head's 128.  The
// online softmax of the reference: per cached token the score (q . K_t) * scale, the running
// max m, the running sum l, the rescaled V accumulator; then acc / l.  No position term.
static inline void c3_attn_one(device const float* q, device const uint* kv, device float* out,
                               constant C3AttnParams& p, uint head, uint n_cached, uint lane) {
    const uint kvh = head / p.q_per_kv;
    const uint kb = p.k_base + kvh * p.kv_stride + lane * 4u;
    const uint vb = p.v_base + kvh * p.kv_stride + lane * 4u;
    device const float* qp = q + head * 128u + lane * 4u;
    const float4 q4 = float4(qp[0], qp[1], qp[2], qp[3]);
    float m = 0.0f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint t = 0; t < n_cached; ++t) {
        const float s = simd_sum(dot(q4, c3_kv_load4(kv, kb + t * 128u, p.dtype))) * p.scale;
        // The reference starts m at -inf, which makes the first token's correction
        // exp(-inf) = 0; the first step is written out so no infinity enters the math.
        const float m_new = (t == 0u || s > m) ? s : m;
        const float corr = t == 0u ? 0.0f : exp(m - m_new);
        const float pr = exp(s - m_new);
        l = l * corr + pr;
        acc = acc * corr + pr * c3_kv_load4(kv, vb + t * 128u, p.dtype);
        m = m_new;
    }
    const float4 o = acc * (1.0f / l);
    device float* op = out + head * 128u + lane * 4u;
    op[0] = o.x;
    op[1] = o.y;
    op[2] = o.z;
    op[3] = o.w;
}

kernel void c3_attn_decode(device const float* q [[buffer(0)]],
                           device const uint* kv [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant C3AttnParams& p [[buffer(3)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    c3_attn_one(q, kv, out, p, tg.x, p.n_cached, uint(lane));
}

struct C3AttnChunkParams {
    uint row_floats;  // floats between two tokens' rows of q and of out (n_heads * 128)
    uint pad0;
    uint pad1;
    uint pad2;
};

// The chunked prefill's attention: the grid is (Q heads, tokens).  Token j of the chunk
// (its K and V already appended, like every chunk token's) attends over p.n_cached + j
// cached tokens - its own causal prefix, nothing past it - with c3_attn_decode's math, so
// its row is the same bits its own decode step gives.  Every token runs at once: a single
// token's attention keeps only 32 simdgroups busy.
kernel void c3_attn_decode_chunk(device const float* q [[buffer(0)]],
                                 device const uint* kv [[buffer(1)]],
                                 device float* out [[buffer(2)]],
                                 constant C3AttnParams& p [[buffer(3)]],
                                 constant C3AttnChunkParams& c [[buffer(4)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    c3_attn_one(q + tg.y * c.row_floats, kv, out + tg.y * c.row_floats, p, tg.x, p.n_cached + tg.y, uint(lane));
}

struct C3AttnSegParams {
    uint seg;     // cached tokens per segment
    uint n_segs;  // ceil(n_cached / seg)
    uint pad0;
    uint pad1;
};

// The decode attention over a long context, in two steps.  c3_attn_decode walks the whole
// cache on one simdgroup per Q head - 32 simdgroups busy, the time growing with the context.
// Here the grid is (Q heads, segments): a simdgroup runs the same online softmax over its
// own `seg` cached tokens and leaves the segment's running maximum m, sum l and V
// accumulator (both relative to m); c3_attn_decode_merge then folds the segments in order
// with the online softmax's own rescaling step.  The same mathematics in another summation
// order: equal to c3_attn_decode within rounding, not bit for bit.
kernel void c3_attn_decode_seg(device const float* q [[buffer(0)]],
                               device const uint* kv [[buffer(1)]],
                               device float* pacc [[buffer(2)]],
                               device float* pml [[buffer(3)]],
                               constant C3AttnParams& p [[buffer(4)]],
                               constant C3AttnSegParams& c [[buffer(5)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    const uint head = tg.x;
    const uint t0 = tg.y * c.seg;
    const uint t1 = min(t0 + c.seg, p.n_cached);
    const uint kvh = head / p.q_per_kv;
    const uint kb = p.k_base + kvh * p.kv_stride + uint(lane) * 4u;
    const uint vb = p.v_base + kvh * p.kv_stride + uint(lane) * 4u;
    device const float* qp = q + head * 128u + uint(lane) * 4u;
    const float4 q4 = float4(qp[0], qp[1], qp[2], qp[3]);
    float m = 0.0f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint t = t0; t < t1; ++t) {
        const float s = simd_sum(dot(q4, c3_kv_load4(kv, kb + t * 128u, p.dtype))) * p.scale;
        const float m_new = (t == t0 || s > m) ? s : m;
        const float corr = t == t0 ? 0.0f : exp(m - m_new);
        const float pr = exp(s - m_new);
        l = l * corr + pr;
        acc = acc * corr + pr * c3_kv_load4(kv, vb + t * 128u, p.dtype);
        m = m_new;
    }
    const uint part = head * c.n_segs + tg.y;
    device float* ap = pacc + part * 128u + uint(lane) * 4u;
    ap[0] = acc.x;
    ap[1] = acc.y;
    ap[2] = acc.z;
    ap[3] = acc.w;
    if (lane == 0) {
        pml[part * 2u] = m;
        pml[part * 2u + 1u] = l;
    }
}

kernel void c3_attn_decode_merge(device const float* pacc [[buffer(0)]],
                                 device const float* pml [[buffer(1)]],
                                 device float* out [[buffer(2)]],
                                 constant C3AttnSegParams& c [[buffer(3)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint head = tg.x;
    const uint base = head * c.n_segs;
    device const float* ap = pacc + base * 128u + uint(lane) * 4u;
    float m = pml[base * 2u];
    float l = pml[base * 2u + 1u];
    float4 acc = float4(ap[0], ap[1], ap[2], ap[3]);
    for (uint sg = 1; sg < c.n_segs; ++sg) {
        ap += 128;
        const float ms = pml[(base + sg) * 2u];
        const float ls = pml[(base + sg) * 2u + 1u];
        const float m_new = max(m, ms);
        const float c0 = exp(m - m_new);
        const float c1 = exp(ms - m_new);
        l = l * c0 + ls * c1;
        acc = acc * c0 + float4(ap[0], ap[1], ap[2], ap[3]) * c1;
        m = m_new;
    }
    const float4 o = acc * (1.0f / l);
    device float* op = out + head * 128u + uint(lane) * 4u;
    op[0] = o.x;
    op[1] = o.y;
    op[2] = o.z;
    op[3] = o.w;
}

struct C3KvAppendParams {
    uint k_base;
    uint v_base;
    uint kv_stride;
    uint token;       // the cache position the token lands at
    uint n_kv_heads;  // 2
    uint dtype;       // 0 FP32, 1 BF16
    uint pad0;
    uint pad1;
};

// Appends one token's K and V ([n_kv_heads x 128] each) to the cache planes at `token`.
// A thread owns two neighbouring elements - one BF16 word, or two FP32 words - so no two
// threads write the same word.  Dispatch over 2 * n_kv_heads * 64 threads.
kernel void c3_attn_kv_append(device const float* k [[buffer(0)]],
                              device const float* v [[buffer(1)]],
                              device uint* kv [[buffer(2)]],
                              constant C3KvAppendParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    const uint per = p.n_kv_heads * 64u;  // pairs per K (or V)
    if (gid >= 2u * per) return;
    const uint which = gid / per;         // 0 K, 1 V
    const uint pair = gid - which * per;
    const uint kvh = pair / 64u;
    const uint d = (pair - kvh * 64u) * 2u;
    device const float* src = which == 0u ? k : v;
    const float a = src[kvh * 128u + d];
    const float b = src[kvh * 128u + d + 1u];
    const uint e = (which == 0u ? p.k_base : p.v_base) + kvh * p.kv_stride + p.token * 128u + d;
    if (p.dtype == 0u) {
        kv[e] = as_type<uint>(a);
        kv[e + 1u] = as_type<uint>(b);
    } else {
        kv[e >> 1] = c3_bf16_bits(a) | (c3_bf16_bits(b) << 16);
    }
}

// ---- MoE combination ----

struct C3CombineParams {
    uint hidden;
    uint top_k;
    uint pad0;
    uint pad1;
};

// out = sum_k weight[k] * routed[k] + shared, accumulated in selection order with the shared
// expert added last (the reference's order).  routed is [top_k x hidden], one thread per
// hidden element.
kernel void c3_moe_combine(device const float* routed [[buffer(0)]],
                           device const float* weight [[buffer(1)]],
                           device const float* shared_out [[buffer(2)]],
                           device float* out [[buffer(3)]],
                           constant C3CombineParams& p [[buffer(4)]],
                           uint h [[thread_position_in_grid]]) {
    if (h >= p.hidden) return;
    float acc = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) acc += weight[k] * routed[k * p.hidden + h];
    out[h] = acc + shared_out[h];
}

// ---- greedy argmax (two stages) ----

struct C3ArgmaxParams {
    uint n;      // stage 1: the logits; stage 2: the partials
    uint chunk;  // stage 1: logits per threadgroup; stage 2: unused
    uint pad0;
    uint pad1;
};

// Stage 1, one simdgroup per chunk of `chunk` logits: each lane scans its strided elements
// in ascending order (strict >, so the lane keeps its first maximum), then the lanes agree
// on the largest value and, among the lanes that hold it, the lowest index.  The logits are
// expected to hold no NaN (the reference's argmax has no useful answer for one either).
kernel void c3_argmax_stage1(device const float* logits [[buffer(0)]],
                             device float* part_val [[buffer(1)]],
                             device uint* part_idx [[buffer(2)]],
                             constant C3ArgmaxParams& p [[buffer(3)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint base = tg.x * p.chunk;
    const uint end = min(p.n, base + p.chunk);
    float bv = -INFINITY;
    uint bi = C3_NO_INDEX;
    for (uint i = base + uint(lane); i < end; i += C3_LANES) {
        const float v = logits[i];
        if (bi == C3_NO_INDEX || v > bv) {
            bv = v;
            bi = i;
        }
    }
    const float mv = simd_max(bv);
    const uint mi = simd_min((bi != C3_NO_INDEX && bv == mv) ? bi : C3_NO_INDEX);
    if (lane == 0) {
        part_val[tg.x] = mv;
        part_idx[tg.x] = mi;
    }
}

// Stage 2, one simdgroup over the partials: the same reduction, ties to the lower token id,
// so the answer is the first index of the largest logit - c3_argmax's.
kernel void c3_argmax_stage2(device const float* part_val [[buffer(0)]],
                             device const uint* part_idx [[buffer(1)]],
                             device uint* out_idx [[buffer(2)]],
                             constant C3ArgmaxParams& p [[buffer(3)]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    float bv = -INFINITY;
    uint bi = C3_NO_INDEX;
    for (uint j = uint(lane); j < p.n; j += C3_LANES) {
        const float v = part_val[j];
        const uint idx = part_idx[j];
        if (idx == C3_NO_INDEX) continue;
        if (bi == C3_NO_INDEX || v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    const float mv = simd_max(bv);
    const uint mi = simd_min((bi != C3_NO_INDEX && bv == mv) ? bi : C3_NO_INDEX);
    if (lane == 0) out_idx[0] = mi;
}
