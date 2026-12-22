// engine/src/cascade3/metal/c3_metal_bridge.hpp - the C++ face of Cascade-3's Metal kernels.
//
// Plain C++ (no Objective-C in this header): c3_metal_bridge.mm is the only Objective-C++
// file, and c3_main.cpp and the parity test include this as ordinary C++.  The bridge is a
// thin wrapper over four Metal objects:
//   MTLDevice        the system default device;
//   MTLLibrary       c3_metal.metal, compiled at run time with safe math by default (the
//                    Command Line Tools ship no offline compiler, so the build embeds the
//                    source in the binary).  STRATA_C3_METAL_KERNELS=<file.metal> compiles a
//                    source file instead, and STRATA_C3_METAL_LIB=<file.metallib> loads a
//                    library the offline compiler built (metal/CMakeLists.txt builds one
//                    when Xcode's Metal toolchain is installed);
//   MTLCommandQueue  one queue; run() encodes a list of dispatches into one serial encoder
//                    of one command buffer, commits and waits;
//   MTLBuffer        shared storage only - Apple Silicon's unified memory, so a buffer's
//                    `ptr` is the same bytes the kernels read (alloc), and wrap() hands the
//                    GPU page-aligned host memory without a copy (an mmap'd .c3q pack).
//
// The dispatch builders at the end of this file are the kernels' calling contract: which
// buffer goes to which slot, the threadgroup shape each kernel was written for, and the
// parameter structs, which mirror the MSL structs field for field.
//
// Scope: the kernels and their parity test.  The whole-trunk decode engine (the dense BF16
// trunk GEMVs, the embedding and lm_head, the expert cache) is not here yet.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace strata::cascade3::metal {

inline constexpr int kC3MetalLanes = 32;           // threads of one simdgroup the kernels assume
inline constexpr int kC3MetalMaxTgThreads = 1024;  // the norm kernels' partial-sum table holds 32 simdgroups
inline constexpr int kC3MetalMaxArgs = 8;

// ---- the handles ----

struct C3MetalBuffer {
    void* handle = nullptr;  // id<MTLBuffer>, retained by the context that made it
    void* ptr = nullptr;     // the CPU address of the same bytes (shared storage)
    size_t bytes = 0;
    template <class T> T* as() const { return static_cast<T*>(ptr); }
    explicit operator bool() const { return handle != nullptr; }
};

struct C3MetalKernel {
    void* handle = nullptr;  // id<MTLComputePipelineState>, retained by the context
    int max_threads = 0;     // maxTotalThreadsPerThreadgroup
    int simd_width = 0;      // threadExecutionWidth
    int arg_min = 0;         // the highest [[buffer(N)]] index + 1 (from the pipeline's reflection)
    std::string name;
};

// One argument of a dispatch: a buffer (+ a byte offset), or up to 64 inline bytes (a
// parameter struct).
struct C3MetalArg {
    const C3MetalBuffer* buf = nullptr;
    size_t off = 0;
    uint8_t val_len = 0;
    uint8_t val[64] = {};

    C3MetalArg() = default;
    C3MetalArg(const C3MetalBuffer& b, size_t byte_offset = 0) : buf(&b), off(byte_offset) {}  // implicit on purpose
    template <class T> static C3MetalArg V(const T& v) {
        static_assert(sizeof(T) <= sizeof(val), "an inline argument holds at most 64 bytes");
        C3MetalArg a;
        a.val_len = static_cast<uint8_t>(sizeof(T));
        std::memcpy(a.val, &v, sizeof(T));
        return a;
    }
};

struct C3MetalDispatch {
    const C3MetalKernel* kernel = nullptr;
    C3MetalArg args[kC3MetalMaxArgs];
    int n_args = 0;
    uint32_t grid[3] = {1, 1, 1};  // threadgroups
    uint32_t tg[3] = {32, 1, 1};   // threads per threadgroup

    C3MetalDispatch& arg(const C3MetalArg& a) {
        if (n_args < kC3MetalMaxArgs) args[n_args] = a;
        ++n_args;  // an overflow is caught by run(), which refuses n_args > kC3MetalMaxArgs
        return *this;
    }
};

// ---- the context ----

class C3MetalContext {
public:
    C3MetalContext();
    ~C3MetalContext();
    C3MetalContext(const C3MetalContext&) = delete;
    C3MetalContext& operator=(const C3MetalContext&) = delete;

    // Takes the system default Metal device and makes the command queue.  False (err set)
    // when the machine has no Metal device - a caller treats that as "skip", not "fail".
    bool init(std::string& err);
    std::string device_name() const;

    // Compiles MSL into the context's library (safe math).  A second call replaces the
    // library; kernels made from the old one stay valid.
    bool compile_source(const std::string& msl, std::string& err);
    // Loads a .metallib the offline compiler built (xcrun metal + metallib).
    bool load_metallib(const std::string& path, std::string& err);
    // The Cascade-3 kernel library: the source file STRATA_C3_METAL_KERNELS names when it is
    // set, else the .metallib STRATA_C3_METAL_LIB names when it is set, else the source the
    // build embedded.
    bool compile_default(std::string& err);
    // Where the current library came from, for a log line ("embedded source, compiled at run
    // time", "metallib <path>", ...).  Empty before a library is loaded.
    std::string library_origin() const;

    // A compute pipeline for the named kernel function of the compiled library.
    bool kernel(const std::string& fn, C3MetalKernel& out, std::string& err);

    // Shared-storage buffer, zeroed.  An empty handle when the allocation fails.
    C3MetalBuffer alloc(size_t bytes);
    // No-copy buffer over caller-owned memory: `page_aligned` must sit on a page boundary
    // and `bytes` must be a multiple of the page size (page_size()); the memory must outlive
    // the buffer.  An empty handle when Metal refuses.
    C3MetalBuffer wrap(void* page_aligned, size_t bytes);
    void release(C3MetalBuffer& b);
    static size_t page_size();

    // Encodes ds[0..n) in order into one serial compute encoder of one command buffer,
    // commits and waits.  False (err set) on a malformed dispatch - too few arguments for
    // the kernel, a threadgroup larger than the pipeline allows (Metal would silently not run
    // it), an offset past the buffer - or a command-buffer error.  gpu_seconds, when given,
    // receives GPUEndTime - GPUStartTime.
    bool run(const C3MetalDispatch* ds, size_t n, std::string& err, double* gpu_seconds = nullptr);
    bool run(const C3MetalDispatch& d, std::string& err) { return run(&d, 1, err); }

private:
    struct Impl;
    Impl* impl_;
};

// ---- the kernel set ----

struct C3MetalKernels {
    C3MetalKernel rmsnorm;
    C3MetalKernel rmsnorm_add;
    C3MetalKernel q4g32_gemv;
    C3MetalKernel dense_gemv;
    C3MetalKernel dense_gemm;
    C3MetalKernel q4g32_gemm;
    C3MetalKernel mamba2_conv1d_decode;
    C3MetalKernel mamba2_dt_decay;
    C3MetalKernel mamba2_ssm_decode;
    C3MetalKernel mamba2_gated_norm;
    C3MetalKernel attn_decode;
    C3MetalKernel attn_decode_chunk;
    C3MetalKernel attn_decode_seg;
    C3MetalKernel attn_decode_merge;
    C3MetalKernel attn_kv_append;
    C3MetalKernel moe_combine;
    C3MetalKernel argmax_stage1;
    C3MetalKernel argmax_stage2;
};

// Builds every pipeline from the context's compiled library and checks the shape the
// kernels were written for: a simdgroup of 32 threads, and room for a 32-thread threadgroup
// (256 for the norm kernels' default).  False (err names the kernel) otherwise.
bool c3_metal_load_kernels(C3MetalContext& ctx, C3MetalKernels& k, std::string& err);

// ---- the parameter structs (mirrors of c3_metal.metal's, field for field) ----

struct C3MetalNormParams {
    uint32_t n;
    float eps;
    uint32_t tg_threads;
    uint32_t pad;
};
struct C3MetalGemvParams {
    uint32_t rows;
    uint32_t groups;
    uint32_t flags;
    uint32_t pad;
};
struct C3MetalGemmParams {
    uint32_t rows;
    uint32_t cols;
    uint32_t dtype;
    uint32_t flags;
    uint32_t n;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t pad;
};
inline constexpr uint32_t kC3MetalGemmRows = 4;         // C3_GEMM_R: the rows of one simdgroup's tile
inline constexpr uint32_t kC3MetalGemmTokens = 4;       // C3_GEMM_B: its (x row, y row) pairs, dense
inline constexpr uint32_t kC3MetalQ4GemmTokens = 8;     // C3_QGEMM_B: the same, Q4G32

struct C3MetalDenseParams {
    uint32_t rows;
    uint32_t cols;
    uint32_t dtype;
    uint32_t flags;
};
struct C3MetalCountParams {
    uint32_t n;
    uint32_t pad[3];
};
struct C3MetalSsmParams {
    uint32_t head_dim;
    uint32_t heads_per_group;
    uint32_t b_off;
    uint32_t c_off;
};
struct C3MetalGatedNormParams {
    uint32_t n;
    uint32_t group;
    float eps;
    uint32_t tg_threads;
};
struct C3MetalAttnParams {
    uint32_t n_cached;
    uint32_t k_base;
    uint32_t v_base;
    uint32_t kv_stride;
    uint32_t q_per_kv;
    uint32_t dtype;
    float scale;
    uint32_t pad;
};
struct C3MetalKvAppendParams {
    uint32_t k_base;
    uint32_t v_base;
    uint32_t kv_stride;
    uint32_t token;
    uint32_t n_kv_heads;
    uint32_t dtype;
    uint32_t pad[2];
};
struct C3MetalCombineParams {
    uint32_t hidden;
    uint32_t top_k;
    uint32_t pad[2];
};
struct C3MetalArgmaxParams {
    uint32_t n;
    uint32_t chunk;
    uint32_t pad[2];
};
static_assert(sizeof(C3MetalNormParams) == 16 && sizeof(C3MetalGemvParams) == 16);
static_assert(sizeof(C3MetalCountParams) == 16 && sizeof(C3MetalSsmParams) == 16);
static_assert(sizeof(C3MetalGatedNormParams) == 16 && sizeof(C3MetalAttnParams) == 32);
static_assert(sizeof(C3MetalKvAppendParams) == 32 && sizeof(C3MetalCombineParams) == 16);
static_assert(sizeof(C3MetalArgmaxParams) == 16);

inline constexpr uint32_t kC3MetalGemvSquRelu = 1u;  // C3MetalGemvParams::flags bit 0
inline constexpr uint32_t kC3MetalDenseF32 = 0u;     // C3MetalDenseParams::dtype
inline constexpr uint32_t kC3MetalDenseBF16 = 1u;
inline constexpr uint32_t kC3MetalKvF32 = 0u;        // C3KVDType::F32
inline constexpr uint32_t kC3MetalKvBF16 = 1u;       // C3KVDType::BF16
inline constexpr int kC3MetalArgmaxChunk = 1024;     // logits per stage-1 threadgroup

// ---- the dispatch builders (the kernels' calling contract) ----
//
// Every buffer argument is a C3MetalArg, so a caller passes either a buffer or
// {buffer, byte offset} (one expert inside a pack, one layer's rows inside a state buffer).
// tg_threads of the norm kernels must be a multiple of 32, at most 1024.

inline uint32_t c3_metal_ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

// out[n] = w * (x * rsqrt(mean(x^2) + eps));  out may not be x.
inline C3MetalDispatch c3_metal_rmsnorm(const C3MetalKernels& k, C3MetalArg x, C3MetalArg w, C3MetalArg out,
                                        int n, float eps, int tg_threads = 256) {
    C3MetalDispatch d;
    d.kernel = &k.rmsnorm;
    const C3MetalNormParams p{static_cast<uint32_t>(n), eps, static_cast<uint32_t>(tg_threads), 0};
    d.arg(x).arg(w).arg(out).arg(C3MetalArg::V(p));
    d.tg[0] = static_cast<uint32_t>(tg_threads);
    return d;
}

// h[n] += delta (in place), then out[n] = w * (h * rsqrt(mean(h^2) + eps)).
inline C3MetalDispatch c3_metal_rmsnorm_add(const C3MetalKernels& k, C3MetalArg h, C3MetalArg delta,
                                            C3MetalArg w, C3MetalArg out, int n, float eps,
                                            int tg_threads = 256) {
    C3MetalDispatch d;
    d.kernel = &k.rmsnorm_add;
    const C3MetalNormParams p{static_cast<uint32_t>(n), eps, static_cast<uint32_t>(tg_threads), 0};
    d.arg(h).arg(delta).arg(w).arg(out).arg(C3MetalArg::V(p));
    d.tg[0] = static_cast<uint32_t>(tg_threads);
    return d;
}

// y[rows] = W x, W packed Q4G32 rows of `cols` weights (cols a multiple of 32), x[cols].
// squ_relu fuses y = v > 0 ? v * v : 0 (an expert's up projection).
inline C3MetalDispatch c3_metal_q4g32_gemv(const C3MetalKernels& k, C3MetalArg packed, C3MetalArg x,
                                           C3MetalArg y, int rows, int cols, bool squ_relu) {
    C3MetalDispatch d;
    d.kernel = &k.q4g32_gemv;
    const C3MetalGemvParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols / 32),
                              squ_relu ? kC3MetalGemvSquRelu : 0u, 0};
    d.arg(packed).arg(x).arg(y).arg(C3MetalArg::V(p));
    d.grid[0] = static_cast<uint32_t>(rows);
    return d;
}

// y[rows] = W x, W a dense row-major FP32 or BF16 matrix (cols a multiple of 4; the matrix's
// first byte 4-byte aligned in its buffer), x[cols].  rows * cols must fit in 32 bits.
inline C3MetalDispatch c3_metal_dense_gemv(const C3MetalKernels& k, C3MetalArg w, C3MetalArg x, C3MetalArg y,
                                           int rows, int cols, uint32_t dtype, bool squ_relu) {
    C3MetalDispatch d;
    d.kernel = &k.dense_gemv;
    const C3MetalDenseParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), dtype,
                               squ_relu ? kC3MetalGemvSquRelu : 0u};
    d.arg(w).arg(x).arg(y).arg(C3MetalArg::V(p));
    d.grid[0] = static_cast<uint32_t>(rows);
    return d;
}

// The chunked GEMMs: y[iy_j] = W x[ix_j] for j < n, rows x_stride / y_stride floats apart;
// idx is a buffer of n uint32 pairs (ix_j, iy_j).  Per pair the result is the GEMV's, bitwise.
// x binds at a 16-byte-aligned offset and x_stride is a multiple of 4 (the dense kernel reads it as float4s).
inline C3MetalDispatch c3_metal_dense_gemm(const C3MetalKernels& k, C3MetalArg w, C3MetalArg x, C3MetalArg y,
                                           C3MetalArg idx, int n, int rows, int cols, uint32_t dtype,
                                           int x_stride, int y_stride, bool squ_relu) {
    C3MetalDispatch d;
    d.kernel = &k.dense_gemm;
    const C3MetalGemmParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), dtype,
                              squ_relu ? kC3MetalGemvSquRelu : 0u, static_cast<uint32_t>(n),
                              static_cast<uint32_t>(x_stride), static_cast<uint32_t>(y_stride), 0};
    d.arg(w).arg(x).arg(y).arg(idx).arg(C3MetalArg::V(p));
    d.grid[0] = c3_metal_ceil_div(static_cast<uint32_t>(rows), kC3MetalGemmRows);
    d.grid[1] = c3_metal_ceil_div(static_cast<uint32_t>(n), kC3MetalGemmTokens);
    return d;
}

inline C3MetalDispatch c3_metal_q4g32_gemm(const C3MetalKernels& k, C3MetalArg packed, C3MetalArg x, C3MetalArg y,
                                           C3MetalArg idx, int n, int rows, int cols, int x_stride, int y_stride,
                                           bool squ_relu) {
    C3MetalDispatch d;
    d.kernel = &k.q4g32_gemm;
    const C3MetalGemmParams p{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), 0u,
                              squ_relu ? kC3MetalGemvSquRelu : 0u, static_cast<uint32_t>(n),
                              static_cast<uint32_t>(x_stride), static_cast<uint32_t>(y_stride), 0};
    d.arg(packed).arg(x).arg(y).arg(idx).arg(C3MetalArg::V(p));
    d.grid[0] = c3_metal_ceil_div(static_cast<uint32_t>(rows), kC3MetalGemmRows);
    d.grid[1] = c3_metal_ceil_div(static_cast<uint32_t>(n), kC3MetalQ4GemmTokens);
    return d;
}

// conv_w [n x 4], conv_b [n], state [n x 3] (updated in place), x_new [n] -> out [n].
inline C3MetalDispatch c3_metal_mamba2_conv1d_decode(const C3MetalKernels& k, C3MetalArg conv_w,
                                                     C3MetalArg conv_b, C3MetalArg state,
                                                     C3MetalArg x_new, C3MetalArg out, int n) {
    C3MetalDispatch d;
    d.kernel = &k.mamba2_conv1d_decode;
    const C3MetalCountParams p{static_cast<uint32_t>(n), {0, 0, 0}};
    d.arg(conv_w).arg(conv_b).arg(state).arg(x_new).arg(out).arg(C3MetalArg::V(p));
    d.grid[0] = c3_metal_ceil_div(static_cast<uint32_t>(n), 32u);
    return d;
}

// dt_raw, dt_bias, a_log [n_heads] -> dt_out, decay_out [n_heads].
inline C3MetalDispatch c3_metal_mamba2_dt_decay(const C3MetalKernels& k, C3MetalArg dt_raw,
                                                C3MetalArg dt_bias, C3MetalArg a_log, C3MetalArg dt_out,
                                                C3MetalArg decay_out, int n_heads) {
    C3MetalDispatch d;
    d.kernel = &k.mamba2_dt_decay;
    const C3MetalCountParams p{static_cast<uint32_t>(n_heads), {0, 0, 0}};
    d.arg(dt_raw).arg(dt_bias).arg(a_log).arg(dt_out).arg(decay_out).arg(C3MetalArg::V(p));
    d.grid[0] = c3_metal_ceil_div(static_cast<uint32_t>(n_heads), 32u);
    return d;
}

// xbc [d_inner + 2 * n_groups * 128] (x | B | C, post-conv post-SiLU), dt, decay, d_skip
// [n_heads], ssm [n_heads * head_dim * 128] (updated in place) -> y [n_heads * head_dim].
// d_state is fixed at 128 (32 lanes of float4).
inline C3MetalDispatch c3_metal_mamba2_ssm_decode(const C3MetalKernels& k, C3MetalArg xbc, C3MetalArg dt,
                                                  C3MetalArg decay, C3MetalArg d_skip, C3MetalArg ssm,
                                                  C3MetalArg y, int n_heads, int head_dim, int n_groups) {
    C3MetalDispatch d;
    d.kernel = &k.mamba2_ssm_decode;
    const uint32_t d_inner = static_cast<uint32_t>(n_heads) * static_cast<uint32_t>(head_dim);
    const C3MetalSsmParams p{static_cast<uint32_t>(head_dim), static_cast<uint32_t>(n_heads / n_groups),
                             d_inner, d_inner + static_cast<uint32_t>(n_groups) * 128u};
    d.arg(xbc).arg(dt).arg(decay).arg(d_skip).arg(ssm).arg(y).arg(C3MetalArg::V(p));
    d.grid[0] = d_inner;
    return d;
}

// z, y, norm_w [n] -> out [n] (out may be y's buffer); n a multiple of group.
inline C3MetalDispatch c3_metal_mamba2_gated_norm(const C3MetalKernels& k, C3MetalArg z, C3MetalArg y,
                                                  C3MetalArg norm_w, C3MetalArg out, int n, int group,
                                                  float eps, int tg_threads = 256) {
    C3MetalDispatch d;
    d.kernel = &k.mamba2_gated_norm;
    const C3MetalGatedNormParams p{static_cast<uint32_t>(n), static_cast<uint32_t>(group), eps,
                                   static_cast<uint32_t>(tg_threads)};
    d.arg(z).arg(y).arg(norm_w).arg(out).arg(C3MetalArg::V(p));
    d.grid[0] = static_cast<uint32_t>(n / group);
    d.tg[0] = static_cast<uint32_t>(tg_threads);
    return d;
}

// The KV planes of one (slot, layer), in cache elements (c3_attn_kv_plane_base's units).
struct C3MetalKvPlanes {
    uint32_t k_base = 0;     // plane_base(slot, layer, 0, 0)
    uint32_t v_base = 0;     // plane_base(slot, layer, 1, 0)
    uint32_t kv_stride = 0;  // capacity * 128
    uint32_t dtype = kC3MetalKvF32;
};

// q [n_heads x 128], the cache -> heads_out [n_heads x 128]; tokens [0, n_cached) are read.
// head_dim is fixed at 128 (32 lanes of float4).
inline C3MetalDispatch c3_metal_attn_decode(const C3MetalKernels& k, C3MetalArg q, C3MetalArg kv,
                                            C3MetalArg heads_out, const C3MetalKvPlanes& pl, int n_cached,
                                            int n_heads, int q_per_kv, float scale) {
    C3MetalDispatch d;
    d.kernel = &k.attn_decode;
    const C3MetalAttnParams p{static_cast<uint32_t>(n_cached), pl.k_base, pl.v_base, pl.kv_stride,
                              static_cast<uint32_t>(q_per_kv), pl.dtype, scale, 0};
    d.arg(q).arg(kv).arg(heads_out).arg(C3MetalArg::V(p));
    d.grid[0] = static_cast<uint32_t>(n_heads);
    return d;
}

// The chunk form: q and heads_out hold n_tokens rows of n_heads x 128; token j attends over
// n_cached_first + j cached tokens (every chunk token's K and V appended beforehand).
inline C3MetalDispatch c3_metal_attn_decode_chunk(const C3MetalKernels& k, C3MetalArg q, C3MetalArg kv,
                                                  C3MetalArg heads_out, const C3MetalKvPlanes& pl,
                                                  int n_cached_first, int n_tokens, int n_heads, int q_per_kv,
                                                  float scale) {
    C3MetalDispatch d;
    d.kernel = &k.attn_decode_chunk;
    const C3MetalAttnParams p{static_cast<uint32_t>(n_cached_first), pl.k_base, pl.v_base, pl.kv_stride,
                              static_cast<uint32_t>(q_per_kv), pl.dtype, scale, 0};
    const uint32_t c[4] = {static_cast<uint32_t>(n_heads) * 128u, 0, 0, 0};
    d.arg(q).arg(kv).arg(heads_out).arg(C3MetalArg::V(p));
    C3MetalArg ca;
    ca.val_len = sizeof c;
    std::memcpy(ca.val, c, sizeof c);
    d.arg(ca);
    d.grid[0] = static_cast<uint32_t>(n_heads);
    d.grid[1] = static_cast<uint32_t>(n_tokens);
    return d;
}

// The decode attention in segments of `seg` cached tokens (two dispatches, in this order).
// pacc holds n_heads x ceil(n_cached / seg) x 128 floats, pml n_heads x ceil(n_cached / seg) x 2.
inline void c3_metal_attn_decode_segmented(const C3MetalKernels& k, C3MetalArg q, C3MetalArg kv, C3MetalArg heads_out,
                                           C3MetalArg pacc, C3MetalArg pml, const C3MetalKvPlanes& pl, int n_cached,
                                           int seg, int n_heads, int q_per_kv, float scale, C3MetalDispatch out[2]) {
    const uint32_t n_segs = c3_metal_ceil_div(static_cast<uint32_t>(n_cached), static_cast<uint32_t>(seg));
    const C3MetalAttnParams p{static_cast<uint32_t>(n_cached), pl.k_base, pl.v_base, pl.kv_stride,
                              static_cast<uint32_t>(q_per_kv), pl.dtype, scale, 0};
    const uint32_t c[4] = {static_cast<uint32_t>(seg), n_segs, 0, 0};
    C3MetalArg ca;
    ca.val_len = sizeof c;
    std::memcpy(ca.val, c, sizeof c);
    out[0] = C3MetalDispatch();
    out[0].kernel = &k.attn_decode_seg;
    out[0].arg(q).arg(kv).arg(pacc).arg(pml).arg(C3MetalArg::V(p)).arg(ca);
    out[0].grid[0] = static_cast<uint32_t>(n_heads);
    out[0].grid[1] = n_segs;
    out[1] = C3MetalDispatch();
    out[1].kernel = &k.attn_decode_merge;
    out[1].arg(pacc).arg(pml).arg(heads_out).arg(ca);
    out[1].grid[0] = static_cast<uint32_t>(n_heads);
}

// k_new, v_new [n_kv_heads x 128] -> the cache planes at position `token`.
inline C3MetalDispatch c3_metal_attn_kv_append(const C3MetalKernels& k, C3MetalArg k_new, C3MetalArg v_new,
                                               C3MetalArg kv, const C3MetalKvPlanes& pl, int token,
                                               int n_kv_heads) {
    C3MetalDispatch d;
    d.kernel = &k.attn_kv_append;
    const C3MetalKvAppendParams p{pl.k_base, pl.v_base, pl.kv_stride, static_cast<uint32_t>(token),
                                  static_cast<uint32_t>(n_kv_heads), pl.dtype, {0, 0}};
    d.arg(k_new).arg(v_new).arg(kv).arg(C3MetalArg::V(p));
    d.grid[0] = c3_metal_ceil_div(2u * static_cast<uint32_t>(n_kv_heads) * 64u, 32u);
    return d;
}

// routed [top_k x hidden], weight [top_k], shared_out [hidden] -> out [hidden].
inline C3MetalDispatch c3_metal_moe_combine(const C3MetalKernels& k, C3MetalArg routed, C3MetalArg weight,
                                            C3MetalArg shared_out, C3MetalArg out, int hidden, int top_k) {
    C3MetalDispatch d;
    d.kernel = &k.moe_combine;
    const C3MetalCombineParams p{static_cast<uint32_t>(hidden), static_cast<uint32_t>(top_k), {0, 0}};
    d.arg(routed).arg(weight).arg(shared_out).arg(out).arg(C3MetalArg::V(p));
    d.grid[0] = c3_metal_ceil_div(static_cast<uint32_t>(hidden), 32u);
    return d;
}

// The stage-1 partial count for n logits: the size (in elements) part_val and part_idx need.
inline int c3_metal_argmax_parts(int n) {
    return static_cast<int>(c3_metal_ceil_div(static_cast<uint32_t>(n), kC3MetalArgmaxChunk));
}

// Greedy argmax over logits [n] in two dispatches (run them in this order, in one run()):
// out_idx[0] is the first index of the largest logit.  part_val (float) and part_idx
// (uint32) hold c3_metal_argmax_parts(n) elements each.
inline void c3_metal_argmax(const C3MetalKernels& k, C3MetalArg logits, C3MetalArg part_val,
                            C3MetalArg part_idx, C3MetalArg out_idx, int n, C3MetalDispatch out[2]) {
    const uint32_t parts = static_cast<uint32_t>(c3_metal_argmax_parts(n));
    C3MetalDispatch a;
    a.kernel = &k.argmax_stage1;
    const C3MetalArgmaxParams pa{static_cast<uint32_t>(n), kC3MetalArgmaxChunk, {0, 0}};
    a.arg(logits).arg(part_val).arg(part_idx).arg(C3MetalArg::V(pa));
    a.grid[0] = parts;
    C3MetalDispatch b;
    b.kernel = &k.argmax_stage2;
    const C3MetalArgmaxParams pb{parts, 0, {0, 0}};
    b.arg(part_val).arg(part_idx).arg(out_idx).arg(C3MetalArg::V(pb));
    out[0] = a;
    out[1] = b;
}

}  // namespace strata::cascade3::metal
