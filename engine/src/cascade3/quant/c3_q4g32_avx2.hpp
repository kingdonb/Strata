// engine/src/cascade3/quant/c3_q4g32_avx2.hpp - the AVX2+FMA+F16C fast path of the
// Cascade-3 Q4G32 CPU dot product, a row-tiled GEMV the CPU MoE pool (gpu/c3_cpu_moe_pool.hpp)
// runs over the missed routed experts while the GPU serves the hits and the shared expert.
// Header-only, std-only, zero third-party code, zero CUDA; compiles and passes its tests on
// x86_64, ARM64 (Apple Silicon) and any host, with no -mavx2 or /arch:AVX2 anywhere.
//
// Portable-binary-safety shape (the reason this file looks the way it does): the AVX2 body
// sits inside ONE function decorated with __attribute__((target("avx2,fma,f16c"))) on
// GCC/Clang x86_64, and the public entry dispatches on a function-local
// __builtin_cpu_supports("avx2")/("fma")/("f16c") check. A host without the features (older
// x86_64, ARM64, MSVC, any non-GNU/Clang compiler) never executes - or even compiles - the
// AVX2 body; it takes the scalar fallback, a per-row loop of the same c3_q4g32_dot_row_fp32()
// the CUDA GEMV is judged against. So a binary built for the baseline ISA can never hit an
// AVX2 instruction (zero SIGILL), and no build flag leaks into the rest of the engine.
//
// ---- the math (one group, 18 bytes: 2 FP16 scale bytes LE + 16 packed nibble bytes) ----
//
// The nibble unpack is branch-free and sign-extends through the XOR-bias trick: with v8 = 8
// broadcast, (nibble ^ 8) - 8 maps the stored 4-bit pattern to its signed value, lo = the
// even column, hi = the odd column; unpacklo/hi_epi8(lo, hi) then lays the 32 columns out in
// natural order (0..15 and 16..31). The scale decodes with one F16C instruction. The kernel
// keeps c3_q4g32.hpp's per-group contract - the group's 32-element partial dot times its
// FP16 scale - and differs from the scalar spec only in the FP32 addition order (a lane sum
// and a 4-step horizontal reduction per group instead of one serial chain), the same class
// of reorder the CUDA kernel already documents against the scalar file. Parity against
// c3_q4g32_dot_row_fp32() is the unit test's 1e-4 bound, not bitwise.
//
// The row tile is 4 rows: x[g*32 .. g*32+31] is loaded ONCE per group into four __m256
// registers and reused by all four rows' unpacks, and each row keeps its own scalar
// accumulator across groups (acc = fmaf(partial, scale, acc)), so a row's result depends
// only on its packed row and x - never on which tile or worker ran it. That per-row
// independence is what lets the pool's outputs be bitwise identical across thread counts.
// Tail rows (< 4) run through the same code with the missing lanes pointed at the tile's
// first row and their stores skipped. The optional fused squared-ReLU (apply_squ_relu:
// v > 0 ? v*v : 0) folds the Up projection's activation into the store, so the pool never
// makes a second pass over the moe_intermediate-sized scratch buffer.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define C3_Q4G32_AVX2_X86_GNUC 1
#endif

#include "c3_q4g32.hpp"

namespace strata::cascade3 {
namespace quant {

// The AVX2 target attribute, defined once; every function holding AVX2/FMA/F16C intrinsics
// carries it, so no helper ever gets inlined into baseline-ISA code.
#if C3_Q4G32_AVX2_X86_GNUC
#define C3_Q4G32_AVX2_FN __attribute__((target("avx2,fma,f16c")))
#else
#define C3_Q4G32_AVX2_FN
#endif

// The runtime feature check, evaluated once. False (and a compile-time false on any
// non-GNU/Clang x86_64) sends every call down the scalar fallback.
inline bool c3_q4g32_cpu_has_avx2() {
#if C3_Q4G32_AVX2_X86_GNUC
    static const bool has = __builtin_cpu_supports("avx2") &&
                            __builtin_cpu_supports("fma") &&
                            __builtin_cpu_supports("f16c");
    return has;
#else
    return false;
#endif
}

// The fused store value: the raw dot, or the squared ReLU (v > 0 ? v*v : 0) the Up
// projection's activation wants.
inline float c3_q4g32_squ_relu_or(float v, bool apply_squ_relu) {
    if (!apply_squ_relu) return v;
    return v > 0.0f ? v * v : 0.0f;
}

// The scalar fallback and the AVX2 kernel share this shape: `n_rows` back-to-back Q4G32
// rows of `cols` weights starting at `packed` (stride c3_q4g32_row_bytes(cols)), dotted
// against `x` (cols floats), results into out[0..n_rows). apply_squ_relu stores the fused
// squared ReLU (v > 0 ? v*v : 0) instead of the raw dot. A cols the format does not apply
// to, or a null packed/x, leaves out untouched; n_rows <= 0 does nothing.
inline void c3_q4g32_gemv_rows_scalar(const uint8_t* packed, const float* x, int cols,
                                      int n_rows, float* out, bool apply_squ_relu) {
    if (!c3_q4g32_cols_ok(cols) || packed == nullptr || x == nullptr || out == nullptr) return;
    if (n_rows <= 0) return;
    const size_t rb = c3_q4g32_row_bytes(cols);
    for (int r = 0; r < n_rows; ++r) {
        out[r] = c3_q4g32_squ_relu_or(
            c3_q4g32_dot_row_fp32(packed + static_cast<size_t>(r) * rb, x, cols),
            apply_squ_relu);
    }
}

#if C3_Q4G32_AVX2_X86_GNUC

// The AVX2 body. Never called directly (the dispatcher below is the public surface); a
// host without avx2/fma/f16c would fault here, which is why the dispatch gates it.
C3_Q4G32_AVX2_FN
inline void c3_q4g32_gemv_rows_avx2(const uint8_t* packed, const float* x, int cols,
                                    int n_rows, float* out, bool apply_squ_relu) {
    const int gmax = c3_q4g32_group_count(cols);
    const size_t rb = c3_q4g32_row_bytes(cols);
    const __m128i v0f = _mm_set1_epi8(static_cast<char>(0x0F));
    const __m128i v8 = _mm_set1_epi8(8);
    for (int r0 = 0; r0 < n_rows; r0 += 4) {
        const int tile = (n_rows - r0 < 4) ? (n_rows - r0) : 4;
        const uint8_t* row[4];
        for (int i = 0; i < 4; ++i) {
            // A missing tail lane reads the tile's first row again (never out of bounds)
            // and its accumulator is simply not stored.
            row[i] = packed + static_cast<size_t>(r0 + (i < tile ? i : 0)) * rb;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int g = 0; g < gmax; ++g) {
            // x[g*32 .. g*32+31] loaded once, shared by the tile's four rows.
            const float* xg = x + static_cast<size_t>(g) * kC3Q4GroupSize;
            const __m256 xf0 = _mm256_loadu_ps(xg);
            const __m256 xf1 = _mm256_loadu_ps(xg + 8);
            const __m256 xf2 = _mm256_loadu_ps(xg + 16);
            const __m256 xf3 = _mm256_loadu_ps(xg + 24);
            for (int i = 0; i < 4; ++i) {
                // This lane's own group: every row carries its own FP16 scale.
                const uint8_t* grp = row[i] + static_cast<size_t>(g) * kC3Q4GroupBytes;
                const uint32_t sb =
                    static_cast<uint32_t>(grp[0]) | (static_cast<uint32_t>(grp[1]) << 8);
                const float s = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                    static_cast<int>(sb))));  // one F16C decode
                const __m128i b =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp + 2));
                const __m128i lo =
                    _mm_sub_epi8(_mm_xor_si128(_mm_and_si128(b, v0f), v8), v8);
                const __m128i hi = _mm_sub_epi8(
                    _mm_xor_si128(_mm_and_si128(_mm_srli_epi16(b, 4), v0f), v8), v8);
                const __m128i q0_15 = _mm_unpacklo_epi8(lo, hi);   // columns 0..15
                const __m128i q16_31 = _mm_unpackhi_epi8(lo, hi);  // columns 16..31
                // 16 int8 lanes -> two 8-lane int32 vectors per half, then float.
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_15));
                const __m256 f1 = _mm256_cvtepi32_ps(
                    _mm256_cvtepi8_epi32(_mm_unpackhi_epi64(q0_15, q0_15)));
                const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16_31));
                const __m256 f3 = _mm256_cvtepi32_ps(
                    _mm256_cvtepi8_epi32(_mm_unpackhi_epi64(q16_31, q16_31)));
                __m256 p = _mm256_mul_ps(f0, xf0);
                p = _mm256_fmadd_ps(f1, xf1, p);
                p = _mm256_fmadd_ps(f2, xf2, p);
                p = _mm256_fmadd_ps(f3, xf3, p);
                // The group's 32-lane partial dot: a fixed 4-step horizontal reduction.
                const __m128 pl = _mm256_castps256_ps128(p);
                const __m128 ph = _mm256_extractf128_ps(p, 1);
                __m128 ps = _mm_add_ps(pl, ph);
                ps = _mm_add_ps(ps, _mm_movehl_ps(ps, ps));            // 0+2, 1+3
                ps = _mm_add_ss(ps, _mm_shuffle_ps(ps, ps, 1));        // (0+2)+(1+3)
                acc[i] = std::fmaf(_mm_cvtss_f32(ps), s, acc[i]);
            }
        }
        for (int i = 0; i < tile; ++i) {
            out[r0 + i] = c3_q4g32_squ_relu_or(acc[i], apply_squ_relu);
        }
    }
}

#endif  // C3_Q4G32_AVX2_X86_GNUC

// The public dispatch entry: AVX2 where the CPU has it, the scalar spec everywhere else.
// The argument validation lives here, ahead of the dispatch, so neither path ever sees a
// shape it cannot handle.
inline void c3_q4g32_gemv_rows_cpu(const uint8_t* packed, const float* x, int cols,
                                   int n_rows, float* out, bool apply_squ_relu) {
    if (!c3_q4g32_cols_ok(cols) || packed == nullptr || x == nullptr || out == nullptr ||
        n_rows <= 0)
        return;
    if (c3_q4g32_cpu_has_avx2()) {
#if C3_Q4G32_AVX2_X86_GNUC
        c3_q4g32_gemv_rows_avx2(packed, x, cols, n_rows, out, apply_squ_relu);
        return;
#endif
    }
    c3_q4g32_gemv_rows_scalar(packed, x, cols, n_rows, out, apply_squ_relu);
}

}  // namespace quant
}  // namespace strata::cascade3
