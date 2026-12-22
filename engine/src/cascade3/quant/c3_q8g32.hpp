// engine/src/cascade3/quant/c3_q8g32.hpp - Cascade-3's 8-bit group quantization (Q8G32) for
// the v2 pack's trunk projections and lm_head.  Header-only, std-only, CPU-checkable: zero
// third-party code, zero GPU, zero engine dependency.
//
// Byte arithmetic (arithmetic, not a measurement): the BF16 trunk + lm_head in the shipped v1
// pack is 118 tensors, 4,388,536,320 bytes (4.09 GiB, per plan/c3_memory_plan.hpp); the same
// weights at 8.50 bits per weight are 4,388,536,320 x 8.5 / 16 = 2,330,786,170 bytes (2.171
// GiB).  This file is the format and its CPU canon only; no speed or VRAM-fit number is
// claimed anywhere in it - those are the CUDA ticket's to measure.
//
// ---- the row format (little-endian throughout) ----
//
// A row of `cols` weights splits into cols/32 groups of 32 consecutive weights.  Every group
// is 34 bytes (8.50 bits per weight):
//   - 2 bytes: the group's FP16 scale, IEEE-754 binary16 bits, low byte first (reuses
//              c3_fp16_pack / c3_fp16_unpack from c3_q4g32.hpp);
//   - 32 bytes: 32 signed int8 weights q in [-127, +127] (symmetric).
//
// Per group: scale = max_abs / 127.0f (0 when every weight is 0), stored as FP16.  The
// quantizer computes q = clamp(roundf(w / scale), -127, +127); dequant gives q * scale.
// A reader that encounters int8 value -128 dequants it normally as -128 * scale.
//
// Container dtype tag (for .c3q packs, backward-compatible with the v1 'C3Q4' header):
//   dtype 0 = FP32, 1 = BF16, 2 = Q4G32, 3 = Q8G32 (this format).  The tag lives in
//   c3_q4g32.hpp's dtype enum beside the container.
#pragma once

#include "c3_q4g32.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define C3_Q8G32_HAS_X86_DISPATCH 1
#else
#define C3_Q8G32_HAS_X86_DISPATCH 0
#endif

namespace strata::cascade3 {
namespace quant {

// ---- format constants ----

inline constexpr int kC3Q8GroupSize = 32;             // matches Q4G32 and CUDA warp width
inline constexpr int kC3Q8QMax = 127;                 // symmetric signed INT8 range [-127, +127]
inline constexpr int kC3Q8GroupBytes = 34;            // 2 (FP16 scale, LE) + 32 (int8 weights)
inline constexpr float kC3Q8BitsPerWeight = 8.5f;     // 34 * 8 / 32

static_assert(kC3Q8GroupBytes == kC3Q4Q8GroupBytes,
              "the container's Q8G32 group bytes must match this header's");

inline bool c3_q8g32_cols_ok(int cols) { return cols > 0 && cols % kC3Q8GroupSize == 0; }

inline size_t c3_q8g32_row_bytes(int cols) {
    return c3_q8g32_cols_ok(cols)
               ? static_cast<size_t>(cols / kC3Q8GroupSize) * static_cast<size_t>(kC3Q8GroupBytes)
               : 0;
}

inline int c3_q8g32_group_count(int cols) { return cols / kC3Q8GroupSize; }

inline size_t c3_q8g32_tensor_bytes(int rows, int cols) {
    if (rows <= 0 || !c3_q8g32_cols_ok(cols)) return 0;
    return static_cast<size_t>(rows) * c3_q8g32_row_bytes(cols);
}

// ---- pack / dequant / dot (scalar CPU canon) ----

// Packs one FP32 row of `cols` weights into `out` (must hold c3_q8g32_row_bytes(cols) bytes).
// Non-finite weights are caller errors (reject upstream in c3_quantize).
inline void c3_q8g32_pack_row(const float* src, int cols, uint8_t* out) {
    const int n_groups = c3_q8g32_group_count(cols);
    for (int g = 0; g < n_groups; ++g) {
        const float* wg = src + g * kC3Q8GroupSize;
        uint8_t* dst = out + static_cast<size_t>(g) * kC3Q8GroupBytes;
        float max_abs = 0.0f;
        for (int i = 0; i < kC3Q8GroupSize; ++i) {
            const float a = std::fabs(wg[i]);
            if (a > max_abs) max_abs = a;
        }
        const uint16_t s_bits = c3_fp16_pack(max_abs / static_cast<float>(kC3Q8QMax));
        dst[0] = static_cast<uint8_t>(s_bits & 0xFFu);
        dst[1] = static_cast<uint8_t>((s_bits >> 8) & 0xFFu);
        const float scale = c3_fp16_unpack(s_bits);
        int8_t* qdst = reinterpret_cast<int8_t*>(dst + 2);
        if (scale == 0.0f || !std::isfinite(scale)) {
            std::memset(qdst, 0, kC3Q8GroupSize);
            continue;
        }
        const float inv_scale = 1.0f / scale;
        for (int i = 0; i < kC3Q8GroupSize; ++i) {
            const float r = std::roundf(wg[i] * inv_scale);
            int q = static_cast<int>(r);
            if (q > kC3Q8QMax) q = kC3Q8QMax;
            if (q < -kC3Q8QMax) q = -kC3Q8QMax;
            qdst[i] = static_cast<int8_t>(q);
        }
    }
}

// Dequantizes one Q8G32 row into `out` (`cols` FP32 floats).
inline void c3_q8g32_dequant_row(const uint8_t* packed, int cols, float* out) {
    const int n_groups = c3_q8g32_group_count(cols);
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* src = packed + static_cast<size_t>(g) * kC3Q8GroupBytes;
        const uint16_t s_bits =
            static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
        const float scale = c3_fp16_unpack(s_bits);
        const int8_t* qsrc = reinterpret_cast<const int8_t*>(src + 2);
        float* dst = out + g * kC3Q8GroupSize;
        for (int i = 0; i < kC3Q8GroupSize; ++i) {
            dst[i] = static_cast<float>(qsrc[i]) * scale;
        }
    }
}

// Scalar CPU dot product: exact spec the CUDA and AVX2 kernels transcribe.
inline float c3_q8g32_dot_row_fp32(const uint8_t* packed, const float* x, int cols) {
    const int n_groups = c3_q8g32_group_count(cols);
    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* src = packed + static_cast<size_t>(g) * kC3Q8GroupBytes;
        const uint16_t s_bits =
            static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
        const float scale = c3_fp16_unpack(s_bits);
        const int8_t* qsrc = reinterpret_cast<const int8_t*>(src + 2);
        const float* xg = x + g * kC3Q8GroupSize;
        for (int i = 0; i < kC3Q8GroupSize; ++i) {
            acc = std::fmaf(static_cast<float>(qsrc[i]) * scale, xg[i], acc);
        }
    }
    return acc;
}

// ---- portable runtime-dispatched AVX2+FMA+F16C multi-row GEMV ----

#if C3_Q8G32_HAS_X86_DISPATCH
__attribute__((target("avx2,fma,f16c"))) inline float c3_q8g32_hsum256_(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma,f16c"))) inline void c3_q8g32_dot_grp_(
    const uint8_t* gp, const __m256& x0, const __m256& x1, const __m256& x2, const __m256& x3,
    __m256& acc) {
    // One group of one row against the x lanes this tile already holds.  A helper, not a
    // lambda: a lambda does not inherit the enclosing function's target attribute, so its
    // body would compile without AVX2 and the always_inline intrinsics would not match.
    const uint16_t s_bits =
        static_cast<uint16_t>(gp[0]) | (static_cast<uint16_t>(gp[1]) << 8);
    const __m256 s = _mm256_set1_ps(
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(s_bits))));
    const int8_t* q = reinterpret_cast<const int8_t*>(gp + 2);
    __m256 p = _mm256_mul_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + 0)))),
        x0);
    p = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + 8)))),
        x1, p);
    p = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + 16)))),
        x2, p);
    p = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(q + 24)))),
        x3, p);
    acc = _mm256_fmadd_ps(s, p, acc);
}

__attribute__((target("avx2,fma,f16c"))) inline void c3_q8g32_gemv_rows_avx2_(
    const uint8_t* packed, const float* x, int cols, int n_rows, float* out) {
    const int n_groups = c3_q8g32_group_count(cols);
    const size_t rb = static_cast<size_t>(n_groups) * kC3Q8GroupBytes;

    int row = 0;
    for (; row + 4 <= n_rows; row += 4) {
        const uint8_t* r0 = packed + static_cast<size_t>(row + 0) * rb;
        const uint8_t* r1 = packed + static_cast<size_t>(row + 1) * rb;
        const uint8_t* r2 = packed + static_cast<size_t>(row + 2) * rb;
        const uint8_t* r3 = packed + static_cast<size_t>(row + 3) * rb;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        for (int g = 0; g < n_groups; ++g) {
            const float* xg = x + g * kC3Q8GroupSize;
            const __m256 x0 = _mm256_loadu_ps(xg + 0);
            const __m256 x1 = _mm256_loadu_ps(xg + 8);
            const __m256 x2 = _mm256_loadu_ps(xg + 16);
            const __m256 x3 = _mm256_loadu_ps(xg + 24);
            const size_t off = static_cast<size_t>(g) * kC3Q8GroupBytes;
            c3_q8g32_dot_grp_(r0 + off, x0, x1, x2, x3, acc0);
            c3_q8g32_dot_grp_(r1 + off, x0, x1, x2, x3, acc1);
            c3_q8g32_dot_grp_(r2 + off, x0, x1, x2, x3, acc2);
            c3_q8g32_dot_grp_(r3 + off, x0, x1, x2, x3, acc3);
        }
        out[row + 0] = c3_q8g32_hsum256_(acc0);
        out[row + 1] = c3_q8g32_hsum256_(acc1);
        out[row + 2] = c3_q8g32_hsum256_(acc2);
        out[row + 3] = c3_q8g32_hsum256_(acc3);
    }
    for (; row < n_rows; ++row) {
        out[row] = c3_q8g32_dot_row_fp32(packed + static_cast<size_t>(row) * rb, x, cols);
    }
}
#endif

// Portable multi-row Q8G32 GEMV (uses AVX2+FMA+F16C when available, scalar fallback otherwise).
inline void c3_q8g32_gemv_rows_cpu(const uint8_t* packed, const float* x, int cols, int n_rows,
                                   float* out) {
#if C3_Q8G32_HAS_X86_DISPATCH
    static const bool has_avx2 = __builtin_cpu_supports("avx2") &&
                                 __builtin_cpu_supports("fma") &&
                                 __builtin_cpu_supports("f16c");
    if (has_avx2) {
        c3_q8g32_gemv_rows_avx2_(packed, x, cols, n_rows, out);
        return;
    }
#endif
    const size_t rb = c3_q8g32_row_bytes(cols);
    for (int row = 0; row < n_rows; ++row) {
        out[row] = c3_q8g32_dot_row_fp32(packed + static_cast<size_t>(row) * rb, x, cols);
    }
}

}  // namespace quant
}  // namespace strata::cascade3
