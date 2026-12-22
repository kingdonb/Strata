// engine/src/cascade3/quant/c3_kv_quant.hpp - the Cascade-3 KV cache's quantized storage
// formats: the dtype enum, the byte rates, and the per-row Q8 / FP8 encode-decode math.
//
// Why: the KV planes are the cheapest big VRAM win this arch has.  Only 6 of 52 layers are
// attention, each with 2 KV heads of 128, so one token's cache is 6 x 2 (K,V) x 2 heads x 128
// elements = 6,144 B in BF16.  One symmetric scale per (plane, token) row - the row is the
// 128 head_dim elements - halves that to 3,120 B/token: a 128-byte data row plus a 2-byte
// FP16 scale per plane per token (24 planes x 130 B).  The freed VRAM buys whole routed
// experts (5.35 MiB each in Q4G32), and attention's KV read bandwidth halves with it.
//
// ---- the layout (the plane enumeration is c3_attn_kv_plane_base's) ----
//
// Per (slot, attention layer, K|V, KV head) - 24 planes per slot - a quantized cache splits
// into two device regions, both addressed with the SAME plane-base formula
// (c3_attn_kv_plane_base, head_dim standing in for the row length):
//   data   [slot][layer][kv][head][token][head_dim]  - one byte per element:
//            Q8: the symmetric int8 code.  FP8: the E4M3FN bit pattern.
//   scale  [slot][layer][kv][head][token]            - one uint16 per token row: the row's
//            symmetric scale as IEEE binary16 bits (the same bit math c3_q4g32.hpp carries
//            host-side; the device kernels read it through cuda_fp16.h's half intrinsics -
//            both sides are IEEE round-to-nearest-even, so the bits agree).
//
// ---- Q8 (Q8_0-style, per-row symmetric int8) ----
//
// scale = max|row| / 127 (0 stays 1), stored as FP16; the encode uses exactly the scale the
// reader will decode (the FP16-rounded one).  q = round-to-nearest-even(v / scale), clamped
// to [-127, +127] (the +128 code stays unused, like the Q4G32 pack's -8).  Decode: q * scale.
// Per-element error is at most half a code step: <= max|row| / 254.
//
// ---- FP8 (E4M3FN) ----
//
// The 1-4-3 float NVIDIA's hardware conversions use: sign, 4 exponent bits (bias 7), 3
// mantissa bits, NO infinities - 0x7F / 0xFF are the only NaN patterns, the largest finite
// value is +-448 (0x7E / 0xFE), the smallest subnormal is 2^-9.  scale = max|row| / 448,
// encode = round-to-nearest-even with saturation to +-448 (values beyond the top binade and
// the 0x7F NaN slot clamp to 448), decode = exact.  encode(decode(b)) == b for every byte.
// The bit math here is written from the format's definition so it compiles and runs
// identically on every CUDA architecture the engine supports (sm_80 through sm_120) - no
// cuda_fp8.h dependency, host and device share one implementation, and the unit test pins
// every one of the 256 patterns.
//
// Header-only.  The host side is std-only (the row encode/decode helpers the CPU tests and
// the synthetic-cache builders use); the scale helpers are __host__ __device__ so the CUDA
// kernels and the CPU tests share one spec.
#pragma once

#include "c3_q4g32.hpp"            // c3_fp16_pack / c3_fp16_unpack (the host IEEE binary16 math)
#include "../attn/c3_attn_ref.hpp" // C3AttnDims, c3_attn_kv_plane_base (the plane layout)

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace strata::cascade3 {

#if defined(__CUDACC__)
#define C3_KVQ_HD __host__ __device__
#else
#define C3_KVQ_HD
#endif

// ---- the storage dtype (the engine's --kv-dtype; BF16 is the exact reference path) ----

enum class C3KvDtype : uint8_t { BF16 = 0, Q8 = 1, FP8 = 2 };

inline constexpr int kC3KvPlanesPerSlot = C3AttnDims::kNLayers * 2 * C3AttnDims::kNKVHeads;  // 24

// One token's cache bytes per slot across the 24 planes:
//   BF16: 24 x (128 elements x 2 B)               = 6,144
//   Q8/FP8: 24 x (128 data bytes + 2 scale bytes) = 3,120
inline size_t c3_kv_bytes_per_token(C3KvDtype d) {
    return d == C3KvDtype::BF16
               ? static_cast<size_t>(kC3KvPlanesPerSlot) * static_cast<size_t>(C3AttnDims::kHeadDim) * 2u
               : static_cast<size_t>(kC3KvPlanesPerSlot) *
                     (static_cast<size_t>(C3AttnDims::kHeadDim) + 2u);
}

// One plane's written bytes per token - the host snapshot cache's per-chunk stride:
// BF16 256 (the row's BF16 elements), Q8/FP8 130 (the 128-byte data row then the 2-byte scale).
inline size_t c3_kv_plane_chunk_bytes_per_token(C3KvDtype d) {
    return d == C3KvDtype::BF16 ? static_cast<size_t>(C3AttnDims::kHeadDim) * 2u
                                : static_cast<size_t>(C3AttnDims::kHeadDim) + 2u;
}

// The two device-region sizes of a quantized cache (the BF16 cache is one flat element
// buffer and keeps its existing allocation).  Byte units.
inline size_t c3_kvq_data_bytes(int n_slots, int capacity) {
    return static_cast<size_t>(n_slots) * static_cast<size_t>(kC3KvPlanesPerSlot) *
           static_cast<size_t>(capacity) * static_cast<size_t>(C3AttnDims::kHeadDim);
}
inline size_t c3_kvq_scale_bytes(int n_slots, int capacity) {
    return static_cast<size_t>(n_slots) * static_cast<size_t>(kC3KvPlanesPerSlot) *
           static_cast<size_t>(capacity) * 2u;
}

// The plane bases: the same formula as c3_attn_kv_plane_base - data planes address BYTES
// (head_dim = kHeadDim rows of head_dim bytes), scale planes address UINT16 ELEMENTS
// (head_dim = 1: one scale per token row).  Callers pass the ACTIVE tier as capacity.
C3_KVQ_HD inline size_t c3_kvq_data_plane_base(int slot, int layer, int kv, int head, int capacity) {
    return c3_attn_kv_plane_base(slot, layer, kv, head, C3AttnDims::kNLayers, C3AttnDims::kNKVHeads,
                                 capacity, C3AttnDims::kHeadDim);
}
C3_KVQ_HD inline size_t c3_kvq_scale_plane_base(int slot, int layer, int kv, int head, int capacity) {
    return c3_attn_kv_plane_base(slot, layer, kv, head, C3AttnDims::kNLayers, C3AttnDims::kNKVHeads,
                                 capacity, 1);
}

// ---- bits <-> float (the only float<->int bridges the bit math needs) ----

C3_KVQ_HD inline float c3_kvq_u32_as_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float v;
    std::memcpy(&v, &u, sizeof v);
    return v;
#endif
}

C3_KVQ_HD inline uint32_t c3_kvq_f32_as_u32(float v) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(v);
#else
    uint32_t u;
    std::memcpy(&u, &v, sizeof u);
    return u;
#endif
}

// ---- the FP16 row scale ----

// The scale's float value from its binary16 bits.  Device: cuda_fp16.h's half widen (exact).
// Host: c3_fp16_unpack (the same IEEE widening, from c3_q4g32.hpp).
C3_KVQ_HD inline float c3_kvq_scale_f32(uint16_t bits) {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(bits));
#else
    return quant::c3_fp16_unpack(bits);
#endif
}

// The binary16 bits of a float, round-to-nearest-even.  Device: __float2half_rn.  Host:
// c3_fp16_pack.  Both round ties to even and are exact below 2^-14, so the bits agree.
C3_KVQ_HD inline uint16_t c3_kvq_scale_bits(float v) {
#if defined(__CUDA_ARCH__)
    return __half_as_ushort(__float2half_rn(v));
#else
    return quant::c3_fp16_pack(v);
#endif
}

// ---- FP8 E4M3FN ----

// Decode one byte exactly: normals (8+m) x 2^(e-10) reassembled bit-exactly, subnormals
// m x 2^-9, 0x7F/0xFF NaN, no infinities.
C3_KVQ_HD inline float c3_kvq_e4m3_decode(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t e = static_cast<uint32_t>(b >> 3) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x7u;
    if (e == 15 && m == 7) return c3_kvq_u32_as_f32(sign | 0x7FC00000u);  // NaN (quiet)
    if (e == 0) {
        if (m == 0) return c3_kvq_u32_as_f32(sign);  // +-0
        // subnormal m x 2^-9 = (1 + frac) x 2^(k-1-9), k = m's top bit (1..3)
        int k = 0;
        for (uint32_t t = m; t != 0; t >>= 1) ++k;
        return c3_kvq_u32_as_f32(sign | (static_cast<uint32_t>(k + 117) << 23) |
                                 ((m - (1u << (k - 1))) << (24 - k)));
    }
    // normal: (1 + m/8) x 2^(e-7) - f32 exponent field e+120, mantissa m<<20
    return c3_kvq_u32_as_f32(sign | ((e + 120u) << 23) | (m << 20));
}

// Encode to the nearest E4M3FN value (round-to-nearest-even), saturating: NaN -> 0x7F (sign
// kept), |v| >= 512 or the 0x7F slot (480) -> +-448.  encode(decode(b)) == b for every byte.
C3_KVQ_HD inline uint8_t c3_kvq_e4m3_encode(float v) {
    const uint32_t u = c3_kvq_f32_as_u32(v);
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t ax = u & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);  // NaN
    if (ax == 0) return sign;                                         // +-0
    if (ax < 0x00800000u) return sign;  // f32 subnormal: ~2^-126, rounds to 0
    const int E = static_cast<int>(ax >> 23) - 127;
    if (E > 8) return static_cast<uint8_t>(sign | 0x7Eu);  // |v| >= 512: saturate to 448
    if (E < -6) {
        // x < 2^-6: the subnormal grid, steps of 2^-9: q = RNE(x x 2^9) in [0, 8]; the q == 8
        // carry lands on the smallest normal (0x08 = 2^-6) by itself.
        const uint32_t m24 = 0x00800000u | (ax & 0x007FFFFFu);  // x = m24 x 2^(E-23)
        const int s = 14 - E;                                   // x x 2^9 = m24 >> s, s >= 21
        if (s >= 25) return sign;                               // m24 < 2^24: RNE gives 0 (no tie)
        uint32_t q = m24 >> s;
        const uint32_t r = m24 & ((1u << s) - 1u);
        const uint32_t half = 1u << (s - 1);
        if (r > half || (r == half && (q & 1u) != 0u)) ++q;  // round to nearest, ties to even
        return static_cast<uint8_t>(sign | q);               // q <= 8: 0..7 subnormal, 8 = 0x08
    }
    // Normal: the mantissa's top 3 bits with RNE on the dropped 20 (x = (1+f) x 2^E,
    // m8 = (1+f) x 8 in [8, 16)).
    const uint32_t f = ax & 0x007FFFFFu;
    uint32_t m8 = 8u + (f >> 20);
    const uint32_t dropped = f & 0xFFFFFu;
    if (dropped > 0x80000u || (dropped == 0x80000u && (m8 & 1u) != 0u)) ++m8;
    int e_m3 = E + 7;  // the fp8 exponent field, [1, 15] here
    if (m8 == 16u) {
        m8 = 8u;
        ++e_m3;
    }
    if (e_m3 > 15 || (e_m3 == 15 && m8 == 15u))
        return static_cast<uint8_t>(sign | 0x7Eu);  // saturate: 0x7F would be NaN
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e_m3) << 3) | (m8 - 8u));
}

// ---- the per-row encode / decode (the CPU spec the kernels transcribe) ----

inline constexpr int kC3KvQ8QMax = 127;      // the int8 code's symmetric range
inline constexpr float kC3KvFp8Max = 448.0f; // E4M3FN's largest finite magnitude

// One row's scale: max|row| / qmax (an all-zero row keeps scale 1 so the codes stay 0).
inline float c3_kvq_row_scale_f(C3KvDtype d, float max_abs) {
    const float qmax = d == C3KvDtype::Q8 ? static_cast<float>(kC3KvQ8QMax) : kC3KvFp8Max;
    return max_abs > 0.0f ? max_abs / qmax : 1.0f;
}

// Quantize one row of n elements.  q (n bytes) gets the codes; *scale_bits the row's FP16
// scale.  The encode divides by the DECODED (FP16-rounded) scale, so the reader's values are
// exactly what the encode targeted.  Rounding is round-to-nearest-even (std::rint under the
// default FP environment; the device kernels use rintf, the same RNE).
inline void c3_kvq_quant_row(C3KvDtype d, const float* v, int n, uint8_t* q, uint16_t* scale_bits) {
    float mx = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float a = std::fabs(v[i]);
        if (a > mx) mx = a;
    }
    const uint16_t sb = c3_kvq_scale_bits(c3_kvq_row_scale_f(d, mx));
    const float s = c3_kvq_scale_f32(sb);
    if (scale_bits != nullptr) *scale_bits = sb;
    if (d == C3KvDtype::Q8) {
        for (int i = 0; i < n; ++i) {
            int qi = static_cast<int>(std::rint(v[i] / s));
            if (qi > kC3KvQ8QMax) qi = kC3KvQ8QMax;
            if (qi < -kC3KvQ8QMax) qi = -kC3KvQ8QMax;
            q[i] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        }
    } else {
        for (int i = 0; i < n; ++i) q[i] = c3_kvq_e4m3_encode(v[i] / s);
    }
}

// One element's decoded value (the kernels' per-element op).
C3_KVQ_HD inline float c3_kvq_dequant_elem(C3KvDtype d, uint8_t q, uint16_t scale_bits) {
    const float s = c3_kvq_scale_f32(scale_bits);
    if (d == C3KvDtype::Q8) return s * static_cast<float>(static_cast<int8_t>(q));
    return s * c3_kvq_e4m3_decode(q);
}

}  // namespace strata::cascade3
