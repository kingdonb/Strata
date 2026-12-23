// engine/src/cascade3/quant/c3_qg64a.hpp - Cascade-3's two affine group-64 routed-expert formats:
// Q3G64A (dtype 4, 3.5 bits per weight) and Q2G64A (dtype 5, 2.5 bits per weight).  Header-only,
// std-only, CPU-checkable: zero third-party code, zero GPU, zero engine dependency.
//
// The routed experts are 15.39 GiB of the shipped v1 pack at Q4G32's 4.5 bpw (5,612,544 bytes a
// slot); at these formats' 3.5 / 2.5 bpw the same weights are, by arithmetic alone, 4,365,312
// (Q3G64A) and 3,118,080 (Q2G64A) bytes a slot.  Whether the quality cost is worth it is what the
// pack ticket measures; this file is the format and its CPU canon only, and no speed, VRAM-fit or
// quality number is claimed anywhere in it.
//
// ---- the row format (little-endian throughout) ----
//
// A row of `cols` weights splits into cols/64 groups of 64 consecutive weights.  Every group is
// 28 (Q3G64A) or 20 (Q2G64A) bytes:
//   - 2 bytes: the group's FP16 min, IEEE-754 binary16 bits, low byte first;
//   - 2 bytes: the group's FP16 scale, same encoding;
//   - the codes: 64 unsigned values in [0, qmax], LSB-first, one bit stream of 24 (Q3) or 16 (Q2)
//     bytes - code k of the group occupies bits [3k, 3k+3) (Q3) or [2k, 2k+2) (Q2) of that stream,
//     bit b living in byte b/8 at bit b%8.  64 x 3 = 192 = 24 x 8 and 64 x 2 = 128 = 16 x 8, so no
//     code straddles the group boundary and a GPU kernel reads fixed strides in place.
//
// Per group: min = the smallest weight, scale = (max - min) / qmax (0 when every weight is equal),
// both stored as FP16.  The quantizer computes q = clamp(round((w - min_d) / scale_d), 0, qmax)
// against the STORED values (min_d, scale_d = the FP16 pairs unpacked) - the codes are then the
// best codes for what a reader actually decodes (w' = min_d + q * scale_d), unlike Q4G32/Q8G32,
// which quantize against the float scale; that departure is deliberate and recorded in
// docs/CASCADE3.md.  Dequant gives w' = min_d + q * scale_d.  An all-equal group stores scale 0
// and q = 0 codes and dequantizes to min_d (the FP16 rounding of the common value; an all-zero
// group dequantizes to exactly 0).
//
// Container dtype tags (for .c3q packs, backward-compatible with the v1 'C3Q4' header):
//   dtype 4 = Q3G64A, dtype 5 = Q2G64A (this file).  The tags live in c3_q4g32.hpp's dtype enum
//   beside the container; the container's per-entry footprint knows both group byte counts.
#pragma once

#include "c3_q4g32.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::cascade3 {
namespace quant {

// ---- format constants ----

inline constexpr int kC3Q3G64AGroupSize = 64;         // weights per group (both affine formats)
inline constexpr int kC3Q3G64AQMax = 7;               // unsigned 3-bit range [0, 7]
inline constexpr int kC3Q3G64AGroupBytes = 28;        // 2 (FP16 min) + 2 (FP16 scale) + 24 codes
inline constexpr float kC3Q3G64ABitsPerWeight = 3.5f;  // 28 * 8 / 64

inline constexpr int kC3Q2G64AGroupSize = 64;
inline constexpr int kC3Q2G64AQMax = 3;               // unsigned 2-bit range [0, 3]
inline constexpr int kC3Q2G64AGroupBytes = 20;        // 2 + 2 + 16
inline constexpr float kC3Q2G64ABitsPerWeight = 2.5f;  // 20 * 8 / 64

static_assert(kC3Q3G64AGroupBytes == kC3Q4Q3GroupBytes,
              "the container's Q3G64A group bytes must match this header's");
static_assert(kC3Q2G64AGroupBytes == kC3Q4Q2GroupBytes,
              "the container's Q2G64A group bytes must match this header's");

inline bool c3_q3g64a_cols_ok(int cols) { return cols > 0 && cols % kC3Q3G64AGroupSize == 0; }

inline size_t c3_q3g64a_row_bytes(int cols) {
    return c3_q3g64a_cols_ok(cols)
               ? static_cast<size_t>(cols / kC3Q3G64AGroupSize) *
                     static_cast<size_t>(kC3Q3G64AGroupBytes)
               : 0;
}

inline int c3_q3g64a_group_count(int cols) { return cols / kC3Q3G64AGroupSize; }

inline size_t c3_q3g64a_tensor_bytes(int rows, int cols) {
    if (rows <= 0 || !c3_q3g64a_cols_ok(cols)) return 0;
    return static_cast<size_t>(rows) * c3_q3g64a_row_bytes(cols);
}

inline bool c3_q2g64a_cols_ok(int cols) { return cols > 0 && cols % kC3Q2G64AGroupSize == 0; }

inline size_t c3_q2g64a_row_bytes(int cols) {
    return c3_q2g64a_cols_ok(cols)
               ? static_cast<size_t>(cols / kC3Q2G64AGroupSize) *
                     static_cast<size_t>(kC3Q2G64AGroupBytes)
               : 0;
}

inline int c3_q2g64a_group_count(int cols) { return cols / kC3Q2G64AGroupSize; }

inline size_t c3_q2g64a_tensor_bytes(int rows, int cols) {
    if (rows <= 0 || !c3_q2g64a_cols_ok(cols)) return 0;
    return static_cast<size_t>(rows) * c3_q2g64a_row_bytes(cols);
}

// ---- pack / dequant (scalar CPU canon) ----

// Packs one FP32 row of `cols` weights into `out` (must hold c3_q3g64a_row_bytes(cols) bytes).
// Non-finite weights are caller errors (reject upstream in c3_quantize, as Q4G32 does).  No-op
// unless c3_q3g64a_cols_ok(cols) and both pointers are set.
inline void c3_q3g64a_pack_row(const float* src, int cols, uint8_t* out) {
    if (!c3_q3g64a_cols_ok(cols) || src == nullptr || out == nullptr) return;
    const int gmax = c3_q3g64a_group_count(cols);
    for (int g = 0; g < gmax; ++g) {
        const float* wg = src + static_cast<size_t>(g) * kC3Q3G64AGroupSize;
        uint8_t* grp = out + static_cast<size_t>(g) * kC3Q3G64AGroupBytes;
        float min_f = wg[0], max_f = wg[0];
        for (int k = 1; k < kC3Q3G64AGroupSize; ++k) {
            if (wg[k] < min_f) min_f = wg[k];
            if (wg[k] > max_f) max_f = wg[k];
        }
        const float scale_f = (max_f - min_f) / static_cast<float>(kC3Q3G64AQMax);
        const uint16_t mb = c3_fp16_pack(min_f);
        const uint16_t sb = c3_fp16_pack(scale_f);
        grp[0] = static_cast<uint8_t>(mb & 0xFFu);  // the FP16 bits, low byte first
        grp[1] = static_cast<uint8_t>(mb >> 8);
        grp[2] = static_cast<uint8_t>(sb & 0xFFu);
        grp[3] = static_cast<uint8_t>(sb >> 8);
        uint8_t* codes = grp + 4;
        for (int k = 0; k < 24; ++k) codes[k] = 0;
        if (sb == 0) continue;  // an all-equal group packs q = 0 codes
        const float min_d = c3_fp16_unpack(mb);
        const float scale_d = c3_fp16_unpack(sb);
        for (int k = 0; k < kC3Q3G64AGroupSize; ++k) {
            int q = static_cast<int>(
                std::lround((wg[k] - min_d) / scale_d));
            q = q < 0 ? 0 : (q > kC3Q3G64AQMax ? kC3Q3G64AQMax : q);
            for (int j = 0; j < 3; ++j) {  // LSB-first: code k at bits [3k, 3k+3)
                if ((q & (1 << j)) != 0) {
                    const int b = 3 * k + j;
                    codes[b / 8] = static_cast<uint8_t>(codes[b / 8] | (1u << (b % 8)));
                }
            }
        }
    }
}

// Dequant one packed row: out[c] = min_d + q * scale_d, the reader side of pack_row.  No-op unless
// c3_q3g64a_cols_ok(cols) and both pointers are set.
inline void c3_q3g64a_dequant_row(const uint8_t* packed, int cols, float* out) {
    if (!c3_q3g64a_cols_ok(cols) || packed == nullptr || out == nullptr) return;
    const int gmax = c3_q3g64a_group_count(cols);
    for (int g = 0; g < gmax; ++g) {
        const uint8_t* grp = packed + static_cast<size_t>(g) * kC3Q3G64AGroupBytes;
        const float min_d =
            c3_fp16_unpack(static_cast<uint16_t>(grp[0] | (grp[1] << 8)));
        const float scale_d =
            c3_fp16_unpack(static_cast<uint16_t>(grp[2] | (grp[3] << 8)));
        const uint8_t* codes = grp + 4;
        float* og = out + static_cast<size_t>(g) * kC3Q3G64AGroupSize;
        for (int k = 0; k < kC3Q3G64AGroupSize; ++k) {
            int q = 0;  // LSB-first: code k at bits [3k, 3k+3)
            for (int j = 0; j < 3; ++j) {
                const int b = 3 * k + j;
                q |= static_cast<int>((codes[b / 8] >> (b % 8)) & 1u) << j;
            }
            og[k] = min_d + static_cast<float>(q) * scale_d;
        }
    }
}

// Packs one FP32 row into c3_q2g64a_row_bytes(cols) bytes; the Q2G64A side of pack_row above.
inline void c3_q2g64a_pack_row(const float* src, int cols, uint8_t* out) {
    if (!c3_q2g64a_cols_ok(cols) || src == nullptr || out == nullptr) return;
    const int gmax = c3_q2g64a_group_count(cols);
    for (int g = 0; g < gmax; ++g) {
        const float* wg = src + static_cast<size_t>(g) * kC3Q2G64AGroupSize;
        uint8_t* grp = out + static_cast<size_t>(g) * kC3Q2G64AGroupBytes;
        float min_f = wg[0], max_f = wg[0];
        for (int k = 1; k < kC3Q2G64AGroupSize; ++k) {
            if (wg[k] < min_f) min_f = wg[k];
            if (wg[k] > max_f) max_f = wg[k];
        }
        const float scale_f = (max_f - min_f) / static_cast<float>(kC3Q2G64AQMax);
        const uint16_t mb = c3_fp16_pack(min_f);
        const uint16_t sb = c3_fp16_pack(scale_f);
        grp[0] = static_cast<uint8_t>(mb & 0xFFu);
        grp[1] = static_cast<uint8_t>(mb >> 8);
        grp[2] = static_cast<uint8_t>(sb & 0xFFu);
        grp[3] = static_cast<uint8_t>(sb >> 8);
        uint8_t* codes = grp + 4;
        for (int k = 0; k < 16; ++k) codes[k] = 0;
        if (sb == 0) continue;  // an all-equal group packs q = 0 codes
        const float min_d = c3_fp16_unpack(mb);
        const float scale_d = c3_fp16_unpack(sb);
        for (int k = 0; k < kC3Q2G64AGroupSize; ++k) {
            int q = static_cast<int>(
                std::lround((wg[k] - min_d) / scale_d));
            q = q < 0 ? 0 : (q > kC3Q2G64AQMax ? kC3Q2G64AQMax : q);
            for (int j = 0; j < 2; ++j) {  // LSB-first: code k at bits [2k, 2k+2)
                if ((q & (1 << j)) != 0) {
                    const int b = 2 * k + j;
                    codes[b / 8] = static_cast<uint8_t>(codes[b / 8] | (1u << (b % 8)));
                }
            }
        }
    }
}

// Dequant one packed Q2G64A row: out[c] = min_d + q * scale_d.
inline void c3_q2g64a_dequant_row(const uint8_t* packed, int cols, float* out) {
    if (!c3_q2g64a_cols_ok(cols) || packed == nullptr || out == nullptr) return;
    const int gmax = c3_q2g64a_group_count(cols);
    for (int g = 0; g < gmax; ++g) {
        const uint8_t* grp = packed + static_cast<size_t>(g) * kC3Q2G64AGroupBytes;
        const float min_d =
            c3_fp16_unpack(static_cast<uint16_t>(grp[0] | (grp[1] << 8)));
        const float scale_d =
            c3_fp16_unpack(static_cast<uint16_t>(grp[2] | (grp[3] << 8)));
        const uint8_t* codes = grp + 4;
        float* og = out + static_cast<size_t>(g) * kC3Q2G64AGroupSize;
        for (int k = 0; k < kC3Q2G64AGroupSize; ++k) {
            int q = 0;  // LSB-first: code k at bits [2k, 2k+2)
            for (int j = 0; j < 2; ++j) {
                const int b = 2 * k + j;
                q |= static_cast<int>((codes[b / 8] >> (b % 8)) & 1u) << j;
            }
            og[k] = min_d + static_cast<float>(q) * scale_d;
        }
    }
}

// ---- one routed expert's packed bytes (the engine's slot layout) ----

// The up projection's packed bytes: [moe_intermediate x hidden], one c3_q3g64a_row_bytes(hidden)
// row per moe_intermediate.  0 when a width fails c3_q3g64a_cols_ok (the pack writer refuses such
// a matrix too).
inline uint64_t c3_q3g64a_expert_up_bytes(int hidden, int moe_intermediate) {
    if (!c3_q3g64a_cols_ok(hidden) || !c3_q3g64a_cols_ok(moe_intermediate)) return 0;
    return static_cast<uint64_t>(moe_intermediate) * c3_q3g64a_row_bytes(hidden);
}

// One routed expert's packed bytes, up then down (the same order the BF16 layout and Q4G32 use, so
// a future GPU kernel keeps the slot layout and only the stride changes).  The Cascade-3 shape
// (2688 x 1856) is 2,182,656 + 2,182,656 = 4,365,312 bytes against Q4G32's 5,612,544.
inline uint64_t c3_q3g64a_expert_bytes(int hidden, int moe_intermediate) {
    if (!c3_q3g64a_cols_ok(hidden) || !c3_q3g64a_cols_ok(moe_intermediate)) return 0;
    return c3_q3g64a_expert_up_bytes(hidden, moe_intermediate) +
           static_cast<uint64_t>(hidden) * c3_q3g64a_row_bytes(moe_intermediate);
}

// The Q2G64A side: 1,559,040 + 1,559,040 = 3,118,080 bytes at the Cascade-3 shape.
inline uint64_t c3_q2g64a_expert_up_bytes(int hidden, int moe_intermediate) {
    if (!c3_q2g64a_cols_ok(hidden) || !c3_q2g64a_cols_ok(moe_intermediate)) return 0;
    return static_cast<uint64_t>(moe_intermediate) * c3_q2g64a_row_bytes(hidden);
}

inline uint64_t c3_q2g64a_expert_bytes(int hidden, int moe_intermediate) {
    if (!c3_q2g64a_cols_ok(hidden) || !c3_q2g64a_cols_ok(moe_intermediate)) return 0;
    return c3_q2g64a_expert_up_bytes(hidden, moe_intermediate) +
           static_cast<uint64_t>(hidden) * c3_q2g64a_row_bytes(moe_intermediate);
}

}  // namespace quant
}  // namespace strata::cascade3
