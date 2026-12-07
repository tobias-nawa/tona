// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// int8 path: unpacking of NVFP4 (type 40) into a Dec. A block of 64 weights is 36 bytes: four UE4M3 scale bytes, one
// per sub-block of 16, then 32 bytes of 4-bit E2M1 codes. In a sub-block of 16, byte j holds weight j in its low and
// weight j + 8 in its high nibble. The codes are the E2M1 values doubled (0, 1, 2, 3, 4, 6, 8, 12 and their negatives,
// as kvalues_mxfp4), small integers, so the dot product with int8 x is exact and the scale (halved, because the values
// are doubled) is applied per 16 weights, as the two halves of Dec. gfx1200 has no FP4 instruction. The per-tensor F32
// ".scale" of the file is not part of the row: the caller applies it after the matvec. Part of matvec_dev.h; do not
// include on its own.
#pragma once

#include "backends/hip/kernels/matvec/matvec_q8_core.h"

#ifndef TONA_Q8_RAW40
#define TONA_Q8_RAW40 1
#endif

namespace tona::gpu {
namespace {

// kvalues_mxfp4 as the four words of lut16 (entry i in byte i)
constexpr int kFp4Lut0 = 0x03020100, kFp4Lut1 = 0x0C080604, kFp4Lut2 = (int)0xFDFEFF00u, kFp4Lut3 = (int)0xF4F8FAFCu;

// UE4M3 byte (unsigned, 4 exponent bits with bias 7, 3 mantissa bits) halved; 0 and 0x7F (NaN) give 0. Normal values
// (e > 0) are (1 + m/8) * 2^(e-8), which packs directly into IEEE-754 FP32 exponent e + 119 and mantissa m << 20;
// bit-identical to ggml_ue4m3_to_fp32 and the CPU dequantization across all 256 byte values.
__device__ __forceinline__ float ue4m3_half(uint32_t x) {
    if (x == 0x7Fu) return 0.0f;
    if ((x & 0x78u) == 0u) return (float)(x & 7u) * 0x1p-10f;
    return __uint_as_float(((x & 0x7Fu) + (119u << 3)) << 20);
}

// One sub-block of 16 weights from its 8 code bytes (lo: bytes 0..3, hi: bytes 4..7) into 4 words
__device__ __forceinline__ void fp4_words(int lo, int hi, int* w) {
    w[0] = lut16(lo & 0x0F0F0F0F, kFp4Lut0, kFp4Lut1, kFp4Lut2, kFp4Lut3);
    w[1] = lut16(hi & 0x0F0F0F0F, kFp4Lut0, kFp4Lut1, kFp4Lut2, kFp4Lut3);
    w[2] = lut16((lo >> 4) & 0x0F0F0F0F, kFp4Lut0, kFp4Lut1, kFp4Lut2, kFp4Lut3);
    w[3] = lut16((hi >> 4) & 0x0F0F0F0F, kFp4Lut0, kFp4Lut1, kFp4Lut2, kFp4Lut3);
}

template <>
struct Raw<40> {
    static constexpr bool kOn = TONA_Q8_RAW40 != 0;
    int q0, q1, q2, q3;
    uint32_t sc2;
};

__device__ __forceinline__ void load_raw(const uint8_t* row, int sub, Raw<40>& r) {
    const uint8_t* b = row + (sub / 2) * 36;
    const int h = sub & 1;
    const uint8_t* q = b + 4 + 16 * h;
    r.sc2 = u16(b + 2 * h);
    r.q0 = ld4(q);
    r.q1 = ld4(q + 4);
    r.q2 = ld4(q + 8);
    r.q3 = ld4(q + 12);
}

__device__ __forceinline__ void decode_raw(const Raw<40>& r, const Tabs&, Dec& o) {
    fp4_words(r.q0, r.q1, o.w);
    fp4_words(r.q2, r.q3, o.w + 4);
    o.s_lo = ue4m3_half(r.sc2 & 0xFFu);
    o.s_hi = ue4m3_half(r.sc2 >> 8);
}

template <>
__device__ __forceinline__ void decode_q8<40>(const uint8_t* row, int sub, const Tabs& tb, Dec& o) {
    Raw<40> r;
    load_raw(row, sub, r);
    decode_raw(r, tb, o);
}

}  // namespace
}  // namespace tona::gpu
