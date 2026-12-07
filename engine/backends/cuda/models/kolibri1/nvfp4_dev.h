// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// NVFP4 (E2M1 + UE4M3 block-16) pack, unpack and 128-dim dot product for Kolibri 1.1 CUDA kernels and host tests.
// Matches tona::ref::nvfp4_round bit-for-bit: max(|x|) / 6 -> nearest E4M3 scale (ties to even), then each element
// x / scale -> nearest E2M1 value (ties to even). Layout per 128-dim head (72 bytes): 64 nibble bytes + 8 E4M3 scales.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace tona::cuda::kolibri {

#ifdef __CUDACC__
#define TONA_CUDA_HD __host__ __device__ __forceinline__
#else
#define TONA_CUDA_HD inline
#endif

constexpr int kNvfp4HeadBytes = 72;  // 64 nibble bytes (128 * 4 bits) + 8 UE4M3 scale bytes

// 16-entry signed E2M1 table indexed by nibble: bit 3 = sign, bits 2..0 = magnitude index
TONA_CUDA_HD float e2m1_lut(uint8_t nib) {
#ifdef __CUDA_ARCH__
    const uint32_t m2 = __byte_perm(0x03020100u, 0x0C080604u, nib & 7u) & 0xFFu;
    const float v = __uint2float_rn(m2) * 0.5f;
    return __uint_as_float(__float_as_uint(v) | ((static_cast<uint32_t>(nib) & 8u) << 28));
#else
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
#endif
}

// Exact signed int8 of 2 * e2m1_lut(nib) in [-12, +12], for bit-exact dp4a NVFP4 routing dot products
TONA_CUDA_HD int8_t e2m1_i8_x2(uint8_t nib) {
#ifdef __CUDA_ARCH__
    const int32_t v = static_cast<int32_t>(__byte_perm(0x03020100u, 0x0C080604u, nib & 7u) & 0xFFu);
    return static_cast<int8_t>((nib & 8u) ? -v : v);
#else
    constexpr int8_t kMag2[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    const int8_t v = kMag2[nib & 7u];
    return (nib & 8u) ? static_cast<int8_t>(-v) : v;
#endif
}

TONA_CUDA_HD int32_t pack4_e2m1_i8_x2(uint8_t b0, uint8_t b1) {
    const uint32_t v0 = static_cast<uint8_t>(e2m1_i8_x2(b0 & 0xFu));
    const uint32_t v1 = static_cast<uint8_t>(e2m1_i8_x2(b0 >> 4));
    const uint32_t v2 = static_cast<uint8_t>(e2m1_i8_x2(b1 & 0xFu));
    const uint32_t v3 = static_cast<uint8_t>(e2m1_i8_x2(b1 >> 4));
    return static_cast<int32_t>(v0 | (v1 << 8) | (v2 << 16) | (v3 << 24));
}

// Decode unsigned E4M3 (0..255): 0 -> 0, subnormals exp==0 -> m * 2^-9, normals -> (1 + m/8) * 2^(e - 7), 0x7f -> 448
TONA_CUDA_HD float e4m3_decode(uint8_t b) {
    const uint32_t u = b & 0x7Fu;
    if (u == 0) return 0.0f;
    const uint32_t exp = u >> 3;
    const uint32_t mant = u & 7u;
    if (exp == 0) return static_cast<float>(mant) * (1.0f / 512.0f);
    if (u == 0x7Fu) return 448.0f;
    const uint32_t bits = ((exp + 120u) << 23) | (mant << 20);
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

// Encode positive float x to nearest unsigned E4M3 (ties to even, clamped to [0, 448]); matches ref::e4m3_round
TONA_CUDA_HD uint8_t e4m3_encode(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;  // 0x7E = 448.0 (largest finite E4M3; 0x7F is NaN in FP8 E4M3)
    const float sub_scale = 512.0f;
    if (x < (1.0f / 64.0f)) {
        const int q = static_cast<int>(nearbyintf(x * sub_scale));
        return static_cast<uint8_t>(q > 7 ? 8 : q);
    }
    int e = 0;
    const float m = frexpf(x, &e);  // x = m * 2^e, m in [0.5, 1)
    int exp = e + 6;
    const float scaled = (m * 2.0f - 1.0f) * 8.0f;
    int mant = static_cast<int>(nearbyintf(scaled));
    if (mant == 8) {
        mant = 0;
        exp++;
    }
    if (exp >= 15 && mant >= 7) return 0x7Eu;
    return static_cast<uint8_t>((exp << 3) | mant);
}

// Quantize a float value to signed E2M1 nibble (ties to even, clamped to [-6, 6]); matches ref::e2m1_round
TONA_CUDA_HD uint8_t e2m1_encode(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t idx = 7;
    if (a <= 0.25f)
        idx = 0;  // tie to even (0.0)
    else if (a < 0.75f)
        idx = 1;
    else if (a <= 1.25f)
        idx = 2;  // ties at 0.75 and 1.25 both round to even (1.0)
    else if (a < 1.75f)
        idx = 3;
    else if (a <= 2.5f)
        idx = 4;  // ties at 1.75 and 2.5 both round to even (2.0)
    else if (a < 3.5f)
        idx = 5;
    else if (a <= 5.0f)
        idx = 6;  // ties at 3.5 and 5.0 both round to even (4.0)
    return static_cast<uint8_t>(sign | idx);
}

// Pack 128 floats into 72-byte NVFP4 head (8 blocks of 16 values: 64 nibble bytes + 8 UE4M3 scale bytes)
TONA_CUDA_HD void nvfp4_pack_head(const float* src, uint8_t* dst) {
    for (int blk = 0; blk < 8; blk++) {
        const float* b = src + blk * 16;
        float mx = 0.0f;
        for (int i = 0; i < 16; i++) mx = fmaxf(mx, fabsf(b[i]));
        const uint8_t sb = e4m3_encode(mx / 6.0f);
        dst[64 + blk] = sb;
        const float sc = e4m3_decode(sb);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int i = 0; i < 8; i++) {
            const uint8_t n0 = e2m1_encode(b[2 * i] * inv);
            const uint8_t n1 = e2m1_encode(b[2 * i + 1] * inv);
            dst[blk * 8 + i] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
    }
}

// Read one dequantized element i in [0, 128) from a 72-byte NVFP4 head
TONA_CUDA_HD float nvfp4_read_val(const uint8_t* p, int i) {
    const uint8_t byte = p[i >> 1];
    const uint8_t nib = (i & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0xFu);
    return e2m1_lut(nib) * e4m3_decode(p[64 + (i >> 4)]);
}

#ifdef __CUDACC__
// Unpack 8 consecutive dims [lane16*8..lane16*8+7] of an 8-byte-aligned 72-byte NVFP4 head using one uint32 load.
__device__ __forceinline__ void nvfp4_unpack_warp_128(const uint8_t* p, float* dst, int lane16) {
    const uint32_t w = *reinterpret_cast<const uint32_t*>(p + lane16 * 4);
    const float sc = e4m3_decode(p[64 + (lane16 >> 1)]);
    const float4 a = make_float4(e2m1_lut(w & 0xFu) * sc, e2m1_lut((w >> 4) & 0xFu) * sc,
                                 e2m1_lut((w >> 8) & 0xFu) * sc, e2m1_lut((w >> 12) & 0xFu) * sc);
    const float4 b = make_float4(e2m1_lut((w >> 16) & 0xFu) * sc, e2m1_lut((w >> 20) & 0xFu) * sc,
                                 e2m1_lut((w >> 24) & 0xFu) * sc, e2m1_lut((w >> 28) & 0xFu) * sc);
    *reinterpret_cast<float4*>(dst + lane16 * 8) = a;
    *reinterpret_cast<float4*>(dst + lane16 * 8 + 4) = b;
}
#endif

// Dot product of two 72-byte NVFP4 heads (128 dims)
TONA_CUDA_HD float nvfp4_dot128(const uint8_t* a, const uint8_t* b) {
    float acc = 0.0f;
    for (int blk = 0; blk < 8; blk++) {
        const float sc = e4m3_decode(a[64 + blk]) * e4m3_decode(b[64 + blk]);
        if (sc == 0.0f) continue;
        float sum = 0.0f;
        const uint8_t* pa = a + blk * 8;
        const uint8_t* pb = b + blk * 8;
        for (int i = 0; i < 8; i++) {
            const uint8_t ba = pa[i];
            const uint8_t bb = pb[i];
            sum = fmaf(e2m1_lut(ba & 0xFu), e2m1_lut(bb & 0xFu), sum);
            sum = fmaf(e2m1_lut(ba >> 4), e2m1_lut(bb >> 4), sum);
        }
        acc = fmaf(sc, sum, acc);
    }
    return acc;
}

#undef TONA_CUDA_HD

}  // namespace tona::cuda::kolibri
