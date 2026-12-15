// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Exact NVFP4 (E2M1 values, per-16 E4M3 scale) pack/unpack for Kolibri 1.1 indexed KV cache and routing queries.
// Matches tona::ref::nvfp4_round (models/ref/ref_ops.cpp) bit-for-bit, including tie-to-even midpoints.
// Layout of one 128-dim head (72 bytes, 8-byte aligned): 64 bytes of packed nibble pairs [low=even, high=odd],
// followed by 8 bytes of E4M3 scales (one per 16-value block).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "cpu/detmath.h"

namespace tona::gpu::kolibri {

inline constexpr int kHeadDim = 128;
inline constexpr int kNvfp4Blk = 16;
inline constexpr int kNvfp4HeadBytes = (kHeadDim / 2) + (kHeadDim / kNvfp4Blk);  // 64 + 8 = 72 bytes

TONA_HD inline uint32_t f32_to_bits(float v) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __float_as_uint(v);
#else
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
#endif
}

TONA_HD inline float bits_to_f32(uint32_t bits) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

TONA_HD inline uint8_t e4m3_encode(float v) {
    if (!(v > 0.0f)) return 0;
    const float clamped = fminf(448.0f, fmaxf(v, 0x1p-9f));
    const int e = (int)((f32_to_bits(clamped) >> 23) & 0xffu) - 127;
    if (e < -6) {
        const int m = (int)nearbyintf(clamped * 512.0f);  // 2^9
        return (uint8_t)(m >= 8 ? 8 : m);
    }
    const float step = bits_to_f32((uint32_t)(e + 124) << 23);  // 2^(e - 3)
    const float r = fminf(448.0f, nearbyintf(clamped / step) * step);
    const uint32_t ru = f32_to_bits(r);
    const int re = (int)((ru >> 23) & 0xffu) - 127;
    const int man = (int)((ru >> 20) & 7u);
    const int code = ((re + 7) << 3) | man;
    return (uint8_t)(code > 0x7e ? 0x7e : code);
}

TONA_HD inline float e4m3_decode(uint8_t code) {
    const uint32_t e = (code >> 3) & 15u;
    const uint32_t m = code & 7u;
    if (e == 0u) return (float)m * 0x1p-9f;
    return bits_to_f32(((e + 120u) << 23) | (m << 20));
}

TONA_HD inline uint8_t e2m1_encode(float x, float scale) {
    const float a = fminf(fabsf(x / scale), 6.0f);
    uint8_t mag = 0;
    if (a < 1.75f) {
        mag = (uint8_t)nearbyintf(a * 2.0f);
    } else if (a < 2.5f) {
        mag = 4;  // 2.0 (tie at 1.75 -> 2.0, tie at 2.5 -> 2.0)
    } else if (a < 3.5f) {
        mag = 5;  // 3.0
    } else if (a <= 5.0f) {
        mag = 6;  // 4.0 (tie at 3.5 -> 4.0, tie at 5.0 -> 4.0)
    } else {
        mag = 7;  // 6.0
    }
    const uint8_t sign = std::signbit(x) ? 8u : 0u;
    return (uint8_t)(sign | mag);
}

TONA_HD inline float e2m1_decode(uint8_t nib) {
    const uint32_t m = nib & 7u;
    const uint32_t mag = m >= 2u ? ((((m >> 1) + 126u) << 23) | ((m & 1u) << 22)) : (m ? 0x3f000000u : 0u);
    const uint32_t bits = ((uint32_t)(nib & 8u) << 28) | mag;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

// Pack 16 floats starting at src into 8 nibble bytes dst_nib[0..7] and 1 scale byte *dst_scale
TONA_HD inline void nvfp4_pack16(const float* src, uint8_t* dst_nib, uint8_t* dst_scale) {
    float amax = 0.0f;
    for (int i = 0; i < 16; i++) amax = fmaxf(amax, fabsf(src[i]));
    const uint8_t sc = e4m3_encode(amax / 6.0f);
    const float scale = e4m3_decode(sc);
    *dst_scale = sc;
    for (int i = 0; i < 8; i++) {
        const uint8_t lo = e2m1_encode(src[2 * i], scale);
        const uint8_t hi = e2m1_encode(src[2 * i + 1], scale);
        dst_nib[i] = (uint8_t)(lo | (hi << 4));
    }
}

TONA_HD inline void nvfp4_pack_head(const float* src, uint8_t* dst) {
    uint8_t* scales = dst + kHeadDim / 2;
    for (int b = 0; b < kHeadDim / kNvfp4Blk; b++) nvfp4_pack16(src + b * 16, dst + b * 8, scales + b);
}

#if defined(__HIPCC__)
// Wavefront-scoped release/acquire memory fence and wave barrier for cross-lane global and LDS visibility on RDNA
// (orders split GFX12 s_wait_storecnt / s_wait_loadcnt / s_wait_dscnt across lanes of one wave32).
__device__ __forceinline__ void wave_mem_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
// Wave-parallel (32 lanes) NVFP4 pack of one 128-dim head: 4 lanes per 16-value block (8 blocks simultaneously).
__device__ __forceinline__ void nvfp4_pack_head_wave(const float* src, uint8_t* dst, int lane) {
    const int blk = lane >> 2, sub = lane & 3;
    const float* p = src + blk * 16 + sub * 4;
    const float v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const uint8_t sc = e4m3_encode(amax * (1.0f / 6.0f));
    const float scale = e4m3_decode(sc);
    if (sub == 0) dst[kHeadDim / 2 + blk] = sc;
    const uint8_t b0 = (uint8_t)(e2m1_encode(v0, scale) | (e2m1_encode(v1, scale) << 4));
    const uint8_t b1 = (uint8_t)(e2m1_encode(v2, scale) | (e2m1_encode(v3, scale) << 4));
    dst[blk * 8 + sub * 2] = b0;
    dst[blk * 8 + sub * 2 + 1] = b1;
}
#endif

TONA_HD inline float nvfp4_read_val(const uint8_t* head, int idx) {
    const uint8_t byte = head[idx >> 1];
    const uint8_t nib = (idx & 1) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0fu);
    const float scale = e4m3_decode(head[kHeadDim / 2 + (idx >> 4)]);
    return e2m1_decode(nib) * scale;
}

// Dot product of two packed 128-dim NVFP4 heads
TONA_HD inline float nvfp4_dot128(const uint8_t* a, const uint8_t* b) {
    const uint8_t* sa = a + kHeadDim / 2;
    const uint8_t* sb = b + kHeadDim / 2;
    float sum = 0.0f;
    for (int blk = 0; blk < kHeadDim / kNvfp4Blk; blk++) {
        const float sc = e4m3_decode(sa[blk]) * e4m3_decode(sb[blk]);
        float acc = 0.0f;
        for (int i = 0; i < 8; i++) {
            const uint8_t pa = a[blk * 8 + i], pb = b[blk * 8 + i];
            acc += e2m1_decode(pa & 0x0fu) * e2m1_decode(pb & 0x0fu);
            acc += e2m1_decode(pa >> 4) * e2m1_decode(pb >> 4);
        }
        sum += acc * sc;
    }
    return sum;
}

}  // namespace tona::gpu::kolibri
