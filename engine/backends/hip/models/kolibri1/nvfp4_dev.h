// Exact NVFP4 (E2M1 values, per-16 E4M3 scale) pack/unpack for Kolibri 1.1 indexed KV cache and routing queries.
// Matches tona::ref::nvfp4_round (models/ref/ref_ops.cpp) bit-for-bit, including tie-to-even midpoints.
// Layout of one 128-dim head (72 bytes, 8-byte aligned): 64 bytes of packed nibble pairs [low=even, high=odd],
// followed by 8 bytes of E4M3 scales (one per 16-value block).
#pragma once

#include <cmath>
#include <cstdint>

#include "cpu/detmath.h"

namespace tona::gpu::kolibri {

inline constexpr int kHeadDim = 128;
inline constexpr int kNvfp4Blk = 16;
inline constexpr int kNvfp4HeadBytes = (kHeadDim / 2) + (kHeadDim / kNvfp4Blk);  // 64 + 8 = 72 bytes

TONA_HD inline uint8_t e4m3_encode(float v) {
    if (!(v > 0.0f)) return 0;
    const float clamped = fminf(448.0f, fmaxf(v, 0x1p-9f));
    const int e = (int)floorf(log2f(clamped));
    if (e < -6) {
        const int m = (int)nearbyintf(clamped * 512.0f);  // 2^9
        return (uint8_t)(m >= 8 ? 8 : m);
    }
    const float step = ldexpf(1.0f, e - 3);
    const float r = fminf(448.0f, nearbyintf(clamped / step) * step);
    const int re = (int)floorf(log2f(r));
    const int exp_bits = re + 7;
    const int man = (int)nearbyintf((r / ldexpf(1.0f, re) - 1.0f) * 8.0f);
    const int code = (exp_bits << 3) | (man & 7);
    return (uint8_t)(code > 0x7e ? 0x7e : code);
}

TONA_HD inline float e4m3_decode(uint8_t code) {
    const int e = (code >> 3) & 15;
    const int m = code & 7;
    if (e == 0) return ldexpf((float)m, -9);
    return ldexpf(1.0f + (float)m * 0.125f, e - 7);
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
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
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
