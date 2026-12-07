// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Coalesced FP32 dot-product specializations for NVFP4 (8 lanes/block, pure register-ALU E2M1 + factored scale)
// and IQ2_XXS (8 lanes/superblock, 32 weights/lane), targeting Nemotron 3.5 Bolt 74B and IQ2_XXS MoE models.
// Shared by mv, mvs, and mvg via FastDot / RowsDotFast so decode and grouped MoE keep width bit-identity.

struct RowMat {
    device const uchar* w;
    uint r0, rs, k;
};

static inline float4 nvfp4_f4(uint u) {
    return float4(kfp4_doubled[u & 0xFu], kfp4_doubled[(u >> 8) & 0xFu], kfp4_doubled[(u >> 16) & 0xFu],
                  kfp4_doubled[(u >> 24) & 0xFu]);
}

static inline float ue4m3_half_fast(uchar x) {
    const uint e = (x >> 3) & 0xFu, m = x & 0x7u;
    const float v = (e == 0u) ? float(m) * (1.0f / 1024.0f) : as_type<float>(((e + 119u) << 23) | (m << 20));
    return (x == 0x7Fu) ? 0.f : v;
}

template <int B>
static inline void dot8_nvfp4(device const uchar* p, uint g, thread const float4 (&xa)[B], thread const float4 (&xc)[B],
                              thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 3) * 36u;
    const uint j = g & 7u, s = j >> 1, hi = (j & 1u) << 2;
    const float d = ue4m3_half_fast(blk[s]);
    const packed_uint2 q = *(device const packed_uint2*)(blk + 4u + (s << 3));
    const float4 wa = nvfp4_f4(q[0] >> hi), wc = nvfp4_f4(q[1] >> hi);
    for (int b = 0; b < B; ++b) acc[b] += d * (dot(wa, xa[b]) + dot(wc, xc[b]));
}

FAST_DOT_NOSUM(NVFP4, dot8_nvfp4)

template <int B>
static inline void iq2xxs_add8(uint idx, uint sign7, thread const XRow (&xs)[B], uint xoff, thread float (&sub)[B]) {
    const ulong gr = iq2xxs_grid[idx];
    const uchar s = ksigns_iq2xs[sign7];
    const float4 wa = iq_sign4(f4_u8(uint(gr)), s, uint4(1u, 2u, 4u, 8u));
    const float4 wc = iq_sign4(f4_u8(uint(gr >> 32)), s, uint4(16u, 32u, 64u, 128u));
    for (int b = 0; b < B; ++b) {
        device const float4* px = (device const float4*)(xs[b] + xoff);
        sub[b] += dot(wa, px[0]) + dot(wc, px[1]);
    }
}

// 8-lanes-per-superblock (32 weights/lane, 4 superblocks = 264 B/SG-iter) for IQ2_XXS:
// Each lane handles one 32-weight sub-block with a single 8-byte packed_ushort4 load (4 indices + aux)
// and factors the sub-block scale db out of all 32 weights (4x fewer d/aux loads and scale multiplies).
template <int B, int R>
static inline void rows_dot_iq2xxs(RowMat M, thread const XRow (&xs)[B], uint lane, thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    const uint sb0 = lane >> 3, ib = lane & 7u, n_sb = M.k >> 8;
    const uint sub_off = 2u + (ib << 3), x_sub = ib << 5;
    for (uint sb = sb0; sb < n_sb; sb += 4u) {
        const uint xbase = (sb << 8) + x_sub;
        for (int r = 0; r < R; ++r) {
            device const uchar* blk = M.w + ulong(M.r0 + uint(r)) * M.rs + sb * 66u;
            const float d = h2f(blk);
            const packed_ushort4 raw = *(device const packed_ushort4*)(blk + sub_off);
            const uint aux = uint(raw[2]) | (uint(raw[3]) << 16);
            const float db = d * (0.5f + float(aux >> 28)) * 0.25f;
            float sub[B];
            for (int b = 0; b < B; ++b) sub[b] = 0.f;
            iq2xxs_add8<B>(raw[0] & 0xFFu, aux & 127u, xs, xbase, sub);
            iq2xxs_add8<B>(raw[0] >> 8, (aux >> 7) & 127u, xs, xbase + 8u, sub);
            iq2xxs_add8<B>(raw[1] & 0xFFu, (aux >> 14) & 127u, xs, xbase + 16u, sub);
            iq2xxs_add8<B>(raw[1] >> 8, (aux >> 21) & 127u, xs, xbase + 24u, sub);
            for (int b = 0; b < B; ++b) acc[r][b] += db * sub[b];
        }
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

template <int B, int R>
struct RowsDotFast<IQ2XXS, B, R> {
    static inline void run(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k, uint lane,
                           thread float (&acc)[R][B]) {
        rows_dot_iq2xxs<B, R>({w, r0, rs, k}, xs, lane, acc);
    }
};
