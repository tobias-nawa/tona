// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// 32-lane-per-superblock factored-scale FP32 dot-product specializations for IQ1_S, IQ1_M, IQ2_XS, IQ2_S, and IQ2_XXS.
// Every lane handles 1 group of 8 weights (100% lane utilization on both k = 512 and k = 2560), loads x and computes
// xsum once across all R rows, and factors the group scale out of the 8-element dot product without float w[8] staging.
// Shared by mv and mvg via RowsDotIq so all pass widths stay bit-identical.

struct IqRowMat {
    device const uchar* w;
    uint r0, rs, k;
};

static inline float4 iq_apply_sign4(float4 v, uchar s, uint4 bits) {
    const uint4 mask = select(uint4(0u), uint4(0x80000000u), (uint4(s) & bits) != 0u);
    return as_type<float4>(as_type<uint4>(v) ^ mask);
}

template <int B>
static inline void iq_load_x(thread const XRow (&xs)[B], uint g, thread float4 (&xa)[B], thread float4 (&xc)[B],
                             thread float (&xsum)[B]) {
    for (int b = 0; b < B; ++b) {
        device const float4* px = (device const float4*)(xs[b] + g * 8u);
        xa[b] = px[0], xc[b] = px[1];
        xsum[b] = (xa[b].x + xa[b].y + xa[b].z + xa[b].w) + (xc[b].x + xc[b].y + xc[b].z + xc[b].w);
    }
}

template <int B>
static inline void iq_load_x_nosum(thread const XRow (&xs)[B], uint g, thread float4 (&xa)[B], thread float4 (&xc)[B]) {
    for (int b = 0; b < B; ++b) {
        device const float4* px = (device const float4*)(xs[b] + g * 8u);
        xa[b] = px[0], xc[b] = px[1];
    }
}

template <int B, int R>
static inline void rows_dot_iq1s(IqRowMat M, thread const XRow (&xs)[B], uint lane, thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    const uint ib = lane >> 2, l = lane & 3u;
    for (uint g = lane; g < M.k / 8u; g += 32u) {
        float4 xa[B], xc[B];
        float xsum[B];
        iq_load_x<B>(xs, g, xa, xc, xsum);
        const uint sb_off = (g >> 5) * 50u;
        for (int r = 0; r < R; ++r) {
            device const uchar* blk = M.w + ulong(M.r0 + uint(r)) * M.rs + sb_off;
            const float d = h2f(blk);
            const uint qh = uint(*(device const ushort*)(blk + 34u + 2u * ib));
            const float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
            const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
            const uint idx = uint(blk[2u + lane]) | (((qh >> (3u * l)) & 7u) << 8);
            const uint2 g2 = as_type<uint2>(iq1s_grid[idx]);
            const float4 wa = float4(as_type<char4>(g2.x)), wc = float4(as_type<char4>(g2.y));
            for (int b = 0; b < B; ++b) acc[r][b] += dl * (dot(wa, xa[b]) + dot(wc, xc[b]) + delta * xsum[b]);
        }
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

template <int B, int R>
static inline void rows_dot_iq1m(IqRowMat M, thread const XRow (&xs)[B], uint lane, thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    const uint ib = lane >> 2, l = lane & 3u;
    const uint sh = 6u * (ib & 1u) + 3u * (l >> 1);
    for (uint g = lane; g < M.k / 8u; g += 32u) {
        float4 xa[B], xc[B];
        float xsum[B];
        iq_load_x<B>(xs, g, xa, xc, xsum);
        const uint sb_off = (g >> 5) * 56u;
        for (int r = 0; r < R; ++r) {
            device const uchar* blk = M.w + ulong(M.r0 + uint(r)) * M.rs + sb_off;
            const ushort4 sc = ushort4(*(device const packed_ushort4*)(blk + 48u));
            const ushort s16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
            const float dl = float(as_type<half>(s16)) * float(2u * ((uint(sc[ib >> 1]) >> sh) & 7u) + 1u);
            const uint qhb = uint(blk[32u + 2u * ib + (l >> 1)]);
            const uint nib = (l & 1u) ? (qhb >> 4) : (qhb & 0xFu);
            const uint idx = uint(blk[lane]) | ((nib & 7u) << 8);
            const float delta = (nib & 8u) ? -0.125f : 0.125f;
            const uint2 g2 = as_type<uint2>(iq1s_grid[idx]);
            const float4 wa = float4(as_type<char4>(g2.x)), wc = float4(as_type<char4>(g2.y));
            for (int b = 0; b < B; ++b) acc[r][b] += dl * (dot(wa, xa[b]) + dot(wc, xc[b]) + delta * xsum[b]);
        }
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

template <int B, int R>
static inline void rows_dot_iq2xs(IqRowMat M, thread const XRow (&xs)[B], uint lane, thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    const uint ib = lane >> 2, l = lane & 3u;
    for (uint g = lane; g < M.k / 8u; g += 32u) {
        float4 xa[B], xc[B];
        iq_load_x_nosum<B>(xs, g, xa, xc);
        const uint sb_off = (g >> 5) * 74u;
        for (int r = 0; r < R; ++r) {
            device const uchar* blk = M.w + ulong(M.r0 + uint(r)) * M.rs + sb_off;
            const uchar sc = blk[66u + ib];
            const float db = h2f(blk) * (0.5f + float(l < 2u ? (sc & 0xfu) : (sc >> 4))) * 0.25f;
            const uint q = uint(*(device const ushort*)(blk + 2u + 2u * lane));
            const uint2 g2 = as_type<uint2>(iq2xs_grid[q & 511u]);
            const uchar s = ksigns_iq2xs[q >> 9];
            const float4 wa = iq_apply_sign4(float4(as_type<uchar4>(g2.x)), s, uint4(1u, 2u, 4u, 8u));
            const float4 wc = iq_apply_sign4(float4(as_type<uchar4>(g2.y)), s, uint4(16u, 32u, 64u, 128u));
            for (int b = 0; b < B; ++b) acc[r][b] += db * (dot(wa, xa[b]) + dot(wc, xc[b]));
        }
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

template <int B, int R>
static inline void rows_dot_iq2s(IqRowMat M, thread const XRow (&xs)[B], uint lane, thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    const uint ib = lane >> 2, l = lane & 3u;
    for (uint g = lane; g < M.k / 8u; g += 32u) {
        float4 xa[B], xc[B];
        iq_load_x_nosum<B>(xs, g, xa, xc);
        const uint sb_off = (g >> 5) * 82u;
        for (int r = 0; r < R; ++r) {
            device const uchar* blk = M.w + ulong(M.r0 + uint(r)) * M.rs + sb_off;
            const uchar sc = blk[74u + ib];
            const float dl = h2f(blk) * (0.5f + float((sc >> (4u * (l >> 1))) & 0xfu)) * 0.25f;
            const uint idx = uint(blk[2u + lane]) | ((uint(blk[66u + ib]) << (8u - 2u * l)) & 0x300u);
            const uint2 g2 = as_type<uint2>(iq2s_grid[idx]);
            const uchar s = blk[34u + lane];
            const float4 wa = iq_apply_sign4(float4(as_type<uchar4>(g2.x)), s, uint4(1u, 2u, 4u, 8u));
            const float4 wc = iq_apply_sign4(float4(as_type<uchar4>(g2.y)), s, uint4(16u, 32u, 64u, 128u));
            for (int b = 0; b < B; ++b) acc[r][b] += dl * (dot(wa, xa[b]) + dot(wc, xc[b]));
        }
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

template <int B, int R>
static inline void rows_dot_iq2xxs(IqRowMat M, thread const XRow (&xs)[B], uint lane, thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    const uint ib = lane >> 2, l = lane & 3u;
    for (uint g = lane; g < M.k / 8u; g += 32u) {
        float4 xa[B], xc[B];
        iq_load_x_nosum<B>(xs, g, xa, xc);
        const uint sb_off = (g >> 5) * 66u;
        for (int r = 0; r < R; ++r) {
            device const uchar* blk = M.w + ulong(M.r0 + uint(r)) * M.rs + sb_off;
            const uint aux = rd32(blk + 2u + 8u * ib + 4u);
            const float db = h2f(blk) * (0.5f + float(aux >> 28)) * 0.25f;
            const uint2 g2 = as_type<uint2>(iq2xxs_grid[blk[2u + 8u * ib + l]]);
            const uchar s = ksigns_iq2xs[(aux >> (7u * l)) & 127u];
            const float4 wa = iq_apply_sign4(float4(as_type<uchar4>(g2.x)), s, uint4(1u, 2u, 4u, 8u));
            const float4 wc = iq_apply_sign4(float4(as_type<uchar4>(g2.y)), s, uint4(16u, 32u, 64u, 128u));
            for (int b = 0; b < B; ++b) acc[r][b] += db * (dot(wa, xa[b]) + dot(wc, xc[b]));
        }
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

template <int B, int R>
static inline void rows_dot_iq3s(IqRowMat M, thread const XRow (&xs)[B], uint lane, thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    const uint ib = lane >> 2, l = lane & 3u;
    for (uint g = lane; g < M.k / 8u; g += 32u) {
        float4 xa[B], xc[B];
        iq_load_x_nosum<B>(xs, g, xa, xc);
        const uint sb_off = (g >> 5) * 110u;
        for (int r = 0; r < R; ++r) {
            device const uchar* blk = M.w + ulong(M.r0 + uint(r)) * M.rs + sb_off;
            const uchar sc = blk[106u + (ib >> 1)];
            const float db = h2f(blk) * float(1u + 2u * ((ib & 1u) ? (sc >> 4) : (sc & 0xFu)));
            const uint qh = blk[66u + ib];
            const uint ix = uint(*(device const ushort*)(blk + 2u + (ib << 3) + (l << 1)));
            const uint i1 = (ix & 0xFFu) | ((qh << (8u - (l << 1))) & 256u);
            const uint i2 = (ix >> 8) | ((qh << (7u - (l << 1))) & 256u);
            const uchar s = blk[74u + (ib << 2) + l];
            const float4 wa = iq_apply_sign4(float4(as_type<uchar4>(iq3s_grid[i1])), s, uint4(1u, 2u, 4u, 8u));
            const float4 wc = iq_apply_sign4(float4(as_type<uchar4>(iq3s_grid[i2])), s, uint4(16u, 32u, 64u, 128u));
            for (int b = 0; b < B; ++b) acc[r][b] += db * (dot(wa, xa[b]) + dot(wc, xc[b]));
        }
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

template <typename T, int B, int R>
struct RowsDotIq {
    static inline bool enabled() { return false; }
    static inline void run(IqRowMat, thread const XRow (&)[B], uint, thread float (&)[R][B]) {}
};

// clang-format off
#define ROWS_DOT_IQ(T, FN)                                                                             \
    template <int B, int R>                                                                            \
    struct RowsDotIq<T, B, R> {                                                                        \
        static inline bool enabled() { return true; }                                                  \
        static inline void run(IqRowMat M, thread const XRow (&xs)[B], uint lane,                      \
                               thread float (&acc)[R][B]) { FN<B, R>(M, xs, lane, acc); }              \
    };
// clang-format on
ROWS_DOT_IQ(IQ1S, rows_dot_iq1s)
ROWS_DOT_IQ(IQ1M, rows_dot_iq1m)
ROWS_DOT_IQ(IQ2XS, rows_dot_iq2xs)
ROWS_DOT_IQ(IQ2S, rows_dot_iq2s)
ROWS_DOT_IQ(IQ2XXS, rows_dot_iq2xxs)
ROWS_DOT_IQ(IQ3S, rows_dot_iq3s)
