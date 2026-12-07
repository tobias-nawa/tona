// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Wide superblock/block fused decode-and-dot loops for Metal mat-vec kernels (mv, mvg, mve).
// Splits K-quant (Q4K, Q5K, Q6K), Q80, and F32 multi-row loops out of decode_dot.metal.
// Uses 8-lanes-per-superblock (4 superblocks = 1024 weights/SG-iter) when k >= 1024 and 16-lanes-per-superblock
// otherwise, hoisting x loads across R rows and using IEEE-754 0x6400u FP16 magic (zero u8->f32 i2f; free f16->f32
// FMA modifier on Apple AGX). Every token b in 0..B-1 executes identical arithmetic to preserve width bit-identity.

using XRow = device const float*;

struct Q4kX32 {
    float4 l0, l1, l2, l3, h0, h1, h2, h3;
    float sl, sh;
};

static inline Q4kX32 load_q4k_x32(device const float* xp) {
    device const float4* px = (device const float4*)xp;
    const float4 a0 = px[0], a1 = px[1], a2 = px[2], a3 = px[3];
    const float4 b0 = px[8], b1 = px[9], b2 = px[10], b3 = px[11];
    Q4kX32 v;
    v.sl = sum4((a0 + a1) + (a2 + a3));
    v.sh = sum4((b0 + b1) + (b2 + b3));
    v.l0 = float4(a0.x, a0.z, a1.x, a1.z);
    v.l1 = float4(a0.y, a0.w, a1.y, a1.w);
    v.l2 = float4(a2.x, a2.z, a3.x, a3.z);
    v.l3 = float4(a2.y, a2.w, a3.y, a3.w);
    v.h0 = float4(b0.x, b0.z, b1.x, b1.z) * (1.0f / 16.0f);
    v.h1 = float4(b0.y, b0.w, b1.y, b1.w) * (1.0f / 16.0f);
    v.h2 = float4(b2.x, b2.z, b3.x, b3.z) * (1.0f / 16.0f);
    v.h3 = float4(b2.y, b2.w, b3.y, b3.w) * (1.0f / 16.0f);
    return v;
}

static inline float q4k_dot32_b1(device const uchar* blk, uint c, uint q_off, thread const Q4kX32& xv) {
    const uint4 hdr = *(device const uint4*)blk;
    const half2 dm = as_type<half2>(hdr.x);
    uint sc0, mn0, sc1, mn1;
    k4_sc_mn(c << 1, hdr.y, hdr.z, hdr.w, sc0, mn0);
    k4_sc_mn((c << 1) | 1u, hdr.y, hdr.z, hdr.w, sc1, mn1);
    const float dl0 = float(dm.x) * float(sc0), ml0 = float(dm.y) * float(mn0) + 1024.0f * dl0;
    const float dl1 = float(dm.x) * float(sc1), ml1 = float(dm.y) * float(mn1) + 64.0f * dl1;
    const uint4 q = *(device const uint4*)(blk + q_off);
    const ushort4 q0 = as_type<ushort4>(q.xy), q1 = as_type<ushort4>(q.zw);
    const ushort4 q0h = q0 >> 8, q1h = q1 >> 8;
    float4 slo = float4(as_type<half4>((q0 & 0x000Fu) | 0x6400u)) * xv.l0;
    slo = fma(float4(as_type<half4>((q0h & 0x000Fu) | 0x6400u)), xv.l1, slo);
    slo = fma(float4(as_type<half4>((q1 & 0x000Fu) | 0x6400u)), xv.l2, slo);
    slo = fma(float4(as_type<half4>((q1h & 0x000Fu) | 0x6400u)), xv.l3, slo);
    float4 shi = float4(as_type<half4>((q0 & 0x00F0u) | 0x6400u)) * xv.h0;
    shi = fma(float4(as_type<half4>((q0h & 0x00F0u) | 0x6400u)), xv.h1, shi);
    shi = fma(float4(as_type<half4>((q1 & 0x00F0u) | 0x6400u)), xv.h2, shi);
    shi = fma(float4(as_type<half4>((q1h & 0x00F0u) | 0x6400u)), xv.h3, shi);
    return (dl0 * sum4(slo) - ml0 * xv.sl) + (dl1 * sum4(shi) - ml1 * xv.sh);
}

// Single-load 2-token Q4K 32-weight dot: loads the superblock once for two hoisted Q4kX32 vectors (bit-identical to
// b1).
static inline float2 q4k_dot32_b2(device const uchar* blk, uint c, uint q_off, thread const Q4kX32& x0,
                                  thread const Q4kX32& x1) {
    const uint4 hdr = *(device const uint4*)blk;
    const half2 dm = as_type<half2>(hdr.x);
    uint sc0, mn0, sc1, mn1;
    k4_sc_mn(c << 1, hdr.y, hdr.z, hdr.w, sc0, mn0);
    k4_sc_mn((c << 1) | 1u, hdr.y, hdr.z, hdr.w, sc1, mn1);
    const float dl0 = float(dm.x) * float(sc0), ml0 = float(dm.y) * float(mn0) + 1024.0f * dl0;
    const float dl1 = float(dm.x) * float(sc1), ml1 = float(dm.y) * float(mn1) + 64.0f * dl1;
    const uint4 q = *(device const uint4*)(blk + q_off);
    const ushort4 q0 = as_type<ushort4>(q.xy), q1 = as_type<ushort4>(q.zw);
    const ushort4 q0h = q0 >> 8, q1h = q1 >> 8;
    const half4 wl0 = as_type<half4>((q0 & 0x000Fu) | 0x6400u), wl1 = as_type<half4>((q0h & 0x000Fu) | 0x6400u);
    const half4 wl2 = as_type<half4>((q1 & 0x000Fu) | 0x6400u), wl3 = as_type<half4>((q1h & 0x000Fu) | 0x6400u);
    const half4 wh0 = as_type<half4>((q0 & 0x00F0u) | 0x6400u), wh1 = as_type<half4>((q0h & 0x00F0u) | 0x6400u);
    const half4 wh2 = as_type<half4>((q1 & 0x00F0u) | 0x6400u), wh3 = as_type<half4>((q1h & 0x00F0u) | 0x6400u);
    float4 s0 = fma(float4(wl3), x0.l3, fma(float4(wl2), x0.l2, fma(float4(wl1), x0.l1, float4(wl0) * x0.l0)));
    float4 h0 = fma(float4(wh3), x0.h3, fma(float4(wh2), x0.h2, fma(float4(wh1), x0.h1, float4(wh0) * x0.h0)));
    float4 s1 = fma(float4(wl3), x1.l3, fma(float4(wl2), x1.l2, fma(float4(wl1), x1.l1, float4(wl0) * x1.l0)));
    float4 h1 = fma(float4(wh3), x1.h3, fma(float4(wh2), x1.h2, fma(float4(wh1), x1.h1, float4(wh0) * x1.h0)));
    return float2((dl0 * sum4(s0) - ml0 * x0.sl) + (dl1 * sum4(h0) - ml1 * x0.sh),
                  (dl0 * sum4(s1) - ml0 * x1.sl) + (dl1 * sum4(h1) - ml1 * x1.sh));
}

// 8-lanes-per-superblock (32 weights/lane, 4 superblocks = 576 B/SG-iter) for Q4K in full FP32 with 0x6400u magic.
template <int B, int R>
static inline void rows_dot_q4k(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k, uint lane,
                                thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    const uint sb0 = lane >> 3, l8 = lane & 7u, c = l8 >> 1, hc = l8 & 1u, n_sb = k >> 8;
    const uint q_off = 16u + (c << 5) + (hc << 4), x_lo = (c << 6) + (hc << 4);
    for (uint sb = sb0; sb < n_sb; sb += 4u) {
        const uint xbase = (sb << 8) + x_lo;
        float4 l0[B], l1[B], l2[B], l3[B], h0[B], h1[B], h2[B], h3[B];
        float sl[B], sh[B];
        for (int b = 0; b < B; ++b) {
            device const float4* px = (device const float4*)(xs[b] + xbase);
            const float4 a0 = px[0], a1 = px[1], a2 = px[2], a3 = px[3];
            const float4 b0 = px[8], b1 = px[9], b2 = px[10], b3 = px[11];
            sl[b] = sum4((a0 + a1) + (a2 + a3));
            sh[b] = sum4((b0 + b1) + (b2 + b3));
            l0[b] = float4(a0.x, a0.z, a1.x, a1.z);
            l1[b] = float4(a0.y, a0.w, a1.y, a1.w);
            l2[b] = float4(a2.x, a2.z, a3.x, a3.z);
            l3[b] = float4(a2.y, a2.w, a3.y, a3.w);
            h0[b] = float4(b0.x, b0.z, b1.x, b1.z) * (1.0f / 16.0f);
            h1[b] = float4(b0.y, b0.w, b1.y, b1.w) * (1.0f / 16.0f);
            h2[b] = float4(b2.x, b2.z, b3.x, b3.z) * (1.0f / 16.0f);
            h3[b] = float4(b2.y, b2.w, b3.y, b3.w) * (1.0f / 16.0f);
        }
        for (int r = 0; r < R; ++r) {
            device const uchar* blk = w + ulong(r0 + uint(r)) * rs + sb * 144u;
            const uint4 hdr = *(device const uint4*)blk;
            const half2 dm = as_type<half2>(hdr.x);
            uint sc0, mn0, sc1, mn1;
            k4_sc_mn(c << 1, hdr.y, hdr.z, hdr.w, sc0, mn0);
            k4_sc_mn((c << 1) | 1u, hdr.y, hdr.z, hdr.w, sc1, mn1);
            const float dl0 = float(dm.x) * float(sc0), ml0 = float(dm.y) * float(mn0) + 1024.0f * dl0;
            const float dl1 = float(dm.x) * float(sc1), ml1 = float(dm.y) * float(mn1) + 64.0f * dl1;
            const uint4 q = *(device const uint4*)(blk + q_off);
            const ushort4 q0 = as_type<ushort4>(q.xy), q1 = as_type<ushort4>(q.zw);
            const ushort4 q0h = q0 >> 8, q1h = q1 >> 8;
            for (int b = 0; b < B; ++b) {
                float4 slo = float4(as_type<half4>((q0 & 0x000Fu) | 0x6400u)) * l0[b];
                slo = fma(float4(as_type<half4>((q0h & 0x000Fu) | 0x6400u)), l1[b], slo);
                slo = fma(float4(as_type<half4>((q1 & 0x000Fu) | 0x6400u)), l2[b], slo);
                slo = fma(float4(as_type<half4>((q1h & 0x000Fu) | 0x6400u)), l3[b], slo);
                float4 shi = float4(as_type<half4>((q0 & 0x00F0u) | 0x6400u)) * h0[b];
                shi = fma(float4(as_type<half4>((q0h & 0x00F0u) | 0x6400u)), h1[b], shi);
                shi = fma(float4(as_type<half4>((q1 & 0x00F0u) | 0x6400u)), h2[b], shi);
                shi = fma(float4(as_type<half4>((q1h & 0x00F0u) | 0x6400u)), h3[b], shi);
                acc[r][b] += (dl0 * sum4(slo) - ml0 * sl[b]) + (dl1 * sum4(shi) - ml1 * sh[b]);
            }
        }
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

// 16-lanes-per-superblock (16 weights/lane, 2 superblocks = 352 B/SG-iter) for Q5K with coalesced uint4 hdr.
template <int B, int R>
static inline void rows_dot_q5k(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k, uint lane,
                                thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    const uint sb0 = lane >> 4, l16 = lane & 15u, c = l16 >> 2, sub = l16 & 3u, n_sb = k >> 8;
    const uint q_off = 48u + (c << 5) + (sub << 3), qh_off = 16u + (sub << 3), x_lo = (c << 6) + (sub << 3);
    const uint b0 = c << 1, b1 = b0 | 1u;
    for (uint sb = sb0; sb < n_sb; sb += 2u) {
        const uint xbase = (sb << 8) + x_lo;
        float sl[B], sh[B];
        for (int b = 0; b < B; ++b) {
            device const float4* px = (device const float4*)(xs[b] + xbase);
            sl[b] = sum4(px[0]) + sum4(px[1]);
            sh[b] = sum4(px[8]) + sum4(px[9]);
        }
        for (int r = 0; r < R; ++r) {
            device const uchar* blk = w + ulong(r0 + uint(r)) * rs + sb * 176u;
            const uint4 hdr = *(device const uint4*)blk;
            const half2 dm = as_type<half2>(hdr.x);
            uint sc0, mn0, sc1, mn1;
            k4_sc_mn(b0, hdr.y, hdr.z, hdr.w, sc0, mn0);
            k4_sc_mn(b1, hdr.y, hdr.z, hdr.w, sc1, mn1);
            const float dl0 = float(dm.x) * float(sc0), ml0 = float(dm.y) * float(mn0);
            const float dl1 = float(dm.x) * float(sc1), ml1 = float(dm.y) * float(mn1);
            const uint2 q = *(device const uint2*)(blk + q_off);
            const uint2 qh = *(device const uint2*)(blk + qh_off);
            for (int b = 0; b < B; ++b) {
                device const float4* px = (device const float4*)(xs[b] + xbase);
                const float dlo = dot(f4_u8((q.x & 0x0F0F0F0Fu) | (((qh.x >> b0) & 0x01010101u) << 4)), px[0]) +
                                  dot(f4_u8((q.y & 0x0F0F0F0Fu) | (((qh.y >> b0) & 0x01010101u) << 4)), px[1]);
                const float dhi = dot(f4_u8(((q.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> b1) & 0x01010101u) << 4)), px[8]) +
                                  dot(f4_u8(((q.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> b1) & 0x01010101u) << 4)), px[9]);
                acc[r][b] += (dl0 * dlo - ml0 * sl[b]) + (dl1 * dhi - ml1 * sh[b]);
            }
        }
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

// 8-lanes-per-superblock (32 weights/lane, 4 superblocks = 840 B/SG-iter) for Q6K with 0x6400u magic when k >= 1024.
template <int B, int R>
static inline void rows_dot_q6k_8(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k,
                                  uint lane, thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    const uint sb0 = lane >> 3, l8 = lane & 7u, n = l8 >> 2, qp = (l8 >> 1) & 1u, sub = l8 & 1u;
    const uint l0 = sub << 4, n_sb = k >> 8;
    const uint ql_off = (n << 6) + (qp << 5) + l0, qh_off = 128u + (n << 5) + l0;
    const uint sc_a = 192u + (n << 3) + (qp << 1) + sub, sc_b = 192u + (n << 3) + ((qp + 2u) << 1) + sub;
    const uint s2a = qp << 1, s2b = (qp + 2u) << 1, x_off = (n << 7) + (qp << 5) + l0;
    for (uint sb = sb0; sb < n_sb; sb += 4u) {
        const uint xbase = (sb << 8) + x_off;
        float4 a0[B], a1[B], a2[B], a3[B], b0[B], b1[B], b2[B], b3[B];
        float sa_x[B], sb_x[B];
        for (int b = 0; b < B; ++b) {
            device const float4* px = (device const float4*)(xs[b] + xbase);
            const float4 p0 = px[0], p1 = px[1], p2 = px[2], p3 = px[3];
            const float4 q0 = px[16], q1 = px[17], q2 = px[18], q3 = px[19];
            sa_x[b] = sum4((p0 + p1) + (p2 + p3));
            sb_x[b] = sum4((q0 + q1) + (q2 + q3));
            a0[b] = float4(p0.x, p0.z, p1.x, p1.z);
            a1[b] = float4(p0.y, p0.w, p1.y, p1.w);
            a2[b] = float4(p2.x, p2.z, p3.x, p3.z);
            a3[b] = float4(p2.y, p2.w, p3.y, p3.w);
            b0[b] = float4(q0.x, q0.z, q1.x, q1.z);
            b1[b] = float4(q0.y, q0.w, q1.y, q1.w);
            b2[b] = float4(q2.x, q2.z, q3.x, q3.z);
            b3[b] = float4(q2.y, q2.w, q3.y, q3.w);
        }
        for (int r = 0; r < R; ++r) {
            device const uchar* blk = w + ulong(r0 + uint(r)) * rs + sb * 210u;
            const float d = h2f(blk + 208u);
            const float da = d * float(((device const char*)blk)[sc_a]);
            const float db = d * float(((device const char*)blk)[sc_b]);
            const ushort4 ql0 = ushort4(*(device const packed_ushort4*)(blk + ql_off));
            const ushort4 ql1 = ushort4(*(device const packed_ushort4*)(blk + ql_off + 8u));
            const ushort4 qh0 = ushort4(*(device const packed_ushort4*)(blk + qh_off));
            const ushort4 qh1 = ushort4(*(device const packed_ushort4*)(blk + qh_off + 8u));
            const ushort4 ql0h = ql0 >> 8, ql1h = ql1 >> 8, qh0h = qh0 >> 8, qh1h = qh1 >> 8;
            for (int b = 0; b < B; ++b) {
                float4 sa = float4(as_type<half4>((ql0 & 0x000Fu) | (((qh0 >> s2a) & 0x0003u) << 4) | 0x6400u)) * a0[b];
                sa = fma(float4(as_type<half4>((ql0h & 0x000Fu) | (((qh0h >> s2a) & 0x0003u) << 4) | 0x6400u)), a1[b],
                         sa);
                sa =
                    fma(float4(as_type<half4>((ql1 & 0x000Fu) | (((qh1 >> s2a) & 0x0003u) << 4) | 0x6400u)), a2[b], sa);
                sa = fma(float4(as_type<half4>((ql1h & 0x000Fu) | (((qh1h >> s2a) & 0x0003u) << 4) | 0x6400u)), a3[b],
                         sa);
                float4 sbv =
                    float4(as_type<half4>(((ql0 >> 4) & 0x000Fu) | (((qh0 >> s2b) & 0x0003u) << 4) | 0x6400u)) * b0[b];
                sbv = fma(float4(as_type<half4>(((ql0h >> 4) & 0x000Fu) | (((qh0h >> s2b) & 0x0003u) << 4) | 0x6400u)),
                          b1[b], sbv);
                sbv = fma(float4(as_type<half4>(((ql1 >> 4) & 0x000Fu) | (((qh1 >> s2b) & 0x0003u) << 4) | 0x6400u)),
                          b2[b], sbv);
                sbv = fma(float4(as_type<half4>(((ql1h >> 4) & 0x000Fu) | (((qh1h >> s2b) & 0x0003u) << 4) | 0x6400u)),
                          b3[b], sbv);
                acc[r][b] += da * (sum4(sa) - 1056.0f * sa_x[b]) + db * (sum4(sbv) - 1056.0f * sb_x[b]);
            }
        }
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

// 16-lanes-per-superblock (16 weights/lane, 2 superblocks = 420 B/SG-iter) for Q6K when k < 1024 (keeps 32 lanes busy).
template <int B, int R>
static inline void rows_dot_q6k_16(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k,
                                   uint lane, thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    const uint sb0 = lane >> 4, l16 = lane & 15u, n = l16 >> 3, qq = (l16 >> 1) & 3u, half_q = l16 & 1u;
    const uint l0 = half_q << 4, n_sb = k >> 8;
    const uint ql_off = (n << 6) + ((qq & 1u) << 5) + l0, qh_off = 128u + (n << 5) + l0;
    const uint sc_off = 192u + (n << 3) + half_q + (qq << 1);
    const uint s4 = qq < 2u ? 0u : 4u, s2 = qq << 1, x_off = (n << 7) + (qq << 5) + l0;
    for (uint sb = sb0; sb < n_sb; sb += 2u) {
        const uint xbase = (sb << 8) + x_off;
        float4 x0[B], x1[B], x2[B], x3[B];
        float xsum[B];
        for (int b = 0; b < B; ++b) {
            device const float4* px = (device const float4*)(xs[b] + xbase);
            const float4 p0 = px[0], p1 = px[1], p2 = px[2], p3 = px[3];
            xsum[b] = sum4((p0 + p1) + (p2 + p3));
            x0[b] = float4(p0.x, p0.z, p1.x, p1.z);
            x1[b] = float4(p0.y, p0.w, p1.y, p1.w);
            x2[b] = float4(p2.x, p2.z, p3.x, p3.z);
            x3[b] = float4(p2.y, p2.w, p3.y, p3.w);
        }
        for (int r = 0; r < R; ++r) {
            device const uchar* blk = w + ulong(r0 + uint(r)) * rs + sb * 210u;
            const float d = h2f(blk + 208u) * float(((device const char*)blk)[sc_off]);
            const ushort4 ql0 = ushort4(*(device const packed_ushort4*)(blk + ql_off));
            const ushort4 ql1 = ushort4(*(device const packed_ushort4*)(blk + ql_off + 8u));
            const ushort4 qh0 = ushort4(*(device const packed_ushort4*)(blk + qh_off));
            const ushort4 qh1 = ushort4(*(device const packed_ushort4*)(blk + qh_off + 8u));
            const ushort4 ql0h = ql0 >> 8, ql1h = ql1 >> 8, qh0h = qh0 >> 8, qh1h = qh1 >> 8;
            for (int b = 0; b < B; ++b) {
                float4 s =
                    float4(as_type<half4>(((ql0 >> s4) & 0x000Fu) | (((qh0 >> s2) & 0x0003u) << 4) | 0x6400u)) * x0[b];
                s = fma(float4(as_type<half4>(((ql0h >> s4) & 0x000Fu) | (((qh0h >> s2) & 0x0003u) << 4) | 0x6400u)),
                        x1[b], s);
                s = fma(float4(as_type<half4>(((ql1 >> s4) & 0x000Fu) | (((qh1 >> s2) & 0x0003u) << 4) | 0x6400u)),
                        x2[b], s);
                s = fma(float4(as_type<half4>(((ql1h >> s4) & 0x000Fu) | (((qh1h >> s2) & 0x0003u) << 4) | 0x6400u)),
                        x3[b], s);
                acc[r][b] += d * (sum4(s) - 1056.0f * xsum[b]);
            }
        }
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

// Direct float4 F32 dot loop (8 floats/lane, hoisted x, zero v[8] staging, zero xsum).
template <int B, int R>
static inline void rows_dot_f32(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k, uint lane,
                                thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    for (uint g = lane; g < k / 8u; g += 32u) {
        float4 xa[B], xc[B];
        for (int b = 0; b < B; ++b) {
            device const float4* px = (device const float4*)(xs[b] + g * 8u);
            xa[b] = px[0], xc[b] = px[1];
        }
        for (int r = 0; r < R; ++r) {
            device const float4* wp = (device const float4*)(w + ulong(r0 + uint(r)) * rs + g * 32u);
            const float4 wa = wp[0], wc = wp[1];
            for (int b = 0; b < B; ++b) acc[r][b] += dot(wa, xa[b]) + dot(wc, xc[b]);
        }
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

// 32-lanes-per-superblock dot loop (used by generic types and small-k Q4K routed experts).
template <typename T, int B, int R>
static inline void rows_dot_fast32(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k,
                                   uint lane, thread float (&acc)[R][B]) {
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    for (uint g = lane; g < k / 8u; g += 32u) {
        float4 xa[B], xc[B];
        float xsum[B];
        for (int b = 0; b < B; ++b) {
            device const float4* xv = (device const float4*)(xs[b] + g * 8u);
            xa[b] = xv[0], xc[b] = xv[1];
            xsum[b] = sum4(xa[b]) + sum4(xc[b]);
        }
        for (int r = 0; r < R; ++r) FastDot<T, B>::add(w, r0 + uint(r), rs, g, xa, xc, xsum, acc[r]);
    }
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < B; ++b) acc[r][b] = simd_sum(acc[r][b]);
}

template <typename T, int B, int R>
struct RowsDotFast {
    static inline void run(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k, uint lane,
                           thread float (&acc)[R][B]) {
        rows_dot_fast32<T, B, R>(w, r0, rs, xs, k, lane, acc);
    }
};

template <int B, int R>
struct RowsDotFast<Q4K, B, R> {
    static inline void run(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k, uint lane,
                           thread float (&acc)[R][B]) {
        rows_dot_q4k<B, R>(w, r0, rs, xs, k, lane, acc);
    }
};

template <int B, int R>
struct RowsDotFast<Q5K, B, R> {
    static inline void run(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k, uint lane,
                           thread float (&acc)[R][B]) {
        rows_dot_q5k<B, R>(w, r0, rs, xs, k, lane, acc);
    }
};

template <int B, int R>
struct RowsDotFast<Q6K, B, R> {
    static inline void run(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k, uint lane,
                           thread float (&acc)[R][B]) {
        if (k >= 1024u)
            rows_dot_q6k_8<B, R>(w, r0, rs, xs, k, lane, acc);
        else
            rows_dot_q6k_16<B, R>(w, r0, rs, xs, k, lane, acc);
    }
};

template <int B, int R>
struct RowsDotFast<Q6KT, B, R> {
    static inline void run(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k, uint lane,
                           thread float (&acc)[R][B]) {
        rows_dot<Q6KT, B, R>(w, r0, rs, xs[0], k, lane, acc);
    }
};

template <int B, int R>
struct RowsDotFast<F32, B, R> {
    static inline void run(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k, uint lane,
                           thread float (&acc)[R][B]) {
        rows_dot_f32<B, R>(w, r0, rs, xs, k, lane, acc);
    }
};

template <typename T, int B, int R>
static inline void rows_dot_fast_at(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k,
                                    uint lane, thread float (&acc)[R][B]) {
    RowsDotFast<T, B, R>::run(w, r0, rs, xs, k, lane, acc);
}

template <typename T, int B, int R>
static inline void rows_dot_fast(device const uchar* w, uint r0, uint rs, device const float* x, uint k, uint lane,
                                 thread float (&acc)[R][B]) {
    XRow xs[B];
    for (int b = 0; b < B; ++b) xs[b] = x + ulong(b) * k;
    RowsDotFast<T, B, R>::run(w, r0, rs, xs, k, lane, acc);
}
