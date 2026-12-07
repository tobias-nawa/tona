// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Coalesced 2-thread/row, 16-weight/thread FP16 GEMM weight loaders for F16, Q5K, Q6K, IQ4NL, IQ2XXS, IQ2XS, IQ2S,
// IQ1S, IQ1M, and IQ3XXS (included from gemm_load.metal). Eliminates the generic 8-weight float v[8] -> half fallback.

static inline half4 gemm_iq_sign4(half4 v, uchar s, uint4 bits) { return select(v, -v, (uint4(s) & bits) != 0u); }

template <>
inline void gemm_load_w<F16>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                             threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    device const half4* p = (device const half4*)(w + ulong(r0 + r) * P.row_bytes + ((k0 + (h16 << 4)) << 1));
    dst[0] = p[0], dst[1] = p[1], dst[2] = p[2], dst[3] = p[3];
}

template <>
inline void gemm_load_w<Q5K>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                             threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    const uint sb = k0 >> 8, j32 = (k0 >> 5) & 7u, c = j32 >> 1, h = j32 & 1u;
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + sb * 176u;
    const uint4 hdr = *(device const uint4*)blk;
    const half2 dm = as_type<half2>(hdr.x);
    uint sc, mn;
    gemm_k4_sc_mn(j32, hdr.y, hdr.z, hdr.w, sc, mn);
    const half dl = dm.x * half(sc), ml = -dm.y * half(mn);
    const uint4 q = *(device const uint4*)(blk + 48u + (c << 5) + (h16 << 4));
    const uint4 qh = *(device const uint4*)(blk + 16u + (h16 << 4));
    const uint s4 = h << 2;
    dst[0] = half4(as_type<uchar4>(((q.x >> s4) & 0x0F0F0F0Fu) | (((qh.x >> j32) & 0x01010101u) << 4))) * dl + ml;
    dst[1] = half4(as_type<uchar4>(((q.y >> s4) & 0x0F0F0F0Fu) | (((qh.y >> j32) & 0x01010101u) << 4))) * dl + ml;
    dst[2] = half4(as_type<uchar4>(((q.z >> s4) & 0x0F0F0F0Fu) | (((qh.z >> j32) & 0x01010101u) << 4))) * dl + ml;
    dst[3] = half4(as_type<uchar4>(((q.w >> s4) & 0x0F0F0F0Fu) | (((qh.w >> j32) & 0x01010101u) << 4))) * dl + ml;
}

template <>
inline void gemm_load_w<Q6K>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                             threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    const uint sb = k0 >> 8, j32 = (k0 >> 5) & 7u, n = j32 >> 2, qq = j32 & 3u, l0 = h16 << 4;
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + sb * 210u;
    const half d =
        *(device const half*)(blk + 208u) * half(((device const char*)(blk + 192u + (n << 3)))[h16 + (qq << 1)]);
    const uint ql_off = (n << 6) + ((qq & 1u) << 5) + l0, qh_off = 128u + (n << 5) + l0;
    const uint2 ql0 = load8_a2(blk + ql_off), ql1 = load8_a2(blk + ql_off + 8u);
    const uint2 qh0 = load8_a2(blk + qh_off), qh1 = load8_a2(blk + qh_off + 8u);
    const uint s4 = qq < 2u ? 0u : 4u, s2 = qq << 1;
    dst[0] = (half4(as_type<uchar4>(((ql0.x >> s4) & 0x0F0F0F0Fu) | (((qh0.x >> s2) & 0x03030303u) << 4))) - 32.h) * d;
    dst[1] = (half4(as_type<uchar4>(((ql0.y >> s4) & 0x0F0F0F0Fu) | (((qh0.y >> s2) & 0x03030303u) << 4))) - 32.h) * d;
    dst[2] = (half4(as_type<uchar4>(((ql1.x >> s4) & 0x0F0F0F0Fu) | (((qh1.x >> s2) & 0x03030303u) << 4))) - 32.h) * d;
    dst[3] = (half4(as_type<uchar4>(((ql1.y >> s4) & 0x0F0F0F0Fu) | (((qh1.y >> s2) & 0x03030303u) << 4))) - 32.h) * d;
}

template <>
inline void gemm_load_w<IQ4NL>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                               threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + (k0 >> 5) * 18u;
    const half d = *(device const half*)blk;
    const uint2 q0 = load8_a2(blk + 2u), q1 = load8_a2(blk + 10u);
    const uint s4 = h16 << 2;
    const uchar4 a0 = as_type<uchar4>((q0.x >> s4) & 0x0F0F0F0Fu), a1 = as_type<uchar4>((q0.y >> s4) & 0x0F0F0F0Fu);
    const uchar4 a2 = as_type<uchar4>((q1.x >> s4) & 0x0F0F0F0Fu), a3 = as_type<uchar4>((q1.y >> s4) & 0x0F0F0F0Fu);
    dst[0] = half4(kvalues_iq4nl[a0.x], kvalues_iq4nl[a0.y], kvalues_iq4nl[a0.z], kvalues_iq4nl[a0.w]) * d;
    dst[1] = half4(kvalues_iq4nl[a1.x], kvalues_iq4nl[a1.y], kvalues_iq4nl[a1.z], kvalues_iq4nl[a1.w]) * d;
    dst[2] = half4(kvalues_iq4nl[a2.x], kvalues_iq4nl[a2.y], kvalues_iq4nl[a2.z], kvalues_iq4nl[a2.w]) * d;
    dst[3] = half4(kvalues_iq4nl[a3.x], kvalues_iq4nl[a3.y], kvalues_iq4nl[a3.z], kvalues_iq4nl[a3.w]) * d;
}

template <>
inline void gemm_load_w<IQ2XXS>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                                threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    const uint sb = k0 >> 8, ib = (k0 >> 5) & 7u, l0 = h16 << 1;
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + sb * 66u;
    const uint aux = rd32(blk + 2u + 8u * ib + 4u);
    const half db = *(device const half*)blk * half(0.5f + float(aux >> 28)) * 0.25h;
    for (uint t = 0; t < 2u; ++t) {
        const uint l = l0 + t;
        const uint2 g2 = as_type<uint2>(iq2xxs_grid[blk[2u + 8u * ib + l]]);
        const uchar s = ksigns_iq2xs[(aux >> (7u * l)) & 127u];
        dst[t * 2u] = gemm_iq_sign4(half4(as_type<uchar4>(g2.x)) * db, s, uint4(1u, 2u, 4u, 8u));
        dst[t * 2u + 1u] = gemm_iq_sign4(half4(as_type<uchar4>(g2.y)) * db, s, uint4(16u, 32u, 64u, 128u));
    }
}

template <>
inline void gemm_load_w<IQ2XS>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                               threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    const uint sb = k0 >> 8, ib = (k0 >> 5) & 7u, l0 = h16 << 1;
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + sb * 74u;
    const uchar sc = blk[66u + ib];
    const half db = *(device const half*)blk * half(0.5f + float(h16 == 0u ? (sc & 0xfu) : (sc >> 4))) * 0.25h;
    for (uint t = 0; t < 2u; ++t) {
        const uint l = l0 + t;
        const uint q = uint(*(device const ushort*)(blk + 2u + (ib << 3) + (l << 1)));
        const uint2 g2 = as_type<uint2>(iq2xs_grid[q & 511u]);
        const uchar s = ksigns_iq2xs[q >> 9];
        dst[t * 2u] = gemm_iq_sign4(half4(as_type<uchar4>(g2.x)) * db, s, uint4(1u, 2u, 4u, 8u));
        dst[t * 2u + 1u] = gemm_iq_sign4(half4(as_type<uchar4>(g2.y)) * db, s, uint4(16u, 32u, 64u, 128u));
    }
}

template <>
inline void gemm_load_w<IQ2S>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                              threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    const uint sb = k0 >> 8, ib = (k0 >> 5) & 7u, l0 = h16 << 1;
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + sb * 82u;
    const uchar sc = blk[74u + ib];
    const half dl = *(device const half*)blk * half(0.5f + float((sc >> (4u * h16)) & 0xfu)) * 0.25h;
    const uint qh = uint(blk[66u + ib]);
    for (uint t = 0; t < 2u; ++t) {
        const uint l = l0 + t;
        const uint idx = uint(blk[2u + (ib << 2) + l]) | ((qh << (8u - 2u * l)) & 0x300u);
        const uint2 g2 = as_type<uint2>(iq2s_grid[idx]);
        const uchar s = blk[34u + (ib << 2) + l];
        dst[t * 2u] = gemm_iq_sign4(half4(as_type<uchar4>(g2.x)) * dl, s, uint4(1u, 2u, 4u, 8u));
        dst[t * 2u + 1u] = gemm_iq_sign4(half4(as_type<uchar4>(g2.y)) * dl, s, uint4(16u, 32u, 64u, 128u));
    }
}

template <>
inline void gemm_load_w<IQ1S>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                              threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    const uint sb = k0 >> 8, ib = (k0 >> 5) & 7u, l0 = h16 << 1;
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + sb * 50u;
    const uint qh = uint(*(device const ushort*)(blk + 34u + 2u * ib));
    const half dl = *(device const half*)blk * half(2u * ((qh >> 12) & 7u) + 1u);
    const half delta = (qh & 0x8000u) ? -0.125h : 0.125h;
    for (uint t = 0; t < 2u; ++t) {
        const uint l = l0 + t;
        const uint idx = uint(blk[2u + (ib << 2) + l]) | (((qh >> (3u * l)) & 7u) << 8);
        const uint2 g2 = as_type<uint2>(iq1s_grid[idx]);
        dst[t * 2u] = (half4(as_type<char4>(g2.x)) + delta) * dl;
        dst[t * 2u + 1u] = (half4(as_type<char4>(g2.y)) + delta) * dl;
    }
}

template <>
inline void gemm_load_w<IQ1M>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                              threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    const uint sb = k0 >> 8, ib = (k0 >> 5) & 7u, l0 = h16 << 1;
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + sb * 56u;
    const ushort4 sc = ushort4(*(device const packed_ushort4*)(blk + 48u));
    const ushort s16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
    const uint sh = 6u * (ib & 1u) + 3u * h16;
    const half dl = as_type<half>(s16) * half(2u * ((uint(sc[ib >> 1]) >> sh) & 7u) + 1u);
    const uint qhb = uint(blk[32u + 2u * ib + h16]);
    for (uint t = 0; t < 2u; ++t) {
        const uint l = l0 + t, nib = (t == 1u) ? (qhb >> 4) : (qhb & 0xFu);
        const uint idx = uint(blk[(ib << 2) + l]) | ((nib & 7u) << 8);
        const half delta = (nib & 8u) ? -0.125h : 0.125h;
        const uint2 g2 = as_type<uint2>(iq1s_grid[idx]);
        dst[t * 2u] = (half4(as_type<char4>(g2.x)) + delta) * dl;
        dst[t * 2u + 1u] = (half4(as_type<char4>(g2.y)) + delta) * dl;
    }
}

template <>
inline void gemm_load_w<IQ3XXS>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                                threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    const uint sb = k0 >> 8, ib = (k0 >> 5) & 7u, l0 = h16 << 1;
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + sb * 98u;
    const packed_ushort2 aw = *(device const packed_ushort2*)(blk + 66u + (ib << 2));
    const uint aux = uint(aw[0]) | (uint(aw[1]) << 16);
    const half db = *(device const half*)blk * half(0.5f + float(aux >> 28)) * 0.5h;
    for (uint t = 0; t < 2u; ++t) {
        const uint l = l0 + t;
        const uchar s = ksigns_iq2xs[(aux >> (7u * l)) & 127u];
        const uint ix = uint(*(device const ushort*)(blk + 2u + (ib << 3) + (l << 1)));
        const half4 v1 = half4(as_type<uchar4>(iq3xxs_grid[ix & 0xFFu])) * db;
        const half4 v2 = half4(as_type<uchar4>(iq3xxs_grid[ix >> 8])) * db;
        dst[t * 2u] = gemm_iq_sign4(v1, s, uint4(1u, 2u, 4u, 8u));
        dst[t * 2u + 1u] = gemm_iq_sign4(v2, s, uint4(16u, 32u, 64u, 128u));
    }
}
