// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Weight tile loaders for gemm.metal (included after GemmAt).

static inline half gemm_clamp_f16(float v) { return isfinite(v) ? half(clamp(v, -65504.f, 65504.f)) : half(v); }

static inline half4 gemm_clamp_f16_4(float4 v) {
    return half4(gemm_clamp_f16(v.x), gemm_clamp_f16(v.y), gemm_clamp_f16(v.z), gemm_clamp_f16(v.w));
}

template <typename T>
struct GemmDec {
    static inline void store(device const uchar* w, uint row, uint rs, uint g, threadgroup half4* dst) {
        float v[8];
        RowAt<T>::dec(w, row, rs, g, v);
        dst[0] = half4(half(v[0]), half(v[1]), half(v[2]), half(v[3]));
        dst[1] = half4(half(v[4]), half(v[5]), half(v[6]), half(v[7]));
    }
};

template <>
struct GemmDec<F16> {
    static inline void store(device const uchar* w, uint row, uint rs, uint g, threadgroup half4* dst) {
        device const half4* p = (device const half4*)(w + ulong(row) * rs + (g << 4));
        dst[0] = p[0], dst[1] = p[1];
    }
};

template <>
struct GemmDec<BF16> {
    static inline void store(device const uchar* w, uint row, uint rs, uint g, threadgroup half4* dst) {
        const uint4 v = *(device const uint4*)(w + ulong(row) * rs + (g << 4));
        dst[0] = half4(half(as_type<float>(v.x << 16)), half(as_type<float>(v.x & 0xFFFF0000u)),
                       half(as_type<float>(v.y << 16)), half(as_type<float>(v.y & 0xFFFF0000u)));
        dst[1] = half4(half(as_type<float>(v.z << 16)), half(as_type<float>(v.z & 0xFFFF0000u)),
                       half(as_type<float>(v.w << 16)), half(as_type<float>(v.w & 0xFFFF0000u)));
    }
};

static inline void gemm_k4_sc_mn(uint idx, uint s0, uint s1, uint s2, thread uint& sc, thread uint& mn) {
    const uint sh = (idx & 3u) << 3;
    sc = idx < 4u ? ((s0 >> sh) & 63u) : (((s2 >> sh) & 15u) | (((s0 >> (sh + 6u)) & 3u) << 4));
    mn = idx < 4u ? ((s1 >> sh) & 63u) : (((s2 >> (sh + 4u)) & 15u) | (((s1 >> (sh + 6u)) & 3u) << 4));
}

template <>
struct GemmDec<Q4K> {
    static inline void store(device const uchar* w, uint row, uint rs, uint g, threadgroup half4* dst) {
        device const uchar* blk = w + ulong(row) * rs + (g >> 5) * 144u;
        const uint j = g & 31u, c = j >> 3, h = (j >> 2) & 1u, sub = j & 3u, idx = (c << 1) | h;
        const half2 dm = *(device const half2*)blk;
        uint sc, mn;
        gemm_k4_sc_mn(idx, *(device const uint*)(blk + 4u), *(device const uint*)(blk + 8u),
                      *(device const uint*)(blk + 12u), sc, mn);
        const half dl = dm.x * half(sc), ml = -dm.y * half(mn);
        const uint2 q = *(device const uint2*)(blk + 16u + (c << 5) + (sub << 3));
        const uint s4 = h << 2;
        dst[0] = half4(as_type<uchar4>((q.x >> s4) & 0x0F0F0F0Fu)) * dl + ml;
        dst[1] = half4(as_type<uchar4>((q.y >> s4) & 0x0F0F0F0Fu)) * dl + ml;
    }
};

template <>
struct GemmDec<Q5K> {
    static inline void store(device const uchar* w, uint row, uint rs, uint g, threadgroup half4* dst) {
        device const uchar* blk = w + ulong(row) * rs + (g >> 5) * 176u;
        const uint j = g & 31u, c = j >> 3, h = (j >> 2) & 1u, sub = j & 3u, idx = (c << 1) | h;
        const half2 dm = *(device const half2*)blk;
        uint sc, mn;
        gemm_k4_sc_mn(idx, *(device const uint*)(blk + 4u), *(device const uint*)(blk + 8u),
                      *(device const uint*)(blk + 12u), sc, mn);
        const half dl = dm.x * half(sc), ml = -dm.y * half(mn);
        const uint2 q = *(device const uint2*)(blk + 48u + (c << 5) + (sub << 3));
        const uint2 qh = *(device const uint2*)(blk + 16u + (sub << 3));
        const uint s4 = h << 2;
        const uint lo = ((q.x >> s4) & 0x0F0F0F0Fu) | (((qh.x >> idx) & 0x01010101u) << 4);
        const uint hi = ((q.y >> s4) & 0x0F0F0F0Fu) | (((qh.y >> idx) & 0x01010101u) << 4);
        dst[0] = half4(as_type<uchar4>(lo)) * dl + ml;
        dst[1] = half4(as_type<uchar4>(hi)) * dl + ml;
    }
};

template <>
struct GemmDec<Q6K> {
    static inline void store(device const uchar* w, uint row, uint rs, uint g, threadgroup half4* dst) {
        device const uchar* blk = w + ulong(row) * rs + (g >> 5) * 210u;
        const uint j = g & 31u, n = j >> 4, v0 = (j & 15u) << 3, qq = v0 >> 5, l0 = v0 & 31u;
        const uint2 ql = load8_a2(blk + (n << 6) + ((qq & 1u) << 5) + l0);
        const uint2 qh = load8_a2(blk + 128u + (n << 5) + l0);
        const half d = *(device const half*)(blk + 208u) *
                       half(((device const char*)(blk + 192u + (n << 3)))[(l0 >> 4) + (qq << 1)]);
        const uint s4 = qq < 2u ? 0u : 4u, s2 = qq << 1;
        const uint lo = ((ql.x >> s4) & 0x0F0F0F0Fu) | (((qh.x >> s2) & 0x03030303u) << 4);
        const uint hi = ((ql.y >> s4) & 0x0F0F0F0Fu) | (((qh.y >> s2) & 0x03030303u) << 4);
        dst[0] = (half4(as_type<uchar4>(lo)) - half(32.h)) * d;
        dst[1] = (half4(as_type<uchar4>(hi)) - half(32.h)) * d;
    }
};

template <>
struct GemmDec<IQ4XS> {
    static inline void store(device const uchar* w, uint row, uint rs, uint g, threadgroup half4* dst) {
        device const uchar* blk = w + ulong(row) * rs + (g >> 5) * 136u;
        const uint j = g & 31u, ib = j >> 2, sub = j & 3u, s4 = sub < 2u ? 0u : 4u;
        const uint sh = uint(*(device const ushort*)(blk + 2u));
        const int ls = ((blk[4u + (ib >> 1)] >> ((ib & 1u) << 2)) & 0xFu) | (((sh >> (ib << 1)) & 3u) << 4);
        const half dl = *(device const half*)blk * half(ls - 32);
        const uint2 q = *(device const uint2*)(blk + 8u + (ib << 4) + ((sub & 1u) << 3));
        const uchar4 a = as_type<uchar4>((q.x >> s4) & 0x0F0F0F0Fu);
        const uchar4 c = as_type<uchar4>((q.y >> s4) & 0x0F0F0F0Fu);
        dst[0] = half4(kvalues_iq4nl[a.x], kvalues_iq4nl[a.y], kvalues_iq4nl[a.z], kvalues_iq4nl[a.w]) * dl;
        dst[1] = half4(kvalues_iq4nl[c.x], kvalues_iq4nl[c.y], kvalues_iq4nl[c.z], kvalues_iq4nl[c.w]) * dl;
    }
};

template <>
struct GemmDec<IQ4NL> {
    static inline void store(device const uchar* w, uint row, uint rs, uint g, threadgroup half4* dst) {
        device const uchar* blk = w + ulong(row) * rs + (g >> 2) * 18u;
        const uint sub = g & 3u, s4 = sub < 2u ? 0u : 4u;
        const half d = *(device const half*)blk;
        const uint2 q = load8_a2(blk + 2u + ((sub & 1u) << 3));
        const uchar4 a = as_type<uchar4>((q.x >> s4) & 0x0F0F0F0Fu);
        const uchar4 c = as_type<uchar4>((q.y >> s4) & 0x0F0F0F0Fu);
        dst[0] = half4(kvalues_iq4nl[a.x], kvalues_iq4nl[a.y], kvalues_iq4nl[a.z], kvalues_iq4nl[a.w]) * d;
        dst[1] = half4(kvalues_iq4nl[c.x], kvalues_iq4nl[c.y], kvalues_iq4nl[c.z], kvalues_iq4nl[c.w]) * d;
    }
};

template <typename T>
static inline void gemm_load_w(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                               threadgroup typename GemmElem<T>::type* ws) {
    for (uint i = tid; i < GM * GK / 8; i += GTH) {
        const uint r = i / (GK / 8), g = i % (GK / 8);
        threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + g * 8);
        if (r0 + r < P.rows)
            GemmDec<T>::store(w, r0 + r, P.row_bytes, k0 / 8 + g, dst);
        else
            dst[0] = half4(0.h), dst[1] = half4(0.h);
    }
}

template <>
inline void gemm_load_w<F32>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                             threadgroup float* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup float4* dst = (threadgroup float4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = float4(0.f), dst[1] = float4(0.f), dst[2] = float4(0.f), dst[3] = float4(0.f);
        return;
    }
    device const float4* src = (device const float4*)(w + ulong(r0 + r) * P.row_bytes + ((k0 + (h16 << 4)) << 2));
    dst[0] = src[0], dst[1] = src[1], dst[2] = src[2], dst[3] = src[3];
}

// GK = 32, GTH = 128 (2 threads per row, 16 weights/thread): one uint4 load and one header decode per thread.
template <>
inline void gemm_load_w<Q4K>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                             threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    const uint sb = k0 >> 8, j32 = (k0 >> 5) & 7u, c = j32 >> 1, h = j32 & 1u;
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + sb * 144u;
    const uint4 hdr = *(device const uint4*)blk;
    const half2 dm = as_type<half2>(hdr.x);
    uint sc, mn;
    gemm_k4_sc_mn(j32, hdr.y, hdr.z, hdr.w, sc, mn);
    const half dl = dm.x * half(sc), ml = -dm.y * half(mn);
    const uint4 q = *(device const uint4*)(blk + 16u + (c << 5) + (h16 << 4));
    const uint s4 = h << 2;
    dst[0] = half4(as_type<uchar4>((q.x >> s4) & 0x0F0F0F0Fu)) * dl + ml;
    dst[1] = half4(as_type<uchar4>((q.y >> s4) & 0x0F0F0F0Fu)) * dl + ml;
    dst[2] = half4(as_type<uchar4>((q.z >> s4) & 0x0F0F0F0Fu)) * dl + ml;
    dst[3] = half4(as_type<uchar4>((q.w >> s4) & 0x0F0F0F0Fu)) * dl + ml;
}

template <>
inline void gemm_load_w<Q80>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                             threadgroup float* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup float4* dst = (threadgroup float4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = float4(0.f), dst[1] = float4(0.f), dst[2] = float4(0.f), dst[3] = float4(0.f);
        return;
    }
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + (k0 >> 5) * 34u;
    const float d = float(*(device const half*)blk);
    const uint2 q0 = load8_a2(blk + 2u + (h16 << 4));
    const uint2 q1 = load8_a2(blk + 10u + (h16 << 4));
    dst[0] = float4(as_type<char4>(q0.x)) * d;
    dst[1] = float4(as_type<char4>(q0.y)) * d;
    dst[2] = float4(as_type<char4>(q1.x)) * d;
    dst[3] = float4(as_type<char4>(q1.y)) * d;
}

template <>
inline void gemm_load_w<Q80H>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                              threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + (k0 >> 5) * 34u;
    const half d = *(device const half*)blk;
    const uint2 q0 = load8_a2(blk + 2u + (h16 << 4));
    const uint2 q1 = load8_a2(blk + 10u + (h16 << 4));
    dst[0] = half4(as_type<char4>(q0.x)) * d;
    dst[1] = half4(as_type<char4>(q0.y)) * d;
    dst[2] = half4(as_type<char4>(q1.x)) * d;
    dst[3] = half4(as_type<char4>(q1.y)) * d;
}

template <>
inline void gemm_load_w<BF16>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                              threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    device const uint4* p = (device const uint4*)(w + ulong(r0 + r) * P.row_bytes + ((k0 + (h16 << 4)) << 1));
    const uint4 v0 = p[0], v1 = p[1];
    dst[0] = half4(half(as_type<float>(v0.x << 16)), half(as_type<float>(v0.x & 0xFFFF0000u)),
                   half(as_type<float>(v0.y << 16)), half(as_type<float>(v0.y & 0xFFFF0000u)));
    dst[1] = half4(half(as_type<float>(v0.z << 16)), half(as_type<float>(v0.z & 0xFFFF0000u)),
                   half(as_type<float>(v0.w << 16)), half(as_type<float>(v0.w & 0xFFFF0000u)));
    dst[2] = half4(half(as_type<float>(v1.x << 16)), half(as_type<float>(v1.x & 0xFFFF0000u)),
                   half(as_type<float>(v1.y << 16)), half(as_type<float>(v1.y & 0xFFFF0000u)));
    dst[3] = half4(half(as_type<float>(v1.z << 16)), half(as_type<float>(v1.z & 0xFFFF0000u)),
                   half(as_type<float>(v1.w << 16)), half(as_type<float>(v1.w & 0xFFFF0000u)));
}

template <>
inline void gemm_load_w<IQ4XS>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                               threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    const uint sb = k0 >> 8, ib = (k0 >> 5) & 7u, s4 = h16 << 2;
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + sb * 136u;
    const uint sh = uint(*(device const ushort*)(blk + 2u));
    const int ls = ((blk[4u + (ib >> 1)] >> ((ib & 1u) << 2)) & 0xFu) | (((sh >> (ib << 1)) & 3u) << 4);
    const half dl = *(device const half*)blk * half(ls - 32);
    // IQ4_XS blocks are 136 bytes (8 mod 16), so blk + 8u is only 8-byte aligned.
    const uint4 q = uint4(*(device const packed_uint4*)(blk + 8u + (ib << 4)));
    const uchar4 a0 = as_type<uchar4>((q.x >> s4) & 0x0F0F0F0Fu);
    const uchar4 a1 = as_type<uchar4>((q.y >> s4) & 0x0F0F0F0Fu);
    const uchar4 a2 = as_type<uchar4>((q.z >> s4) & 0x0F0F0F0Fu);
    const uchar4 a3 = as_type<uchar4>((q.w >> s4) & 0x0F0F0F0Fu);
    dst[0] = half4(kvalues_iq4nl[a0.x], kvalues_iq4nl[a0.y], kvalues_iq4nl[a0.z], kvalues_iq4nl[a0.w]) * dl;
    dst[1] = half4(kvalues_iq4nl[a1.x], kvalues_iq4nl[a1.y], kvalues_iq4nl[a1.z], kvalues_iq4nl[a1.w]) * dl;
    dst[2] = half4(kvalues_iq4nl[a2.x], kvalues_iq4nl[a2.y], kvalues_iq4nl[a2.z], kvalues_iq4nl[a2.w]) * dl;
    dst[3] = half4(kvalues_iq4nl[a3.x], kvalues_iq4nl[a3.y], kvalues_iq4nl[a3.z], kvalues_iq4nl[a3.w]) * dl;
}

template <>
inline void gemm_load_w<IQ3S>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                              threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    const uint sb = k0 >> 8, ib = (k0 >> 5) & 7u, l0 = h16 << 1;
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + sb * 110u;
    const uchar sc = blk[106u + (ib >> 1)];
    const half db = *(device const half*)blk * half(1u + 2u * ((ib & 1u) ? (sc >> 4) : (sc & 0xFu)));
    const uint qh = blk[66u + ib];
    for (uint t = 0; t < 2u; ++t) {
        const uint l = l0 + t;
        const uint ix = uint(*(device const ushort*)(blk + 2u + (ib << 3) + (l << 1)));
        const uint g1 = iq3s_grid[(ix & 0xFFu) | ((qh << (8u - (l << 1))) & 256u)];
        const uint g2 = iq3s_grid[(ix >> 8) | ((qh << (7u - (l << 1))) & 256u)];
        const uchar s = blk[74u + (ib << 2) + l];
        const half4 v1 = half4(as_type<uchar4>(g1)) * db, v2 = half4(as_type<uchar4>(g2)) * db;
        dst[t * 2u] = select(v1, -v1, (uint4(s) & uint4(1u, 2u, 4u, 8u)) != 0u);
        dst[t * 2u + 1u] = select(v2, -v2, (uint4(s) & uint4(16u, 32u, 64u, 128u)) != 0u);
    }
}

template <>
inline void gemm_load_w<NVFP4>(device const uchar* w, constant GemmParams& P, uint r0, uint k0, uint tid,
                               threadgroup half* ws) {
    const uint r = tid >> 1, h16 = tid & 1u;
    threadgroup half4* dst = (threadgroup half4*)(ws + r * GS + (h16 << 4));
    if (r0 + r >= P.rows) {
        dst[0] = half4(0.h), dst[1] = half4(0.h), dst[2] = half4(0.h), dst[3] = half4(0.h);
        return;
    }
    const uint sb = k0 >> 6, s = ((k0 >> 4) & 3u) + h16;
    device const uchar* blk = w + ulong(r0 + r) * P.row_bytes + sb * 36u;
    const half d = half(ue4m3_half(blk[s]));
    // NVFP4 blocks are 36 bytes (4 mod 8), so blk + 4u is only 4-byte aligned.
    const packed_uint2 q = *(device const packed_uint2*)(blk + 4u + (s << 3));
    const uint q0 = q[0], q1 = q[1];
    dst[0] = half4(kfp4_doubled[q0 & 15u], kfp4_doubled[(q0 >> 8) & 15u], kfp4_doubled[(q0 >> 16) & 15u],
                   kfp4_doubled[(q0 >> 24) & 15u]) *
             d;
    dst[1] = half4(kfp4_doubled[q1 & 15u], kfp4_doubled[(q1 >> 8) & 15u], kfp4_doubled[(q1 >> 16) & 15u],
                   kfp4_doubled[(q1 >> 24) & 15u]) *
             d;
    dst[2] = half4(kfp4_doubled[(q0 >> 4) & 15u], kfp4_doubled[(q0 >> 12) & 15u], kfp4_doubled[(q0 >> 20) & 15u],
                   kfp4_doubled[(q0 >> 28) & 15u]) *
             d;
    dst[3] = half4(kfp4_doubled[(q1 >> 4) & 15u], kfp4_doubled[(q1 >> 12) & 15u], kfp4_doubled[(q1 >> 20) & 15u],
                   kfp4_doubled[(q1 >> 28) & 15u]) *
             d;
}

#include "gemm_load_iq.metal"
