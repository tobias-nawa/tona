// Matrix products of the prefill: Y[t][r] = sum_k W[r][k] X[t][k] for T tokens over any decoded weight type, on the
// 8x8 matrix units (simdgroup_half8x8 inputs with simdgroup_float8x8 accumulation). Storing the 64x32 weight and token
// tiles in half cuts threadgroup memory from 18.4 KB to 9.5 KB (allowing 3 threadgroups per Apple GPU core instead of
// 1), halves shared-memory bandwidth, and eliminates the scalar transpose in gemm_load_x via simdgroup_load transpose.
// Every output element is reduced over K alone, in a fixed order, and never across tokens: a token's result does not
// depend on which other tokens share its tile, so where a prefill is cut does not matter (docs/use/prompt-cache.md).

constant constexpr uint GM = 64;      // weight rows per threadgroup
constant constexpr uint GT = 64;      // tokens per threadgroup
constant constexpr uint GTH = 128;    // threads per threadgroup: 4 simdgroups (4x4 tiles each)
constant constexpr uint GK = 32;      // K per step (keeps threadgroup memory at 10.5 KB -> 3 TGs/core)
constant constexpr uint GS = GK + 8;  // row stride in threadgroup memory (halfs): 16-byte aligned, bank-conflict free

// Keep F32 and Q8_0 in FP32 so synthetic <1e-4 unit tests stay exact; all lower-bit quantized types stage in FP16.
template <typename T>
struct GemmElem {
    using type = half;
};
template <>
struct GemmElem<F32> {
    using type = float;
};
template <>
struct GemmElem<Q80> {
    using type = float;
};

// Threadgroup memory of a tile and the source and target row of each of its tokens (-1: no token)
template <typename E = half>
struct GemmTg {
    threadgroup E* ws;  // [row][k]
    threadgroup E* xs;  // [token][k]
    threadgroup int* xr;
    threadgroup int* yr;
};

struct GemmAt {
    uint r0, tid, sg, lane;
    bool contig;  // token j of the tile is row yr[0] + j for all valid j: direct stores
};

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
    const half2 dm = *(device const half2*)blk;
    uint sc, mn;
    gemm_k4_sc_mn(j32, *(device const uint*)(blk + 4u), *(device const uint*)(blk + 8u),
                  *(device const uint*)(blk + 12u), sc, mn);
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
    const uint4 q = *(device const uint4*)(blk + 8u + (ib << 4));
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
    const uint2 q = *(device const uint2*)(blk + 4u + (s << 3));
    const uint q0 = q.x, q1 = q.y;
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

template <typename E>
static inline void gemm_load_x(device const float* x, constant GemmParams& P, uint k0, uint tid, GemmTg<E> m) {
    const uint t = tid >> 1, h16 = tid & 1u;
    const int row = m.xr[t];
    threadgroup vec<E, 4>* dst = (threadgroup vec<E, 4>*)(m.xs + t * GS + (h16 << 4));
    if (row >= 0) {
        device const float4* src = (device const float4*)(x + ulong(row) * P.k + k0 + (h16 << 4));
        dst[0] = vec<E, 4>(src[0]), dst[1] = vec<E, 4>(src[1]), dst[2] = vec<E, 4>(src[2]), dst[3] = vec<E, 4>(src[3]);
    } else {
        dst[0] = vec<E, 4>(0), dst[1] = vec<E, 4>(0), dst[2] = vec<E, 4>(0), dst[3] = vec<E, 4>(0);
    }
}

// The 8x8 result block (rows r ... r + 7, tile tokens j ... j + 7) into y[row][r]; blocks on the edge or with scattered
// rows go through threadgroup memory
template <typename E>
static inline void gemm_store(simdgroup_float8x8 c, device float* y, constant GemmParams& P, uint2 at, GemmTg<E> m,
                              GemmAt a) {
    const uint r = at.x, j = at.y;
    if (a.contig && r + 8 <= P.rows && m.yr[j + 7] >= 0) {
        simdgroup_store(c, y + ulong(m.yr[j]) * P.rows + r, P.rows, ulong2(0, 0), true);
        return;
    }
    threadgroup float* stage = (threadgroup float*)m.ws + a.sg * 64;
    simdgroup_store(c, stage, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = a.lane; e < 64; e += 32) {
        const int row = m.yr[j + e % 8];
        if (r + e / 8 < P.rows && row >= 0) y[ulong(row) * P.rows + r + e / 8] = stage[e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// 4 simdgroups: simdgroup s takes rows (s / 2) * 32 ... + 32 and tokens (s % 2) * 32 ... + 32 of the tile
template <typename T>
static inline void gemm_body(device const uchar* w, device const float* x, device float* y, constant GemmParams& P,
                             GemmTg<typename GemmElem<T>::type> m, GemmAt a) {
    using E = typename GemmElem<T>::type;
    const uint mr = (a.sg / 2) * 32, mt = (a.sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // xr, yr written
    const bool busy = m.xr[mt] >= 0;                  // tokens fill a tile from its start
    for (uint k0 = 0; k0 < P.k; k0 += GK) {
        gemm_load_w<T>(w, P, a.r0, k0, a.tid, m.ws);
        gemm_load_x(x, P, k0, a.tid, m);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; busy && kk < GK; kk += 8) {
            simdgroup_matrix<E, 8, 8> wa[4], xb[4];
            for (int i = 0; i < 4; ++i) simdgroup_load(wa[i], m.ws + (mr + i * 8) * GS + kk, GS);
            for (int j = 0; j < 4; ++j) simdgroup_load(xb[j], m.xs + (mt + j * 8) * GS + kk, GS, ulong2(0, 0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], wa[i], xb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4 && busy; ++i)
        for (int j = 0; j < 4; ++j) gemm_store(acc[i][j], y, P, uint2(a.r0 + mr + i * 8, mt + j * 8), m, a);
}

// Dense: tokens t0 ... t0 + 63 of x and y
template <typename T>
kernel void gemm(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                 device float* y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    using E = typename GemmElem<T>::type;
    threadgroup E ws[GM * GS], xs[GT * GS];
    threadgroup int xr[GT], yr[GT];
    if (tid < GT) xr[tid] = yr[tid] = tg.y * GT + tid < P.tokens ? int(tg.y * GT + tid) : -1;
    gemm_body<T>(w, x, y, P, GemmTg<E>{ws, xs, xr, yr}, GemmAt{tg.x * GM, tid, sg, lane, true});
}

// Routed experts grouped by expert (tg.z): the tile takes slots off[e] + tg.y * 64 ... of the slot list perm
// (moe_group); slot s reads x row s / xdiv and writes y row s, with the weights of expert e
template <typename T>
kernel void gemmx(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                  device float* y [[buffer(2)]], device const int* off [[buffer(3)]],
                  device const int* perm [[buffer(4)]], constant GemmParams& P [[buffer(5)]],
                  uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const int first = off[tg.z] + int(tg.y * GT), n = off[tg.z + 1] - first;
    if (n <= 0) return;  // the whole threadgroup: no expert has a tile here
    using E = typename GemmElem<T>::type;
    threadgroup E ws[GM * GS], xs[GT * GS];
    threadgroup int xr[GT], yr[GT];
    if (tid < GT) {
        const int s = int(tid) < n ? perm[first + int(tid)] : -1;
        xr[tid] = s >= 0 ? s / int(P.xdiv) : -1;
        yr[tid] = s;
    }
    gemm_body<T>(w + ulong(tg.z) * P.ebytes, x, y, P, GemmTg<E>{ws, xs, xr, yr},
                 GemmAt{tg.x * GM, tid, sg, lane, false});
}

// Matrices of fewer than 16 rows (the gated reads' inject, 4 rows): a GEMM tile of 64 rows would idle 94 % of its
// work. Threadgroup per token, simdgroup per row; lane l sums the groups l, l + 32, ... and the lanes add in a fixed
// order, so a token's result does not depend on the other tokens.
template <typename T>
kernel void gemv_narrow(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                        device float* y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
                        uint t [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    if (sg >= P.rows) return;
    device const float4* xt = (device const float4*)(x + ulong(t) * P.k);
    float acc = 0.f;
    for (uint g = lane; g < P.k / 8; g += 32) {
        float v[8];
        RowAt<T>::dec(w, sg, P.row_bytes, g, v);
        acc += dot(float4(v[0], v[1], v[2], v[3]), xt[2 * g]) + dot(float4(v[4], v[5], v[6], v[7]), xt[2 * g + 1]);
    }
    acc = simd_sum(acc);
    if (lane == 0) y[ulong(t) * P.rows + sg] = acc;
}

// clang-format off
#define GEMM(T) \
    template [[host_name("gemm_" #T)]] kernel void gemm<T>(device const uchar*, device const float*, device float*, \
                                                           constant GemmParams&, uint2, uint, uint, uint); \
    template [[host_name("gemmx_" #T)]] kernel void gemmx<T>(device const uchar*, device const float*, device float*, \
        device const int*, device const int*, constant GemmParams&, uint3, uint, uint, uint); \
    template [[host_name("gemv_narrow_" #T)]] kernel void gemv_narrow<T>(device const uchar*, device const float*, \
        device float*, constant GemmParams&, uint, uint, uint);
GEMM(F32)
GEMM(F16)
GEMM(BF16)
GEMM(Q80)
GEMM(Q4K)
GEMM(Q5K)
GEMM(Q6K)
GEMM(IQ4XS)
GEMM(IQ4NL)
GEMM(IQ2XXS)
GEMM(IQ2XS)
GEMM(IQ2S)
GEMM(IQ1S)
GEMM(IQ3XXS)
GEMM(IQ3XXSR)
// tile type: dense matrices only, no expert GEMM
template [[host_name("gemm_Q6KT")]] kernel void gemm<Q6KT>(device const uchar*, device const float*, device float*,
                                                          constant GemmParams&, uint2, uint, uint, uint);
template [[host_name("gemv_narrow_Q6KT")]] kernel void gemv_narrow<Q6KT>(device const uchar*, device const float*,
                                                                        device float*, constant GemmParams&, uint, uint,
                                                                        uint);
GEMM(IQ3S)
GEMM(Q20)
GEMM(NVFP4)
// clang-format on
