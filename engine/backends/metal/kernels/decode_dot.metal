// Fused decode-and-dot specializations for Metal mat-vec kernels (mv, mvs, mvg).
// Uses 8-lanes-per-superblock (4 superblocks = 1024 weights per simdgroup iteration) for K-quants and IQ3 types,
// and 2-lanes-per-block (16 weights per lane, both nibbles of one load) for IQ4_NL. Every token b in 0..B-1 executes
// the exact same arithmetic as B = 1, preserving width bit-identity under -fno-fast-math.

static inline float4 iq_sign4(float4 v, uchar s, uint4 bits) { return select(v, -v, (uint4(s) & bits) != 0u); }

static inline float4 f4_u8(uint u) { return float4(as_type<uchar4>(u)); }

static inline float sum4(float4 v) { return (v.x + v.y) + (v.z + v.w); }

// Default: decode 8 weights via RowAt<T> (used by F32, F16, BF16, Q80, NVFP4, Q6KT, IQ3XXSR).
template <typename T, int B>
static inline void dot8_row(device const uchar* w, uint row, uint rs, uint g, thread const float4 (&xa)[B],
                            thread const float4 (&xc)[B], thread const float (&xsum)[B], thread float (&acc)[B]) {
    (void)xsum;
    float v[8];
    RowAt<T>::dec(w, row, rs, g, v);
    const float4 wa = float4(v[0], v[1], v[2], v[3]), wc = float4(v[4], v[5], v[6], v[7]);
    for (int b = 0; b < B; ++b) acc[b] += dot(wa, xa[b]) + dot(wc, xc[b]);
}

static inline void k4_sc_mn(uint idx, uint s0, uint s1, uint s2, thread uint& sc, thread uint& mn) {
    const uint sh = (idx & 3u) << 3;
    sc = idx < 4u ? ((s0 >> sh) & 63u) : (((s2 >> sh) & 15u) | (((s0 >> (sh + 6u)) & 3u) << 4));
    mn = idx < 4u ? ((s1 >> sh) & 63u) : (((s2 >> (sh + 4u)) & 15u) | (((s1 >> (sh + 6u)) & 3u) << 4));
}

template <int B>
static inline void dot8_q4k(device const uchar* p, uint g, thread const float4 (&xa)[B], thread const float4 (&xc)[B],
                            thread const float (&xsum)[B], thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 5) * 144u;
    const uint j = g & 31u, c = j >> 3, h = (j >> 2) & 1u, sub = j & 3u, idx = (c << 1) | h;
    const uint4 hdr = *(device const uint4*)blk;
    const half2 dm = as_type<half2>(hdr.x);
    uint sc, mn;
    k4_sc_mn(idx, hdr.y, hdr.z, hdr.w, sc, mn);
    const float dl = float(dm.x) * float(sc), ml = float(dm.y) * float(mn) + 1024.0f * dl;
    const ushort4 q = as_type<ushort4>(*(device const uint2*)(blk + 16u + (c << 5) + (sub << 3)));
    const uint s4 = h << 2;
    const half4 we = as_type<half4>(((q >> s4) & 0x000Fu) | 0x6400u);
    const half4 wo = as_type<half4>(((q >> (s4 + 8u)) & 0x000Fu) | 0x6400u);
    for (int b = 0; b < B; ++b) {
        const float4 ev = float4(xa[b].x, xa[b].z, xc[b].x, xc[b].z);
        const float4 od = float4(xa[b].y, xa[b].w, xc[b].y, xc[b].w);
        acc[b] += dl * sum4(fma(float4(wo), od, float4(we) * ev)) - ml * xsum[b];
    }
}

template <int B>
static inline void dot8_q5k(device const uchar* p, uint g, thread const float4 (&xa)[B], thread const float4 (&xc)[B],
                            thread const float (&xsum)[B], thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 5) * 176u;
    const uint j = g & 31u, c = j >> 3, h = (j >> 2) & 1u, sub = j & 3u, idx = (c << 1) | h;
    const uint4 hdr = *(device const uint4*)blk;
    const half2 dm = as_type<half2>(hdr.x);
    uint sc, mn;
    k4_sc_mn(idx, hdr.y, hdr.z, hdr.w, sc, mn);
    const float dl = float(dm.x) * float(sc), ml = float(dm.y) * float(mn) + 1024.0f * dl;
    const ushort4 q = as_type<ushort4>(*(device const uint2*)(blk + 48u + (c << 5) + (sub << 3)));
    const ushort4 qh = as_type<ushort4>(*(device const uint2*)(blk + 16u + (sub << 3)));
    const uint s4 = h << 2;
    const half4 we = as_type<half4>((((q >> s4) & 0x000Fu) | (((qh >> idx) & 0x0001u) << 4)) | 0x6400u);
    const half4 wo = as_type<half4>((((q >> (s4 + 8u)) & 0x000Fu) | (((qh >> (idx + 8u)) & 0x0001u) << 4)) | 0x6400u);
    for (int b = 0; b < B; ++b) {
        const float4 ev = float4(xa[b].x, xa[b].z, xc[b].x, xc[b].z);
        const float4 od = float4(xa[b].y, xa[b].w, xc[b].y, xc[b].w);
        acc[b] += dl * sum4(fma(float4(wo), od, float4(we) * ev)) - ml * xsum[b];
    }
}

template <int B>
static inline void dot8_q6k(device const uchar* p, uint g, thread const float4 (&xa)[B], thread const float4 (&xc)[B],
                            thread const float (&xsum)[B], thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 5) * 210u;
    const uint j = g & 31u, n = j >> 4, v0 = (j & 15u) << 3, qq = v0 >> 5, l0 = v0 & 31u;
    const ushort4 ql = ushort4(*(device const packed_ushort4*)(blk + (n << 6) + ((qq & 1u) << 5) + l0));
    const ushort4 qh = ushort4(*(device const packed_ushort4*)(blk + 128u + (n << 5) + l0));
    const float d = h2f(blk + 208u) * float(((device const char*)(blk + 192u + (n << 3)))[(l0 >> 4) + (qq << 1)]);
    const uint s4 = qq < 2u ? 0u : 4u, s2 = qq << 1;
    const half4 we = as_type<half4>((((ql >> s4) & 0x000Fu) | (((qh >> s2) & 0x0003u) << 4)) | 0x6400u);
    const half4 wo = as_type<half4>((((ql >> (s4 + 8u)) & 0x000Fu) | (((qh >> (s2 + 8u)) & 0x0003u) << 4)) | 0x6400u);
    for (int b = 0; b < B; ++b) {
        const float4 ev = float4(xa[b].x, xa[b].z, xc[b].x, xc[b].z);
        const float4 od = float4(xa[b].y, xa[b].w, xc[b].y, xc[b].w);
        acc[b] += d * (sum4(fma(float4(wo), od, float4(we) * ev)) - 1056.0f * xsum[b]);
    }
}

template <int B>
static inline void dot8_iq4nl(device const uchar* p, uint g, thread const float4 (&xa)[B], thread const float4 (&xc)[B],
                              thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 2) * 18u;
    const uint sub = g & 3u, s4 = sub < 2u ? 0u : 4u;
    const float d = h2f(blk);
    const uint2 q = load8_a2(blk + 2u + ((sub & 1u) << 3));
    const uchar4 a = as_type<uchar4>((q.x >> s4) & 0x0F0F0F0Fu);
    const uchar4 c = as_type<uchar4>((q.y >> s4) & 0x0F0F0F0Fu);
    const float4 wa = float4(kvalues_iq4nl[a.x], kvalues_iq4nl[a.y], kvalues_iq4nl[a.z], kvalues_iq4nl[a.w]);
    const float4 wc = float4(kvalues_iq4nl[c.x], kvalues_iq4nl[c.y], kvalues_iq4nl[c.z], kvalues_iq4nl[c.w]);
    for (int b = 0; b < B; ++b) acc[b] += d * (dot(wa, xa[b]) + dot(wc, xc[b]));
}

template <int B>
static inline void dot8_iq4xs(device const uchar* p, uint g, thread const float4 (&xa)[B], thread const float4 (&xc)[B],
                              thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 5) * 136u;
    const uint j = g & 31u, ib = j >> 2, sub = j & 3u, s4 = sub < 2u ? 0u : 4u;
    const float d = h2f(blk);
    const uint sh = uint(*(device const ushort*)(blk + 2u));
    const int ls = ((blk[4u + (ib >> 1)] >> ((ib & 1u) << 2)) & 0xFu) | (((sh >> (ib << 1)) & 3u) << 4);
    const float dl = d * float(ls - 32);
    const uint2 q = *(device const uint2*)(blk + 8u + (ib << 4) + ((sub & 1u) << 3));
    const uchar4 a = as_type<uchar4>((q.x >> s4) & 0x0F0F0F0Fu);
    const uchar4 c = as_type<uchar4>((q.y >> s4) & 0x0F0F0F0Fu);
    const float4 wa = float4(kvalues_iq4nl[a.x], kvalues_iq4nl[a.y], kvalues_iq4nl[a.z], kvalues_iq4nl[a.w]);
    const float4 wc = float4(kvalues_iq4nl[c.x], kvalues_iq4nl[c.y], kvalues_iq4nl[c.z], kvalues_iq4nl[c.w]);
    for (int b = 0; b < B; ++b) acc[b] += dl * (dot(wa, xa[b]) + dot(wc, xc[b]));
}

template <int B>
static inline void dot8_iq3s(device const uchar* p, uint g, thread const float4 (&xa)[B], thread const float4 (&xc)[B],
                             thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 5) * 110u;
    const uint j = g & 31u, ib = j >> 2, l = j & 3u;
    const float d = h2f(blk);
    const uchar sc = blk[106u + (ib >> 1)];
    const float db = d * float(1u + 2u * ((ib & 1u) ? (sc >> 4) : (sc & 0xFu)));
    const uint qh = blk[66u + ib];
    const uint ix = uint(*(device const ushort*)(blk + 2u + (ib << 3) + (l << 1)));
    const uint i1 = (ix & 0xFFu) | ((qh << (8u - (l << 1))) & 256u);
    const uint i2 = (ix >> 8) | ((qh << (7u - (l << 1))) & 256u);
    const uchar s = blk[74u + (ib << 2) + l];
    const float4 wa = iq_sign4(f4_u8(iq3s_grid[i1]), s, uint4(1u, 2u, 4u, 8u));
    const float4 wc = iq_sign4(f4_u8(iq3s_grid[i2]), s, uint4(16u, 32u, 64u, 128u));
    for (int b = 0; b < B; ++b) acc[b] += db * (dot(wa, xa[b]) + dot(wc, xc[b]));
}

template <int B>
static inline void dot8_iq3xxs(device const uchar* p, uint g, thread const float4 (&xa)[B],
                               thread const float4 (&xc)[B], thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 5) * 98u;
    const uint j = g & 31u, ib = j >> 2, l = j & 3u;
    const float d = h2f(blk);
    const packed_ushort2 aw = *(device const packed_ushort2*)(blk + 66u + (ib << 2));
    const uint aux = uint(aw[0]) | (uint(aw[1]) << 16);
    const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
    const uchar s = ksigns_iq2xs[(aux >> (7u * l)) & 127u];
    const uint ix = uint(*(device const ushort*)(blk + 2u + (ib << 3) + (l << 1)));
    const float4 wa = iq_sign4(f4_u8(iq3xxs_grid[ix & 0xFFu]), s, uint4(1u, 2u, 4u, 8u));
    const float4 wc = iq_sign4(f4_u8(iq3xxs_grid[ix >> 8]), s, uint4(16u, 32u, 64u, 128u));
    for (int b = 0; b < B; ++b) acc[b] += db * (dot(wa, xa[b]) + dot(wc, xc[b]));
}

template <int B>
static inline void dot8_iq2xxs(device const uchar* p, uint g, thread const float4 (&xa)[B],
                               thread const float4 (&xc)[B], thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 5) * 66u;
    const uint j = g & 31u, ib = j >> 2, l = j & 3u;
    const float d = h2f(blk);
    const packed_ushort2 aw = *(device const packed_ushort2*)(blk + 6u + (ib << 3));
    const uint aux = uint(aw[0]) | (uint(aw[1]) << 16);
    const float db = d * (0.5f + float(aux >> 28)) * 0.25f;
    const ulong gr = iq2xxs_grid[blk[2u + (ib << 3) + l]];
    const uchar s = ksigns_iq2xs[(aux >> (7u * l)) & 127u];
    const float4 wa = iq_sign4(f4_u8(uint(gr)), s, uint4(1u, 2u, 4u, 8u));
    const float4 wc = iq_sign4(f4_u8(uint(gr >> 32)), s, uint4(16u, 32u, 64u, 128u));
    for (int b = 0; b < B; ++b) acc[b] += db * (dot(wa, xa[b]) + dot(wc, xc[b]));
}

template <int B>
static inline void dot8_iq2xs(device const uchar* p, uint g, thread const float4 (&xa)[B], thread const float4 (&xc)[B],
                              thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 5) * 74u;
    const uint j = g & 31u, ib = j >> 2, l = j & 3u;
    const float d = h2f(blk);
    const uchar sc = blk[66u + ib];
    const float db = d * (0.5f + float(l < 2u ? (sc & 0xFu) : (sc >> 4))) * 0.25f;
    const uint q = uint(*(device const ushort*)(blk + 2u + (j << 1)));
    const ulong gr = iq2xs_grid[q & 511u];
    const uchar s = ksigns_iq2xs[q >> 9];
    const float4 wa = iq_sign4(f4_u8(uint(gr)), s, uint4(1u, 2u, 4u, 8u));
    const float4 wc = iq_sign4(f4_u8(uint(gr >> 32)), s, uint4(16u, 32u, 64u, 128u));
    for (int b = 0; b < B; ++b) acc[b] += db * (dot(wa, xa[b]) + dot(wc, xc[b]));
}

template <int B>
static inline void dot8_iq2s(device const uchar* p, uint g, thread const float4 (&xa)[B], thread const float4 (&xc)[B],
                             thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 5) * 82u;
    const uint j = g & 31u, ib = j >> 2, l = j & 3u;
    const float d = h2f(blk);
    const uchar sc = blk[74u + ib];
    const float dl = d * (0.5f + float((sc >> ((l & 2u) << 1)) & 0xFu)) * 0.25f;
    const uint idx = blk[2u + (ib << 2) + l] | ((uint(blk[66u + ib]) << (8u - (l << 1))) & 0x300u);
    const ulong gr = iq2s_grid[idx];
    const uchar s = blk[34u + (ib << 2) + l];
    const float4 wa = iq_sign4(f4_u8(uint(gr)), s, uint4(1u, 2u, 4u, 8u));
    const float4 wc = iq_sign4(f4_u8(uint(gr >> 32)), s, uint4(16u, 32u, 64u, 128u));
    for (int b = 0; b < B; ++b) acc[b] += dl * (dot(wa, xa[b]) + dot(wc, xc[b]));
}

template <int B>
static inline void dot8_iq1s(device const uchar* p, uint g, thread const float4 (&xa)[B], thread const float4 (&xc)[B],
                             thread const float (&xsum)[B], thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 5) * 50u;
    const uint j = g & 31u, ib = j >> 2, l = j & 3u;
    const float d = h2f(blk);
    const uint qh = uint(*(device const ushort*)(blk + 34u + (ib << 1)));
    const float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    const uint idx = uint(blk[2u + j]) | (((qh >> (3u * l)) & 7u) << 8);
    const ulong gr = iq1s_grid[idx];
    const float4 wa = float4(as_type<char4>(uint(gr)));
    const float4 wc = float4(as_type<char4>(uint(gr >> 32)));
    for (int b = 0; b < B; ++b) acc[b] += dl * (dot(wa, xa[b]) + dot(wc, xc[b]) + delta * xsum[b]);
}

template <int B>
static inline void dot8_q20(device const uchar* p, uint g, thread const float4 (&xa)[B], thread const float4 (&xc)[B],
                            thread const float (&xsum)[B], thread float (&acc)[B]) {
    device const uchar* blk = p + (g >> 3) * 18u;
    const float d = h2f(blk);
    const uint q = uint(*(device const ushort*)(blk + 2u + ((g & 7u) << 1)));
    const float4 wa = float4(float(q & 3u), float((q >> 2) & 3u), float((q >> 4) & 3u), float((q >> 6) & 3u));
    const float4 wc = float4(float((q >> 8) & 3u), float((q >> 10) & 3u), float((q >> 12) & 3u), float((q >> 14) & 3u));
    for (int b = 0; b < B; ++b) acc[b] += d * ((dot(wa, xa[b]) + dot(wc, xc[b])) - xsum[b]);
}

template <typename T, int B>
struct FastDot {
    static inline void add(device const uchar* w, uint row, uint rs, uint g, thread const float4 (&xa)[B],
                           thread const float4 (&xc)[B], thread const float (&xsum)[B], thread float (&acc)[B]) {
        dot8_row<T, B>(w, row, rs, g, xa, xc, xsum, acc);
    }
};

#define FAST_DOT_SPEC(T, FN)                                                                                          \
    template <int B>                                                                                                  \
    struct FastDot<T, B> {                                                                                            \
        static inline void add(device const uchar* w, uint row, uint rs, uint g, thread const float4 (&xa)[B],        \
                               thread const float4 (&xc)[B], thread const float (&xsum)[B], thread float (&acc)[B]) { \
            FN<B>(w + ulong(row) * rs, g, xa, xc, xsum, acc);                                                         \
        }                                                                                                             \
    };
#define FAST_DOT_NOSUM(T, FN)                                                                                         \
    template <int B>                                                                                                  \
    struct FastDot<T, B> {                                                                                            \
        static inline void add(device const uchar* w, uint row, uint rs, uint g, thread const float4 (&xa)[B],        \
                               thread const float4 (&xc)[B], thread const float (&xsum)[B], thread float (&acc)[B]) { \
            (void)xsum;                                                                                               \
            FN<B>(w + ulong(row) * rs, g, xa, xc, acc);                                                               \
        }                                                                                                             \
    };

FAST_DOT_SPEC(Q4K, dot8_q4k)
FAST_DOT_SPEC(Q5K, dot8_q5k)
FAST_DOT_SPEC(Q6K, dot8_q6k)
FAST_DOT_NOSUM(IQ4NL, dot8_iq4nl)
FAST_DOT_NOSUM(IQ4XS, dot8_iq4xs)
FAST_DOT_NOSUM(IQ3S, dot8_iq3s)
FAST_DOT_NOSUM(IQ3XXS, dot8_iq3xxs)
FAST_DOT_NOSUM(IQ2XXS, dot8_iq2xxs)
FAST_DOT_NOSUM(IQ2XS, dot8_iq2xs)
FAST_DOT_NOSUM(IQ2S, dot8_iq2s)
FAST_DOT_SPEC(IQ1S, dot8_iq1s)
FAST_DOT_SPEC(Q20, dot8_q20)

using XRow = device const float*;

// 8-lanes-per-superblock (32 weights/lane, 4 superblocks = 576 B/SG-iter) for Q4K in full FP32 with IEEE-754
// 0x6400u FP16-magic dequant (zero u8->f32 i2f; free f16->f32 FMA modifier on Apple AGX).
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

// 16-lanes-per-superblock (16 weights/lane, 2 superblocks = 352 B/SG-iter) for Q5K in full FP32.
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
            const half2 dm = *(device const half2*)blk;
            const uint s0 = *(device const uint*)(blk + 4u);
            const uint s1 = *(device const uint*)(blk + 8u);
            const uint s2 = *(device const uint*)(blk + 12u);
            uint sc0, mn0, sc1, mn1;
            k4_sc_mn(b0, s0, s1, s2, sc0, mn0);
            k4_sc_mn(b1, s0, s1, s2, sc1, mn1);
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

// 16-lanes-per-superblock (16 weights/lane, 2 superblocks = 420 B/SG-iter) for Q6K in full FP32 with 0x6400u magic.
template <int B, int R>
static inline void rows_dot_q6k(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k, uint lane,
                                thread float (&acc)[R][B]) {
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

// 32-lanes-per-superblock dot loop (used by mvg and mve for Q4K so k = 512 keeps all 32 lanes active, MB = 4 avoids
// register spills, and B = 1..4 remain bit-identical).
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
        rows_dot_q6k<B, R>(w, r0, rs, xs, k, lane, acc);
    }
};

template <int B, int R>
struct RowsDotFast<Q6KT, B, R> {
    static inline void run(device const uchar* w, uint r0, uint rs, thread const XRow (&xs)[B], uint k, uint lane,
                           thread float (&acc)[R][B]) {
        rows_dot<Q6KT, B, R>(w, r0, rs, xs[0], k, lane, acc);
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
