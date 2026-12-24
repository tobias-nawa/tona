// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Decode attention per (part, KV head, token of the pass): a simdgroup per Q head of the KV head, all of them walking
// the part's cells together, so each K and V row comes from memory once and from the cache for the other Q heads.
// Online softmax per simdgroup; each lane holds hd / 32 elements of the output. The part size depends on the token's
// cell count alone (at least 32 cells, at most ATTN_GPARTS parts), never on the width of the pass, so every width
// gives the same bits. Default path (TONA_METAL_ATTN_LAZY=1) blocks 4 cells at a time with lazy max-rescaling and
// hardware fast::exp2 in log2 space (q pre-scaled by scale * log2(e), m converted back to natural log at store),
// cutting 64K attention time by 35-70 % on Apple M1 Max while keeping max diff ~3e-9 and exact width bit-identity.

struct AttnKvVec {
    float4 k0, k1, v0, v1;
};

struct AttnTokAcc {
    float4 q0, q1, a0, a1;
    float m, l;
};

constant float ATTN_LOG2E = 1.4426950408889634f;
constant float ATTN_LN2 = 0.6931471805599453f;

// KVM, the cache format: 0 f32, 1 IEEE f16, 2 int8 planes. An int8 plane holds per (cell, KV head) hd int8 values and
// then hd / 32 f32 scales (models/kv_int8.h rounding), hd * 9 / 8 bytes, so element offset `row` is byte row + row / 8.
// TWO is the 256-wide head (Ornith), else 128 (Bolt): a lane holds dims 4 * lane .. + 3 (and 128 + 4 * lane .. + 3),
// whose scale is the group lane / 8 (and 4 + lane / 8).
template <int KVM, bool TWO>
static inline void load_kv_half(device const void* buf, ulong row, uint lane, thread float4& x0, thread float4& x1) {
    if (KVM == 2) {
        constexpr uint hd = TWO ? 256u : 128u;
        device const uchar* b = (device const uchar*)buf + row + row / 8u;
        device const float* sc = (device const float*)(b + hd);
        x0 = float4(*(device const char4*)(b + 4u * lane)) * sc[lane / 8u];
        if (TWO) x1 = float4(*(device const char4*)(b + 128u + 4u * lane)) * sc[4u + lane / 8u];
    } else if (KVM == 1) {
        device const half4* h = (device const half4*)((device const half*)buf + row);
        x0 = float4(h[lane]);
        if (TWO) x1 = float4(h[lane + 32]);
    } else {
        device const float4* f = (device const float4*)((device const float*)buf + row);
        x0 = f[lane];
        if (TWO) x1 = f[lane + 32];
    }
}

template <int KVM, bool TWO>
static inline AttnKvVec load_kv_dyn(device const void* kc, device const void* vc, ulong row, uint lane) {
    float4 k0, k1 = float4(0.f), v0, v1 = float4(0.f);
    load_kv_half<KVM, TWO>(kc, row, lane, k0, k1);
    load_kv_half<KVM, TWO>(vc, row, lane, v0, v1);
    return {k0, k1, v0, v1};
}

template <bool TWO>
static inline void attend_step_lazy_v(thread AttnTokAcc& st, float s, float4 v0, float4 v1) {
    if (s > st.m) {
        const float corr = fast::exp2(st.m - s);
        st.l = st.l * corr + 1.0f;
        st.a0 = st.a0 * corr + v0;
        if (TWO) st.a1 = st.a1 * corr + v1;
        st.m = s;
    } else {
        const float p = fast::exp2(s - st.m);
        st.l += p;
        st.a0 += p * v0;
        if (TWO) st.a1 += p * v1;
    }
}

template <bool TWO>
static inline void attend_step_lazy(thread AttnTokAcc& st, AttnKvVec kv) {
    float d = dot(st.q0, kv.k0);
    if (TWO) d += dot(st.q1, kv.k1);
    attend_step_lazy_v<TWO>(st, simd_sum(d), kv.v0, kv.v1);
}

template <bool TWO>
static inline void attend_step_legacy(thread AttnTokAcc& st, AttnKvVec kv, float scale) {
    float d = dot(st.q0, kv.k0);
    if (TWO) d += dot(st.q1, kv.k1);
    const float s = simd_sum(d) * scale;
    const float mn = max(st.m, s), corr = exp(st.m - mn), p = exp(s - mn);
    st.l = st.l * corr + p;
    st.a0 = st.a0 * corr + p * kv.v0;
    if (TWO) st.a1 = st.a1 * corr + p * kv.v1;
    st.m = mn;
}

template <bool TWO>
static inline void store_tok_acc_dyn(device float* out, thread const AttnTokAcc& st, uint hd, uint lane) {
    for (uint j = 0; j < 4; ++j) out[4 * lane + j] = st.a0[j];
    if (TWO)
        for (uint j = 0; j < 4; ++j) out[4 * (lane + 32) + j] = st.a1[j];
    if (lane == 0) out[hd] = st.m, out[hd + 1] = st.l;
}

// 4-cell blocked online softmax step for B tokens on aligned cells [c_blk, c_blk + 4) (identical for B = 1 and B > 1).
// Preloads all 4 K rows and all 4 V rows into registers before reduction/accumulation for 4x memory-level parallelism.
template <int B, bool TWO, int KVM>
static inline void attend_bk4(thread AttnTokAcc (&st)[B], device const void* kc, device const void* vc,
                              constant AttnGParams& P, uint3 c_kvh_lane) {
    const uint c_blk = c_kvh_lane.x, kvh = c_kvh_lane.y, lane = c_kvh_lane.z;
    float4 k0[4], k1[4];
    for (uint k = 0; k < 4; ++k) {
        k1[k] = float4(0.f);
        load_kv_half<KVM, TWO>(kc, (ulong(c_blk + k) * P.nkv + kvh) * P.hd, lane, k0[k], k1[k]);
    }
    float sc[B][4];
    for (uint k = 0; k < 4; ++k) {
        for (int b = 0; b < B; ++b) {
            float d = dot(st[b].q0, k0[k]);
            if (TWO) d += dot(st[b].q1, k1[k]);
            sc[b][k] = simd_sum(d);
        }
    }
    float p4[B][4];
    for (int b = 0; b < B; ++b) {
        const float mb = max(max(sc[b][0], sc[b][1]), max(sc[b][2], sc[b][3]));
        if (mb > st[b].m) {
            const float corr = fast::exp2(st[b].m - mb);
            st[b].l *= corr;
            st[b].a0 *= corr;
            if (TWO) st[b].a1 *= corr;
            st[b].m = mb;
        }
        for (uint k = 0; k < 4; ++k) {
            const float pk = fast::exp2(sc[b][k] - st[b].m);
            p4[b][k] = pk;
            st[b].l += pk;
        }
    }
    float4 v0[4], v1[4];
    for (uint k = 0; k < 4; ++k) {
        v1[k] = float4(0.f);
        load_kv_half<KVM, TWO>(vc, (ulong(c_blk + k) * P.nkv + kvh) * P.hd, lane, v0[k], v1[k]);
    }
    for (uint k = 0; k < 4; ++k) {
        for (int b = 0; b < B; ++b) {
            st[b].a0 += p4[b][k] * v0[k];
            if (TWO) st[b].a1 += p4[b][k] * v1[k];
        }
    }
}

// Causal tail for BK=4 multi-token attention (span = {c_blk, n0, c1_max, kvh}): tokens covering [c_blk, c_blk+4)
// execute the exact same BK=4 math as attend_gpart at B=1, while tokens ending inside run 1-cell steps
template <int B, bool TWO, int KVM>
static inline void attend_tail_bk4(thread AttnTokAcc (&st)[B], device const void* kc, device const void* vc,
                                   constant AttnGParams& P, uint4 span, uint lane) {
    const uint c_blk = span.x, n0 = span.y, c1_max = span.z, kvh = span.w, rem = min(4u, c1_max - c_blk);
    float sc[B][4];
    for (uint k = 0; k < rem; ++k) {
        float4 k0, k1 = float4(0.f);
        load_kv_half<KVM, TWO>(kc, (ulong(c_blk + k) * P.nkv + kvh) * P.hd, lane, k0, k1);
        for (int b = 0; b < B; ++b) {
            if (c_blk + k >= n0 + uint(b)) continue;
            float d = dot(st[b].q0, k0);
            if (TWO) d += dot(st[b].q1, k1);
            sc[b][k] = simd_sum(d);
        }
    }
    float p4[B][4];
    for (int b = 0; b < B; ++b) {
        if (c_blk + 3 >= min(n0 + uint(b), c1_max)) continue;
        const float mb = max(max(sc[b][0], sc[b][1]), max(sc[b][2], sc[b][3]));
        if (mb > st[b].m) {
            const float corr = fast::exp2(st[b].m - mb);
            st[b].l *= corr;
            st[b].a0 *= corr;
            if (TWO) st[b].a1 *= corr;
            st[b].m = mb;
        }
        for (uint k = 0; k < 4; ++k) {
            const float pk = fast::exp2(sc[b][k] - st[b].m);
            p4[b][k] = pk;
            st[b].l += pk;
        }
    }
    for (uint k = 0; k < rem; ++k) {
        float4 v0, v1 = float4(0.f);
        load_kv_half<KVM, TWO>(vc, (ulong(c_blk + k) * P.nkv + kvh) * P.hd, lane, v0, v1);
        for (int b = 0; b < B; ++b) {
            const uint nb_lim = min(n0 + uint(b), c1_max);
            if (c_blk + k >= nb_lim) continue;
            if (c_blk + 3 < nb_lim) {
                st[b].a0 += p4[b][k] * v0;
                if (TWO) st[b].a1 += p4[b][k] * v1;
            } else {
                attend_step_lazy_v<TWO>(st[b], sc[b][k], v0, v1);
            }
        }
    }
}

// Single-token decode attention per (part, KV head, token); LAZY=true uses BK=4 + lazy rescale + fast::exp2
template <bool G, bool TWO, int KVM, bool LAZY>
kernel void attend_gpart(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                         device const void* vc [[buffer(2)]], device float* part [[buffer(3)]],
                         constant AttnGParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.z, kvh = tg.y, n = P.ncells + t, ps = attn_gpart_size(n), c0 = tg.x * ps;
    if (c0 >= n) return;
    const uint c1 = min(n, c0 + ps), h = kvh * (P.nh / P.nkv) + sg;
    const float qmul = LAZY ? (P.scale * ATTN_LOG2E) : 1.0f;
    device const float4* qh = (device const float4*)(q + t * P.qstride + h * (G ? 2 : 1) * P.hd);
    AttnTokAcc st[1] = {
        {qh[lane] * qmul, TWO ? qh[lane + 32] * qmul : float4(0.f), float4(0.f), float4(0.f), -INFINITY, 0.f}};
    uint c = c0;
    if (LAZY) {
        for (; c + 3 < c1; c += 4) attend_bk4<1, TWO, KVM>(st, kc, vc, P, uint3(c, kvh, lane));
        for (; c < c1; ++c)
            attend_step_lazy<TWO>(st[0], load_kv_dyn<KVM, TWO>(kc, vc, (ulong(c) * P.nkv + kvh) * P.hd, lane));
        if (st[0].m > -INFINITY) st[0].m *= ATTN_LN2;
    } else {
        for (; c < c1; ++c)
            attend_step_legacy<TWO>(st[0], load_kv_dyn<KVM, TWO>(kc, vc, (ulong(c) * P.nkv + kvh) * P.hd, lane),
                                    P.scale);
    }
    device float* out = part + ((ulong(t) * P.nh + h) * P.parts + tg.x) * (P.hd + 2);
    store_tok_acc_dyn<TWO>(out, st[0], P.hd, lane);
}

static inline float attn_tg_max(float v, threadgroup float* tmp, uint sg, uint lane) {
    v = simd_max(v);
    if (lane == 0) tmp[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = tmp[0];
    for (uint i = 1; i < 8; ++i) m = max(m, tmp[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return m;
}

// The parts of Q head tg.x of token tg.y, scaled to the common maximum, times sigmoid(gate) when G (as attend_djoin).
// Computes per-part weights once in parallel across threads and caches them in threadgroup memory (eliminating
// redundant per-thread exp() calls and metadata loads inside the head-dim accumulation loop).
template <bool G>
kernel void attend_gjoin(device const float* q [[buffer(0)]], device const float* part [[buffer(1)]],
                         device float* o [[buffer(2)]], constant AttnGParams& P [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_w[ATTN_GPARTS], sm_tmp[8];
    const uint h = tg.x, t = tg.y, n = P.ncells + t, ps = attn_gpart_size(n), parts = (n + ps - 1) / ps;
    const uint stride = P.hd + 2;
    device const float* ph = part + (ulong(t) * P.nh + h) * P.parts * stride;
    const float m_p = tid < parts ? ph[tid * stride + P.hd] : -INFINITY;
    const float mx = attn_tg_max(m_p, sm_tmp, sg, lane);
    const float w_p = (tid < parts && m_p > -INFINITY) ? fast::exp2((m_p - mx) * ATTN_LOG2E) : 0.f;
    if (tid < parts) sm_w[tid] = w_p;
    const float sum = tg_sum(tid < parts ? w_p * ph[tid * stride + P.hd + 1] : 0.f, sm_tmp, tid, sg, lane);
    const float inv_sum = 1.0f / sum;
    device const float* gate = q + t * P.qstride + h * 2 * P.hd + P.hd;
    for (uint i = tid; i < P.hd; i += 256) {
        float acc = 0.f;
        for (uint p = 0; p < parts; ++p) acc += sm_w[p] * ph[p * stride + i];
        o[(ulong(t) * P.nh + h) * P.hd + i] = G ? acc * inv_sum * sigmoidf(gate[i]) : acc * inv_sum;
    }
}

// Legacy per-cell multi-token decode loop (span = {c0, c1_all, c1_max, kvh}), used when TONA_METAL_ATTN_LAZY=0
template <int B, bool TWO, int KVM>
static inline void attend_legacy_m(thread AttnTokAcc (&st)[B], device const void* kc, device const void* vc,
                                   constant AttnGParams& P, uint4 span, uint lane) {
    const uint c0 = span.x, c1_all = span.y, c1_max = span.z, kvh = span.w;
    for (uint c = c0; c < c1_all; ++c) {
        const AttnKvVec kv = load_kv_dyn<KVM, TWO>(kc, vc, (ulong(c) * P.nkv + kvh) * P.hd, lane);
        for (int b = 0; b < B; ++b) attend_step_legacy<TWO>(st[b], kv, P.scale);
    }
    for (uint c = c1_all; c < c1_max; ++c) {
        const AttnKvVec kv = load_kv_dyn<KVM, TWO>(kc, vc, (ulong(c) * P.nkv + kvh) * P.hd, lane);
        for (int b = 0; b < B; ++b)
            if (c < P.ncells + uint(b)) attend_step_legacy<TWO>(st[b], kv, P.scale);
    }
}

// Multi-token decode attention per (part, KV head): shares each K and V cache read across B consecutive verify tokens
template <bool G, bool TWO, int B, int KVM, bool LAZY>
kernel void attend_gpart_m(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                           device const void* vc [[buffer(2)]], device float* part [[buffer(3)]],
                           constant AttnGParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint kvh = tg.y, n0 = P.ncells, n_max = n0 + uint(B - 1);
    const uint ps = attn_gpart_size(n0), c0 = tg.x * ps;
    if (c0 >= n_max) return;
    const uint c1_max = min(n_max, c0 + ps), c1_all = max(c0, min(n0, c1_max)), h = kvh * (P.nh / P.nkv) + sg;
    const float qmul = LAZY ? (P.scale * ATTN_LOG2E) : 1.0f;
    AttnTokAcc st[B];
    for (int b = 0; b < B; ++b) {
        device const float4* qh = (device const float4*)(q + ulong(b) * P.qstride + h * (G ? 2 : 1) * P.hd);
        st[b] = {qh[lane] * qmul, TWO ? qh[lane + 32] * qmul : float4(0.f), float4(0.f), float4(0.f), -INFINITY, 0.f};
    }
    if (LAZY) {
        uint c = c0;
        for (; c + 3 < c1_all; c += 4) attend_bk4<B, TWO, KVM>(st, kc, vc, P, uint3(c, kvh, lane));
        for (; c < c1_max; c += 4) attend_tail_bk4<B, TWO, KVM>(st, kc, vc, P, uint4(c, n0, c1_max, kvh), lane);
    } else {
        attend_legacy_m<B, TWO, KVM>(st, kc, vc, P, uint4(c0, c1_all, c1_max, kvh), lane);
    }
    for (int b = 0; b < B; ++b) {
        if (c0 >= n0 + uint(b)) continue;
        if (LAZY && st[b].m > -INFINITY) st[b].m *= ATTN_LN2;
        device float* out = part + ((ulong(b) * P.nh + h) * P.parts + tg.x) * (P.hd + 2);
        store_tok_acc_dyn<TWO>(out, st[b], P.hd, lane);
    }
}

// clang-format off
#define ATTEND_G(G, TWO, SUFFIX) \
    template [[host_name("attend_gpart" SUFFIX)]] kernel void attend_gpart<G, TWO, 0, true>(device const float*, \
        device const void*, device const void*, device float*, constant AttnGParams&, uint3, uint, uint); \
    template [[host_name("attend_gpart" SUFFIX "_f16")]] kernel void attend_gpart<G, TWO, 1, true>( \
        device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, \
        uint, uint); \
    template [[host_name("attend_gpart" SUFFIX "_legacy")]] kernel void attend_gpart<G, TWO, 0, false>( \
        device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, \
        uint, uint); \
    template [[host_name("attend_gpart" SUFFIX "_f16_legacy")]] kernel void attend_gpart<G, TWO, 1, false>( \
        device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, \
        uint, uint); \
    template [[host_name("attend_gpart" SUFFIX "_q8")]] kernel void attend_gpart<G, TWO, 2, true>( \
        device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, \
        uint, uint); \
    template [[host_name("attend_gjoin" SUFFIX)]] kernel void attend_gjoin<G>(device const float*, device const float*, \
        device float*, constant AttnGParams&, uint2, uint, uint, uint);
#define ATTEND_GM(G, TWO, SUFFIX, B) \
    template [[host_name("attend_gpart" SUFFIX "_m" #B)]] kernel void attend_gpart_m<G, TWO, B, 0, true>( \
        device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, \
        uint, uint); \
    template [[host_name("attend_gpart" SUFFIX "_f16_m" #B)]] kernel void attend_gpart_m<G, TWO, B, 1, true>( \
        device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, \
        uint, uint); \
    template [[host_name("attend_gpart" SUFFIX "_q8_m" #B)]] kernel void attend_gpart_m<G, TWO, B, 2, true>( \
        device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, \
        uint, uint); \
    template [[host_name("attend_gpart" SUFFIX "_legacy_m" #B)]] kernel void attend_gpart_m<G, TWO, B, 0, false>( \
        device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, \
        uint, uint); \
    template [[host_name("attend_gpart" SUFFIX "_f16_legacy_m" #B)]] kernel void attend_gpart_m<G, TWO, B, 1, false>( \
        device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, \
        uint, uint);
// clang-format on
ATTEND_G(true, true, "")
ATTEND_G(false, false, "_plain")
ATTEND_GM(true, true, "", 2)
ATTEND_GM(false, false, "_plain", 2)
ATTEND_GM(false, false, "_plain", 3)
ATTEND_GM(false, false, "_plain", 4)
