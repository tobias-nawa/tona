// Decode attention per (part, KV head, token of the pass): a simdgroup per Q head of the KV head, all of them walking
// the part's cells together, so each K and V row comes from memory once and from the cache for the other Q heads.
// Online softmax per simdgroup; each lane holds hd / 32 elements of the output. The part size depends on the token's
// cell count alone (at least 32 cells, at most ATTN_GPARTS parts), never on the width of the pass, so every width
// gives the same bits. attend_dpart (dense.metal) ran a threadgroup per (part of 128, Q head) and re-read each row for
// every Q head (Bolt 16, Ornith 8; research/measurements/2026-11-27-mac-bolt-anchors.md); a first version of this file
// with attend_dpart's parts of 128 per KV head was bit-exact but slower: too few threadgroups
// (research/measurements/2026-11-27-mac-attend-group.md). Token t sees the cells 0 .. ncells + t - 1.

struct AttnKvVec {
    float4 k0, k1, v0, v1;
};

template <bool FP16>
static inline AttnKvVec load_kv_dyn(device const void* kc, device const void* vc, ulong row, uint lane, bool two) {
    if (FP16) {
        device const half4* kh = (device const half4*)((device const half*)kc + row);
        device const half4* vh = (device const half4*)((device const half*)vc + row);
        return {float4(kh[lane]), two ? float4(kh[lane + 32]) : float4(0.f), float4(vh[lane]),
                two ? float4(vh[lane + 32]) : float4(0.f)};
    }
    device const float4* kf = (device const float4*)((device const float*)kc + row);
    device const float4* vf = (device const float4*)((device const float*)vc + row);
    return {kf[lane], two ? kf[lane + 32] : float4(0.f), vf[lane], two ? vf[lane + 32] : float4(0.f)};
}

// part[t][h][p] = [hd | max | sum] of the part's cells; FP16: kc and vc hold IEEE half, widened in hardware to f32
template <bool G, bool FP16>
kernel void attend_gpart(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                         device const void* vc [[buffer(2)]], device float* part [[buffer(3)]],
                         constant AttnGParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.z, kvh = tg.y, n = P.ncells + t, ps = attn_gpart_size(n), c0 = tg.x * ps;
    if (c0 >= n) return;
    const uint c1 = min(n, c0 + ps), h = kvh * (P.nh / P.nkv) + sg, hd4 = P.hd / 4;
    const bool two = lane + 32 < hd4;  // head dim 256: two float4 per lane; 128: one
    device const float4* qh = (device const float4*)(q + t * P.qstride + h * (G ? 2 : 1) * P.hd);
    const float4 q0 = qh[lane], q1 = two ? qh[lane + 32] : float4(0.f);
    float m = -INFINITY, l = 0.f;
    float4 a0 = float4(0.f), a1 = float4(0.f);
    for (uint c = c0; c < c1; ++c) {
        const AttnKvVec kv = load_kv_dyn<FP16>(kc, vc, (ulong(c) * P.nkv + kvh) * P.hd, lane, two);
        float d = dot(q0, kv.k0);
        if (two) d += dot(q1, kv.k1);
        const float s = simd_sum(d) * P.scale;
        const float mn = max(m, s), corr = exp(m - mn), p = exp(s - mn);
        l = l * corr + p;
        a0 = a0 * corr + p * kv.v0;
        if (two) a1 = a1 * corr + p * kv.v1;
        m = mn;
    }
    // Scalar stores: a part's row of hd + 2 floats is not 16-byte aligned
    device float* out = part + ((ulong(t) * P.nh + h) * P.parts + tg.x) * (P.hd + 2);
    for (uint j = 0; j < 4; ++j) out[4 * lane + j] = a0[j];
    if (two)
        for (uint j = 0; j < 4; ++j) out[4 * (lane + 32) + j] = a1[j];
    if (lane == 0) out[P.hd] = m, out[P.hd + 1] = l;
}

// The parts of Q head tg.x of token tg.y, scaled to the common maximum, times sigmoid(gate) when G (as attend_djoin)
template <bool G>
kernel void attend_gjoin(device const float* q [[buffer(0)]], device const float* part [[buffer(1)]],
                         device float* o [[buffer(2)]], constant AttnGParams& P [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, t = tg.y, n = P.ncells + t, ps = attn_gpart_size(n), parts = (n + ps - 1) / ps;
    device const float* ph = part + (ulong(t) * P.nh + h) * P.parts * (P.hd + 2);
    float mx = -INFINITY;
    for (uint p = 0; p < parts; ++p) mx = max(mx, ph[p * (P.hd + 2) + P.hd]);
    float sum = 0.f;
    for (uint p = 0; p < parts; ++p) sum += exp(ph[p * (P.hd + 2) + P.hd] - mx) * ph[p * (P.hd + 2) + P.hd + 1];
    device const float* gate = q + t * P.qstride + h * 2 * P.hd + P.hd;
    for (uint i = tid; i < P.hd; i += 256) {
        float acc = 0.f;
        for (uint p = 0; p < parts; ++p) acc += exp(ph[p * (P.hd + 2) + P.hd] - mx) * ph[p * (P.hd + 2) + i];
        o[(ulong(t) * P.nh + h) * P.hd + i] = G ? acc / sum * sigmoidf(gate[i]) : acc / sum;
    }
}

// Multi-token decode attention per (part, KV head): shares each K and V cache read across B consecutive verify
// tokens that have the same part size ps = attn_gpart_size(ncells + b). Every token runs the exact same arithmetic
// and part boundaries as attend_gpart at B = 1, so outputs are bit-identical across widths 1..8.
struct AttnTokAcc {
    float4 q0, q1, a0, a1;
    float m, l;
};

template <bool TWO>
static inline void attend_tok_step(thread AttnTokAcc& st, AttnKvVec kv, float scale) {
    float d = dot(st.q0, kv.k0);
    if (TWO) d += dot(st.q1, kv.k1);
    const float s = simd_sum(d) * scale;
    const float mn = max(st.m, s), corr = exp(st.m - mn), p = exp(s - mn);
    st.l = st.l * corr + p;
    st.a0 = st.a0 * corr + p * kv.v0;
    if (TWO) st.a1 = st.a1 * corr + p * kv.v1;
    st.m = mn;
}

template <bool TWO, bool FP16>
static inline AttnKvVec load_kv_vec(device const void* kc, device const void* vc, ulong row, uint lane) {
    if (FP16) {
        device const half4* k = (device const half4*)((device const half*)kc + row);
        device const half4* v = (device const half4*)((device const half*)vc + row);
        return {float4(k[lane]), TWO ? float4(k[lane + 32]) : float4(0.f), float4(v[lane]),
                TWO ? float4(v[lane + 32]) : float4(0.f)};
    }
    device const float4* k = (device const float4*)((device const float*)kc + row);
    device const float4* v = (device const float4*)((device const float*)vc + row);
    return {k[lane], TWO ? k[lane + 32] : float4(0.f), v[lane], TWO ? v[lane + 32] : float4(0.f)};
}

template <bool TWO>
static inline void store_tok_acc(device float* out, thread const AttnTokAcc& st, uint hd, uint lane) {
    for (uint j = 0; j < 4; ++j) out[4 * lane + j] = st.a0[j];
    if (TWO)
        for (uint j = 0; j < 4; ++j) out[4 * (lane + 32) + j] = st.a1[j];
    if (lane == 0) out[hd] = st.m, out[hd + 1] = st.l;
}

template <bool G, bool TWO, int B, bool FP16>
kernel void attend_gpart_m(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                           device const void* vc [[buffer(2)]], device float* part [[buffer(3)]],
                           constant AttnGParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint kvh = tg.y, n0 = P.ncells, n_max = n0 + uint(B - 1);
    const uint ps = attn_gpart_size(n0), c0 = tg.x * ps;
    if (c0 >= n_max) return;
    const uint c1_max = min(n_max, c0 + ps), c1_all = max(c0, min(n0, c1_max)), h = kvh * (P.nh / P.nkv) + sg;
    AttnTokAcc st[B];
    for (int b = 0; b < B; ++b) {
        device const float4* qh = (device const float4*)(q + ulong(b) * P.qstride + h * (G ? 2 : 1) * P.hd);
        st[b] = {qh[lane], TWO ? qh[lane + 32] : float4(0.f), float4(0.f), float4(0.f), -INFINITY, 0.f};
    }
    for (uint c = c0; c < c1_all; ++c) {
        const AttnKvVec kv = load_kv_vec<TWO, FP16>(kc, vc, (ulong(c) * P.nkv + kvh) * P.hd, lane);
        for (int b = 0; b < B; ++b) attend_tok_step<TWO>(st[b], kv, P.scale);
    }
    for (uint c = c1_all; c < c1_max; ++c) {
        const AttnKvVec kv = load_kv_vec<TWO, FP16>(kc, vc, (ulong(c) * P.nkv + kvh) * P.hd, lane);
        for (int b = 0; b < B; ++b)
            if (c < n0 + uint(b)) attend_tok_step<TWO>(st[b], kv, P.scale);
    }
    for (int b = 0; b < B; ++b) {
        if (c0 >= n0 + uint(b)) continue;
        device float* out = part + ((ulong(b) * P.nh + h) * P.parts + tg.x) * (P.hd + 2);
        store_tok_acc<TWO>(out, st[b], P.hd, lane);
    }
}

// clang-format off
#define ATTEND_G(G, SUFFIX) \
    template [[host_name("attend_gpart" SUFFIX)]] kernel void attend_gpart<G, false>(device const float*, \
        device const void*, device const void*, device float*, constant AttnGParams&, uint3, uint, uint); \
    template [[host_name("attend_gpart" SUFFIX "_f16")]] kernel void attend_gpart<G, true>(device const float*, \
        device const void*, device const void*, device float*, constant AttnGParams&, uint3, uint, uint); \
    template [[host_name("attend_gjoin" SUFFIX)]] kernel void attend_gjoin<G>(device const float*, device const float*, \
        device float*, constant AttnGParams&, uint2, uint);
#define ATTEND_GM(G, TWO, SUFFIX, B) \
    template [[host_name("attend_gpart" SUFFIX "_m" #B)]] kernel void attend_gpart_m<G, TWO, B, false>( \
        device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, \
        uint, uint); \
    template [[host_name("attend_gpart" SUFFIX "_f16_m" #B)]] kernel void attend_gpart_m<G, TWO, B, true>( \
        device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, \
        uint, uint);
// clang-format on
ATTEND_G(true, "")
ATTEND_G(false, "_plain")
ATTEND_GM(true, true, "", 2)
ATTEND_GM(false, false, "_plain", 2)
ATTEND_GM(false, false, "_plain", 3)
ATTEND_GM(false, false, "_plain", 4)
