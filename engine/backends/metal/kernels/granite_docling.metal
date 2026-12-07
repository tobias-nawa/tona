// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Metal kernels for Granite Docling V2 (500M and 2B): in-place scaling (embedding_multiplier and 1/logits_scaling),
// scaled residual add, NeoX split-half 1D RoPE + FP16/FP32 KV store, hd=64 partitioned decode attention (compatible
// with attend_gjoin_plain), generic decode attention fallback, hd=64 causal prefill FlashAttention, and DeepStack
// visual residual injection.

static inline half gd_clamp_f16(float v) { return isfinite(v) ? half(clamp(v, -65504.f, 65504.f)) : half(v); }

kernel void gd_scale(device float* x [[buffer(0)]], constant ScaleParams& P [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < P.n) x[i] *= P.s;
}

kernel void gd_scaled_add(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                          constant ScaleParams& P [[buffer(2)]], uint i [[thread_position_in_grid]]) {
#pragma clang fp contract(off)
    if (i < P.n) x[i] += y[i] * P.s;
}

kernel void gd_deepstack_add(device float* x [[buffer(0)]], device const float* ds [[buffer(1)]],
                             device const int* img_slot [[buffer(2)]], constant GdDeepStackParams& P [[buffer(3)]],
                             uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (t >= P.nt) return;
    const int slot = img_slot[t];
    if (slot < 0) return;
    device float* xr = x + ulong(t) * P.d;
    device const float* dr = ds + ulong(slot) * P.d;
    for (uint i = tid; i < P.d; i += 256u) xr[i] += dr[i];
}

// NeoX split-half 1D RoPE on Q: pairs (i, i + n_rot / 2).
kernel void gd_rope_neox_q(device float* q [[buffer(0)]], device const float* cs [[buffer(1)]],
                           constant GdRopeParams& P [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint i [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const uint h = tg.x, t = tg.y, half_rot = P.n_rot / 2;
    if (i >= half_rot) return;
    device float* qp = q + (ulong(t) * P.nh + h) * P.hd;
    device const float* cst = cs + ulong(t) * P.n_rot;
    const float c = cst[i], s = cst[half_rot + i];
    const float x0 = qp[i], x1 = qp[i + half_rot];
    qp[i] = x0 * c - x1 * s;
    qp[i + half_rot] = x0 * s + x1 * c;
}

template <bool FP16>
static inline void gd_store_kv_pair(device void* kc, device void* vc, ulong base, uint i0, uint i1, float4 kv) {
    if (FP16) {
        device half* kd = (device half*)kc + base;
        device half* vd = (device half*)vc + base;
        kd[i0] = gd_clamp_f16(kv.x);
        kd[i1] = gd_clamp_f16(kv.y);
        vd[i0] = gd_clamp_f16(kv.z);
        vd[i1] = gd_clamp_f16(kv.w);
    } else {
        device float* kd = (device float*)kc + base;
        device float* vd = (device float*)vc + base;
        kd[i0] = kv.x;
        kd[i1] = kv.y;
        vd[i0] = kv.z;
        vd[i1] = kv.w;
    }
}

template <bool FP16>
kernel void gd_rope_neox_kv_impl(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                                 device const float* cs [[buffer(2)]], device void* kc [[buffer(3)]],
                                 device void* vc [[buffer(4)]], constant GdRopeParams& P [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const uint kh = tg.x, t = tg.y, half_rot = P.n_rot / 2;
    const ulong base = (ulong(t) * P.nkv + kh) * P.hd;
    if (i < half_rot) {
        device const float* cst = cs + ulong(t) * P.n_rot;
        const float c = cst[i], s = cst[half_rot + i];
        const float x0 = k[base + i], x1 = k[base + i + half_rot];
        gd_store_kv_pair<FP16>(kc, vc, base, i, i + half_rot,
                               float4(x0 * c - x1 * s, x0 * s + x1 * c, v[base + i], v[base + i + half_rot]));
        return;
    }
    const uint j0 = P.n_rot + 2u * (i - half_rot);
    if (j0 + 1u < P.hd) {
        gd_store_kv_pair<FP16>(kc, vc, base, j0, j0 + 1u,
                               float4(k[base + j0], k[base + j0 + 1u], v[base + j0], v[base + j0 + 1u]));
    }
}

template <bool FP16>
kernel void gd_rope_neox_qkv_impl(device float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                                  device const float* v [[buffer(2)]], device const float* cs [[buffer(3)]],
                                  device void* kc [[buffer(4)]], device void* vc [[buffer(5)]],
                                  constant GdRopeParams& P [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                                  uint i [[thread_index_in_threadgroup]]) {
#pragma clang fp contract(off)
    const uint t = tg.y, half_rot = P.n_rot / 2;
    if (tg.x < P.nh) {
        if (i >= half_rot) return;
        device float* qp = q + (ulong(t) * P.nh + tg.x) * P.hd;
        device const float* cst = cs + ulong(t) * P.n_rot;
        const float c = cst[i], s = cst[half_rot + i];
        const float x0 = qp[i], x1 = qp[i + half_rot];
        qp[i] = x0 * c - x1 * s;
        qp[i + half_rot] = x0 * s + x1 * c;
        return;
    }
    const uint kh = tg.x - P.nh;
    const ulong base = (ulong(t) * P.nkv + kh) * P.hd;
    if (i < half_rot) {
        device const float* cst = cs + ulong(t) * P.n_rot;
        const float c = cst[i], s = cst[half_rot + i];
        const float x0 = k[base + i], x1 = k[base + i + half_rot];
        gd_store_kv_pair<FP16>(kc, vc, base, i, i + half_rot,
                               float4(x0 * c - x1 * s, x0 * s + x1 * c, v[base + i], v[base + i + half_rot]));
        return;
    }
    const uint j0 = P.n_rot + 2u * (i - half_rot);
    if (j0 + 1u < P.hd) {
        gd_store_kv_pair<FP16>(kc, vc, base, j0, j0 + 1u,
                               float4(k[base + j0], k[base + j0 + 1u], v[base + j0], v[base + j0 + 1u]));
    }
}

// Partitioned GQA decode attention for hd == 64 (500M preset): 32 lanes * 2 floats/lane, outputs attn_part_ layout
// compatible with attend_gjoin_plain (kernels/attend_group.metal).
template <bool FP16>
kernel void gd_attend_decode_64_impl(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                                     device const void* vc [[buffer(2)]], device float* part [[buffer(3)]],
                                     constant AttnGParams& P [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint kvh = tg.y, t = tg.z, n = P.ncells + t;
    const uint ps = attn_gpart_size(n), c0 = tg.x * ps;
    if (c0 >= n) return;
    const uint c1 = min(n, c0 + ps), h = kvh * (P.nh / P.nkv) + sg;
    device const float2* qh = (device const float2*)(q + ulong(t) * P.qstride + ulong(h) * 64u);
    const float2 qv = qh[lane] * (P.scale * ATTN_LOG2E);
    float m = -INFINITY, l = 0.f;
    float2 acc = float2(0.f);
    for (uint c = c0; c < c1; ++c) {
        const ulong row = (ulong(c) * P.nkv + kvh) * 64u;
        const float2 kv = FP16 ? float2(((device const half2*)((device const half*)kc + row))[lane])
                               : ((device const float2*)((device const float*)kc + row))[lane];
        const float2 vv = FP16 ? float2(((device const half2*)((device const half*)vc + row))[lane])
                               : ((device const float2*)((device const float*)vc + row))[lane];
        const float s = simd_sum(dot(qv, kv));
        if (s > m) {
            const float corr = (m == -INFINITY) ? 0.f : fast::exp2(m - s);
            l = l * corr + 1.f;
            acc = acc * corr + vv;
            m = s;
        } else {
            const float p = fast::exp2(s - m);
            l += p;
            acc += p * vv;
        }
    }
    device float* out = part + ((ulong(t) * P.nh + h) * P.parts + tg.x) * (64u + 2u);
    ((device float2*)out)[lane] = acc;
    if (lane == 0u) {
        out[64u] = m > -INFINITY ? (m * ATTN_LN2) : -INFINITY;
        out[65u] = l;
    }
}

// Generic single-pass decode attention fallback for arbitrary hd (e.g. tiny synthetic test head dims).
template <bool FP16>
kernel void gd_attend_decode_generic_impl(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                                          device const void* vc [[buffer(2)]], device float* o [[buffer(3)]],
                                          constant AttnGParams& P [[buffer(4)]],
                                          uint2 tg [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    const uint h = tg.x, t = tg.y, kvh = h / (P.nh / P.nkv), n = P.ncells + t;
    device const float* qh = q + ulong(t) * P.qstride + ulong(h) * P.hd;
    float qv = tid < P.hd ? qh[tid] * P.scale : 0.f;
    float m = -INFINITY, l = 0.f, acc = 0.f;
    for (uint c = 0; c < n; ++c) {
        const ulong row = (ulong(c) * P.nkv + kvh) * P.hd;
        const float kv =
            tid < P.hd ? (FP16 ? float(((device const half*)kc)[row + tid]) : ((device const float*)kc)[row + tid])
                       : 0.f;
        const float s = tg_sum(qv * kv, tmp, tid, sg, lane);
        const float mn = max(m, s);
        const float al = (m == -INFINITY) ? 0.f : exp(m - mn);
        const float p = exp(s - mn);
        const float vv =
            tid < P.hd ? (FP16 ? float(((device const half*)vc)[row + tid]) : ((device const float*)vc)[row + tid])
                       : 0.f;
        acc = acc * al + p * vv;
        l = l * al + p;
        m = mn;
    }
    if (tid < P.hd) o[(ulong(t) * P.nh + h) * P.hd + tid] = l > 0.f ? (acc / l) : 0.f;
}

// Causal FlashAttention prefill for hd == 64 (500M preset): 8 simdgroups (256 threads) share 32-row TG K/V tiles.
template <uint G, bool FP16>
kernel void gd_attend_prefill_64_impl(device const float* q [[buffer(0)]], device const void* kc [[buffer(1)]],
                                      device const void* vc [[buffer(2)]], device float* o [[buffer(3)]],
                                      constant AttnPParams& P [[buffer(4)]],
                                      uint tg_idx [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HD = 64u, W = 8u, TT = W / G, CCB = 32u, STRIDE = 68u;
    threadgroup float Ks[CCB][STRIDE];
    threadgroup float Vs[CCB][STRIDE];
    const uint ntile = (P.nb + TT - 1u) / TT;
    const uint tile = ntile - 1u - tg_idx / P.nkv;
    const uint kvh = tg_idx % P.nkv;
    const uint tb = tile * TT, tok = P.t_base + tb + sg / G, qh = kvh * G + sg % G;
    const bool row_ok = tok < P.t_base + P.nb;
    float q0 = 0.f, q1 = 0.f;
    if (row_ok) {
        device const float* qp = q + ulong(tok) * P.q_row + ulong(qh) * HD;
        q0 = qp[lane] * P.scale;
        q1 = qp[lane + 32u] * P.scale;
    }
    const uint n_keys = P.pos0 + P.t_base + min(tb + TT, P.nb);
    const uint row_pos = P.pos0 + tok;
    float m = -INFINITY, l = 0.f, acc0 = 0.f, acc1 = 0.f;
    const uint s_cc = tid >> 3, s_c = (tid & 7u) * 8u;
    for (uint c0 = 0; c0 < n_keys; c0 += CCB) {
        const uint cn = min(CCB, n_keys - c0);
        const ulong base = (ulong(c0 + s_cc) * P.nkv + kvh) * HD + s_c;
        for (uint j = 0; j < 8u; ++j) {
            Ks[s_cc][s_c + j] =
                s_cc < cn ? (FP16 ? float(((device const half*)kc)[base + j]) : ((device const float*)kc)[base + j])
                          : 0.f;
            Vs[s_cc][s_c + j] =
                s_cc < cn ? (FP16 ? float(((device const half*)vc)[base + j]) : ((device const float*)vc)[base + j])
                          : 0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row_ok && c0 <= row_pos) {
            const uint lim = min(cn, row_pos - c0 + 1u);
            for (uint cc = 0; cc < lim; ++cc) {
                const float dot = simd_sum(q0 * Ks[cc][lane] + q1 * Ks[cc][lane + 32u]);
                const float mn = max(m, dot);
                const float al = l > 0.f ? exp(m - mn) : 0.f;
                const float p = exp(dot - mn);
                acc0 = acc0 * al + p * Vs[cc][lane];
                acc1 = acc1 * al + p * Vs[cc][lane + 32u];
                l = l * al + p;
                m = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!row_ok) return;
    const float inv_l = l > 0.f ? (1.f / l) : 0.f;
    device float* op = o + ulong(tok) * P.o_row + ulong(qh) * HD;
    op[lane] = acc0 * inv_l;
    op[lane + 32u] = acc1 * inv_l;
}

// clang-format off
template [[host_name("gd_rope_neox_kv_f16")]] kernel void gd_rope_neox_kv_impl<true>(
    device const float*, device const float*, device const float*, device void*, device void*, constant GdRopeParams&, uint2, uint);
template [[host_name("gd_rope_neox_kv_f32")]] kernel void gd_rope_neox_kv_impl<false>(
    device const float*, device const float*, device const float*, device void*, device void*, constant GdRopeParams&, uint2, uint);
template [[host_name("gd_rope_neox_qkv_f16")]] kernel void gd_rope_neox_qkv_impl<true>(
    device float*, device const float*, device const float*, device const float*, device void*, device void*, constant GdRopeParams&, uint2, uint);
template [[host_name("gd_rope_neox_qkv_f32")]] kernel void gd_rope_neox_qkv_impl<false>(
    device float*, device const float*, device const float*, device const float*, device void*, device void*, constant GdRopeParams&, uint2, uint);
template [[host_name("gd_attend_decode_64_f16")]] kernel void gd_attend_decode_64_impl<true>(
    device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, uint, uint);
template [[host_name("gd_attend_decode_64_f32")]] kernel void gd_attend_decode_64_impl<false>(
    device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint3, uint, uint);
template [[host_name("gd_attend_decode_generic_f16")]] kernel void gd_attend_decode_generic_impl<true>(
    device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint2, uint, uint, uint);
template [[host_name("gd_attend_decode_generic_f32")]] kernel void gd_attend_decode_generic_impl<false>(
    device const float*, device const void*, device const void*, device float*, constant AttnGParams&, uint2, uint, uint, uint);
#define GD_PREFILL64(G) \
    template [[host_name("gd_attend_prefill_64_g" #G "_f16")]] kernel void gd_attend_prefill_64_impl<G, true>( \
        device const float*, device const void*, device const void*, device float*, constant AttnPParams&, uint, uint, uint, uint); \
    template [[host_name("gd_attend_prefill_64_g" #G "_f32")]] kernel void gd_attend_prefill_64_impl<G, false>( \
        device const float*, device const void*, device const void*, device float*, constant AttnPParams&, uint, uint, uint, uint);
GD_PREFILL64(1)
GD_PREFILL64(2)
GD_PREFILL64(4)
GD_PREFILL64(8)
// clang-format on
