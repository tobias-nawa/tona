// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kernels of the DFlash drafter on Metal (arch/nemotron_h/dflash.mm): feature tap from target layers, f16 SWA KV ring
// store, kernel-2 group convolution, and non-causal SWA GQA attention with attention sinks.

// Copies R[t0 + t][c] into feat[t * n_feat * d + fi * d + c]
kernel void dflash_tap(device const float* R [[buffer(0)]], device float* feat [[buffer(1)]],
                       constant DFlashTapParams& P [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x < P.d && gid.y < P.nb)
        feat[(ulong(gid.y) * P.n_feat + P.fi) * P.d + gid.x] = R[ulong(P.t0 + gid.y) * P.d + gid.x];
}

// Writes normalized+RoPE'd f32 K and f32 V into the per-slot f16 SWA ring at (pos0 + t) % ring
kernel void dflash_kv_store(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                            device half* ring_k [[buffer(2)]], device half* ring_v [[buffer(3)]],
                            constant DFlashKvParams& P [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint row = P.nkv * P.hd;
    if (gid.x >= row || gid.y >= P.nb) return;
    const uint slot = (P.pos0 + gid.y) % P.ring;
    const ulong src = ulong(gid.y) * row + gid.x;
    const ulong dst = ulong(slot) * row + gid.x;
    ring_k[dst] = half(k[src]);
    ring_v[dst] = half(v[src]);
}

// Block convolution with kernel size 2 (cpu/dflash.cpp DFlash::conv): side 0 input, side 1 output (adds to residual)
kernel void dflash_conv(device const float* x [[buffer(0)]], device const float* dyn [[buffer(1)]],
                        device const float* base [[buffer(2)]], device float* out [[buffer(3)]],
                        constant DFlashConvParams& P [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, t = gid.y;
    if (c >= P.d || t >= P.nb) return;
    const uint G = P.d / P.group, Pdim = 4 * G, g = c / P.group;
    const uint s0 = 2 * P.side, s1 = s0 + 1;
    const float w0 = dyn[ulong(t) * Pdim + g + G * s0] + base[c + ulong(P.d) * s0];
    float acc = w0 * x[ulong(t) * P.d + c];
    if (t > 0) {
        const float w1 = dyn[ulong(t) * Pdim + g + G * s1] + base[c + ulong(P.d) * s1];
        acc += w1 * x[ulong(t - 1) * P.d + c];
    }
    const ulong dst = ulong(t) * P.d + c;
    out[dst] = P.add_res ? out[dst] + acc : acc;
}

static inline uint dflash_c0(constant DFlashAttnParams& P, uint t) {
    const uint p_abs = P.pos + t;
    return (P.swa > 0 && p_abs + 1 > P.swa) ? (p_abs + 1 - P.swa) : 0u;
}

// Non-causal SWA GQA attention part for hd == 128 (Bolt LiLiCorr): a simdgroup per Q head of KV head tg.y, 4 dims/lane
kernel void dflash_attn_part_128(device const float* q [[buffer(0)]], device const half* rk [[buffer(1)]],
                                 device const half* rv [[buffer(2)]], device const float* bk [[buffer(3)]],
                                 device const float* bv [[buffer(4)]], device float* part [[buffer(5)]],
                                 constant DFlashAttnParams& P [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.z, kvh = tg.y, c0 = dflash_c0(P, t);
    const uint n_ctx = P.pos > c0 ? (P.pos - c0) : 0u, n_tot = n_ctx + P.nb;
    const uint ps = dflash_part_size(n_tot), idx0 = tg.x * ps;
    if (idx0 >= n_tot) return;
    const uint idx1 = min(n_tot, idx0 + ps), h = kvh * (P.nh / P.nkv) + sg;
    const float4 qv = ((device const float4*)(q + (ulong(t) * P.nh + h) * 128))[lane];
    float m = -INFINITY, l = 0.f;
    float4 acc = float4(0.f);
    for (uint idx = idx0; idx < idx1; ++idx) {
        float4 kv, vv;
        if (idx < n_ctx) {
            const ulong row = (ulong((c0 + idx) % P.ring) * P.nkv + kvh) * 128;
            kv = float4(((device const half4*)(rk + row))[lane]);
            vv = float4(((device const half4*)(rv + row))[lane]);
        } else {
            const uint u = idx - n_ctx;
            if (P.swa > 0 && int(t) - int(u) >= int(P.swa)) continue;
            const ulong row = (ulong(u) * P.nkv + kvh) * 128;
            kv = ((device const float4*)(bk + row))[lane];
            vv = ((device const float4*)(bv + row))[lane];
        }
        constexpr float LOG2E = 1.4426950408889634f;
        const float s = simd_sum(dot(qv, kv)) * P.scale;
        const float mn = max(m, s);
        const float corr = (m == -INFINITY) ? 0.f : fast::exp2((m - mn) * LOG2E);
        const float pv = fast::exp2((s - mn) * LOG2E);
        l = l * corr + pv;
        acc = acc * corr + pv * vv;
        m = mn;
    }
    device float* out = part + ((ulong(t) * P.nh + h) * P.parts + tg.x) * 130;
    for (uint j = 0; j < 4; ++j) out[4 * lane + j] = acc[j];
    if (lane == 0) out[128] = m, out[129] = l;
}

// General hd <= 32 part kernel for small synthetic test models (e.g. test_lilicorr with hd = 4)
kernel void dflash_attn_part_gen(device const float* q [[buffer(0)]], device const half* rk [[buffer(1)]],
                                 device const half* rv [[buffer(2)]], device const float* bk [[buffer(3)]],
                                 device const float* bv [[buffer(4)]], device float* part [[buffer(5)]],
                                 constant DFlashAttnParams& P [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.z, kvh = tg.y, c0 = dflash_c0(P, t);
    const uint n_ctx = P.pos > c0 ? (P.pos - c0) : 0u, n_tot = n_ctx + P.nb;
    const uint ps = dflash_part_size(n_tot), idx0 = tg.x * ps;
    if (idx0 >= n_tot) return;
    const uint idx1 = min(n_tot, idx0 + ps), h = kvh * (P.nh / P.nkv) + sg;
    const bool act = lane < P.hd;
    const float qv = act ? q[(ulong(t) * P.nh + h) * P.hd + lane] : 0.f;
    float m = -INFINITY, l = 0.f, acc = 0.f;
    for (uint idx = idx0; idx < idx1; ++idx) {
        float kv = 0.f, vv = 0.f;
        if (idx < n_ctx) {
            const ulong row = (ulong((c0 + idx) % P.ring) * P.nkv + kvh) * P.hd;
            if (act) kv = float(rk[row + lane]), vv = float(rv[row + lane]);
        } else {
            const uint u = idx - n_ctx;
            if (P.swa > 0 && int(t) - int(u) >= int(P.swa)) continue;
            const ulong row = (ulong(u) * P.nkv + kvh) * P.hd;
            if (act) kv = bk[row + lane], vv = bv[row + lane];
        }
        const float s = simd_sum(qv * kv) * P.scale;
        const float mn = max(m, s), corr = exp(m - mn), pv = exp(s - mn);
        l = l * corr + pv;
        acc = acc * corr + pv * vv;
        m = mn;
    }
    device float* out = part + ((ulong(t) * P.nh + h) * P.parts + tg.x) * (P.hd + 2);
    if (act) out[lane] = acc;
    if (lane == 0) out[P.hd] = m, out[P.hd + 1] = l;
}

// Joins attention parts and folds optional per-head attention sinks (zero value contribution)
kernel void dflash_attn_join(device const float* part [[buffer(0)]], device const float* sinks [[buffer(1)]],
                             device float* o [[buffer(2)]], constant DFlashAttnParams& P [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, t = tg.y, c0 = dflash_c0(P, t);
    const uint n_ctx = P.pos > c0 ? (P.pos - c0) : 0u, n_tot = n_ctx + P.nb;
    const uint ps = dflash_part_size(n_tot), n_parts = (n_tot + ps - 1) / ps;
    const uint stride = P.hd + 2;
    device const float* ph = part + (ulong(t) * P.nh + h) * P.parts * stride;
    constexpr float LOG2E = 1.4426950408889634f;
    float mx = P.has_sinks ? sinks[h] : -INFINITY;
    for (uint p = 0; p < n_parts; ++p) mx = max(mx, ph[p * stride + P.hd]);
    float sum = P.has_sinks ? fast::exp2((sinks[h] - mx) * LOG2E) : 0.f;
    for (uint p = 0; p < n_parts; ++p) {
        const float pm = ph[p * stride + P.hd];
        if (pm != -INFINITY) sum += fast::exp2((pm - mx) * LOG2E) * ph[p * stride + P.hd + 1];
    }
    for (uint i = tid; i < P.hd; i += 256) {
        float acc = 0.f;
        for (uint p = 0; p < n_parts; ++p) {
            const float pm = ph[p * stride + P.hd];
            if (pm != -INFINITY) acc += fast::exp2((pm - mx) * LOG2E) * ph[p * stride + i];
        }
        o[(ulong(t) * P.nh + h) * P.hd + i] = acc / sum;
    }
}
