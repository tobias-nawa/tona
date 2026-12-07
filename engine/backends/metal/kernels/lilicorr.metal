// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kernels of the LiLiCorr GPU scorer on Metal (arch/nemotron_h/lilicorr.mm): scale+bias, exact two-stage top-K with
// 5-dim feature extraction, LayerNorm+feature MLP, 4-stream node sum, biased multi-head attention, factor concat,
// L2 norm with vector_eps clamp, and scaled cosine lattice scoring.

// y[b][r] = (has_scale ? y[b][r] * scale[0] : y[b][r]) + bias[r] (NVFP4 scale always applied before bias)
kernel void lc_scale_add_bias(device float* y [[buffer(0)]], device const float* scale [[buffer(1)]],
                              device const float* bias [[buffer(2)]], constant LcBiasParams& P [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= P.rows * P.nb) return;
    const uint r = i % P.rows;
    float v = y[i];
    if (P.has_scale) v *= scale[0];
    y[i] = v + bias[r];
}

static inline bool lc_taken(uint id, threadgroup const uint* chosen, uint count) {
    for (uint i = 0; i < count; ++i)
        if (chosen[i] == id) return true;
    return false;
}

// Stage 1: per (slice tg.x, slot tg.y), extract exact local top-K (tie to smaller id) and (max, sum_exp)
kernel void lc_topk_part(device const float* lg [[buffer(0)]], device uint* part_id [[buffer(1)]],
                         device float* part_val [[buffer(2)]], device float* part_ms [[buffer(3)]],
                         constant LcTopkParams& P [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tv[8], tmp[8];
    threadgroup uint tr[8], chosen[LC_TOPK_MAX];
    const uint g = tg.x, s = tg.y, r0 = g * P.per, r1 = min(P.vocab, r0 + P.per);
    device const float* row = lg + ulong(s) * P.vocab;
    const ulong base = (ulong(s) * P.groups + g) * P.k;
    float mx = -INFINITY;
    for (uint k = 0; k < P.k; ++k) {
        float bv = -INFINITY;
        uint br = 0xFFFFFFFFu;
        for (uint r = r0 + tid; r < r1; r += 256) {
            if (lc_taken(r, chosen, k)) continue;
            pick_better(bv, br, pick_clamp(row[r]), r);
        }
        pick_reduce(bv, br, tv, tr, sg, lane);
        if (tid == 0) {
            chosen[k] = br;
            part_id[base + k] = br;
            part_val[base + k] = bv;
        }
        if (k == 0) mx = bv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float se = 0.f;
    if (mx > -INFINITY)
        for (uint r = r0 + tid; r < r1; r += 256) se += exp(pick_clamp(row[r]) - mx);
    se = tg_sum(se, tmp, tid, sg, lane);
    if (tid == 0) {
        const ulong ms = (ulong(s) * P.groups + g) * 2;
        part_ms[ms] = mx;
        part_ms[ms + 1] = se;
    }
}

// Stage 2: merge slice partials for slot s into global top-K candidates and 5-dim feature vectors
kernel void lc_topk_join(device const uint* part_id [[buffer(0)]], device const float* part_val [[buffer(1)]],
                         device const float* part_ms [[buffer(2)]], device int* cand [[buffer(3)]],
                         device float* feat [[buffer(4)]], constant LcTopkParams& P [[buffer(5)]],
                         uint s [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tv[8], tmp[8], cval[LC_TOPK_MAX];
    threadgroup uint tr[8], chosen[LC_TOPK_MAX];
    const ulong ms_base = ulong(s) * P.groups * 2;
    float mx = -INFINITY;
    for (uint g = tid; g < P.groups; g += 256) mx = max(mx, part_ms[ms_base + g * 2]);
    mx = tg_max(mx, tmp, sg, lane);
    float z = 0.f;
    for (uint g = tid; g < P.groups; g += 256) {
        const float pm = part_ms[ms_base + g * 2], ps = part_ms[ms_base + g * 2 + 1];
        if (pm > -INFINITY) z += ps * exp(pm - mx);
    }
    z = tg_sum(z, tmp, tid, sg, lane);
    const ulong base = ulong(s) * P.groups * P.k;
    const uint total = P.groups * P.k;
    for (uint k = 0; k < P.k; ++k) {
        float bv = -INFINITY;
        uint br = 0xFFFFFFFFu;
        for (uint j = tid; j < total; j += 256) {
            const uint id = part_id[base + j];
            if (id == 0xFFFFFFFFu || lc_taken(id, chosen, k)) continue;
            pick_better(bv, br, part_val[base + j], id);
        }
        pick_reduce(bv, br, tv, tr, sg, lane);
        if (tid == 0) chosen[k] = br, cval[k] = bv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float log_z = log(z), lp0 = (cval[0] - mx) - log_z;
    if (tid < P.k) {
        const uint node = s * P.k + tid;
        cand[node] = int(chosen[tid]);
        const float lp = (cval[tid] - mx) - log_z;
        device float* u = feat + ulong(node) * 5;
        u[0] = lp;
        u[1] = exp(lp);
        u[2] = tid == 0 ? 0.f : (lp - lp0);
        u[3] = P.k == 1 ? 0.f : float(tid) / float(P.k - 1);
        u[4] = tid == 0 ? 1.f : 0.f;
    }
}

// 5-dim feature LayerNorm (eps = 1e-5) + feat_up (5 -> H) + bias + SiLU
kernel void lc_feat_ln_up_silu(device const float* feat [[buffer(0)]], device const float* ln_w [[buffer(1)]],
                               device const float* ln_b [[buffer(2)]], device const float* up_w [[buffer(3)]],
                               device const float* up_b [[buffer(4)]], device float* out [[buffer(5)]],
                               constant LcFeatParams& P [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, n = gid.y;
    if (c >= P.h || n >= P.n) return;
    device const float* f = feat + ulong(n) * 5;
    const float mean = (f[0] + f[1] + f[2] + f[3] + f[4]) * 0.2f;
    float var = 0.f;
    for (uint j = 0; j < 5; ++j) {
        const float d = f[j] - mean;
        var += d * d;
    }
    const float inv = 1.0f / sqrt(var * 0.2f + P.eps);
    float acc = up_b[c];
    for (uint j = 0; j < 5; ++j) acc += ((f[j] - mean) * inv * ln_w[j] + ln_b[j]) * up_w[ulong(c) * 5 + j];
    out[ulong(n) * P.h + c] = siluf(acc);
}

// 4-stream node sum: x[s*K+r] += pass_h[s] + feat_out[s*K+r] + slot_emb[s] + rank_emb[r]
kernel void lc_node_sum(device float* x [[buffer(0)]], device const float* pass_h [[buffer(1)]],
                        device const float* feat_out [[buffer(2)]], device const float* slot_emb [[buffer(3)]],
                        device const float* rank_emb [[buffer(4)]], constant LcSumParams& P [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, n = gid.y;
    if (c >= P.h || n >= P.s * P.k) return;
    const uint s = n / P.k, r = n % P.k;
    x[ulong(n) * P.h + c] += pass_h[ulong(s) * P.h + c] + feat_out[ulong(n) * P.h + c] + slot_emb[ulong(s) * P.h + c] +
                             rank_emb[ulong(r) * P.h + c];
}

// Biased multi-head attention over N nodes (hd == 128 fast path): attention_bias layout [key_node, query_node, head]
kernel void lc_attn_128(device const float* qkv [[buffer(0)]], device const float* bias [[buffer(1)]],
                        device float* ctx [[buffer(2)]], constant LcAttnParams& P [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint qi = tg.x, h = tg.y, stride = 3 * P.h, hoff = h * 128;
    const float4 qv = ((device const float4*)(qkv + ulong(qi) * stride + hoff))[lane];
    device const float* bq = bias + (ulong(h) * P.n + qi) * P.n;
    float m = -INFINITY, l = 0.f;
    float4 acc = float4(0.f);
    for (uint ki = 0; ki < P.n; ++ki) {
        const float4 kv = ((device const float4*)(qkv + ulong(ki) * stride + P.h + hoff))[lane];
        const float4 vv = ((device const float4*)(qkv + ulong(ki) * stride + 2 * P.h + hoff))[lane];
        const float s = simd_sum(dot(qv, kv)) * P.scale + bq[ki];
        const float mn = max(m, s), corr = exp(m - mn), pv = exp(s - mn);
        l = l * corr + pv;
        acc = acc * corr + pv * vv;
        m = mn;
    }
    ((device float4*)(ctx + ulong(qi) * P.h + hoff))[lane] = acc / l;
}

// General hd <= 32 biased attention for synthetic tests
kernel void lc_attn_gen(device const float* qkv [[buffer(0)]], device const float* bias [[buffer(1)]],
                        device float* ctx [[buffer(2)]], constant LcAttnParams& P [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint qi = tg.x, h = tg.y, stride = 3 * P.h, hoff = h * P.hd;
    const bool act = lane < P.hd;
    const float qv = act ? qkv[ulong(qi) * stride + hoff + lane] : 0.f;
    device const float* bq = bias + (ulong(h) * P.n + qi) * P.n;
    float m = -INFINITY, l = 0.f, acc = 0.f;
    for (uint ki = 0; ki < P.n; ++ki) {
        const float kv = act ? qkv[ulong(ki) * stride + P.h + hoff + lane] : 0.f;
        const float vv = act ? qkv[ulong(ki) * stride + 2 * P.h + hoff + lane] : 0.f;
        const float s = simd_sum(qv * kv) * P.scale + bq[ki];
        const float mn = max(m, s), corr = exp(m - mn), pv = exp(s - mn);
        l = l * corr + pv;
        acc = acc * corr + pv * vv;
        m = mn;
    }
    if (act) ctx[ulong(qi) * P.h + hoff + lane] = acc / l;
}

// Builds [x[n], anchor, x[n] * anchor] into out[n][3 * H]
kernel void lc_factor_cat(device const float* x [[buffer(0)]], device const float* anchor [[buffer(1)]],
                          device float* out [[buffer(2)]], constant LcFeatParams& P [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, n = gid.y;
    if (c >= P.h || n >= P.n) return;
    const float xv = x[ulong(n) * P.h + c], av = anchor[c];
    const ulong base = ulong(n) * 3 * P.h;
    out[base + c] = xv;
    out[base + P.h + c] = av;
    out[base + 2 * P.h + c] = xv * av;
}

// In-place L2 normalization with vector_eps clamp: x /= max(||x||_2, eps)
kernel void lc_l2_norm(device float* x [[buffer(0)]], constant LcL2Params& P [[buffer(1)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    device float* xr = x + ulong(row) * P.f;
    float ss = 0.f;
    for (uint i = tid; i < P.f; i += 256) ss += xr[i] * xr[i];
    ss = tg_sum(ss, tmp, tid, sg, lane);
    const float inv = 1.0f / max(sqrt(ss), P.eps);
    for (uint i = tid; i < P.f; i += 256) xr[i] *= inv;
}

// First-slot scores: dot(anchor_v, in_v[j]) * scale
kernel void lc_score_first(device const float* anc_v [[buffer(0)]], device const float* in_v [[buffer(1)]],
                           device float* first_scores [[buffer(2)]], constant LcScoreParams& P [[buffer(3)]],
                           uint j [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    device const float* iv = in_v + ulong(j) * P.f;
    float acc = 0.f;
    for (uint d = tid; d < P.f; d += 256) acc += anc_v[d] * iv[d];
    acc = tg_sum(acc, tmp, tid, sg, lane);
    if (tid == 0) first_scores[j] = acc * P.scale;
}

// Transition scores: dot(out_v[(s - 1) * K + i], in_v[s * K + j]) * scale
kernel void lc_score_trans(device const float* out_v [[buffer(0)]], device const float* in_v [[buffer(1)]],
                           device float* trans_scores [[buffer(2)]], constant LcScoreParams& P [[buffer(3)]],
                           uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    const uint j = tg.x, i = tg.y, s = tg.z + 1;
    device const float* ov = out_v + ulong((s - 1) * P.k + i) * P.f;
    device const float* iv = in_v + ulong(s * P.k + j) * P.f;
    float acc = 0.f;
    for (uint d = tid; d < P.f; d += 256) acc += ov[d] * iv[d];
    acc = tg_sum(acc, tmp, tid, sg, lane);
    if (tid == 0) trans_scores[(ulong(tg.z) * P.k + i) * P.k + j] = acc * P.scale;
}
