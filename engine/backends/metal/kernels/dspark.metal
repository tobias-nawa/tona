// Inkling-2-Mini DSpark 3-layer speculative drafter and BF16 Markov RNN head Metal kernels.
// Needs ops.metal and inkling.metal.

// Mix 4 target feature tensors [4][feat_stride][d] with mix[0..3], then RMSNorm with norm[0..d]
kernel void dspark_ctx_mix(device const float* feats [[buffer(0)]], device const float* mix [[buffer(1)]],
                           device const float* norm [[buffer(2)]], device float* out [[buffer(3)]],
                           constant DsparkMixParams& P [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    const float m0 = mix[0], m1 = mix[1], m2 = mix[2], m3 = mix[3];
    const ulong s = P.feat_stride, d = P.d;
    float ss = 0.0f;
    for (uint i = tid; i < P.d; i += 256u) {
        const float v = m0 * feats[ulong(t) * d + i] + m1 * feats[(s + t) * d + i] + m2 * feats[(2u * s + t) * d + i] +
                        m3 * feats[(3u * s + t) * d + i];
        ss += v * v;
    }
    const float f = 1.0f / sqrt(tg_sum(ss, tmp, tid, sg, lane) / float(P.d) + P.eps);
    device float* dst = out + ulong(t) * d;
    for (uint i = tid; i < P.d; i += 256u) {
        const float v = m0 * feats[ulong(t) * d + i] + m1 * feats[(s + t) * d + i] + m2 * feats[(2u * s + t) * d + i] +
                        m3 * feats[(3u * s + t) * d + i];
        dst[i] = v * f * norm[i];
    }
}

// Per-head RMSNorm + NeoX RoPE (using host double-precision cos/sin table cs[t][hd]) + optional f16 KV cache write
kernel void dspark_head_norm_rope(device float* x [[buffer(0)]], device const float* nw [[buffer(1)]],
                                  device const float* cs [[buffer(2)]], device half* cache [[buffer(3)]],
                                  constant DsparkRopeParams& P [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    const uint h = tg.x, t = tg.y, half_d = P.hd / 2u;
    device float* xh = x + (ulong(t) * P.nh + h) * P.hd;
    device const float* cst = cs + ulong(t) * P.hd;
    float ss = 0.0f;
    for (uint i = tid; i < P.hd; i += 256u) ss += xh[i] * xh[i];
    const float f = 1.0f / sqrt(tg_sum(ss, tmp, tid, sg, lane) / float(P.hd) + P.eps);
    for (uint i = tid; i < P.hd; i += 256u) xh[i] *= f * nw[i];
    threadgroup_barrier(mem_flags::mem_device);
    for (uint i = tid; i < half_d; i += 256u) {
        const float c = cst[i], s = cst[half_d + i], x0 = xh[i], x1 = xh[half_d + i];
        xh[i] = x0 * c - x1 * s;
        xh[half_d + i] = x0 * s + x1 * c;
    }
    if (!P.write_cache) return;
    threadgroup_barrier(mem_flags::mem_device);
    const ulong pos = P.pos0 + t;
    const ulong cell = P.ring ? (pos % P.ring) : pos;
    device half* dst = cache + (cell * P.nh + h) * P.hd;
    for (uint i = tid; i < P.hd; i += 256u) dst[i] = half(xh[i]);
}

// Write [n][width] f32 into f16 KV cache at pos0..pos0+n-1 (ring if ring > 0)
kernel void dspark_kv_write_f16(device const float* src [[buffer(0)]], device half* cache [[buffer(1)]],
                                constant DsparkKvParams& P [[buffer(2)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= P.n * P.width) return;
    const uint t = idx / P.width, c = idx % P.width;
    const ulong pos = P.pos0 + t;
    const ulong cell = P.ring ? (pos % P.ring) : pos;
    cache[cell * P.width + c] = half(src[idx]);
}

// Build draft block input: row 0 = rmsnorm(anchor_emb) * tok_norm; rows 1..nb-1 = mask_embd[t-1]
kernel void dspark_build_inputs(device const float* anchor [[buffer(0)]], device const float* tok_norm [[buffer(1)]],
                                device const float* mask_embd [[buffer(2)]], device float* out [[buffer(3)]],
                                constant DsparkInputParams& P [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    device float* dst = out + ulong(t) * P.d;
    if (t == 0u) {
        float ss = 0.0f;
        for (uint i = tid; i < P.d; i += 256u) ss += anchor[i] * anchor[i];
        const float f = 1.0f / sqrt(tg_sum(ss, tmp, tid, sg, lane) / float(P.d) + P.eps);
        for (uint i = tid; i < P.d; i += 256u) dst[i] = anchor[i] * f * tok_norm[i];
        return;
    }
    device const float* src = mask_embd + ulong(t - 1u) * P.d;
    for (uint i = tid; i < P.d; i += 256u) dst[i] = src[i];
}

struct DsparkKvSrc {
    device const half* K_ctx;
    device const half* V_ctx;
    device const float* k_blk;
    device const float* v_blk;
};

struct DsparkAttnPos {
    uint idx, first, n_ctx, kvh, n_vec, lane;
};

static inline float dspark_load_kv(DsparkKvSrc S, constant DsparkAttnParams& P, DsparkAttnPos L, thread const float* qv,
                                   thread float* vv) {
    float dot = 0.0f;
    const bool in_ctx = L.idx < L.n_ctx;
    const ulong p = L.first + L.idx;
    const ulong cell = P.ring ? (p % P.ring) : p;
    const ulong row = ulong(P.nkv) * P.hd;
    const ulong ctx_off = cell * row + ulong(L.kvh) * P.hd;
    const ulong blk_off = ulong(L.idx - L.n_ctx) * row + ulong(L.kvh) * P.hd;
    for (uint v = 0; v < L.n_vec; ++v) {
        const uint d = L.lane + v * 32u;
        const float kd = d < P.hd ? (in_ctx ? float(S.K_ctx[ctx_off + d]) : S.k_blk[blk_off + d]) : 0.0f;
        vv[v] = d < P.hd ? (in_ctx ? float(S.V_ctx[ctx_off + d]) : S.v_blk[blk_off + d]) : 0.0f;
        dot += qv[v] * kd;
    }
    return simd_sum(dot);
}

// Non-causal block attention: query (h, tok) attends to context [first..pos-1] + block [0..nb-1]
kernel void dspark_attend(device const float* q [[buffer(0)]], device const float* k_blk [[buffer(1)]],
                          device const float* v_blk [[buffer(2)]], device const half* K_ctx [[buffer(3)]],
                          device const half* V_ctx [[buffer(4)]], device float* o [[buffer(5)]],
                          constant DsparkAttnParams& P [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tok = tg.x, kvh = tg.y, h = kvh * (P.nh / P.nkv) + sg;
    const uint first = (P.win > 0u && P.pos + 1u > P.win) ? (P.pos + 1u - P.win) : 0u;
    const uint n_ctx = P.pos > first ? (P.pos - first) : 0u;
    const uint total = n_ctx + P.nb;
    const uint n_vec = (P.hd + 31u) / 32u;
    device const float* qh = q + (ulong(tok) * P.nh + h) * P.hd;
    float qv[8], acc[8];
    for (uint v = 0; v < n_vec; ++v) {
        const uint d = lane + v * 32u;
        qv[v] = d < P.hd ? qh[d] : 0.0f;
        acc[v] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (uint idx = 0; idx < total; ++idx) {
        float vv[8];
        const float dot =
            dspark_load_kv({K_ctx, V_ctx, k_blk, v_blk}, P, {idx, first, n_ctx, kvh, n_vec, lane}, qv, vv);
        const float s = dot * P.scale;
        const float mn = max(m, s), corr = (m == -INFINITY) ? 0.0f : exp(m - mn), w = exp(s - mn);
        l = l * corr + w;
        for (uint v = 0; v < n_vec; ++v) acc[v] = acc[v] * corr + w * vv[v];
        m = mn;
    }
    device float* oh = o + (ulong(tok) * P.nh + h) * P.hd;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (uint v = 0; v < n_vec; ++v) {
        const uint d = lane + v * 32u;
        if (d < P.hd) oh[d] = acc[v] * inv;
    }
}

// Assemble Markov RNN input: [state[rank], w1[prev_tok][rank], h_out[d], f_rnn[d]]
kernel void dspark_markov_in(device const float* state [[buffer(0)]], device const float* h_out [[buffer(1)]],
                             device const float* f_rnn [[buffer(2)]], device const uchar* w1 [[buffer(3)]],
                             device const int* prev_tok [[buffer(4)]], device float* joint_in [[buffer(5)]],
                             constant DsparkMarkovInParams& P [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const uint total = 2u * P.rank + 2u * P.d;
    if (i >= total) return;
    if (i < P.rank) {
        joint_in[i] = state[i];
    } else if (i < 2u * P.rank) {
        const ulong tok = ulong(*prev_tok);
        const ulong idx = tok * P.rank + (i - P.rank);
        joint_in[i] =
            P.w1_bf16 ? as_type<float>(uint(((device const ushort*)w1)[idx]) << 16) : ((device const float*)w1)[idx];
    } else if (i < 2u * P.rank + P.d) {
        joint_in[i] = h_out[i - 2u * P.rank];
    } else {
        joint_in[i] = f_rnn[i - 2u * P.rank - P.d];
    }
}

// GRU update for Markov RNN head
kernel void dspark_gru_update(device const float* joint [[buffer(0)]], device const float* bias [[buffer(1)]],
                              device float* state [[buffer(2)]], device float* markov [[buffer(3)]],
                              constant uint& rank [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= rank) return;
    const float g = sigmoidf(joint[i] + bias[i]);
    const float c = tanh(joint[rank + i] + bias[rank + i]);
    const float m = tanh(joint[2u * rank + i] + bias[2u * rank + i]);
    state[i] = g * state[i] + (1.0f - g) * c;
    markov[i] = m;
}

static inline float dspark_logit(device const float* base_lg, device const float* m_lg, device const float* bias,
                                 constant DsparkPickParams& P, uint i) {
    float v = base_lg[i] + m_lg[i] + (P.has_bias ? bias[i] : 0.0f);
    if (P.softcap > 0.0f) v = P.softcap * tanh(v / P.softcap);
    return v;
}

// Parallel argmax + softmax denominator over vocab (stage 1: DSPARK_PICK_BLOCKS threadgroups of 256)
kernel void dspark_pick_stage1(device const float* base_lg [[buffer(0)]], device const float* m_lg [[buffer(1)]],
                               device const float* bias [[buffer(2)]], device float* blk_max [[buffer(3)]],
                               device float* blk_sum [[buffer(4)]], device int* blk_idx [[buffer(5)]],
                               constant DsparkPickParams& P [[buffer(6)]], uint b [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_v[8], tmp[8];
    threadgroup int sm_i[8];
    const uint stride = DSPARK_PICK_BLOCKS * 256u;
    float mx = -INFINITY;
    int bi = 0;
    for (uint i = b * 256u + tid; i < P.vocab; i += stride) {
        const float v = dspark_logit(base_lg, m_lg, bias, P, i);
        if (v > mx) mx = v, bi = int(i);
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(mx, off);
        const int oi = simd_shuffle_xor(bi, off);
        if (ov > mx || (ov == mx && oi < bi)) mx = ov, bi = oi;
    }
    if (lane == 0u) sm_v[sg] = mx, sm_i[sg] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sm_v[0];
        int bidx = sm_i[0];
        for (uint w = 1u; w < 8u; ++w)
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bidx)) bv = sm_v[w], bidx = sm_i[w];
        blk_max[b] = bv, blk_idx[b] = bidx;
    }
    threadgroup_barrier(mem_flags::mem_device);
    const float bmx = blk_max[b];
    float sum = 0.0f;
    for (uint i = b * 256u + tid; i < P.vocab; i += stride) sum += exp(dspark_logit(base_lg, m_lg, bias, P, i) - bmx);
    sum = tg_sum(sum, tmp, tid, sg, lane);
    if (tid == 0u) blk_sum[b] = sum;
}

// Stage 2: reduce DSPARK_PICK_BLOCKS blocks to final (out_tok, out_prob)
kernel void dspark_pick_stage2(device const float* blk_max [[buffer(0)]], device const float* blk_sum [[buffer(1)]],
                               device const int* blk_idx [[buffer(2)]], device int* out_tok [[buffer(3)]],
                               device float* out_prob [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_v[8], tmp[8], gmx;
    threadgroup int sm_i[8], gidx;
    float mx = blk_max[tid];
    int bi = blk_idx[tid];
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(mx, off);
        const int oi = simd_shuffle_xor(bi, off);
        if (ov > mx || (ov == mx && oi < bi)) mx = ov, bi = oi;
    }
    if (lane == 0u) sm_v[sg] = mx, sm_i[sg] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sm_v[0];
        int bidx = sm_i[0];
        for (uint w = 1u; w < 8u; ++w)
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bidx)) bv = sm_v[w], bidx = sm_i[w];
        gmx = bv, gidx = bidx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum = tg_sum(blk_sum[tid] * exp(blk_max[tid] - gmx), tmp, tid, sg, lane);
    if (tid == 0u) *out_tok = gidx, *out_prob = sum > 0.0f ? 1.0f / sum : 0.0f;
}
