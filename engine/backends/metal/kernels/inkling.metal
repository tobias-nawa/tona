// Inkling-2-Mini (inkling2_loop, arch/inkling2) Metal kernels:
//   - Depth attention over residual block states (inkling_depth_mix)
//   - Cross-pass loop controller input norm + tanh gain/forget blend (inkling_ctrl_in, inkling_ctrl_apply)
//   - Causal short convolutions with zero-rollback history ring and optional dynamic per-head taps
//   - L2 head clipping with per-channel scale and global tau scaling (inkling_clip_rows)
//   - Relative-position bias + sink attention over f16 KV cache (local ring or global)
//   - Sigmoid+bias normalized MoE router, SITU activation, MoE sum, and final logit softcap
// Needs ops.metal and moe.metal.

static inline device const float* ink_state_ptr(device const float* blocks, device const float* cur,
                                                constant InklingDepthParams& P, uint s, uint b) {
    const ulong blk_stride = ulong(P.nb_stride) * P.d;
    return s < P.n_blocks ? (blocks + ulong(P.n_blocks - 1u - s) * blk_stride + ulong(b) * P.d)
                          : (cur + ulong(b) * P.d);
}

// Depth attention over [blocks[n_blocks-1], ..., blocks[0], cur], each RMS-normed (eps=1e-6)
kernel void inkling_depth_mix(device const float* blocks [[buffer(0)]], device const float* cur [[buffer(1)]],
                              device const float* queries [[buffer(2)]], device float* out [[buffer(3)]],
                              constant InklingDepthParams& P [[buffer(4)]], uint b [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8], inv_rms[16], w[16];
    const uint n_st = P.n_blocks + 1u;
    const ulong blk_stride = ulong(P.nb_stride) * P.d;
    for (uint s = 0; s < n_st; ++s) {
        device const float* src = ink_state_ptr(blocks, cur, P, s, b);
        float ss = 0.0f;
        for (uint i = tid; i < P.d; i += 256u) ss += src[i] * src[i];
        const float inv = 1.0f / sqrt(tg_sum(ss, tmp, tid, sg, lane) / float(P.d) + P.eps);
        if (tid == 0u) inv_rms[s] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < P.nq; ++q) {
        device const float* qv = queries + ulong(q) * P.d;
        for (uint s = 0; s < n_st; ++s) {
            device const float* src = ink_state_ptr(blocks, cur, P, s, b);
            float dot = 0.0f;
            for (uint i = tid; i < P.d; i += 256u) dot += src[i] * qv[i];
            const float p = tg_sum(dot, tmp, tid, sg, lane) * inv_rms[s] * P.scale;
            if (tid == 0u) w[s] = p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mx = w[0];
            for (uint s = 1; s < n_st; ++s) mx = max(mx, w[s]);
            float sum = 0.0f;
            for (uint s = 0; s < n_st; ++s) w[s] = exp(w[s] - mx), sum += w[s];
            for (uint s = 0; s < n_st; ++s) w[s] /= sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float* dst = out + ulong(q) * blk_stride + ulong(b) * P.d;
        for (uint i = tid; i < P.d; i += 256u) {
            float acc = 0.0f;
            for (uint s = 0; s < n_st; ++s) {
                device const float* src = ink_state_ptr(blocks, cur, P, s, b);
                acc += w[s] * (src[i] * inv_rms[s]);
            }
            dst[i] = acc;
        }
    }
}

// Concatenate rms_norm(cur, 1e-6) and rms_norm(msg, 1e-6) into out[b][0..2*d)
kernel void inkling_ctrl_in(device const float* cur [[buffer(0)]], device const float* msg [[buffer(1)]],
                            device float* out [[buffer(2)]], constant uint& d [[buffer(3)]],
                            uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    device const float* cr = cur + ulong(b) * d;
    device const float* mr = msg + ulong(b) * d;
    device float* dst = out + ulong(b) * 2u * d;
    float sc = 0.0f, sm = 0.0f;
    for (uint i = tid; i < d; i += 256u) sc += cr[i] * cr[i], sm += mr[i] * mr[i];
    const float ic = 1.0f / sqrt(tg_sum(sc, tmp, tid, sg, lane) / float(d) + 1e-6f);
    const float im = 1.0f / sqrt(tg_sum(sm, tmp, tid, sg, lane) / float(d) + 1e-6f);
    for (uint i = tid; i < d; i += 256u) dst[i] = cr[i] * ic, dst[d + i] = mr[i] * im;
}

// In-place controller blend: cur[i] = (cur[i] - tanh(forget[i]) * cur[i]) + tanh(gain[i]) * msg[i]
kernel void inkling_ctrl_apply(device float* cur [[buffer(0)]], device const float* msg [[buffer(1)]],
                               device const float* gain [[buffer(2)]], device const float* forget [[buffer(3)]],
                               constant uint& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float c = cur[i];
    cur[i] = (c - tanh(forget[i]) * c) + tanh(gain[i]) * msg[i];
}

// Causal short convolution with optional per-head dynamic taps; reads p < pos0 from hist ring
kernel void inkling_short_conv(device const float* x [[buffer(0)]], device const float* hist [[buffer(1)]],
                               device const float* w [[buffer(2)]], device const float* dyn [[buffer(3)]],
                               device float* y [[buffer(4)]], constant InklingConvParams& P [[buffer(5)]],
                               uint idx [[thread_position_in_grid]]) {
    if (idx >= P.nb * P.ch) return;
    const uint b = idx / P.ch, c = idx % P.ch;
    const int pos = int(P.pos0 + b);
    const int taps = int(P.taps);
    float acc = 0.0f;
    for (int i = 0; i < taps; ++i) {
        const int p = pos - (taps - 1 - i);
        const float v = p < 0 ? 0.0f
                              : (p < int(P.pos0) ? hist[ulong(uint(p) % P.hcap) * P.ch + c]
                                                 : x[ulong(uint(p) - P.pos0) * P.ch + c]);
        acc += v * w[ulong(c) * P.taps + uint(i)];
    }
    if (P.has_dyn) {
        const uint h = c / (P.ch / P.n_heads);
        device const float* dh = dyn + (ulong(b) * P.n_heads + h) * P.taps;
        for (int lag = 0; lag < taps; ++lag) {
            const int p = pos - lag;
            const float v = p < 0 ? 0.0f
                                  : (p < int(P.pos0) ? hist[ulong(uint(p) % P.hcap) * P.ch + c]
                                                     : x[ulong(uint(p) - P.pos0) * P.ch + c]);
            acc += v * dh[lag];
        }
    }
    y[idx] = (x[idx] + acc) * P.scale;
}

// Commit the last min(nb, hcap) tokens of x into the zero-rollback short-conv history ring
kernel void inkling_conv_commit(device const float* x [[buffer(0)]], device float* hist [[buffer(1)]],
                                constant InklingConvParams& P [[buffer(2)]], uint idx [[thread_position_in_grid]]) {
    const uint n_write = min(P.nb, P.hcap), b_off = P.nb - n_write;
    if (idx >= n_write * P.ch) return;
    const uint b = b_off + idx / P.ch, c = idx % P.ch;
    hist[ulong((P.pos0 + b) % P.hcap) * P.ch + c] = x[ulong(b) * P.ch + c];
}

// L2-clip each head row [dim] with optional per-head weight w and optional per-token tau scale
kernel void inkling_clip_rows(device float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                              device const float* tau [[buffer(2)]], constant InklingClipParams& P [[buffer(3)]],
                              uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    const uint b = row / P.heads, h = row % P.heads;
    device float* xr = x + ulong(row) * P.dim;
    device const float* wr = w + ulong(h) * P.dim;
    float ss = 0.0f;
    for (uint i = tid; i < P.dim; i += 256u) {
        const float v = P.use_w ? xr[i] * wr[i] : xr[i];
        xr[i] = v;
        ss += v * v;
    }
    const float norm = sqrt(tg_sum(ss, tmp, tid, sg, lane));
    const float f = (P.thresh / max(norm, P.thresh)) * (P.use_tau ? tau[b] : 1.0f);
    for (uint i = tid; i < P.dim; i += 256u) xr[i] *= f;
}

static inline float ink_rel_bias(device const float* rel_bias, device const float* rh, uint dist, uint extent, uint rel,
                                 uint lane) {
    if (dist >= extent) return 0.0f;
    device const float* rb = rel_bias + ulong(dist) * rel;
    float acc = 0.0f;
    for (uint i = lane; i < rel; i += 32u) acc += rb[i] * rh[i];
    return simd_sum(acc);
}

struct InkKvBufs {
    device const half* kv;
    device const float* kb;
    device const float* vb;
};

struct InkKvLoc {
    uint p, kvh, n_vec, lane;
};

static inline float ink_load_kv(InkKvBufs B, constant InklingAttnParams& P, InkKvLoc L, thread const float* qv,
                                thread float* vv) {
    float dot = 0.0f;
    const bool cached = L.p < P.pos0;
    const ulong slot = P.local ? ulong(L.p % P.rcap) : ulong(L.p);
    const ulong base = slot * 2u * P.nkv;
    const ulong row = (ulong(L.p - P.pos0) * P.nkv + L.kvh) * P.hd;
    device const half* kh = B.kv + (base + L.kvh) * P.hd;
    device const half* vh = B.kv + (base + P.nkv + L.kvh) * P.hd;
    for (uint v = 0; v < L.n_vec; ++v) {
        const uint d = L.lane + v * 32u;
        const float kd = d < P.hd ? (cached ? float(kh[d]) : float(half(B.kb[row + d]))) : 0.0f;
        vv[v] = d < P.hd ? (cached ? float(vh[d]) : float(half(B.vb[row + d]))) : 0.0f;
        dot += qv[v] * kd;
    }
    return simd_sum(dot);
}

// Causal relative-position bias + sink attention over f16 KV cache (local ring or global)
kernel void inkling_attend(device const float* q [[buffer(0)]], device const float* r [[buffer(1)]],
                           device const float* sink [[buffer(2)]], device const float* rel_bias [[buffer(3)]],
                           device const half* kv [[buffer(4)]], device const float* k_buf [[buffer(5)]],
                           device const float* v_buf [[buffer(6)]], device float* o [[buffer(7)]],
                           constant InklingAttnParams& P [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x, kvh = tg.y, h = kvh * (P.nh / P.nkv) + sg;
    const uint pos = P.pos0 + b;
    const uint c0 = (P.local && pos + 1u > P.win) ? (pos + 1u - P.win) : 0u;
    const uint n_vec = (P.hd + 31u) / 32u;
    device const float* qh = q + (ulong(b) * P.nh + h) * P.hd;
    device const float* rh = r + (ulong(b) * P.nh + h) * P.rel;
    const float sink_h = sink[ulong(b) * P.nh + h];
    float qv[8], acc[8];
    for (uint v = 0; v < n_vec; ++v) {
        const uint d = lane + v * 32u;
        qv[v] = d < P.hd ? qh[d] : 0.0f;
        acc[v] = 0.0f;
    }
    // Sink key (logit 0, value 0) initialized directly in online softmax state
    float m = 0.0f, l = 1.0f;
    for (uint p = c0; p <= pos; ++p) {
        const float bias = ink_rel_bias(rel_bias, rh, pos - p, P.extent, P.rel, lane);
        float vv[8];
        const float dot = ink_load_kv({kv, k_buf, v_buf}, P, {p, kvh, n_vec, lane}, qv, vv);
        const float s = dot * P.scale + (bias - sink_h);
        const float mn = max(m, s), corr = exp(m - mn), w = exp(s - mn);
        l = l * corr + w;
        for (uint v = 0; v < n_vec; ++v) acc[v] = acc[v] * corr + w * vv[v];
        m = mn;
    }
    device float* oh = o + (ulong(b) * P.nh + h) * P.hd;
    const float inv = 1.0f / l;
    for (uint v = 0; v < n_vec; ++v) {
        const uint d = lane + v * 32u;
        if (d < P.hd) oh[d] = acc[v] * inv;
    }
}

// Commit K and V of [pos0, pos0 + nb) to f16 KV cache (local ring or global linear)
kernel void inkling_kv_commit(device const float* k_buf [[buffer(0)]], device const float* v_buf [[buffer(1)]],
                              device half* kv [[buffer(2)]], constant InklingAttnParams& P [[buffer(3)]],
                              uint idx [[thread_position_in_grid]]) {
    const uint n_write = P.local ? min(P.nb, P.rcap) : P.nb;
    const uint b_off = P.nb - n_write;
    const uint stride = P.nkv * P.hd;
    if (idx >= n_write * stride) return;
    const uint rem = idx % stride, b = b_off + idx / stride, kvh = rem / P.hd, d = rem % P.hd;
    const ulong slot = P.local ? ulong((P.pos0 + b) % P.rcap) : ulong(P.pos0 + b);
    const ulong dst = slot * 2u * P.nkv;
    const ulong src = (ulong(b) * P.nkv + kvh) * P.hd + d;
    kv[(dst + kvh) * P.hd + d] = half(k_buf[src]);
    kv[(dst + P.nkv + kvh) * P.hd + d] = half(v_buf[src]);
}

// Sigmoid+bias router: top n_used by (sigmoid(logit) + bias), normalized by (sum + eps) * scale
kernel void inkling_route_sig_norm(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                                   device int* ids [[buffer(2)]], device float* weights [[buffer(3)]],
                                   device atomic_uint* nan_count [[buffer(4)]],
                                   constant InklingRouteParams& P [[buffer(5)]],
                                   uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    logits += t * P.n_expert, ids += t * P.n_used, weights += t * P.n_used;
    threadgroup float key[1024], chosen[64];
    const float l = clean_logit(logits, tid, P.n_expert, nan_count);
    const float s = tid < P.n_expert ? sigmoidf(l) : 0.0f;
    key[tid] = tid < P.n_expert ? s + bias[tid] : -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < P.n_expert) {
        const float ke = key[tid];
        uint rank = 0;
        for (uint j = 0; j < P.n_expert; ++j) rank += key[j] > ke || (key[j] == ke && j < tid);
        if (rank < P.n_used) ids[rank] = int(tid), chosen[rank] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < P.n_used) {
        float sum = 0.0f;
        for (uint r = 0; r < P.n_used; ++r) sum += chosen[r];
        weights[tid] = chosen[tid] / (sum + P.eps) * P.scale;
    }
}

// SITU activation over fused gate_up [slots][2*ff] -> act[slots][ff]
kernel void inkling_situ(device const float* gu [[buffer(0)]], device float* act [[buffer(1)]],
                         constant InklingSituParams& P [[buffer(2)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= P.slots * P.ff) return;
    const uint s = idx / P.ff, j = idx % P.ff;
    const float g = gu[ulong(s) * 2u * P.ff + j], u = gu[ulong(s) * 2u * P.ff + P.ff + j];
    const float a = P.beta * tanh(g / P.beta) * sigmoidf(g);
    act[idx] = a * (P.lb > 0.0f ? P.lb * tanh(u / P.lb) : u);
}

// MoE weighted sum without shared expert
kernel void inkling_moe_sum(device const float* out [[buffer(0)]], device const float* weights [[buffer(1)]],
                            device float* y [[buffer(2)]], constant SumParams& P [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= P.d * P.nb) return;
    const uint t = i / P.d, j = i % P.d;
    float acc = 0.0f;
    for (uint s = 0; s < P.n_used; ++s) acc += weights[t * P.n_used + s] * out[(t * P.n_used + s) * P.d + j];
    y[i] = acc;
}

// Elementwise helpers: gate multiply, vector add, copy, and final logit softcap + vocab_real mask
kernel void inkling_mul_sigmoid(device float* o [[buffer(0)]], device const float* g [[buffer(1)]],
                                constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) o[i] *= sigmoidf(g[i]);
}

kernel void inkling_add(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                        device float* dst [[buffer(2)]], constant uint& n [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = a[i] + b[i];
}

kernel void inkling_copy(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                         constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = src[i];
}

kernel void inkling_softcap(device float* logits [[buffer(0)]], constant InklingSoftcapParams& P [[buffer(1)]],
                            uint idx [[thread_position_in_grid]]) {
    if (idx >= P.nb * P.vocab) return;
    const uint i = idx % P.vocab;
    if (i >= P.vocab_real)
        logits[idx] = -INFINITY;
    else if (P.cap != 0.0f)
        logits[idx] = P.cap * tanh(logits[idx] / P.cap);
}
