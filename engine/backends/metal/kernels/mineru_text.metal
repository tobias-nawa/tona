// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The language model of the page reader (Qwen2 with M-RoPE, grouped-query attention, SwiGLU; models/mineru/text.mm):
// everything between two matrix products. The rows stay F32 (the GEMMs of gemm.metal read F32); the cache holds F16
// as on HIP and CUDA (models/mineru/gpu/reader_kernels.h computes the same values).

constant constexpr uint MR_THREADS = 256;  // threads of the row kernels: 8 simdgroups
constant constexpr uint MR_SG = MR_THREADS / 32;
constant constexpr uint MR_MAX_HD = 128;  // the attention keeps hd / 32 dimensions per lane

static inline float mr_block_sum(float v, threadgroup float* red, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0;
    for (uint i = 0; i < MR_SG; ++i) s += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// One threadgroup per output row: y = x / sqrt(mean(x^2) + eps) * w; with use_rows output row i reads row rows[i]
kernel void mr_rms_norm(device const float* x [[buffer(0)]], device const int* rows [[buffer(1)]],
                        device const float* w [[buffer(2)]], device float* y [[buffer(3)]],
                        constant MrNormParams& P [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[MR_SG];
    device const float* xr = x + ulong(P.use_rows ? uint(rows[row]) : row) * P.d;
    float s = 0;
    for (uint i = tid; i < P.d; i += MR_THREADS) s += xr[i] * xr[i];
    const float inv = 1.0f / sqrt(mr_block_sum(s, red, sg, lane) / float(P.d) + P.eps);
    for (uint i = tid; i < P.d; i += MR_THREADS) y[ulong(row) * P.d + i] = xr[i] * inv * w[i];
}

// One threadgroup per row: bias, M-RoPE (pair i of a head takes the time, row or column position by its section, in
// the rotate_half form) and the cache write of k (rotated) and v
kernel void mr_text_qkv(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                        device const float* v [[buffer(2)]], device const float* qb [[buffer(3)]],
                        device const float* kb [[buffer(4)]], device const float* vb [[buffer(5)]],
                        device const MrTextRow* info [[buffer(6)]], device const float* inv_freq [[buffer(7)]],
                        device half* q_out [[buffer(8)]], device half* k_cache [[buffer(9)]],
                        device half* v_cache [[buffer(10)]], constant MrQkvParams& P [[buffer(11)]],
                        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const MrTextRow r = info[row];
    const uint half_d = P.hd / 2, kvd = P.n_kv * P.hd, qd = P.n_head * P.hd;
    for (uint idx = tid; idx < (P.n_head + P.n_kv) * half_d; idx += MR_THREADS) {
        const uint head = idx / half_d, i = idx % half_d;
        const bool is_q = head < P.n_head;
        const int comp = i < P.sec_t ? r.pos_t : (i < P.sec_h ? r.pos_h : r.pos_w);
        const float ang = float(comp) * inv_freq[i];
        const float s = precise::sin(ang), c = precise::cos(ang);
        const uint off = (is_q ? head : head - P.n_head) * P.hd;
        device const float* src = is_q ? q + ulong(row) * qd : k + ulong(row) * kvd;
        device const float* bias = is_q ? qb : kb;
        const float x0 = src[off + i] + bias[off + i], x1 = src[off + i + half_d] + bias[off + i + half_d];
        const float r0 = x0 * c - x1 * s, r1 = x1 * c + x0 * s;
        device half* dst = is_q ? q_out + ulong(row) * qd + off : k_cache + ulong(r.cache_row) * kvd + off;
        dst[i] = half(r0);
        dst[i + half_d] = half(r1);
    }
    for (uint i = tid; i < kvd; i += MR_THREADS)
        v_cache[ulong(r.cache_row) * kvd + i] = half(v[ulong(row) * kvd + i] + vb[i]);
}

// Grid (rows, n_head), 8 simdgroups: causal attention of one row and one head over its sequence's pages. Simdgroup g
// takes the positions g, g + 8, ... with a running maximum (no score array, so any context fits the threadgroup
// memory); the 8 partial results are joined in a fixed order, so the value does not depend on the other rows.
kernel void mr_text_attn(device const half* q [[buffer(0)]], device const half* k_cache [[buffer(1)]],
                         device const half* v_cache [[buffer(2)]], device const MrTextRow* info [[buffer(3)]],
                         device const int* table [[buffer(4)]], device float* out [[buffer(5)]],
                         constant MrAttnParams& P [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part_acc[MR_SG][MR_MAX_HD];
    threadgroup float part_m[MR_SG], part_l[MR_SG];
    const MrTextRow r = info[tg.x];
    const uint head = tg.y, kvh = head / (P.n_head / P.n_kv), kvd = P.n_kv * P.hd, per = P.hd / 32;
    device const half* qr = q + (ulong(tg.x) * P.n_head + head) * P.hd;
    float qv[MR_MAX_HD / 32], acc[MR_MAX_HD / 32];
    for (uint i = 0; i < per; ++i) qv[i] = float(qr[lane + 32 * i]), acc[i] = 0;
    float m = -INFINITY, l = 0;
    for (int j = int(sg); j <= r.at; j += int(MR_SG)) {
        const int page = table[uint(r.seq) * P.pages_per_seq + uint(j) / P.page_rows];
        const ulong cell = (ulong(page) * P.page_rows + uint(j) % P.page_rows) * kvd + kvh * P.hd;
        float dot = 0;
        for (uint i = 0; i < per; ++i) dot += qv[i] * float(k_cache[cell + lane + 32 * i]);
        const float s = simd_sum(dot) * P.scale, mn = max(m, s);
        const float corr = exp(m - mn), p = exp(s - mn);
        l = l * corr + p;
        for (uint i = 0; i < per; ++i) acc[i] = acc[i] * corr + p * float(v_cache[cell + lane + 32 * i]);
        m = mn;
    }
    for (uint i = 0; i < per; ++i) part_acc[sg][lane + 32 * i] = acc[i];
    if (lane == 0) part_m[sg] = m, part_l[sg] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float mx = part_m[0];
    for (uint g = 1; g < MR_SG; ++g) mx = max(mx, part_m[g]);
    float sum = 0, o[MR_MAX_HD / 32] = {0, 0, 0, 0};
    for (uint g = 0; g < MR_SG; ++g) {
        const float f = part_l[g] > 0 ? exp(part_m[g] - mx) : 0.0f;
        sum += part_l[g] * f;
        for (uint i = 0; i < per; ++i) o[i] += part_acc[g][lane + 32 * i] * f;
    }
    device float* dst = out + (ulong(tg.x) * P.n_head + head) * P.hd;
    for (uint i = 0; i < per; ++i) dst[lane + 32 * i] = o[i] / sum;
}

// gate = silu(gate) * up, in place
kernel void mr_silu_mul(device float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                        constant ulong& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) gate[i] = gate[i] / (1.0f + exp(-gate[i])) * up[i];
}

// x += y
kernel void mr_add(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                   constant ulong& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) x[i] += y[i];
}
