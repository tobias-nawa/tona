// Gated DeltaNet of nb consecutive tokens, as engine/models/qwen4exp/ref/ref_qwen4exp.cpp Qwen4ExpOracle::deltanet once
// per token, in order. Needs ops.metal (sigmoidf, siluf, softplusf, tg_sum). Head dim 128 (checked on the host).

// Causal depthwise conv over [kconv - 1 old inputs; current] with SiLU; then the window moves by one; token by token.
// Split win_in/win_out allows zero-blit speculative passes (win_in == win_out runs in-place).
kernel void dn_conv(device const float* qkv [[buffer(0)]], device const float* win_in [[buffer(1)]],
                    device float* win_out [[buffer(2)]], device const float* w [[buffer(3)]],
                    device float* out [[buffer(4)]], constant DnParams& P [[buffer(5)]],
                    uint c [[thread_position_in_grid]]) {
    if (c >= P.ch) return;
    const uint K = P.kconv;
    float wr[3];
    for (uint k = 0; k + 1 < K; ++k) wr[k] = win_in[k * P.ch + c];
    for (uint t = 0; t < P.nb; ++t) {
        const float in = qkv[t * P.ch + c];
        float acc = 0.f;
        for (uint k = 0; k + 1 < K; ++k) acc += w[c * K + k] * wr[k];
        acc += w[c * K + K - 1] * in;
        out[t * P.ch + c] = siluf(acc);
        for (uint k = 0; k + 2 < K; ++k) wr[k] = wr[k + 1];
        wr[K - 2] = in;
    }
    for (uint k = 0; k + 1 < K; ++k) win_out[k * P.ch + c] = wr[k];
}

static inline float tg_sum4(float v, threadgroup float* tmp, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0) tmp[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// L2 norm per head of q and k (the first 2 nk heads of each token's conv output): rms_norm(eps / 128) / sqrt(128)
kernel void dn_l2(device float* x [[buffer(0)]], constant DnParams& P [[buffer(1)]],
                  uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[4];
    device float* xh = x + (head / (2 * P.nk)) * P.ch + (head % (2 * P.nk)) * 128;
    const float v = xh[tid];
    const float ss = tg_sum4(v * v, tmp, sg, lane);
    const float scale = 1.0f / sqrt(ss / 128.0f + P.eps / 128.0f);
    xh[tid] = v * scale * (1.0f / sqrt(128.0f));
}

// Per V head j and state row vi, for each token t in order: s *= alpha; d = (v - s.k) * beta; s += k d;
// o = (s.q) / sqrt(128). One simdgroup per 8 rows (4 values per lane each), the rows in registers across the tokens.
// The 8 rows go through each token together: they share k, q, alpha and beta, and their independent sums hide each
// other's latency; every row's operations keep their order, so the result is the same as row by row.
// alpha = exp(softplus(a + dt) * A), beta = sigmoid(b); a, b [nb][nv], o [nb][nv][128].
kernel void dn_step(device const float* state_in [[buffer(0)]], device float* state_out [[buffer(1)]],
                    device const float* conv [[buffer(2)]], device const float* a [[buffer(3)]],
                    device const float* b [[buffer(4)]], device const float* dt [[buffer(5)]],
                    device const float* A [[buffer(6)]], device float* o [[buffer(7)]],
                    constant DnParams& P [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.y, kh = j % P.nk;
    const uint v0 = (tg.x * nsg + sg) * 8;
    const ulong off = (ulong(j) * 128 + v0) * 128;
    device const float4* rows_in = (device const float4*)(state_in + off) + lane;
    device float4* rows_out = (device float4*)(state_out + off) + lane;
    float4 s[8];
    for (uint r = 0; r < 8; ++r) s[r] = rows_in[r * 32];
    for (uint t = 0; t < P.nb; ++t) {
        device const float* ct = conv + t * P.ch;
        const float alpha = exp(softplusf(a[t * P.nv + j] + dt[j]) * A[j]);
        const float beta = sigmoidf(b[t * P.nv + j]);
        const float4 kk = ((device const float4*)(ct + P.nk * 128 + kh * 128))[lane];
        const float4 qq = ((device const float4*)(ct + kh * 128))[lane];
        device const float* v = ct + 2 * P.nk * 128 + j * 128 + v0;
        float ov[8];
        for (uint r = 0; r < 8; ++r) {
            s[r] *= alpha;
            const float sk = simd_sum(dot(s[r], kk));
            s[r] += kk * ((v[r] - sk) * beta);
            ov[r] = simd_sum(dot(s[r], qq));
        }
        if (lane < 8) o[(t * P.nv + j) * 128 + v0 + lane] = ov[lane] * (1.0f / sqrt(128.0f));
    }
    for (uint r = 0; r < 8; ++r) rows_out[r * 32] = s[r];
}

// Per V head of every token (o and z [nb][nv][128]): RMS norm with the weight as it is (not 1 + w), then the sigmoid
// gate z
kernel void dn_out(device float* o [[buffer(0)]], device const float* z [[buffer(1)]],
                   device const float* w [[buffer(2)]], constant DnParams& P [[buffer(3)]],
                   uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[4];
    device float* oh = o + head * 128;
    const float v = oh[tid];
    const float ss = tg_sum4(v * v, tmp, sg, lane);
    const float scale = 1.0f / sqrt(ss / 128.0f + P.eps);
    oh[tid] = v * scale * w[tid] * sigmoidf(z[head * 128 + tid]);
}
