// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Gated DeltaNet of nb consecutive tokens, as engine/models/qwen4exp/ref/ref_qwen4exp.cpp Qwen4ExpOracle::deltanet once
// per token, in order. Needs ops.metal (sigmoidf, siluf, softplusf). Head dim 128 (checked on the host).
// Prefill uses 2D-parallel conv1d (dn_conv_prefill + dn_conv_win, bit-exact with dn_conv).

// Causal depthwise conv over [kconv - 1 old inputs; current] with SiLU; token by token for decode (small nb).
kernel void dn_conv(device const float* qkv [[buffer(0)]], device const float* win_in [[buffer(1)]],
                    device float* win_out [[buffer(2)]], device const float* w [[buffer(3)]],
                    device float* out [[buffer(4)]], constant DnParams& P [[buffer(5)]],
                    uint c [[thread_position_in_grid]]) {
    if (c >= P.ch) return;
    const uint K = P.kconv;
    float wr[3], ww[4];
    for (uint k = 0; k < K; ++k) ww[k] = w[c * K + k];
    for (uint k = 0; k + 1 < K; ++k) wr[k] = win_in[k * P.ch + c];
    for (uint t = 0; t < P.nb; ++t) {
        const float in = qkv[t * P.ch + c];
        float acc = 0.f;
        for (uint k = 0; k + 1 < K; ++k) acc += ww[k] * wr[k];
        acc += ww[K - 1] * in;
        out[t * P.ch + c] = siluf(acc);
        for (uint k = 0; k + 2 < K; ++k) wr[k] = wr[k + 1];
        wr[K - 2] = in;
    }
    for (uint k = 0; k + 1 < K; ++k) win_out[k * P.ch + c] = wr[k];
}

// 2D-parallel causal conv1d for prefill (bit-exact with dn_conv): tg.x covers 256 channels, tg.y covers 32 tokens.
// Does not touch win_in; dn_conv_win updates win_out afterwards so in-place win_in == win_out is race-free.
kernel void dn_conv_prefill(device const float* qkv [[buffer(0)]], device const float* win_in [[buffer(1)]],
                            device const float* w [[buffer(2)]], device float* out [[buffer(3)]],
                            constant DnParams& P [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, t0 = gid.y * 32;
    if (c >= P.ch || t0 >= P.nb) return;
    const uint K = P.kconv, t_end = min(t0 + 32, P.nb);
    float wr[3], ww[4];
    for (uint k = 0; k < K; ++k) ww[k] = w[c * K + k];
    for (uint k = 0; k + 1 < K; ++k) {
        const int src = int(t0) - int(K - 1) + int(k);
        wr[k] = src < 0 ? win_in[(src + int(K - 1)) * P.ch + c] : qkv[ulong(src) * P.ch + c];
    }
    for (uint t = t0; t < t_end; ++t) {
        const float in = qkv[ulong(t) * P.ch + c];
        float acc = 0.f;
        for (uint k = 0; k + 1 < K; ++k) acc += ww[k] * wr[k];
        acc += ww[K - 1] * in;
        out[ulong(t) * P.ch + c] = siluf(acc);
        for (uint k = 0; k + 2 < K; ++k) wr[k] = wr[k + 1];
        wr[K - 2] = in;
    }
}

// Updates the (K - 1)-row sliding conv window after dn_conv_prefill; safe when win_in == win_out.
kernel void dn_conv_win(device const float* qkv [[buffer(0)]], device const float* win_in [[buffer(1)]],
                        device float* win_out [[buffer(2)]], constant DnParams& P [[buffer(3)]],
                        uint c [[thread_position_in_grid]]) {
    if (c >= P.ch) return;
    const uint K = P.kconv;
    float wr[3];
    for (uint k = 0; k + 1 < K; ++k) {
        const int src = int(P.nb) - int(K - 1) + int(k);
        wr[k] = src < 0 ? win_in[(src + int(K - 1)) * P.ch + c] : qkv[ulong(src) * P.ch + c];
    }
    for (uint k = 0; k + 1 < K; ++k) win_out[k * P.ch + c] = wr[k];
}

// L2 norm per head of q and k (4 heads per threadgroup = 4 simdgroups × 32 lanes × float4, zero TG memory/barriers)
kernel void dn_l2(device float* x [[buffer(0)]], constant DnParams& P [[buffer(1)]],
                  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    const uint head = tg * 4 + sg;
    if (head >= 2 * P.nk * P.nb) return;
    device float4* xh = (device float4*)(x + ulong(head / (2 * P.nk)) * P.ch + (head % (2 * P.nk)) * 128);
    const float4 v = xh[lane];
    const float ss = simd_sum(dot(v, v));
    const float scale = rsqrt(ss / 128.0f + P.eps / 128.0f) * (1.0f / sqrt(128.0f));
    xh[lane] = v * scale;
}

// Per V head j and state row vi, for each token t in order: s *= alpha; d = (v - s.k) * beta; s += k d;
// o = (s.q) / sqrt(128). 8 simdgroups × 8 rows = 64 rows per threadgroup (2 threadgroups per V head, 256 threads).
// Stages 8 tokens of K, Q, V, alpha, beta cooperatively in 10.1 KB TG memory (<= 16 KB -> 2+ TGs/core), cutting
// global K/Q/V loads and exp/softplus/sigmoid evaluations by 8× while keeping per-row arithmetic 100 % bit-identical.
kernel void dn_step(device const float* state_in [[buffer(0)]], device float* state_out [[buffer(1)]],
                    device const float* conv [[buffer(2)]], device const float* a [[buffer(3)]],
                    device const float* b [[buffer(4)]], device const float* dt [[buffer(5)]],
                    device const float* A [[buffer(6)]], device float* o [[buffer(7)]],
                    constant DnParams& P [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 kt[8 * 32], qt[8 * 32];
    threadgroup float vt[8 * 64], at[8], bt[8];
    const uint j = tg.y, kh = j % P.nk, v_tg = tg.x * 64;
    const uint v0 = v_tg + sg * 8;
    const ulong off = (ulong(j) * 128 + v0) * 128;
    device const float4* rows_in = (device const float4*)(state_in + off) + lane;
    device float4* rows_out = (device float4*)(state_out + off) + lane;
    float4 s[8];
    for (uint r = 0; r < 8; ++r) s[r] = rows_in[r * 32];
    const float dtj = dt[j], Aj = A[j];
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    for (uint t0 = 0; t0 < P.nb; t0 += 8) {
        const uint cnt = min(8u, P.nb - t0);
        const uint tk = tid >> 5, kl = tid & 31u;
        if (tk < cnt) {
            device const float* ct = conv + ulong(t0 + tk) * P.ch;
            kt[tid] = ((device const float4*)(ct + P.nk * 128 + kh * 128))[kl];
            qt[tid] = ((device const float4*)(ct + kh * 128))[kl];
            const uint vr = kl * 2;
            device const float* vp = ct + 2 * P.nk * 128 + j * 128 + v_tg + vr;
            vt[tk * 64 + vr] = vp[0];
            vt[tk * 64 + vr + 1] = vp[1];
        }
        if (tid < cnt) {
            at[tid] = exp(softplusf(a[(t0 + tid) * P.nv + j] + dtj) * Aj);
            bt[tid] = sigmoidf(b[(t0 + tid) * P.nv + j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < cnt; ++k) {
            const float alpha = at[k], beta = bt[k];
            const float4 kk = kt[k * 32 + lane], qq = qt[k * 32 + lane];
            threadgroup const float* v = vt + k * 64 + sg * 8;
            float d[8], ov[8];
            for (uint r = 0; r < 8; ++r) {
                s[r] *= alpha;
                d[r] = dot(s[r], kk);
            }
            for (uint r = 0; r < 8; ++r) {
                const float sk = simd_sum(d[r]);
                s[r] += kk * ((v[r] - sk) * beta);
                d[r] = dot(s[r], qq);
            }
            for (uint r = 0; r < 8; ++r) ov[r] = simd_sum(d[r]);
            if (lane < 8) o[(ulong(t0 + k) * P.nv + j) * 128 + v0 + lane] = ov[lane] * inv_sqrt128;
        }
        if (t0 + 8 < P.nb) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < 8; ++r) rows_out[r * 32] = s[r];
    (void)nsg;
}

static inline float dn_sub8_sum(float v) {
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 4u);
    return v;
}

// Zero-TG-memory 8-lane sub-warp recurrence for decode / small passes (nb <= 8): bit-identical to dn_step_sub8
// without reserving 8.8 KB of threadgroup memory or issuing threadgroup barriers.
kernel void dn_step_sub8_dec(device const float* state_in [[buffer(0)]], device float* state_out [[buffer(1)]],
                             device const float* conv [[buffer(2)]], device const float* a [[buffer(3)]],
                             device const float* b [[buffer(4)]], device const float* dt [[buffer(5)]],
                             device const float* A [[buffer(6)]], device float* o [[buffer(7)]],
                             constant DnParams& P [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.y, kh = j % P.nk, v_tg = tg.x * 16u;
    const uint sub = lane >> 3, slane = lane & 7u, vi = v_tg + sg * 4u + sub;
    const ulong off = (ulong(j) * 128u + vi) * 128u;
    device const float4* rows_in = (device const float4*)(state_in + off) + slane;
    device float4* rows_out = (device float4*)(state_out + off) + slane;
    float4 s0 = rows_in[0], s1 = rows_in[8], s2 = rows_in[16], s3 = rows_in[24];
    const float dtj = dt[j], Aj = A[j];
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    for (uint t = 0; t < P.nb; ++t) {
        device const float* ct = conv + ulong(t) * P.ch;
        device const float4* kp = (device const float4*)(ct + P.nk * 128u + kh * 128u) + slane;
        device const float4* qp = (device const float4*)(ct + kh * 128u) + slane;
        const float alpha = simd_broadcast_first(lane == 0u ? exp(softplusf(a[t * P.nv + j] + dtj) * Aj) : 0.f);
        const float beta = simd_broadcast_first(lane == 0u ? sigmoidf(b[t * P.nv + j]) : 0.f);
        const float vv = ct[2u * P.nk * 128u + j * 128u + vi];
        const float4 k0 = kp[0], k1 = kp[8], k2 = kp[16], k3 = kp[24];
        s0 *= alpha, s1 *= alpha, s2 *= alpha, s3 *= alpha;
        const float sk = dn_sub8_sum(dot(s0, k0) + dot(s1, k1) + dot(s2, k2) + dot(s3, k3));
        const float delta = (vv - sk) * beta;
        s0 = fma(k0, delta, s0), s1 = fma(k1, delta, s1);
        s2 = fma(k2, delta, s2), s3 = fma(k3, delta, s3);
        const float4 q0 = qp[0], q1 = qp[8], q2 = qp[16], q3 = qp[24];
        const float ov = dn_sub8_sum(dot(s0, q0) + dot(s1, q1) + dot(s2, q2) + dot(s3, q3));
        if (slane == 0u) o[(ulong(t) * P.nv + j) * 128u + vi] = ov * inv_sqrt128;
    }
    rows_out[0] = s0, rows_out[8] = s1, rows_out[16] = s2, rows_out[24] = s3;
}

// 8-lane sub-warp Gated DeltaNet recurrence (llama.cpp #33645): 4 independent 128-wide FP32 state rows per 32-lane
// simdgroup (8 lanes × float4[4] = 128 floats/row), 4 simdgroups = 16 rows/TG, 8 TGs per V head (128 threads/TG).
kernel void dn_step_sub8(device const float* state_in [[buffer(0)]], device float* state_out [[buffer(1)]],
                         device const float* conv [[buffer(2)]], device const float* a [[buffer(3)]],
                         device const float* b [[buffer(4)]], device const float* dt [[buffer(5)]],
                         device const float* A [[buffer(6)]], device float* o [[buffer(7)]],
                         constant DnParams& P [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 kt[8 * 32], qt[8 * 32];
    threadgroup float vt[8 * 16], at[8], bt[8];
    const uint j = tg.y, kh = j % P.nk, v_tg = tg.x * 16u;
    const uint sub = lane >> 3, slane = lane & 7u, row_local = sg * 4u + sub, vi = v_tg + row_local;
    const ulong off = (ulong(j) * 128u + vi) * 128u;
    device const float4* rows_in = (device const float4*)(state_in + off) + slane;
    device float4* rows_out = (device float4*)(state_out + off) + slane;
    float4 s0 = rows_in[0], s1 = rows_in[8], s2 = rows_in[16], s3 = rows_in[24];
    const float dtj = dt[j], Aj = A[j];
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    for (uint t0 = 0; t0 < P.nb; t0 += 8u) {
        const uint cnt = min(8u, P.nb - t0);
        const uint tk = tid >> 4, kl = tid & 15u;
        if (tk < cnt) {
            device const float* ct = conv + ulong(t0 + tk) * P.ch;
            device const float4* kp = (device const float4*)(ct + P.nk * 128u + kh * 128u);
            device const float4* qp = (device const float4*)(ct + kh * 128u);
            kt[tk * 32u + kl] = kp[kl];
            kt[tk * 32u + kl + 16u] = kp[kl + 16u];
            qt[tk * 32u + kl] = qp[kl];
            qt[tk * 32u + kl + 16u] = qp[kl + 16u];
            vt[tk * 16u + kl] = ct[2u * P.nk * 128u + j * 128u + v_tg + kl];
        }
        if (tid < cnt) {
            at[tid] = exp(softplusf(a[(t0 + tid) * P.nv + j] + dtj) * Aj);
            bt[tid] = sigmoidf(b[(t0 + tid) * P.nv + j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < cnt; ++k) {
            const float alpha = at[k], beta = bt[k], vv = vt[k * 16u + row_local];
            threadgroup const float4* kp = kt + k * 32u + slane;
            threadgroup const float4* qp = qt + k * 32u + slane;
            const float4 k0 = kp[0], k1 = kp[8], k2 = kp[16], k3 = kp[24];
            s0 *= alpha, s1 *= alpha, s2 *= alpha, s3 *= alpha;
            const float sk = dn_sub8_sum(dot(s0, k0) + dot(s1, k1) + dot(s2, k2) + dot(s3, k3));
            const float delta = (vv - sk) * beta;
            s0 = fma(k0, delta, s0), s1 = fma(k1, delta, s1);
            s2 = fma(k2, delta, s2), s3 = fma(k3, delta, s3);
            const float4 q0 = qp[0], q1 = qp[8], q2 = qp[16], q3 = qp[24];
            const float ov = dn_sub8_sum(dot(s0, q0) + dot(s1, q1) + dot(s2, q2) + dot(s3, q3));
            if (slane == 0u) o[(ulong(t0 + k) * P.nv + j) * 128u + vi] = ov * inv_sqrt128;
        }
        if (t0 + 8u < P.nb) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    rows_out[0] = s0, rows_out[8] = s1, rows_out[16] = s2, rows_out[24] = s3;
}

// Per V head of every token (o and z [nb][nv][128]): RMS norm with the weight as it is (not 1 + w), then sigmoid(z).
// 4 heads per threadgroup = 4 simdgroups × 32 lanes × float4, zero TG memory/barriers.
kernel void dn_out(device float* o [[buffer(0)]], device const float* z [[buffer(1)]],
                   device const float* w [[buffer(2)]], constant DnParams& P [[buffer(3)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint head = tg * 4 + sg;
    if (head >= P.nv * P.nb) return;
    device float4* oh = (device float4*)(o + ulong(head) * 128);
    const float4 v = oh[lane];
    const float ss = simd_sum(dot(v, v));
    const float scale = rsqrt(ss / 128.0f + P.eps);
    const float4 ww = ((device const float4*)w)[lane];
    const float4 zz = ((device const float4*)(z + ulong(head) * 128))[lane];
    oh[lane] = v * scale * ww * (1.0f / (1.0f + exp(-zz)));
}
