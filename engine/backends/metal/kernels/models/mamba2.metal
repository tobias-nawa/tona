// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kernels of nemotron_h_moe (Bolt, arch/nemotron_h): the Mamba-2 block as engine/models/nemotron_h/ref/ref_mamba2.cpp
// computes it, attention without gate for the prefill, sigmoid routing with a selection bias, the squared ReLU and the
// latent expert sum. Needs ops.metal and moe.metal. Every token runs the same arithmetic whatever the width of its
// pass.

// y[i] *= s[0]: the F32 scale of an NVFP4 projection, applied after the product as the reference does
kernel void mul_scalar(device float* y [[buffer(0)]], device const float* s [[buffer(1)]],
                       constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] *= s[0];
}

kernel void mul_scalar_v4(device float4* y [[buffer(0)]], device const float* s [[buffer(1)]],
                          constant uint& n4 [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n4) y[i] *= s[0];
}

// x <- relu(x)^2
kernel void relu_sq(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] = x[i] > 0.f ? x[i] * x[i] : 0.f;
}

kernel void relu_sq_v4(device float4* x [[buffer(0)]], constant uint& n4 [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    if (i < n4) {
        const float4 v = x[i];
        x[i] = select(float4(0.f), v * v, v > 0.f);
    }
}

// Causal depthwise conv of channel c over the nb tokens in order: the window holds the last conv - 1 inputs (oldest
// first, win[k * ch + c]), weight (k, channel) at c * conv + k, then bias and SiLU into xbc[t][c]. Split win_in/win_out
// allows zero-blit speculative passes (win_in == win_out runs in-place). conv <= 4.
kernel void m2_conv(device const float* zx [[buffer(0)]], device const float* win_in [[buffer(1)]],
                    device float* win_out [[buffer(2)]], device const float* cw [[buffer(3)]],
                    device const float* bias [[buffer(4)]], device float* xbc [[buffer(5)]],
                    constant M2Params& P [[buffer(6)]], uint c [[thread_position_in_grid]]) {
    if (c >= P.ch) return;
    const uint K = P.conv;
    float w[3];
    for (uint k = 0; k + 1 < K; ++k) w[k] = win_in[k * P.ch + c];
    for (uint t = 0; t < P.nb; ++t) {
        const float v = zx[ulong(t) * P.in_dim + P.inner + c];
        float acc = 0.f;
        for (uint k = 0; k + 1 < K; ++k) acc += cw[c * K + k] * w[k];
        acc += cw[c * K + K - 1] * v;
        xbc[ulong(t) * P.ch + c] = siluf(acc + bias[c]);
        for (uint k = 0; k + 2 < K; ++k) w[k] = w[k + 1];
        w[K - 2] = v;
    }
    for (uint k = 0; k + 1 < K; ++k) win_out[k * P.ch + c] = w[k];
}

// SSM scan, one simdgroup per row i of head h, a lane holds 4 of the 128 state values (state 128). Split
// state_in/state_out allows zero-blit speculative passes (state_in == state_out runs in-place).
kernel void m2_scan(device const float* state_in [[buffer(0)]], device float* state_out [[buffer(1)]],
                    device const float* xbc [[buffer(2)]], device const float* zx [[buffer(3)]],
                    device const float* dt_bias [[buffer(4)]], device const float* a [[buffer(5)]],
                    device const float* dskip [[buffer(6)]], device float* y [[buffer(7)]],
                    constant M2Params& P [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.y, i = tg.x * 8 + sg;
    if (i >= P.head_dim) return;
    const uint at = h * P.head_dim + i, g = h / (P.heads / P.groups), n = lane * 4;
    const ulong off = ulong(at) * P.state + n;
    float4 s = *(device const float4*)(state_in + off);
    for (uint t = 0; t < P.nb; ++t) {
        device const float* row = xbc + ulong(t) * P.ch;
        const float dt = softplusf(zx[ulong(t) * P.in_dim + P.in_dim - P.heads + h] + dt_bias[h]);
        const float decay = exp(dt * a[h]);
        const float x = row[at], x_dt = x * dt;
        const float4 B = *(device const float4*)(row + P.inner + g * P.state + n);
        const float4 C = *(device const float4*)(row + P.inner + (P.groups + g) * P.state + n);
        s = s * decay + B * x_dt;
        const float acc = simd_sum(dot(s, C));
        if (lane == 0) y[ulong(t) * P.inner + at] = acc + x * dskip[h];
    }
    *(device float4*)(state_out + off) = s;
}

// y <- rmsnorm(y * silu(z)) per group of inner / groups values with the group's weights; threadgroup (group, token)
kernel void m2_gate_norm(device float* y [[buffer(0)]], device const float* zx [[buffer(1)]],
                         device const float* w [[buffer(2)]], constant M2Params& P [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    const uint n = P.inner / P.groups, off = tg.x * n;
    device float* yr = y + ulong(tg.y) * P.inner + off;
    device const float* z = zx + ulong(tg.y) * P.in_dim + off;
    float ss = 0.f;
    for (uint i = tid; i < n; i += 256) {
        const float v = yr[i] * siluf(z[i]);
        yr[i] = v;
        ss += v * v;
    }
    ss = tg_sum(ss, tmp, tid, sg, lane);
    const float scale = 1.0f / sqrt(ss / float(n) + P.eps);
    for (uint i = tid; i < n; i += 256) yr[i] = yr[i] * scale * w[off + i];
}

// Prefill attention, head dim 128: threadgroup (token, KV head), a simdgroup per Q head of the group walks the
// positions 0 .. pos0 + t in order with an online softmax; a lane holds 4 dimensions. The K and V rows are shared by
// the simdgroups of the group through the cache.
kernel void attend_flat(device const float* q [[buffer(0)]], device const float* kc [[buffer(1)]],
                        device const float* vc [[buffer(2)]], device float* o [[buffer(3)]],
                        constant AttnFParams& P [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint t = P.t_base + tg.x, kvh = tg.y, h = kvh * (P.nh / P.nkv) + sg;
    if (t >= P.nb) return;
    const ulong nq = P.nh * P.hd;
    const float4 qv = *(device const float4*)(q + t * nq + h * P.hd + lane * 4);
    float m = -INFINITY, l = 0.f;
    float4 acc = 0.f;
    const uint cells = P.pos0 + t + 1;
    for (uint c = 0; c < cells; ++c) {
        const ulong row = (ulong(c) * P.nkv + kvh) * P.hd + lane * 4;
        const float s = simd_sum(dot(qv, *(device const float4*)(kc + row))) * P.scale;
        const float mn = max(m, s), corr = exp(m - mn), p = exp(s - mn);
        l = l * corr + p;
        acc = acc * corr + p * *(device const float4*)(vc + row);
        m = mn;
    }
    *(device float4*)(o + t * nq + h * P.hd + lane * 4) = acc / l;
}

// Sigmoid routing of one token per threadgroup of 1024 (n_expert <= 1024): score s = sigmoid(logit), the n_used largest
// s + bias (ties to the lower index), weight = s / max(sum of the chosen s in rank order, 2^-14) * scale
kernel void route_sig(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                      device int* ids [[buffer(2)]], device float* weights [[buffer(3)]],
                      device atomic_uint* nan_count [[buffer(4)]], constant RouteSParams& P [[buffer(5)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    logits += t * P.n_expert, ids += t * P.n_used, weights += t * P.n_used;
    threadgroup float key[1024];
    threadgroup float chosen[1024];
    float s = 0.f;
    if (tid < P.n_expert) {
        s = 1.0f / (1.0f + exp(-clean_logit(logits, tid, P.n_expert, nan_count)));
        const float k = s + bias[tid];
        key[tid] = isnan(k) ? -FLT_MAX : k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < P.n_expert) {
        const float ke = key[tid];
        uint rank = 0;
        for (uint j = 0; j < P.n_expert; ++j) rank += key[j] > ke || (key[j] == ke && j < tid);
        if (rank < P.n_used) ids[rank] = int(tid), chosen[rank] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < P.n_used) {
        float sum = 0.f;
        for (uint r = 0; r < P.n_used; ++r) sum += chosen[r];
        weights[tid] = chosen[tid] / max(sum, 6.103515625e-5f) * P.scale;
    }
}

// mixed[t] = sum over the chosen of weight * expert output (latent width P.d)
kernel void moe_wsum(device const float* out [[buffer(0)]], device const float* weights [[buffer(1)]],
                     device float* y [[buffer(2)]], constant SumParams& P [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= P.d * P.nb) return;
    const uint t = i / P.d, j = i % P.d;
    float acc = 0.f;
    for (uint s = 0; s < P.n_used; ++s) acc += weights[t * P.n_used + s] * out[(t * P.n_used + s) * P.d + j];
    y[i] = acc;
}

kernel void moe_wsum_v4(device const float4* out [[buffer(0)]], device const float* weights [[buffer(1)]],
                        device float4* y [[buffer(2)]], constant SumParams& P [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    const uint d4 = P.d >> 2;
    if (i >= d4 * P.nb) return;
    const uint t = i / d4, j = i % d4;
    float4 acc = float4(0.f);
    for (uint s = 0; s < P.n_used; ++s) acc += weights[t * P.n_used + s] * out[(t * P.n_used + s) * d4 + j];
    y[i] = acc;
}
