// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Metal kernels for the Granite Docling V2 SigLIP2 vision encoder, pixel-shuffle connector, DeepStack mergers,
// and optional density router.

// Abramowitz & Stegun 7.1.26 rational approximation for erf(x) (|err| < 1.5e-7; MSL has no built-in erf).
static inline float gd_erff(float x) {
    const float s = x < 0.0f ? -1.0f : 1.0f;
    const float a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float poly =
        (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return s * (1.0f - poly * exp(-a * a));
}

static inline float gd_vit_epilogue(float v, float prev, uint ep) {
    if (ep == 1u) return prev + v;
    if (ep == 2u) return 0.5f * v * (1.0f + tanh(0.79788456080286535588f * v * (1.0f + 0.044715f * v * v)));
    if (ep == 3u) return 0.5f * v * (1.0f + gd_erff(v * 0.70710678118654752440f));
    return v;
}

template <bool IsF32>
static inline float gd_vit_load_w(device const void* w, ulong idx) {
    if (IsF32) return ((device const float*)w)[idx];
    return float(((device const half*)w)[idx]);
}

template <bool IsF32>
static inline float gd_vit_tile_elem(device const void* p, uint row, uint col, uint lim_r, uint lim_c) {
    if (row >= lim_r || col >= lim_c) return 0.0f;
    return gd_vit_load_w<IsF32>(p, ulong(row) * lim_c + col);
}

static inline void gd_vit_store_elem(device float* y, device const float* bias, constant GdVitGemmParams& P, uint r,
                                     uint c, float a) {
    if (r >= P.M || c >= P.N) return;
    const ulong idx = ulong(r) * P.N + c;
    const float v = a + (P.has_bias ? bias[c] : 0.0f);
    const float prev = P.epilogue == 1u ? y[idx] : 0.0f;
    y[idx] = gd_vit_epilogue(v, prev, P.epilogue);
}

// 32x32 output tile with 16x16 threads (2x2 per thread): handles arbitrary M, N, K (including K=4304, K=12288, M=1).
template <bool IsF32>
kernel void gd_vit_gemm_impl(device const float* x [[buffer(0)]], device const void* w [[buffer(1)]],
                             device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
                             constant GdVitGemmParams& P [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint2 tid [[thread_position_in_threadgroup]]) {
    constexpr uint BM = 32u, BN = 32u, BK = 16u;
    threadgroup float As[BM][BK + 1u];
    threadgroup float Bs[BN][BK + 1u];
    const uint tx = tid.x, ty = tid.y, m0 = tg.y * BM, n0 = tg.x * BN;
    float4 acc = float4(0.0f);
    for (uint k0 = 0; k0 < P.K; k0 += BK) {
        const uint kk = k0 + tx;
        As[ty][tx] = gd_vit_tile_elem<true>(x, m0 + ty, kk, P.M, P.K);
        As[ty + 16u][tx] = gd_vit_tile_elem<true>(x, m0 + ty + 16u, kk, P.M, P.K);
        Bs[ty][tx] = gd_vit_tile_elem<IsF32>(w, n0 + ty, kk, P.N, P.K);
        Bs[ty + 16u][tx] = gd_vit_tile_elem<IsF32>(w, n0 + ty + 16u, kk, P.N, P.K);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < BK; ++k) {
            const float a0 = As[ty * 2u][k], a1 = As[ty * 2u + 1u][k];
            const float b0 = Bs[tx * 2u][k], b1 = Bs[tx * 2u + 1u][k];
            acc.x = fma(a0, b0, acc.x);
            acc.y = fma(a0, b1, acc.y);
            acc.z = fma(a1, b0, acc.z);
            acc.w = fma(a1, b1, acc.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint r0 = m0 + ty * 2u, c0 = n0 + tx * 2u;
    gd_vit_store_elem(y, bias, P, r0, c0, acc.x);
    gd_vit_store_elem(y, bias, P, r0, c0 + 1u, acc.y);
    gd_vit_store_elem(y, bias, P, r0 + 1u, c0, acc.z);
    gd_vit_store_elem(y, bias, P, r0 + 1u, c0 + 1u, acc.w);
}

kernel void gd_vit_layernorm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                             device const float* b [[buffer(2)]], device float* y [[buffer(3)]],
                             constant GdVitLnParams& P [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    device const float* xr = x + ulong(row) * P.d;
    device float* yr = y + ulong(row) * P.d;
    float s = 0.0f;
    for (uint i = tid; i < P.d; i += 256u) s += xr[i];
    const float mean = tg_sum(s, tmp, tid, sg, lane) / float(P.d);
    float v = 0.0f;
    for (uint i = tid; i < P.d; i += 256u) {
        const float df = xr[i] - mean;
        v += df * df;
    }
    const float inv = rsqrt(tg_sum(v, tmp, tid, sg, lane) / float(P.d) + P.eps);
    for (uint i = tid; i < P.d; i += 256u) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

kernel void gd_vit_mha(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                       device const float* v [[buffer(2)]], device float* out [[buffer(3)]],
                       constant GdVitMhaParams& P [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[4];
    const uint qi = tg.x, h = tg.y, d = P.n_head * P.hd, h_off = h * P.hd;
    device const float* qp = q + ulong(qi) * d + h_off;
    const float q0 = tid < P.hd ? qp[tid] * P.scale : 0.0f;
    const float q1 = tid + 128u < P.hd ? qp[tid + 128u] * P.scale : 0.0f;
    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (uint kj = 0; kj < P.n_tok; ++kj) {
        device const float* kp = k + ulong(kj) * d + h_off;
        device const float* vp = v + ulong(kj) * d + h_off;
        float dot = (tid < P.hd ? q0 * kp[tid] : 0.0f) + (tid + 128u < P.hd ? q1 * kp[tid + 128u] : 0.0f);
        dot = simd_sum(dot);
        if (lane == 0u) sm[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float s = sm[0] + sm[1] + sm[2] + sm[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mn = max(m, s);
        const float al = l > 0.0f ? exp(m - mn) : 0.0f;
        const float p = exp(s - mn);
        if (tid < P.hd) a0 = a0 * al + p * vp[tid];
        if (tid + 128u < P.hd) a1 = a1 * al + p * vp[tid + 128u];
        l = l * al + p;
        m = mn;
    }
    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    device float* op = out + ulong(qi) * d + h_off;
    if (tid < P.hd) op[tid] = a0 * inv_l;
    if (tid + 128u < P.hd) op[tid + 128u] = a1 * inv_l;
}

kernel void gd_vit_add_inplace(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                               constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] += y[i];
}

kernel void gd_vit_gelu_exact_inplace(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]],
                                      uint i [[thread_position_in_grid]]) {
    if (i < n) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + gd_erff(v * 0.70710678118654752440f));
    }
}

kernel void gd_vit_pixel_shuffle(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                                 constant GdVitShuffleParams& P [[buffer(2)]], uint idx [[thread_position_in_grid]]) {
    const uint out_h = P.gh / P.scale, out_w = P.gw / P.scale;
    const ulong out_d = ulong(P.d) * P.scale * P.scale;
    const ulong total = ulong(out_h) * out_w * out_d;
    if (ulong(idx) >= total) return;
    const ulong tok = ulong(idx) / out_d, rem = ulong(idx) - tok * out_d;
    const uint c = uint(rem % P.d), sub = uint(rem / P.d);
    const uint dy = sub / P.scale, dx = sub % P.scale;
    const uint by = uint(tok / out_w), bx = uint(tok % out_w);
    const ulong src_tok = ulong(by * P.scale + dy) * P.gw + (bx * P.scale + dx);
    dst[idx] = src[src_tok * P.d + c];
}

kernel void gd_router_pool(device const float* x [[buffer(0)]], device const float* att_logits [[buffer(1)]],
                           device float* pooled [[buffer(2)]], constant GdRouterPoolParams& P [[buffer(3)]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[8];
    float mx = -INFINITY;
    for (uint i = tid; i < P.n_tok; i += 256u) mx = max(mx, att_logits[i]);
    mx = simd_max(mx);
    if (lane == 0u) tmp[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_v = tmp[0];
    for (uint w = 1u; w < 8u; ++w) max_v = max(max_v, tmp[w]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint i = tid; i < P.n_tok; i += 256u) sum += exp(att_logits[i] - max_v);
    const float tot = tg_sum(sum, tmp, tid, sg, lane);
    const float inv = tot > 0.0f ? (1.0f / tot) : 0.0f;
    for (uint j = tid; j < P.d; j += 256u) {
        float acc = 0.0f;
        for (uint i = 0; i < P.n_tok; ++i) acc = fma(exp(att_logits[i] - max_v) * inv, x[ulong(i) * P.d + j], acc);
        pooled[j] = acc;
    }
}

// clang-format off
template [[host_name("gd_vit_gemm_f32")]] kernel void gd_vit_gemm_impl<true>(
    device const float*, device const void*, device const float*, device float*, constant GdVitGemmParams&, uint2, uint2);
template [[host_name("gd_vit_gemm_f16")]] kernel void gd_vit_gemm_impl<false>(
    device const float*, device const void*, device const float*, device float*, constant GdVitGemmParams&, uint2, uint2);
// clang-format on
