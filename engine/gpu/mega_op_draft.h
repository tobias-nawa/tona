// Drafter step functions around the attention: dynamic convolution and norm + RoPE of q and k.
// Part of the kernel translation unit (arch/<name>/kernel.hip, no -fgpu-rdc); do not include elsewhere.
#pragma once

#include "gpu/mega_op_common.h"

namespace tona::gpu {
namespace {

// Convolution over the tokens of the block with kernel 2 and groups of i[1] channels (side i[2]): the weight of tap t
// for channel c = dyn[g + G·(t + 2·side)] + base[c + d·(t + 2·side)], g = c / group. in, out, q: d = i[0] per token;
// dyn: 4·G per token. i[3] = 1: out += convolution (residual). HasScale: multiply input by f[0] (NVFP4 per-tensor
// scale).
template <bool HasScale = false>
__device__ __noinline__ void op_dconv(const MegaOp& op, const Ctx& c) {
    const float* in = (const float*)op.p[0];
    const float* dyn = (const float*)op.p[1];
    const float* base = (const float*)op.p[2];
    float* out = (float*)op.p[3];
    int8_t* q = (int8_t*)op.p[4];
    Q8Meta* meta = (Q8Meta*)op.p[5];
    const int d = op.i[0], grp = op.i[1], side = op.i[2], G = d / grp, P = 4 * G;
    const float in_sc = HasScale ? op.f[0] : 1.0f;
    for (int64_t t = c.gt; t < (int64_t)c.nb * d; t += c.GT) {
        const int b = (int)(t / d), ch = (int)(t % d), g = ch / grp;
        float acc = 0;
        for (int tap = 0; tap < 2 && tap <= b; tap++) {
            const float x = HasScale ? in[(int64_t)(b - tap) * d + ch] * in_sc : in[(int64_t)(b - tap) * d + ch];
            acc += (dyn[(int64_t)b * P + g + G * (tap + 2 * side)] + base[ch + d * (tap + 2 * side)]) * x;
        }
        const float o = op.i[3] ? out[t] + acc : acc;
        out[t] = o;
        if (q) wave_q8(o, t, q, meta);
    }
}

struct DqkRope {
    int64_t pos;
    float base, eps, in_scale;
};

// One wave: RMSNorm ⊙ w over 128 values, then NeoX RoPE over all 128 (pairs i, i + 64)
template <typename T, bool HasScale = false>
__device__ __forceinline__ void wave_norm_rope128(const float* src, T* dst, const float* w, const DqkRope& r) {
    const int lane = threadIdx.x % WAVE;
    float v[4], ss = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        v[k] = HasScale ? src[lane + 32 * k] * r.in_scale : src[lane + 32 * k];
        ss += v[k] * v[k];
    }
    const float scale = rsqrtf(wave_sum(ss) / 128 + r.eps);
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] *= scale * w[lane + 32 * k];
    rope_pair(v[0], v[2], lane, 128, r.pos, r.base);
    rope_pair(v[1], v[3], lane + 32, 128, r.pos, r.base);
#pragma unroll
    for (int k = 0; k < 4; k++) dst[lane + 32 * k] = (T)v[k];
}

// i[2] = 0: block at pos, q heads in place, K/V at pos + b; i[2] = 1: only K/V at pos − commit + b (context).
// q: nh*128 per token; k, v: nkv*128 per token; Kc, Vc by position, float or (T = _Float16, i[4] = 1) half.
// HasScale: optional p[7] points to float[3] = {q_scale, k_scale, v_scale} (null -> 1.0f).
template <typename T, bool HasScale = false>
__device__ void op_dqk_t(const MegaOp& op, const Ctx& c) {
    float* q = (float*)op.p[0];
    const float* q_norm = (const float*)op.p[1];
    const float* k = (const float*)op.p[2];
    const float* v = (const float*)op.p[3];
    const float* k_norm = (const float*)op.p[4];
    T* Kc = (T*)op.p[5];
    T* Vc = (T*)op.p[6];
    const float* sc = HasScale ? (const float*)op.p[7] : nullptr;
    const float q_sc = sc ? sc[0] : 1.0f, k_sc = sc ? sc[1] : 1.0f, v_sc = sc ? sc[2] : 1.0f;
    const int nkv = op.i[1], ctx = op.i[2], nh = ctx ? 0 : op.i[0], hd = 128;
    const int64_t ring = op.i[3];  // places in the KV ring (window + buffer)
    const int64_t p0 = ctx ? c.pos - c.P->commit : c.pos;
    const int per = nh + nkv;
    for (int64_t u0 = c.gw; u0 < (int64_t)c.nb * per; u0 += c.GW) {
        const int b = (int)(u0 / per), u = (int)(u0 % per);
        const int64_t pos = p0 + b;
        if (u < nh) {
            float* qh = q + ((int64_t)b * op.i[0] + u) * hd;
            wave_norm_rope128<float, HasScale>(qh, qh, q_norm, {pos, op.f[1], op.f[0], q_sc});
        } else {
            const int h = u - nh;
            const int64_t slot = pos % ring;
            wave_norm_rope128<T, HasScale>(k + ((int64_t)b * nkv + h) * hd, Kc + (slot * nkv + h) * hd, k_norm,
                                           {pos, op.f[1], op.f[0], k_sc});
            for (int i = c.lane; i < hd; i += WAVE) {
                const float vv = v[((int64_t)b * nkv + h) * hd + i];
                Vc[(slot * nkv + h) * hd + i] = (T)(HasScale ? vv * v_sc : vv);
            }
        }
    }
}

template <bool HasScale = false>
__device__ __noinline__ void op_dqk(const MegaOp& op, const Ctx& c) {
    if (op.i[4])
        op_dqk_t<_Float16, HasScale>(op, c);
    else
        op_dqk_t<float, HasScale>(op, c);
}

// Standalone quantize for drafter-only profiles (same formula as OP_QUANT in mega_op_norm.h)
[[maybe_unused]] __device__ __noinline__ void op_dquant(const MegaOp& op, const Ctx& c) {
    const float* x = (const float*)op.p[0];
    int8_t* q = (int8_t*)op.p[1];
    Q8Meta* meta = (Q8Meta*)op.p[2];
    const int n = op.i[0];
    for (int64_t u = c.gw; u < (int64_t)c.nb * (n / 32); u += c.GW) {
        const int64_t i = u * 32 + c.lane;
        wave_q8(x[i], i, q, meta);
    }
}

// Drafter RMSNorm with input scale f[1] (NVFP4 fc.scale) and optional anchor ring write p[5] (i[1] rows) at slot
// (pos - commit + b) % ring_rows for LiLiCorr context g_{pos-1}
[[maybe_unused]] __device__ __noinline__ void op_dnorm(const MegaOp& op, const Ctx& c) {
    const float* x = (const float*)op.p[0];
    const float* w = (const float*)op.p[1];
    float* out = (float*)op.p[2];
    int8_t* q = (int8_t*)op.p[3];
    Q8Meta* meta = (Q8Meta*)op.p[4];
    float* ring = (float*)op.p[5];
    const int n = op.i[0], ring_rows = op.i[1];
    const float in_sc = op.f[1];
    const int64_t p0 = c.pos - c.P->commit;
    for (int b = 0; b < c.nb; b++) {
        const float* xb = x + (int64_t)b * n;
        float ss = 0;
        for (int i = threadIdx.x; i < n; i += THREADS) {
            const float v = xb[i] * in_sc;
            ss += v * v;
        }
        const float scale = rsqrtf(block_sum(ss, c.sm) / n + op.f[0]);
        float* rdst = (ring && ring_rows > 0) ? ring + ((p0 + b) % ring_rows) * (int64_t)n : nullptr;
        for (int64_t j = c.gt; j < n; j += c.GT) {
            const float o = xb[j] * in_sc * scale * w[j];
            out[(int64_t)b * n + j] = o;
            if (rdst) rdst[j] = o;
            if (q) wave_q8(o, (int64_t)b * n + j, q, meta);
        }
    }
}

// Drafter SwiGLU with per-tensor NVFP4 scales: f[0] = gate_scale, f[1] = up_scale
[[maybe_unused]] __device__ __noinline__ void op_dswiglu(const MegaOp& op, const Ctx& c) {
    const float* g = (const float*)op.p[0];
    const float* u = (const float*)op.p[1];
    float* out = (float*)op.p[2];
    int8_t* q = (int8_t*)op.p[3];
    Q8Meta* meta = (Q8Meta*)op.p[4];
    const float g_sc = op.f[0], u_sc = op.f[1];
    for (int64_t w = c.gw; w < (int64_t)c.nb * (op.i[0] / 32); w += c.GW) {
        const int64_t i = w * 32 + c.lane;
        const float a = silu_f(g[i] * g_sc) * (u[i] * u_sc);
        out[i] = a;
        wave_q8(a, i, q, meta);
    }
}

}  // namespace
}  // namespace tona::gpu
