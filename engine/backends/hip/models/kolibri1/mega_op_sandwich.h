// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 fused sandwich RMSNorm and ungated MoE sum ops for the megakernel (models/kolibri1/kernel.hip).
// OP_SANDWICH_NORM: y' = rmsnorm(y) * w_post; R' = R + y'; xn = rmsnorm(R') * w_next (+ int8 quant).
// Without y (y == nullptr): R' = R; xn = rmsnorm(R') * w_next (first embedding norm or final output norm).
// OP_MOE_SUM_UNGATED: y[t] = sum_e w_e * ed[e] + sh[t] (fixed-point sum of GPU+CPU routed experts + ungated shared).
#pragma once

#include "backends/hip/kernels/ops/mega_op_common.h"

namespace tona::gpu {
namespace {

constexpr int kSandWpt = MWAVES / PNB;

struct SandwichArgs {
    const float *R, *y, *w_post, *w_next;
    float *Rout, *xn;
    int8_t* q;
    Q8Meta* meta;
    int d;
    float eps;
};

__device__ __forceinline__ void sandwich_post_scales(const SandwichArgs& a, const Ctx& c, float* part, float* scale) {
    const int wv = threadIdx.x / WAVE, sub = wv % kSandWpt;
    for (int b = wv / kSandWpt; b < c.nb; b += MWAVES / kSandWpt) {
        const float4* y4 = reinterpret_cast<const float4*>(a.y + (int64_t)b * a.d);
        float ss = 0.0f;
#pragma unroll 4
        for (int i = sub * WAVE + c.lane; i < a.d / 4; i += kSandWpt * WAVE) {
            const float4 u = y4[i];
            ss += u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
        }
        ss = wave_sum(ss);
        if (c.lane == 0) part[b * kSandWpt + sub] = ss;
    }
    lds_sync();
    if ((int)threadIdx.x < c.nb) {
        float t = 0.0f;
        for (int i = 0; i < kSandWpt; i++) t += part[threadIdx.x * kSandWpt + i];
        scale[threadIdx.x] = rsqrtf(t / (float)a.d + a.eps);
    }
    lds_sync();
}

__device__ __forceinline__ void sandwich_res_scales(const SandwichArgs& a, const Ctx& c, const float* y_scale,
                                                    float* part, float* r_scale) {
    const int wv = threadIdx.x / WAVE, sub = wv % kSandWpt;
    for (int b = wv / kSandWpt; b < c.nb; b += MWAVES / kSandWpt) {
        const float4* R4 = reinterpret_cast<const float4*>(a.R + (int64_t)b * a.d);
        const float4* y4 = a.y ? reinterpret_cast<const float4*>(a.y + (int64_t)b * a.d) : nullptr;
        const float4* wp4 = a.w_post ? reinterpret_cast<const float4*>(a.w_post) : nullptr;
        const float ys = y_scale ? y_scale[b] : 1.0f;
        float ss = 0.0f;
#pragma unroll 4
        for (int i = sub * WAVE + c.lane; i < a.d / 4; i += kSandWpt * WAVE) {
            float4 v = R4[i];
            if (y4) {
                const float4 u = y4[i];
                const float4 w = wp4[i];
                v.x += u.x * ys * w.x;
                v.y += u.y * ys * w.y;
                v.z += u.z * ys * w.z;
                v.w += u.w * ys * w.w;
            }
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = wave_sum(ss);
        if (c.lane == 0) part[b * kSandWpt + sub] = ss;
    }
    lds_sync();
    if ((int)threadIdx.x < c.nb) {
        float t = 0.0f;
        for (int i = 0; i < kSandWpt; i++) t += part[threadIdx.x * kSandWpt + i];
        r_scale[threadIdx.x] = rsqrtf(t / (float)a.d + a.eps);
    }
    lds_sync();
}

// p[0] R, p[1] y (nullable), p[2] w_post (nullable), p[3] w_next (nullable), p[4] Rout, p[5] xn, p[6] q, p[7] meta;
// i[0] = d; f[0] = eps.
__device__ __noinline__ void op_sandwich_norm(const MegaOp& op, const Ctx& c) {
    const SandwichArgs a{(const float*)op.p[0],
                         (const float*)op.p[1],
                         (const float*)op.p[2],
                         (const float*)op.p[3],
                         (float*)op.p[4],
                         (float*)op.p[5],
                         (int8_t*)op.p[6],
                         (Q8Meta*)op.p[7],
                         op.i[0],
                         op.f[0]};
    float* y_scale = c.sm + 64;
    float* r_scale = c.sm + 96;
    if (a.y && a.w_post) sandwich_post_scales(a, c, c.sm, y_scale);
    if (a.w_next) sandwich_res_scales(a, c, a.y && a.w_post ? y_scale : nullptr, c.sm, r_scale);
    for (int64_t t = c.gt; t < (int64_t)c.nb * a.d; t += c.GT) {
        const int b = (int)(t / a.d);
        const int col = (int)(t % a.d);
        const float add = a.y ? (a.w_post ? a.y[t] * y_scale[b] * a.w_post[col] : a.y[t]) : 0.0f;
        const float v = a.R[t] + add;
        if (a.Rout) a.Rout[t] = v;
        if (!a.w_next) continue;
        const float o = v * r_scale[b] * a.w_next[col];
        if (a.xn) a.xn[t] = o;
        if (a.q) wave_q8(o, t, a.q, a.meta);
    }
}

// p[0] ed, p[1] sh, p[2] y, p[3] cpu_y (nullable); i[0] = UMAX, i[1] = d
__device__ __noinline__ void op_moe_sum_ungated(const MegaOp& op, const Ctx& c) {
    const float* ed = (const float*)op.p[0];
    const float* sh = (const float*)op.p[1];
    float* y = (float*)op.p[2];
    const int d = op.i[1], nu = c.P->n_u;
    float* w_all = c.sm;
    for (int k = threadIdx.x; k < c.nb * UMAX; k += THREADS) w_all[k] = c.P->ew[k];
    lds_sync();
    for (int64_t t = c.gt; t < (int64_t)c.nb * d; t += c.GT) {
        const int b = (int)(t / d);
        const int64_t i = t % d;
        const float* w = w_all + b * UMAX;
        int64_t a = c.P->n_cpu ? ((const int64_t*)op.p[3])[t] : 0;
        for (int e = 0; e < nu; e++)
            if (w[e] != 0.0f) a += tona::det::to_fix(w[e] * ed[((int64_t)b * UMAX + e) * d + i]);
        y[t] = tona::det::from_fix(a) + sh[t];
    }
}

// p[0] g, p[1] u, p[2] out, p[3] q, p[4] meta; i[0] = dense_ff (multiple of 32)
__device__ __noinline__ void op_kolibri_dense_swiglu(const MegaOp& op, const Ctx& c) {
    const float* g = (const float*)op.p[0];
    const float* u = (const float*)op.p[1];
    float* out = (float*)op.p[2];
    int8_t* q = (int8_t*)op.p[3];
    Q8Meta* meta = (Q8Meta*)op.p[4];
    const int ff = op.i[0];
    for (int64_t t = c.gt; t < (int64_t)c.nb * ff; t += c.GT) {
        const float a = tona::det::silu(g[t]) * u[t];
        out[t] = a;
        if (q) wave_q8(a, t, q, meta);
    }
}

__device__ __forceinline__ bool dispatch_kolibri_norm_moe(const MegaOp& op, const Ctx& c) {
    if (op.kind == OP_SANDWICH_NORM) {
        op_sandwich_norm(op, c);
        return true;
    }
    if (op.kind == OP_MOE_SUM_UNGATED) {
        op_moe_sum_ungated(op, c);
        return true;
    }
    if (op.kind == OP_SWIGLU) {
        op_kolibri_dense_swiglu(op, c);
        return true;
    }
    return false;
}

}  // namespace
}  // namespace tona::gpu
