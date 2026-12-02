// Kolibri 1.1 sliding-window attention ops for the megakernel (models/kolibri1/kernel.hip):
//   OP_KOLIBRI_SLIDING_PREP: per-head QK RMSNorm + full 128-dim NeoX RoPE + f16 ring KV store
//   OP_KOLIBRI_SLIDING_ATTN: causal sliding-window decode attention over f16 ring cache, int8 output
#pragma once

#include <cmath>

#include "backends/hip/kernels/ops/mega_op_common.h"

namespace tona::gpu {
namespace {

__device__ __forceinline__ void kolibri_neox_pair(float& x0, float& x1, int i, int64_t pos, float base) {
    const double theta = (double)pos * pow((double)base, -2.0 * (double)i / 128.0);
    const double c = cos(theta), s = sin(theta);
    const double a = x0, b = x1;
    x0 = (float)(a * c - b * s);
    x1 = (float)(a * s + b * c);
}

struct KolibriNormCfg {
    float eps, base;
    int64_t pos;
    bool do_rope;
};

// Per-head RMSNorm (dim=128) + optional full 128-dim NeoX RoPE in one wave (4 elements per lane: i, i+32, i+64, i+96)
__device__ __forceinline__ void kolibri_norm_head128(float* x, const float* w, const KolibriNormCfg& cfg, int lane) {
    float a0 = x[lane], a1 = x[lane + 64], b0 = x[lane + 32], b1 = x[lane + 96];
    const float ss = wave_sum(a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + cfg.eps);
    a0 *= inv * w[lane];
    a1 *= inv * w[lane + 64];
    b0 *= inv * w[lane + 32];
    b1 *= inv * w[lane + 96];
    if (cfg.do_rope) {
        kolibri_neox_pair(a0, a1, lane, cfg.pos, cfg.base);
        kolibri_neox_pair(b0, b1, lane + 32, cfg.pos, cfg.base);
    }
    x[lane] = a0;
    x[lane + 64] = a1;
    x[lane + 32] = b0;
    x[lane + 96] = b1;
}

// p[0] q, p[1] q_norm, p[2] k, p[3] k_norm, p[4] v, p[5] ring (_Float16[ring_cap][2 * nkv * 128]);
// i[0] = nh, i[1] = nkv, i[2] = ring_cap; f[0] = eps, f[1] = rope_base.
__device__ __noinline__ void op_kolibri_sliding_prep(const MegaOp& op, const Ctx& c) {
    float* q = (float*)op.p[0];
    const float* qn = (const float*)op.p[1];
    float* k = (float*)op.p[2];
    const float* kn = (const float*)op.p[3];
    const float* v = (const float*)op.p[4];
    _Float16* ring = (_Float16*)op.p[5];
    const int nh = op.i[0], nkv = op.i[1], rcap = op.i[2];
    const float eps = op.f[0], base = op.f[1];
    const int total_q = c.nb * nh, total_kv = c.nb * nkv;
    for (int id = c.gw; id < total_q + total_kv; id += c.GW) {
        if (id < total_q) {
            const int b = id / nh, h = id % nh;
            kolibri_norm_head128(q + ((int64_t)b * nh + h) * 128, qn, {eps, base, c.pos + b, true}, c.lane);
        } else {
            const int kid = id - total_q, b = kid / nkv, h = kid % nkv;
            float* kh = k + ((int64_t)b * nkv + h) * 128;
            const float* vh = v + ((int64_t)b * nkv + h) * 128;
            kolibri_norm_head128(kh, kn, {eps, base, c.pos + b, true}, c.lane);
            const int64_t slot = (c.pos + b) % rcap;
            _Float16* dst_k = ring + (slot * 2 * nkv + h) * 128;
            _Float16* dst_v = ring + (slot * 2 * nkv + nkv + h) * 128;
            for (int off = c.lane; off < 128; off += WAVE) {
                dst_k[off] = (_Float16)kh[off];
                dst_v[off] = (_Float16)vh[off];
            }
        }
    }
}

// p[0] q, p[1] ring (const _Float16*), p[2] o, p[3] q_o.q, p[4] q_o.meta;
// i[0] = nh, i[1] = nkv, i[2] = window, i[3] = ring_cap; f[0] = scale.
__device__ __noinline__ void op_kolibri_sliding_attn(const MegaOp& op, const Ctx& c) {
    const float* q = (const float*)op.p[0];
    const _Float16* ring = (const _Float16*)op.p[1];
    float* o = (float*)op.p[2];
    int8_t* qo = (int8_t*)op.p[3];
    Q8Meta* qm = (Q8Meta*)op.p[4];
    const int nh = op.i[0], nkv = op.i[1], win = op.i[2], rcap = op.i[3], grp = nh / nkv;
    const float scale = op.f[0];
    for (int id = c.gw; id < c.nb * nh; id += c.GW) {
        const int b = id / nh, h = id % nh, kvh = h / grp;
        const float* qh = q + ((int64_t)b * nh + h) * 128;
        const float q0 = qh[c.lane], q1 = qh[c.lane + 32], q2 = qh[c.lane + 64], q3 = qh[c.lane + 96];
        const int64_t pos = c.pos + b;
        const int64_t c0 = pos - win + 1 > 0 ? pos - win + 1 : 0;
        float m = -INFINITY, s = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int64_t p = c0; p <= pos; p++) {
            const int64_t slot = p % rcap;
            const _Float16* kh = ring + (slot * 2 * nkv + kvh) * 128;
            const _Float16* vh = ring + (slot * 2 * nkv + nkv + kvh) * 128;
            float dot = q0 * (float)kh[c.lane] + q1 * (float)kh[c.lane + 32] + q2 * (float)kh[c.lane + 64] +
                        q3 * (float)kh[c.lane + 96];
            dot = wave_sum(dot) * scale;
            const float nm = fmaxf(m, dot);
            const float alpha = expf(m - nm);
            const float beta = expf(dot - nm);
            s = s * alpha + beta;
            a0 = a0 * alpha + beta * (float)vh[c.lane];
            a1 = a1 * alpha + beta * (float)vh[c.lane + 32];
            a2 = a2 * alpha + beta * (float)vh[c.lane + 64];
            a3 = a3 * alpha + beta * (float)vh[c.lane + 96];
            m = nm;
        }
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        const int64_t base = ((int64_t)b * nh + h) * 128;
        const float out[4] = {a0 * inv, a1 * inv, a2 * inv, a3 * inv};
        for (int k = 0; k < 4; k++) {
            const int64_t idx = base + k * 32 + c.lane;
            o[idx] = out[k];
            if (qo) wave_q8(out[k], idx, qo, qm);
        }
    }
}

__device__ __forceinline__ bool dispatch_kolibri_sliding(const MegaOp& op, const Ctx& c) {
    if (op.kind == OP_KOLIBRI_SLIDING_PREP) {
        op_kolibri_sliding_prep(op, c);
        return true;
    }
    if (op.kind == OP_KOLIBRI_SLIDING_ATTN) {
        op_kolibri_sliding_attn(op, c);
        return true;
    }
    return false;
}

}  // namespace
}  // namespace tona::gpu
