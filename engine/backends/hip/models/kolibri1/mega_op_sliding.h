// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 sliding-window attention ops for the megakernel (models/kolibri1/kernel.hip):
//   OP_KOLIBRI_SLIDING_PREP: per-head QK RMSNorm + full 128-dim NeoX RoPE (fast range-reduced sincosf) + f16 ring store
//   OP_KOLIBRI_SLIDING_ATTN: Split-K RDNA4 WMMA GQA-12 sliding-window decode attention over f16 ring
#pragma once

#include <cmath>

#include "backends/hip/kernels/ops/mega_op_common.h"
#include "backends/hip/models/kolibri1/mega_op_attn_wmma.h"

namespace tona::gpu {
namespace {

inline constexpr float kKolibriTwoPiF = 6.28318530717958647692f;

// Double-float (hi + lo) representation of 10000^(-2*i/128) / (2*pi) for pure-FP32 RoPE (max err 1.6e-10 rad at 262K).
__constant__ float d_kolibri_inv2pi_hi[64] = {
    1.59154937e-01f, 1.37822509e-01f, 1.19349368e-01f, 1.03352293e-01f, 8.94993991e-02f, 7.75032863e-02f,
    6.71150833e-02f, 5.81192672e-02f, 5.03292121e-02f, 4.35833037e-02f, 3.77415866e-02f, 3.26828659e-02f,
    2.83021964e-02f, 2.45086923e-02f, 2.12236531e-02f, 1.83789264e-02f, 1.59154944e-02f, 1.37822507e-02f,
    1.19349370e-02f, 1.03352293e-02f, 8.94994009e-03f, 7.75032910e-03f, 6.71150815e-03f, 5.81192691e-03f,
    5.03292121e-03f, 4.35833028e-03f, 3.77415842e-03f, 3.26828659e-03f, 2.83021969e-03f, 2.45086919e-03f,
    2.12236517e-03f, 1.83789257e-03f, 1.59154949e-03f, 1.37822505e-03f, 1.19349372e-03f, 1.03352300e-03f,
    8.94994009e-04f, 7.75032910e-04f, 6.71150803e-04f, 5.81192668e-04f, 5.03292133e-04f, 4.35833033e-04f,
    3.77415854e-04f, 3.26828653e-04f, 2.83021946e-04f, 2.45086907e-04f, 2.12236526e-04f, 1.83789263e-04f,
    1.59154937e-04f, 1.37822499e-04f, 1.19349374e-04f, 1.03352293e-04f, 8.94994009e-05f, 7.75032895e-05f,
    6.71150847e-05f, 5.81192689e-05f, 5.03292104e-05f, 4.35833026e-05f, 3.77415854e-05f, 3.26828667e-05f,
    2.83021964e-05f, 2.45086921e-05f, 2.12236519e-05f, 1.83789252e-05f};
__constant__ float d_kolibri_inv2pi_lo[64] = {
    6.42063824e-09f,  -6.20796792e-09f, 2.29466490e-09f,  3.24627991e-09f,  2.54291965e-09f,  2.45328446e-09f,
    -3.31602884e-10f, 2.16610743e-10f,  5.17329929e-12f,  -1.58464930e-09f, -1.84855165e-09f, 1.42789947e-11f,
    -5.82655202e-10f, -4.62091670e-10f, -3.43103879e-10f, -3.35393741e-10f, -1.02994224e-10f, -4.34532271e-10f,
    4.32019698e-11f,  3.24627991e-10f,  6.80274517e-11f,  -2.20332849e-10f, 1.53104224e-10f,  -1.64603442e-10f,
    5.17330102e-13f,  -6.53326768e-11f, 4.79754847e-11f,  1.42789903e-12f,  -1.04831643e-10f, 3.56960989e-13f,
    1.05387997e-10f,  3.63098163e-11f,  -5.68655505e-11f, -2.01701624e-11f, -1.89628677e-11f, -3.73863961e-11f,
    6.80274500e-12f,  -2.20332849e-11f, 2.69519546e-11f,  6.82272034e-12f,  -1.15897994e-11f, -1.23540336e-11f,
    -6.84398371e-12f, 5.96355604e-12f,  1.27999000e-11f,  1.16772286e-11f,  1.80765060e-12f,  -2.18978438e-12f,
    5.95497696e-12f,  3.80374985e-12f,  -3.35147817e-12f, 3.53731822e-12f,  6.80274522e-13f,  -7.48137012e-13f,
    -1.67037911e-12f, -1.50051521e-12f, 1.75140317e-12f,  -5.07807609e-13f, -6.84398393e-13f, -8.58835897e-13f,
    -5.38999455e-13f, -2.87468698e-13f, 9.08360843e-13f,  8.72415204e-13f};

__device__ __forceinline__ void kolibri_neox_pair(float& x0, float& x1, int i, int64_t pos, float base) {
    float rem;
    if (base == 10000.0f) {
        const float pf = (float)pos;
        const float hi = d_kolibri_inv2pi_hi[i], lo = d_kolibri_inv2pi_lo[i];
        const float p_hi = pf * hi;
        const float p_lo = fmaf(pf, hi, -p_hi) + pf * lo;
        rem = ((p_hi - rintf(p_hi)) + p_lo) * kKolibriTwoPiF;
    } else {
        const double theta = (double)pos * pow((double)base, -2.0 * (double)i / 128.0);
        rem = (float)(theta - 6.28318530717958647692 * rint(theta * 0.15915494309189533577));
    }
    float s, c;
    __sincosf(rem, &s, &c);
    const float a = x0, b = x1;
    x0 = a * c - b * s;
    x1 = a * s + b * c;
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

// p[0] q, p[1] ring (const _Float16*), p[2] partials; i[0]=nh, i[1]=nkv, i[2]=window, i[3]=ring_cap; f[0]=scale.
__device__ __noinline__ void op_kolibri_sliding_attn(const MegaOp& op, const Ctx& c) {
    const float* q = (const float*)op.p[0];
    const _Float16* ring = (const _Float16*)op.p[1];
    float* part = (float*)op.p[2];
    const int nh = op.i[0], nkv = op.i[1], win = op.i[2], rcap = op.i[3], g = nh / nkv;
    const float scale = op.f[0];
    const fa::Lds<kKolibriHd> l = fa::lds_of<kKolibriHd>(c.sm);
    const int lane = c.lane, r16 = lane & 15;
    for (int it = (int)blockIdx.x; it < c.nb * nkv * kKolibriSpl; it += (int)gridDim.x) {
        const KolibriSplitMeta t{it / kKolibriSpl / nkv, it / kKolibriSpl % nkv, nh, nkv, it % kKolibriSpl};
        const int64_t pos = c.pos + t.b;
        const int64_t win_start = pos - win + 1 > 0 ? pos - win + 1 : 0;
        const int n_cells = (int)(pos - win_start + 1);
        const int ch = kolibri_attn_chunk(n_cells), cs = t.s * ch;
        if (cs >= n_cells) continue;
        const int ce = n_cells < cs + ch ? n_cells : cs + ch;
        fa::half8 qa[fa::Geo<kKolibriHd>::STEPS] = {};
        const float* qr = r16 < g ? q + ((int64_t)t.b * nh + t.kvh * g + r16) * kKolibriHd : nullptr;
        fa::load_q<kKolibriHd>(qr, scale, qa, lane);
        lds_sync();
        fa::reset_rows(l.mrow, l.lrow);
        fa::float8 acc = {};
        int base_slot = (int)((win_start + cs) % rcap);
        const KolibriRingSrc src{ring, nkv, t.kvh, rcap};
        for (int c0 = cs; c0 < ce; c0 += fa::CC) {
            const int cn = fa::CC < ce - c0 ? fa::CC : ce - c0;
            lds_sync();
            kolibri_stage_ring(src, base_slot, cn, l);
            kolibri_wmma_step(qa, l, acc, cn, lane);
            base_slot += fa::CC;
            if (base_slot >= rcap) base_slot -= rcap;
        }
        kolibri_store_part(t, l, acc, part, lane);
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
    if (op.kind == OP_KOLIBRI_ATTN_MERGE) {
        op_kolibri_attn_merge(op, c);
        return true;
    }
    return false;
}

}  // namespace
}  // namespace tona::gpu
