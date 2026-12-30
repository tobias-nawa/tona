// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Fused hyper-connection (gated residual) ops for qwen4exp:
// 1. OP_GR_DOWN: intra-block split-K=2 Q8_0 down projection with interleaved sub-blocks (keeps all 512 waves busy and
//    keeps the active qxn window L0-resident across waves) plus split-K=16 Q8_0 inject rows (blocks 0..n_inj-1).
// 2. OP_GR_UP_MIX: fused Q8_0 up projection + 4-stream HC sigmoid mix + Q8 quant, loading two adjacent output channels
//    per wave together to hide VRAM latency and reuse each LDS x load across both channels.
// With hc2_ the activations (stream and low-rank vector) come as two int8 planes: the second holds what the first left
// over (wave_q8x2), the decoded weights run against both and the two dot products add. The integer dot product is
// V_DOT4_I32_IU8 (AMD RDNA4 ISA reference guide, "VOP3P Opcodes" table 98, opcode 22, p. 403; clamp bit ignored, p.
// 83), the same instruction as the one plane form, so the extra plane costs one more dot per 4 values, not another read
// of the weights. Part of the kernel translation unit (models/qwen4exp/kernel.hip); do not include elsewhere.
#pragma once

#include "backends/hip/kernels/matvec/matvec_q8_row.h"
#include "backends/hip/kernels/ops/mega_op_common.h"

namespace tona::gpu {
namespace {

struct GrChunk {
    const uint8_t* row;
    const int8_t* xq;
    const Q8Meta* xm;
    const int8_t* xq2;  // second int8 plane of x (null: one plane): the same decoded weights run against both
    const Q8Meta* xm2;
    int sub_start, sub_end, step;
    int64_t xs;
    int lane, nb;
};

// Partial Q8_0 dot product for one row over strided sub-blocks (sub0 = sub_start + lane, stride G * step) across 32
// lanes. Interleaved step=64 keeps both halves of a split-K=2 row in the same L0 window of xq.
template <int NB>
__device__ __forceinline__ void gr_q8_strided(const GrChunk& g, float (&s)[NB]) {
    constexpr int G = 2;
    const Tabs tb{};
#pragma unroll
    for (int b = 0; b < NB; b++) s[b] = 0;
    for (int sub0 = g.sub_start + g.lane; sub0 < g.sub_end; sub0 += G * g.step) {
        Dec o[G];
#pragma unroll
        for (int k = 0; k < G; k++)
            if (sub0 + k * g.step < g.sub_end) decode_q8<8>(g.row, sub0 + k * g.step, tb, o[k]);
        const Q8RowArgs a{g.row, g.xq, g.xm, g.sub_end * 32, g.lane, g.step, g.nb, g.xs, ~0u};
        row_q8_round<8, NB, G>(a, sub0, o, s);
        if (g.xq2) {
            const Q8RowArgs a2{g.row, g.xq2, g.xm2, g.sub_end * 32, g.lane, g.step, g.nb, g.xs, ~0u};
            row_q8_round<8, NB, G>(a2, sub0, o, s);
        }
    }
    reduce_lanes<NB>(WAVE, s);
}

struct GrDownX {
    const int8_t* xq;
    const Q8Meta* xm;
    const int8_t* xq2;
    const Q8Meta* xm2;
    float* red;
};

// Split-K=2 Q8_0 down projection: 8 rows per block (2 waves/row = 512/512 active waves for r_out = 256).
template <int NB>
__device__ __forceinline__ void gr_down_rows(const MegaOp& op, const Ctx& c, const GrDownX& gx, int r_in, int r_out) {
    const uint8_t* w = (const uint8_t*)op.p[0];
    float* lo = (float*)op.p[4];
    const int64_t rb = (int64_t)(r_in / 32) * 34;
    const int subs = r_in / 32;
    const int wv = threadIdx.x / WAVE, pair = wv >> 1, half = wv & 1;
    const int per_blk = MWAVES / 2, stride_r = (int)gridDim.x * per_blk;
    const float scale = op.f[0];
    for (int base = (int)blockIdx.x * per_blk; base < r_out; base += stride_r) {
        const int r = base + pair;
        float s[NB];
        if (r < r_out)
            gr_q8_strided<NB>(
                {w + (int64_t)r * rb, gx.xq, gx.xm, gx.xq2, gx.xm2, half * WAVE, subs, 2 * WAVE, r_in, c.lane, c.nb},
                s);
        if (r < r_out && half == 1 && c.lane == 0) {
#pragma unroll
            for (int b = 0; b < NB; b++) gx.red[pair * NB + b] = s[b];
        }
        lds_sync();
        if (r < r_out && half == 0 && c.lane == 0) {
#pragma unroll
            for (int b = 0; b < NB; b++)
                if (b < c.nb) lo[(int64_t)b * r_out + r] = silu_f((s[b] + gx.red[pair * NB + b]) * scale);
        }
        if (base + stride_r < r_out) lds_sync();
    }
}

// Split-K=16 Q8_0 inject rows: block b computes inject row b (0..n_inj-1) using all 16 waves of that block.
template <int NB>
__device__ __forceinline__ void gr_down_inject(const MegaOp& op, const Ctx& c, const GrDownX& gx, int r_in, int n_inj) {
    if ((int)blockIdx.x >= n_inj) return;
    const uint8_t* winj = (const uint8_t*)op.p[1];
    float* inj = (float*)op.p[5];
    const int64_t rb = (int64_t)(r_in / 32) * 34;
    const int subs = r_in / 32, wv = threadIdx.x / WAVE;
    const int chunk = subs / MWAVES;
    const int sb = wv * chunk, se = (wv + 1 == MWAVES) ? subs : sb + chunk;
    float s[NB];
    gr_q8_strided<NB>({winj + (int64_t)blockIdx.x * rb, gx.xq, gx.xm, gx.xq2, gx.xm2, sb, se, WAVE, r_in, c.lane, c.nb},
                      s);
    if (c.lane == 0) {
#pragma unroll
        for (int b = 0; b < NB; b++) gx.red[wv * NB + b] = s[b];
    }
    lds_sync();
    if (wv == 0 && c.lane < c.nb) {
        float acc = 0;
        for (int w = 0; w < MWAVES; w++) acc += gx.red[w * NB + c.lane];
        inj[(int64_t)c.lane * 32 + blockIdx.x] = acc;
    }
}

template <int NB>
__device__ __forceinline__ void gr_down_body(const MegaOp& op, const Ctx& c, const GrDownX& gx, int r_in, int r_out,
                                             int n_inj) {
    gr_down_rows<NB>(op, c, gx, r_in, r_out);
    if (op.p[1] && n_inj > 0) {
        lds_sync();
        gr_down_inject<NB>(op, c, gx, r_in, n_inj);
    }
}

// Copies x (int8 values and their metadata) of nb tokens into LDS at lx; returns the end of the copy in bytes
__device__ __forceinline__ int64_t gr_stage_x(const int8_t* xq, const Q8Meta* xm, int8_t* lx, int64_t qbytes,
                                              int64_t mbytes) {
    Q8Meta* lm = reinterpret_cast<Q8Meta*>(lx + qbytes);
    const uint4* xsrc = reinterpret_cast<const uint4*>(xq);
    for (int64_t i = threadIdx.x; i < qbytes / 16; i += THREADS) reinterpret_cast<uint4*>(lx)[i] = xsrc[i];
    const uint2* msrc = reinterpret_cast<const uint2*>(xm);
    for (int64_t i = threadIdx.x; i < mbytes / 8; i += THREADS) reinterpret_cast<uint2*>(lm)[i] = msrc[i];
    return qbytes + mbytes;
}

template <int NB>
__device__ __noinline__ void op_gr_down(const MegaOp& op, const Ctx& c) {
    const int r_in = op.i[0], r_out = op.i[1], n_inj = op.i[2];
    const int8_t* xq = (const int8_t*)op.p[2];
    const Q8Meta* xm = (const Q8Meta*)op.p[3];
    const int8_t* xq2 = (const int8_t*)op.p[8];  // second plane (null: one plane)
    const Q8Meta* xm2 = (const Q8Meta*)op.p[9];
    const int64_t qbytes = (int64_t)c.nb * r_in;
    const int64_t mbytes = (int64_t)c.nb * (r_in / 32) * (int64_t)sizeof(Q8Meta);
    const int64_t xbytes = (qbytes + mbytes) * (xq2 ? 2 : 1);
    // Stage b_.qxn (and its second plane) into LDS for multi-token passes (w=2..4: <= 40 KB + 256 B reduction <=
    // XSTAGE_BYTES) so all 16 waves/block read x via ds_load from LDS instead of thrashing the 32 KB L0 cache.
    if (c.nb > 1 && xbytes + (int64_t)MWAVES * NB * 4 <= XSTAGE_BYTES) {
        int8_t* lx = reinterpret_cast<int8_t*>(c.sm);
        const int64_t first = gr_stage_x(xq, xm, lx, qbytes, mbytes);
        int8_t* lx2 = xq2 ? lx + first : nullptr;
        if (xq2) gr_stage_x(xq2, xm2, lx2, qbytes, mbytes);
        lds_sync();
        gr_down_body<NB>(op, c,
                         {lx, reinterpret_cast<Q8Meta*>(lx + qbytes), lx2,
                          lx2 ? reinterpret_cast<Q8Meta*>(lx2 + qbytes) : nullptr, c.sm + xbytes / 4},
                         r_in, r_out, n_inj);
    } else {
        gr_down_body<NB>(op, c, {xq, xm, xq2, xm2, c.sm}, r_in, r_out, n_inj);
    }
}

struct GrUpArgs {
    const uint8_t* wup;
    const float* xn;
    const int8_t* lx;
    const Q8Meta* lm;
    const int8_t* lx2;  // second plane of the quantized low-rank vector in LDS (null: one plane)
    const Q8Meta* lm2;
    int d, r_in, lane, nb;
};

// Multiply two decoded Q8_0 sub-blocks (adjacent channels) against tokens [B0, B1), reading LDS x once per token.
template <int NB, int B0, int B1>
__device__ __forceinline__ void gr_up_apply_pair(const GrUpArgs& u, int sub, const Dec& o0, const Dec& o1,
                                                 float (&s0)[NB], float (&s1)[NB]) {
    const int subs = u.r_in / 32;
#pragma unroll
    for (int b = B0; b < B1; b++) {
        if (b >= u.nb) continue;
        const uint4* xp = reinterpret_cast<const uint4*>(u.lx + (int64_t)b * u.r_in + sub * 32);
        const uint4 xa = xp[0], xc = xp[1];
        const Q8Meta mm = u.lm[(int64_t)b * subs + sub];
        const int xi[8] = {(int)xa.x, (int)xa.y, (int)xa.z, (int)xa.w, (int)xc.x, (int)xc.y, (int)xc.z, (int)xc.w};
        s0[b] = apply_q8<8>(o0, xi, mm, s0[b]);
        s1[b] = apply_q8<8>(o1, xi, mm, s1[b]);
        if (!u.lx2) continue;
        const uint4* xp2 = reinterpret_cast<const uint4*>(u.lx2 + (int64_t)b * u.r_in + sub * 32);
        const uint4 xa2 = xp2[0], xc2 = xp2[1];
        const Q8Meta mm2 = u.lm2[(int64_t)b * subs + sub];
        const int xi2[8] = {(int)xa2.x, (int)xa2.y, (int)xa2.z, (int)xa2.w,
                            (int)xc2.x, (int)xc2.y, (int)xc2.z, (int)xc2.w};
        s0[b] = apply_q8<8>(o0, xi2, mm2, s0[b]);
        s1[b] = apply_q8<8>(o1, xi2, mm2, s1[b]);
    }
}

// Two adjacent channels (ci, ci + 1) across all 4 streams in 1 wave: issues both Q8_0 row loads in flight together and
// reuses each LDS x load across both channels (2x MLP, 50% LDS traffic).
template <int NB>
__device__ __forceinline__ void gr_up_mix_pair(const GrUpArgs& u, int ci, float* m_out) {
    const int g = u.lane >> 3, j = u.lane & 7, subs = u.r_in / 32;
    const int64_t rb = (int64_t)subs * 34, n = (int64_t)4 * u.d;
    const uint8_t* row0 = u.wup + (int64_t)(g * u.d + ci) * rb;
    const uint8_t* row1 = row0 + rb;
    const Tabs tb{};
    float s0[NB], s1[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) s0[b] = 0, s1[b] = 0;
    for (int sub = j; sub < subs; sub += 8) {
        Dec o0, o1;
        decode_q8<8>(row0, sub, tb, o0);
        decode_q8<8>(row1, sub, tb, o1);
        constexpr int H = NB > 4 ? 4 : NB;
        gr_up_apply_pair<NB, 0, H>(u, sub, o0, o1, s0, s1);
        if constexpr (NB > H) {
            if (u.nb > H) {
                __builtin_amdgcn_sched_barrier(0);
                gr_up_apply_pair<NB, H, NB>(u, sub, o0, o1, s0, s1);
            }
        }
    }
    reduce_lanes<NB>(8, s0);
    reduce_lanes<NB>(8, s1);
#pragma unroll
    for (int b = 0; b < NB; b++) {
        if (b >= u.nb) continue;
        const int64_t base = (int64_t)b * n + (int64_t)g * u.d + ci;
        float v0 = u.xn[base] * sigm(s0[b]);
        float v1 = u.xn[base + 1] * sigm(s1[b]);
        v0 += __shfl_xor(v0, 8, WAVE), v1 += __shfl_xor(v1, 8, WAVE);
        v0 += __shfl_xor(v0, 16, WAVE), v1 += __shfl_xor(v1, 16, WAVE);
        if (u.lane == 0) m_out[b * 32] = v0 * 0.25f, m_out[b * 32 + 1] = v1 * 0.25f;
    }
}

// Fused Q8_0 gr.up + 4-stream HC sigmoid mix + Q8 quant: eliminates b_.gate traffic and 81 grid barriers per pass.
template <int NB>
__device__ __noinline__ void op_gr_up_mix(const MegaOp& op, const Ctx& c) {
    const uint8_t* wup = (const uint8_t*)op.p[0];
    const float* lo = (const float*)op.p[1];
    const float* xn = (const float*)op.p[2];
    float* mixed = (float*)op.p[3];
    int8_t* q = (int8_t*)op.p[4];
    Q8Meta* meta = (Q8Meta*)op.p[5];
    const int d = op.i[1], r_in = op.i[2], subs = r_in / 32;
    int8_t* lx = reinterpret_cast<int8_t*>(c.sm);
    Q8Meta* lm = reinterpret_cast<Q8Meta*>(lx + (int64_t)c.nb * r_in);
    const bool two = op.i[3] != 0;  // two int8 planes of lo
    // Keep lx2 16-byte aligned for uint4 loads when c.nb * subs is odd (sizeof(Q8Meta) == 8).
    const int64_t p1_bytes = ((int64_t)c.nb * (r_in + subs * (int64_t)sizeof(Q8Meta)) + 15) & ~int64_t{15};
    int8_t* lx2 = two ? lx + p1_bytes : nullptr;
    Q8Meta* lm2 = two ? reinterpret_cast<Q8Meta*>(lx2 + (int64_t)c.nb * r_in) : nullptr;
    float* m_lds = two ? reinterpret_cast<float*>(lm2 + (int64_t)c.nb * subs)
                       : reinterpret_cast<float*>(lm + (int64_t)c.nb * subs);
    const int wv = threadIdx.x / WAVE;
    for (int u = wv; u < c.nb * subs; u += MWAVES) {
        const int64_t i = (int64_t)u * 32 + c.lane;
        wave_q8x2(lo[i], i, lx, lm, lx2, lm2);
    }
    lds_sync();
    const GrUpArgs ua{wup, xn, lx, lm, lx2, lm2, d, r_in, c.lane, c.nb};
    const int n_grp = d / 32, gdim = (int)gridDim.x;
    for (int grp = (int)blockIdx.x; grp < n_grp; grp += gdim) {
        const int i0 = grp * 32, ch = wv * 2;
        gr_up_mix_pair<NB>(ua, i0 + ch, m_lds + ch);
        lds_sync();
        for (int b = wv; b < c.nb; b += MWAVES) {
            const float m = m_lds[b * 32 + c.lane];
            const int64_t idx = (int64_t)b * d + i0 + c.lane;
            mixed[idx] = m;
            wave_q8(m, idx, q, meta);
        }
        if (grp + gdim < n_grp) lds_sync();
    }
}

template <int NB>
__device__ __forceinline__ bool dispatch_hc(const MegaOp& op, const Ctx& c) {
    if (op.kind == OP_GR_DOWN) {
        op_gr_down<NB>(op, c);
        return true;
    }
    if (op.kind == OP_GR_UP_MIX) {
        op_gr_up_mix<NB>(op, c);
        return true;
    }
    return false;
}

}  // namespace
}  // namespace tona::gpu
