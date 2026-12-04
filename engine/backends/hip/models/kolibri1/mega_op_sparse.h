// Kolibri 1.1 token-level indexed sparse attention ops for the megakernel (models/kolibri1/kernel.hip):
//   OP_KOLIBRI_SPARSE_PREP:  per-head QK RMSNorm (NoPE) + NVFP4 K/V store + raw K0 ring staging
//   OP_KOLIBRI_SPARSE_SCORE: exact raw-mean block summary + NVFP4 routing Q + pool/token selection
//   OP_KOLIBRI_SPARSE_ATTN:  gather decode attention over NVFP4 K/V cells, int8 output
#pragma once

#include <cmath>

#include "backends/hip/kernels/ops/mega_op_common.h"
#include "backends/hip/models/kolibri1/mega_op_sliding.h"
#include "backends/hip/models/kolibri1/nvfp4_dev.h"
#include "backends/hip/models/kolibri1/radix_select.h"

namespace tona::gpu {
namespace {

inline constexpr int kKolibriSink = 8;
inline constexpr int kKolibriRecent = 128;
inline constexpr int kKolibriRouteMax = 12;

__device__ __forceinline__ void kolibri_write_block_summary(const float* raw_k0, int raw_cap, int64_t end_pos,
                                                            int pool_block, uint8_t* dst_blk) {
    float mean[128];
    const float inv = 1.0f / (float)pool_block;
    const int64_t start = end_pos - pool_block + 1;
    for (int i = 0; i < 128; i++) {
        float acc = 0.0f;
        for (int j = 0; j < pool_block; j++) acc += raw_k0[((start + j) % raw_cap) * 128 + i];
        mean[i] = acc * inv;
    }
    kolibri::nvfp4_pack_head(mean, dst_blk);
}

// p[0] q, p[1] q_norm, p[2] k (nullable), p[3] k_norm (nullable), p[4] v (nullable),
// p[5] kv_nvfp4 (uint8_t[max_ctx][2*nkv*72]), p[6] raw_k0 (float[raw_cap][128]);
// i[0]=nh, i[1]=nkv, i[2]=owns_kv, i[3]=raw_cap; f[0]=eps.
__device__ __noinline__ void op_kolibri_sparse_prep(const MegaOp& op, const Ctx& c) {
    float* q = (float*)op.p[0];
    const float* qn = (const float*)op.p[1];
    float* k = (float*)op.p[2];
    const float* kn = (const float*)op.p[3];
    const float* v = (const float*)op.p[4];
    uint8_t* kv = (uint8_t*)op.p[5];
    float* raw_k0 = (float*)op.p[6];
    const int nh = op.i[0], nkv = op.i[1], owns_kv = op.i[2], raw_cap = op.i[3];
    const float eps = op.f[0];
    const int total_q = c.nb * nh, total_kv = owns_kv ? c.nb * nkv : 0;
    const int64_t kv_stride = (int64_t)2 * nkv * kolibri::kNvfp4HeadBytes;
    for (int id = c.gw; id < total_q + total_kv; id += c.GW) {
        if (id < total_q) {
            const int b = id / nh, h = id % nh;
            kolibri_norm_head128(q + ((int64_t)b * nh + h) * 128, qn, {eps, 0.0f, 0, false}, c.lane);
        } else {
            const int kid = id - total_q, b = kid / nkv, h = kid % nkv;
            float* kh = k + ((int64_t)b * nkv + h) * 128;
            const float* vh = v + ((int64_t)b * nkv + h) * 128;
            kolibri_norm_head128(kh, kn, {eps, 0.0f, 0, false}, c.lane);
            if (c.lane == 0) {
                const int64_t pos = c.pos + b;
                uint8_t* row = kv + pos * kv_stride;
                kolibri::nvfp4_pack_head(kh, row + (int64_t)h * kolibri::kNvfp4HeadBytes);
                kolibri::nvfp4_pack_head(vh, row + (int64_t)(nkv + h) * kolibri::kNvfp4HeadBytes);
                if (h == 0 && raw_k0 && raw_cap > 0) {
                    float* dst = raw_k0 + (pos % raw_cap) * 128;
                    for (int i = 0; i < 128; i++) dst[i] = kh[i];
                }
            }
        }
    }
}

__device__ __forceinline__ float kolibri_route_score(const uint8_t* qr, int n_route, const uint8_t* k0, float inv) {
    float total = 0.0f;
    for (int h = 0; h < n_route; h++) {
        const float dot = kolibri::nvfp4_dot128(qr + (int64_t)h * kolibri::kNvfp4HeadBytes, k0);
        total += fmaxf(dot, 0.0f);
    }
    return total * inv;
}

struct SparseScoreCtx {
    const uint8_t* kv;
    const uint8_t* blk_sum;
    uint8_t* pm;
    float* sc;
    int32_t* cb;
    const uint8_t* qr;
    int n, n_route, topk, pblk, pblks;
    int64_t kv_stride;
    float inv;
};

__device__ __forceinline__ void kolibri_update_pool(const SparseScoreCtx& s, kolibri::RadixSmem& sm) {
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    const int n_full = s.n / s.pblk, n_blk = n_full + 1;
    if (s.n <= s.pblks * s.pblk) {
        for (int bi = tid; bi < n_blk; bi += nt) s.pm[bi] = 1;
        __syncthreads();
        return;
    }
    for (int bi = tid; bi < n_full; bi += nt)
        s.sc[bi] = kolibri_route_score(s.qr, s.n_route, s.blk_sum + (int64_t)bi * kolibri::kNvfp4HeadBytes, s.inv);
    if (tid == 0) s.sc[n_full] = (s.n % s.pblk == 0) ? -INFINITY : 0.0f;
    for (int bi = tid; bi < n_blk; bi += nt) s.pm[bi] = 0;
    __syncthreads();
    kolibri::radix_find_topk_thresh(s.sc, 0, n_blk, s.pblks, sm);
    kolibri::radix_mark_mask(s.sc, 0, n_blk, s.pm, sm);
}

__device__ __forceinline__ int kolibri_select_cells(const SparseScoreCtx& s, kolibri::RadixSmem& sm) {
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    if (s.n <= s.topk + kKolibriSink + kKolibriRecent) {
        for (int j = tid; j < s.n; j += nt) s.cb[j] = j;
        __syncthreads();
        return s.n;
    }
    const int lo = kKolibriSink, hi = s.n - kKolibriRecent;
    for (int j = lo + tid; j < hi; j += nt) {
        s.sc[j] = (s.pm && !s.pm[j / s.pblk])
                      ? -INFINITY
                      : kolibri_route_score(s.qr, s.n_route, s.kv + (int64_t)j * s.kv_stride, s.inv);
    }
    if (tid < kKolibriSink) s.cb[tid] = tid;
    if (tid == 0) sm.out_n = kKolibriSink;
    __syncthreads();
    kolibri::radix_find_topk_thresh(s.sc, lo, hi, s.topk, sm);
    kolibri::radix_emit_cells(s.sc, lo, hi, s.cb, sm);
    const int base = sm.out_n;
    for (int t = tid; t < kKolibriRecent; t += nt) s.cb[base + t] = hi + t;
    __syncthreads();
    return base + kKolibriRecent;
}

__device__ __forceinline__ void kolibri_maybe_flush_blk(const float* raw_k0, uint8_t* blk_sum, int64_t pos, int pblk,
                                                        bool owns_kv) {
    if ((int)threadIdx.x != 0 || !owns_kv || !raw_k0 || !blk_sum || pblk <= 0) return;
    if ((pos + 1) % pblk == 0)
        kolibri_write_block_summary(raw_k0, pblk + BMAX, pos, pblk, blk_sum + (pos / pblk) * kolibri::kNvfp4HeadBytes);
}

// p[0] q, p[1] kv_nvfp4, p[2] blk_sum, p[3] pool_mask, p[4] scores, p[5] cells, p[6] q_route, p[7] raw_k0 (if owns_kv);
// i[0]=nh, i[1]=nkv, i[2]=flags (bit0: is_pool_source, bit1: owns_kv), i[3]=index_topk, i[4]=pool_block,
// i[5]=pool_blocks, i[6]=max_blocks, i[7]=max_ctx.
__device__ __noinline__ void op_kolibri_sparse_score(const MegaOp& op, const Ctx& c) {
    static_assert(sizeof(kolibri::RadixSmem) <= SM_FLOATS * sizeof(float), "RadixSmem must fit in megakernel LDS");
    if (blockIdx.x != 0) return;
    const int tid = (int)threadIdx.x;
    auto& rsm = *reinterpret_cast<kolibri::RadixSmem*>(c.sm);
    const float* q = (const float*)op.p[0];
    const uint8_t* kv = (const uint8_t*)op.p[1];
    uint8_t* blk_sum = (uint8_t*)op.p[2];
    uint8_t* pool_mask = (uint8_t*)op.p[3];
    float* scores = (float*)op.p[4];
    int32_t* cells = (int32_t*)op.p[5];
    uint8_t* q_route = (uint8_t*)op.p[6];
    const float* raw_k0 = (const float*)op.p[7];
    const int nh = op.i[0], nkv = op.i[1], flags = op.i[2], topk = op.i[3];
    const int pblk = op.i[4], pblks = op.i[5], max_blk = op.i[6], max_ctx = op.i[7];
    const bool is_pool = (flags & 1) != 0, owns_kv = (flags & 2) != 0;
    const int n_route = nh / nkv < kKolibriRouteMax ? nh / nkv : kKolibriRouteMax;
    const float inv = 1.0f / ((float)n_route * sqrtf(128.0f));
    const int64_t kv_stride = (int64_t)2 * nkv * kolibri::kNvfp4HeadBytes;

    for (int b = 0; b < c.nb; b++) {
        const int64_t pos = c.pos + b;
        kolibri_maybe_flush_blk(raw_k0, blk_sum, pos, pblk, owns_kv);
        uint8_t* qr = q_route + (int64_t)b * kKolibriRouteMax * kolibri::kNvfp4HeadBytes;
        if (tid < n_route)
            kolibri::nvfp4_pack_head(q + ((int64_t)b * nh + tid) * 128, qr + (int64_t)tid * kolibri::kNvfp4HeadBytes);
        __syncthreads();
        const SparseScoreCtx s{kv,
                               blk_sum,
                               pool_mask ? pool_mask + (int64_t)b * max_blk : nullptr,
                               scores + (int64_t)b * max_ctx,
                               cells + (int64_t)b * MAX_CELLS,
                               qr,
                               (int)(pos + 1),
                               n_route,
                               topk,
                               pblk,
                               pblks,
                               kv_stride,
                               inv};
        if (is_pool && blk_sum && s.pm) kolibri_update_pool(s, rsm);
        const int nc = kolibri_select_cells(s, rsm);
        if (tid == 0) c.P->n_cells[c.r0 + b] = nc;
        __syncthreads();
    }
}

// p[0] q, p[1] kv_nvfp4 (of kv_source), p[2] cells, p[3] o, p[4] q_o.q, p[5] q_o.meta;
// i[0]=nh, i[1]=nkv; f[0]=scale.
__device__ __noinline__ void op_kolibri_sparse_attn(const MegaOp& op, const Ctx& c) {
    const float* q = (const float*)op.p[0];
    const uint8_t* kv = (const uint8_t*)op.p[1];
    const int32_t* cells = (const int32_t*)op.p[2];
    float* o = (float*)op.p[3];
    int8_t* qo = (int8_t*)op.p[4];
    Q8Meta* qm = (Q8Meta*)op.p[5];
    const int nh = op.i[0], nkv = op.i[1], grp = nh / nkv;
    const float scale = op.f[0];
    const int64_t kv_stride = (int64_t)2 * nkv * kolibri::kNvfp4HeadBytes;
    for (int id = c.gw; id < c.nb * nh; id += c.GW) {
        const int b = id / nh, h = id % nh, kvh = h / grp;
        const float* qh = q + ((int64_t)b * nh + h) * 128;
        const float q0 = qh[c.lane], q1 = qh[c.lane + 32], q2 = qh[c.lane + 64], q3 = qh[c.lane + 96];
        const int nc = c.P->n_cells[c.r0 + b];
        const int32_t* cb = cells + (int64_t)b * MAX_CELLS;
        float m = -INFINITY, s = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int ci = 0; ci < nc; ci++) {
            const uint8_t* row = kv + (int64_t)cb[ci] * kv_stride;
            const uint8_t* kh = row + (int64_t)kvh * kolibri::kNvfp4HeadBytes;
            const uint8_t* vh = row + (int64_t)(nkv + kvh) * kolibri::kNvfp4HeadBytes;
            float dot = q0 * kolibri::nvfp4_read_val(kh, c.lane) + q1 * kolibri::nvfp4_read_val(kh, c.lane + 32) +
                        q2 * kolibri::nvfp4_read_val(kh, c.lane + 64) + q3 * kolibri::nvfp4_read_val(kh, c.lane + 96);
            dot = wave_sum(dot) * scale;
            const float nm = fmaxf(m, dot);
            const float alpha = expf(m - nm);
            const float beta = expf(dot - nm);
            s = s * alpha + beta;
            a0 = a0 * alpha + beta * kolibri::nvfp4_read_val(vh, c.lane);
            a1 = a1 * alpha + beta * kolibri::nvfp4_read_val(vh, c.lane + 32);
            a2 = a2 * alpha + beta * kolibri::nvfp4_read_val(vh, c.lane + 64);
            a3 = a3 * alpha + beta * kolibri::nvfp4_read_val(vh, c.lane + 96);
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

__device__ __forceinline__ bool dispatch_kolibri_sparse(const MegaOp& op, const Ctx& c) {
    if (op.kind == OP_KOLIBRI_SPARSE_PREP) {
        op_kolibri_sparse_prep(op, c);
        return true;
    }
    if (op.kind == OP_KOLIBRI_SPARSE_SCORE) {
        op_kolibri_sparse_score(op, c);
        return true;
    }
    if (op.kind == OP_KOLIBRI_SPARSE_ATTN) {
        op_kolibri_sparse_attn(op, c);
        return true;
    }
    return false;
}

}  // namespace
}  // namespace tona::gpu
