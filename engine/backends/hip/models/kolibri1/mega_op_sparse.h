// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 token-level indexed sparse attention ops for the megakernel (models/kolibri1/kernel.hip):
//   OP_KOLIBRI_SPARSE_PREP:   per-head QK RMSNorm (NoPE) + NVFP4 K/V store + q_route pack + blk_sum flush
//   OP_KOLIBRI_POOL_SCORE:    all-GPU parallel block-summary scoring (or pool_mask=1 when n <= 16K)
//   OP_KOLIBRI_POOL_SELECT:   block-0 256-thread 4-pass radix-select for top-1024 pool blocks
//   OP_KOLIBRI_SPARSE_SCORE:  all-GPU parallel FOSCAR-folded NVFP4 token scoring across all waves
//   OP_KOLIBRI_SPARSE_SELECT: block-0 256-thread 4-pass radix-select for top-2048 + sinks + recent cells
//   OP_KOLIBRI_SPARSE_ATTN:   Split-K RDNA4 WMMA GQA-12 gather decode attention over NVFP4 K/V cells
#pragma once

#include <cmath>

#include "backends/hip/kernels/ops/mega_op_common.h"
#include "backends/hip/models/kolibri1/mega_op_attn_wmma.h"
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

// 4-head wave sum (10 shuffles instead of 20), matching mega_op_idx.h heads4_sum.
__device__ __forceinline__ void kolibri_heads4_sum(const float (&d)[4], float (&out)[4], int lane) {
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    float keep0 = hi16 ? d[2] : d[0], keep1 = hi16 ? d[3] : d[1];
    const float send0 = hi16 ? d[0] : d[2], send1 = hi16 ? d[1] : d[3];
    keep0 += __shfl_xor(send0, 16, WAVE);
    keep1 += __shfl_xor(send1, 16, WAVE);
    float s = hi8 ? keep1 : keep0;
    s += __shfl_xor(hi8 ? keep0 : keep1, 8, WAVE);
    for (int off = 4; off > 0; off >>= 1) s += __shfl_xor(s, off, WAVE);
#pragma unroll
    for (int h = 0; h < 4; h++) out[h] = __shfl(s, 16 * (h >> 1) + 8 * (h & 1), WAVE);
}

// Unpack n_route NVFP4 routing query heads into LDS float[n_route][128] (<= 6 KiB inside c.sm).
__device__ __forceinline__ void kolibri_unpack_qr_lds(const uint8_t* qr, int n_route, float* dst) {
    const int total = n_route * 128;
    for (int idx = (int)threadIdx.x; idx < total; idx += THREADS) {
        const int h = idx >> 7, dim = idx & 127;
        dst[idx] = kolibri::nvfp4_read_val(qr + (int64_t)h * kolibri::kNvfp4HeadBytes, dim);
    }
    lds_sync();
}

// Score one NVFP4 key head k0 against n_route unpacked routing queries in qr_sm (one wave = 32 lanes x 4 dims).
__device__ __forceinline__ float kolibri_wave_score_k0(const float* qr_sm, int n_route, const uint8_t* k0, float inv,
                                                       int lane) {
    const float ks = kolibri::e4m3_decode(k0[64 + (lane >> 2)]);
    const uint16_t p = *reinterpret_cast<const uint16_t*>(k0 + lane * 2);
    const float kv0 = kolibri::e2m1_decode((uint8_t)(p & 0x0fu)) * ks;
    const float kv1 = kolibri::e2m1_decode((uint8_t)((p >> 4) & 0x0fu)) * ks;
    const float kv2 = kolibri::e2m1_decode((uint8_t)((p >> 8) & 0x0fu)) * ks;
    const float kv3 = kolibri::e2m1_decode((uint8_t)(p >> 12)) * ks;
    float total = 0.0f;
    const int g4_end = n_route >> 2;
    for (int g4 = 0; g4 < g4_end; g4++) {
        float d[4], out[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const float* qh = qr_sm + (g4 * 4 + r) * 128 + lane * 4;
            d[r] = qh[0] * kv0 + qh[1] * kv1 + qh[2] * kv2 + qh[3] * kv3;
        }
        kolibri_heads4_sum(d, out, lane);
#pragma unroll
        for (int r = 0; r < 4; r++) total += fmaxf(out[r], 0.0f);
    }
    for (int h = g4_end * 4; h < n_route; h++) {
        const float* qh = qr_sm + h * 128 + lane * 4;
        const float dot = wave_sum(qh[0] * kv0 + qh[1] * kv1 + qh[2] * kv2 + qh[3] * kv3);
        total += fmaxf(dot, 0.0f);
    }
    return total * inv;
}

__device__ __forceinline__ void kolibri_wave_mem_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

__device__ __forceinline__ void kolibri_prep_kv_head0(const MegaOp& op, const Ctx& c, int nkv, int raw_cap, int pblk,
                                                      int64_t kv_stride) {
    float* k = (float*)op.p[2];
    const float* kn = (const float*)op.p[3];
    const float* v = (const float*)op.p[4];
    uint8_t* kv = (uint8_t*)op.p[5];
    float* raw_k0 = (float*)op.p[6];
    uint8_t* blk_sum = (uint8_t*)op.p[8];
    const float eps = op.f[0];
    // Run h==0 across b=0..nb-1 sequentially in one wave so raw_k0 -> blk_sum flush is race-free for all pass widths.
    for (int b = 0; b < c.nb; b++) {
        float* kh = k + (int64_t)b * nkv * 128;
        const float* vh = v + (int64_t)b * nkv * 128;
        kolibri_norm_head128(kh, kn, {eps, 0.0f, 0, false}, c.lane);
        kolibri_wave_mem_fence();
        const int64_t pos = c.pos + b;
        uint8_t* row = kv + pos * kv_stride;
        kolibri::nvfp4_pack_head_wave(kh, row, c.lane);
        kolibri::nvfp4_pack_head_wave(vh, row + (int64_t)nkv * kolibri::kNvfp4HeadBytes, c.lane);
        if (raw_k0 && raw_cap > 0) {
            float* dst = raw_k0 + (pos % raw_cap) * 128;
            for (int off = c.lane; off < 128; off += WAVE) dst[off] = kh[off];
            kolibri_wave_mem_fence();
            if (c.lane == 0 && blk_sum && pblk > 0 && (pos + 1) % pblk == 0)
                kolibri_write_block_summary(raw_k0, raw_cap, pos, pblk,
                                            blk_sum + (pos / pblk) * kolibri::kNvfp4HeadBytes);
        }
        kolibri_wave_mem_fence();
    }
}

// p[0] q, p[1] q_norm, p[2] k (nullable), p[3] k_norm (nullable), p[4] v (nullable),
// p[5] kv_nvfp4, p[6] raw_k0, p[7] q_route, p[8] blk_sum (nullable);
// i[0]=nh, i[1]=nkv, i[2]=owns_kv, i[3]=raw_cap, i[4]=pblk; f[0]=eps.
__device__ __noinline__ void op_kolibri_sparse_prep(const MegaOp& op, const Ctx& c) {
    float* q = (float*)op.p[0];
    const float* qn = (const float*)op.p[1];
    float* k = (float*)op.p[2];
    const float* kn = (const float*)op.p[3];
    const float* v = (const float*)op.p[4];
    uint8_t* kv = (uint8_t*)op.p[5];
    uint8_t* q_route = (uint8_t*)op.p[7];
    const int nh = op.i[0], nkv = op.i[1], owns_kv = op.i[2], raw_cap = op.i[3], pblk = op.i[4];
    const int n_route = nh / nkv < kKolibriRouteMax ? nh / nkv : kKolibriRouteMax;
    const float eps = op.f[0];
    const int total_q = c.nb * nh, total_other_kv = owns_kv ? c.nb * (nkv - 1) : 0;
    const int total_tasks = total_q + (owns_kv ? 1 + total_other_kv : 0);
    const int64_t kv_stride = (int64_t)2 * nkv * kolibri::kNvfp4HeadBytes;
    for (int id = c.gw; id < total_tasks; id += c.GW) {
        if (id < total_q) {
            const int b = id / nh, h = id % nh;
            float* qh = q + ((int64_t)b * nh + h) * 128;
            kolibri_norm_head128(qh, qn, {eps, 0.0f, 0, false}, c.lane);
            kolibri_wave_mem_fence();
            if (h < n_route && q_route)
                kolibri::nvfp4_pack_head_wave(
                    qh, q_route + ((int64_t)b * kKolibriRouteMax + h) * kolibri::kNvfp4HeadBytes, c.lane);
        } else if (id == total_q) {
            kolibri_prep_kv_head0(op, c, nkv, raw_cap, pblk, kv_stride);
        } else {
            const int kid = id - total_q - 1, b = kid / (nkv - 1), h = 1 + kid % (nkv - 1);
            float* kh = k + ((int64_t)b * nkv + h) * 128;
            const float* vh = v + ((int64_t)b * nkv + h) * 128;
            kolibri_norm_head128(kh, kn, {eps, 0.0f, 0, false}, c.lane);
            kolibri_wave_mem_fence();
            uint8_t* row = kv + (c.pos + b) * kv_stride;
            kolibri::nvfp4_pack_head_wave(kh, row + (int64_t)h * kolibri::kNvfp4HeadBytes, c.lane);
            kolibri::nvfp4_pack_head_wave(vh, row + (int64_t)(nkv + h) * kolibri::kNvfp4HeadBytes, c.lane);
        }
    }
}

// p[0] blk_sum, p[1] pool_mask, p[2] scores, p[3] q_route;
// i[0]=nh, i[1]=nkv, i[2]=pblk, i[3]=pblks, i[4]=max_blk, i[5]=max_ctx.
__device__ __noinline__ void op_kolibri_pool_score(const MegaOp& op, const Ctx& c) {
    const uint8_t* blk_sum = (const uint8_t*)op.p[0];
    uint8_t* pool_mask = (uint8_t*)op.p[1];
    float* scores = (float*)op.p[2];
    const uint8_t* q_route = (const uint8_t*)op.p[3];
    const int nh = op.i[0], nkv = op.i[1], pblk = op.i[2], pblks = op.i[3], max_blk = op.i[4], max_ctx = op.i[5];
    const int n_route = nh / nkv < kKolibriRouteMax ? nh / nkv : kKolibriRouteMax;
    const float inv = 1.0f / ((float)n_route * sqrtf(128.0f));
    for (int b = 0; b < c.nb; b++) {
        const int n = (int)(c.pos + b + 1), n_full = n / pblk, n_blk = n_full + 1;
        uint8_t* pm = pool_mask + (int64_t)b * max_blk;
        float* sc = scores + (int64_t)b * max_ctx;
        if (n <= pblks * pblk) {
            for (int bi = c.gt; bi < n_blk; bi += c.GT) pm[bi] = 1;
            continue;
        }
        kolibri_unpack_qr_lds(q_route + (int64_t)b * kKolibriRouteMax * kolibri::kNvfp4HeadBytes, n_route, c.sm);
        for (int bi = c.gw; bi < n_full; bi += c.GW) {
            const float v =
                kolibri_wave_score_k0(c.sm, n_route, blk_sum + (int64_t)bi * kolibri::kNvfp4HeadBytes, inv, c.lane);
            if (c.lane == 0) sc[bi] = v;
        }
        if (c.gt == 0) sc[n_full] = (n % pblk == 0) ? -INFINITY : 0.0f;
        for (int bi = c.gt; bi < n_blk; bi += c.GT) pm[bi] = 0;
        lds_sync();
    }
}

// p[0] pool_mask, p[1] scores; i[0]=pblk, i[1]=pblks, i[2]=max_blk, i[3]=max_ctx.
__device__ __noinline__ void op_kolibri_pool_select(const MegaOp& op, const Ctx& c) {
    if (blockIdx.x != 0) return;
    auto& rsm = *reinterpret_cast<kolibri::RadixSmem*>(c.sm);
    uint8_t* pool_mask = (uint8_t*)op.p[0];
    const float* scores = (const float*)op.p[1];
    const int pblk = op.i[0], pblks = op.i[1], max_blk = op.i[2], max_ctx = op.i[3];
    for (int b = 0; b < c.nb; b++) {
        const int n = (int)(c.pos + b + 1);
        if (n <= pblks * pblk) continue;
        const int n_blk = n / pblk + 1;
        const float* sc = scores + (int64_t)b * max_ctx;
        uint8_t* pm = pool_mask + (int64_t)b * max_blk;
        kolibri::radix_find_topk_thresh(sc, 0, n_blk, pblks, rsm);
        kolibri::radix_mark_mask(sc, 0, n_blk, pm, rsm);
    }
}

// p[0] kv_nvfp4, p[1] pool_mask, p[2] scores, p[3] q_route;
// i[0]=nh, i[1]=nkv, i[2]=topk, i[3]=pblk, i[4]=max_blk, i[5]=max_ctx.
__device__ __noinline__ void op_kolibri_sparse_score(const MegaOp& op, const Ctx& c) {
    const uint8_t* kv = (const uint8_t*)op.p[0];
    const uint8_t* pool_mask = (const uint8_t*)op.p[1];
    float* scores = (float*)op.p[2];
    const uint8_t* q_route = (const uint8_t*)op.p[3];
    const int nh = op.i[0], nkv = op.i[1], topk = op.i[2], pblk = op.i[3], max_blk = op.i[4], max_ctx = op.i[5];
    const int n_route = nh / nkv < kKolibriRouteMax ? nh / nkv : kKolibriRouteMax;
    const float inv = 1.0f / ((float)n_route * sqrtf(128.0f));
    const int64_t kv_stride = (int64_t)2 * nkv * kolibri::kNvfp4HeadBytes;
    for (int b = 0; b < c.nb; b++) {
        const int n = (int)(c.pos + b + 1);
        if (n <= topk + kKolibriSink + kKolibriRecent) continue;
        const int lo = kKolibriSink, hi = n - kKolibriRecent;
        const uint8_t* pm = pool_mask ? pool_mask + (int64_t)b * max_blk : nullptr;
        float* sc = scores + (int64_t)b * max_ctx;
        kolibri_unpack_qr_lds(q_route + (int64_t)b * kKolibriRouteMax * kolibri::kNvfp4HeadBytes, n_route, c.sm);
        for (int j = lo + c.gw; j < hi; j += c.GW) {
            if (pm && !pm[j / pblk]) {
                if (c.lane == 0) sc[j] = -INFINITY;
                continue;
            }
            const float v = kolibri_wave_score_k0(c.sm, n_route, kv + (int64_t)j * kv_stride, inv, c.lane);
            if (c.lane == 0) sc[j] = v;
        }
        lds_sync();
    }
}

// p[0] scores, p[1] cells; i[0]=topk, i[1]=max_ctx.
__device__ __noinline__ void op_kolibri_sparse_select(const MegaOp& op, const Ctx& c) {
    static_assert(sizeof(kolibri::RadixSmem) <= SM_FLOATS * sizeof(float), "RadixSmem must fit in megakernel LDS");
    if (blockIdx.x != 0) return;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    auto& rsm = *reinterpret_cast<kolibri::RadixSmem*>(c.sm);
    const float* scores = (const float*)op.p[0];
    int32_t* cells = (int32_t*)op.p[1];
    const int topk = op.i[0], max_ctx = op.i[1];
    for (int b = 0; b < c.nb; b++) {
        const int n = (int)(c.pos + b + 1);
        int32_t* cb = cells + (int64_t)b * MAX_CELLS;
        int nc = n;
        if (n <= topk + kKolibriSink + kKolibriRecent) {
            for (int j = tid; j < n; j += nt) cb[j] = j;
            __syncthreads();
        } else {
            const int lo = kKolibriSink, hi = n - kKolibriRecent;
            const float* sc = scores + (int64_t)b * max_ctx;
            if (tid < kKolibriSink) cb[tid] = tid;
            if (tid == 0) rsm.out_n = kKolibriSink;
            __syncthreads();
            kolibri::radix_find_topk_thresh(sc, lo, hi, topk, rsm);
            kolibri::radix_emit_cells(sc, lo, hi, cb, rsm);
            const int base = rsm.out_n;
            for (int t = tid; t < kKolibriRecent; t += nt) cb[base + t] = hi + t;
            __syncthreads();
            nc = base + kKolibriRecent;
        }
        if (tid == 0) c.P->n_cells[c.r0 + b] = nc;
        __syncthreads();
    }
}

// p[0] q, p[1] kv_nvfp4, p[2] cells, p[3] partials; i[0]=nh, i[1]=nkv; f[0]=scale.
__device__ __noinline__ void op_kolibri_sparse_attn(const MegaOp& op, const Ctx& c) {
    const float* q = (const float*)op.p[0];
    const uint8_t* kv = (const uint8_t*)op.p[1];
    const int32_t* cells = (const int32_t*)op.p[2];
    float* part = (float*)op.p[3];
    const int nh = op.i[0], nkv = op.i[1], g = nh / nkv;
    const float scale = op.f[0];
    const int64_t kv_stride = (int64_t)2 * nkv * kolibri::kNvfp4HeadBytes;
    const fa::Lds<kKolibriHd> l = fa::lds_of<kKolibriHd>(c.sm);
    const int lane = c.lane, r16 = lane & 15;
    for (int it = (int)blockIdx.x; it < c.nb * nkv * kKolibriSpl; it += (int)gridDim.x) {
        const KolibriSplitMeta t{it / kKolibriSpl / nkv, it / kKolibriSpl % nkv, nh, nkv, it % kKolibriSpl};
        const int n_cells = c.P->n_cells[c.r0 + t.b];
        const int ch = kolibri_attn_chunk(n_cells), cs = t.s * ch;
        if (cs >= n_cells) continue;
        const int ce = n_cells < cs + ch ? n_cells : cs + ch;
        const int32_t* cb = cells + (int64_t)t.b * MAX_CELLS;
        fa::half8 qa[fa::Geo<kKolibriHd>::STEPS] = {};
        const float* qr = r16 < g ? q + ((int64_t)t.b * nh + t.kvh * g + r16) * kKolibriHd : nullptr;
        fa::load_q<kKolibriHd>(qr, scale, qa, lane);
        lds_sync();
        fa::reset_rows(l.mrow, l.lrow);
        fa::float8 acc = {};
        const KolibriNvfp4Src src{kv, cb, kv_stride, nkv, t.kvh};
        for (int c0 = cs; c0 < ce; c0 += fa::CC) {
            const int cn = fa::CC < ce - c0 ? fa::CC : ce - c0;
            lds_sync();
            kolibri_stage_nvfp4(src, c0, cn, l);
            kolibri_wmma_step(qa, l, acc, cn, lane);
        }
        kolibri_store_part(t, l, acc, part, lane);
    }
}

__device__ __forceinline__ bool dispatch_kolibri_sparse(const MegaOp& op, const Ctx& c) {
    switch (op.kind) {
        case OP_KOLIBRI_SPARSE_PREP:
            op_kolibri_sparse_prep(op, c);
            return true;
        case OP_KOLIBRI_POOL_SCORE:
            op_kolibri_pool_score(op, c);
            return true;
        case OP_KOLIBRI_POOL_SELECT:
            op_kolibri_pool_select(op, c);
            return true;
        case OP_KOLIBRI_SPARSE_SCORE:
            op_kolibri_sparse_score(op, c);
            return true;
        case OP_KOLIBRI_SPARSE_SELECT:
            op_kolibri_sparse_select(op, c);
            return true;
        case OP_KOLIBRI_SPARSE_ATTN:
            op_kolibri_sparse_attn(op, c);
            return true;
        default:
            return false;
    }
}

}  // namespace
}  // namespace tona::gpu
