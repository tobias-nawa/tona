// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 CUDA token-level indexed sparse attention kernels (NoPE, QK RMSNorm, NVFP4 K/V, ReLU-sum indexer,
// block-16 pool summaries, top-2048 + 8 sinks + 128 recent gather attention).
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/nh_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/models/kolibri1/nvfp4_dev.h"

namespace tona::cuda::kolibri {

constexpr int kKolibriSink = 8;
constexpr int kKolibriRecent = 128;
constexpr int kKolibriMaxCells = 2560;  // >= 2048 + 8 + 128
constexpr int kKolibriRouteMax = 16;    // nh / nkv = 48 / 4 = 12 <= 16

struct SparsePrepArgs {
    float* q;             // [nb, nh, 128] in-place RMSNorm (NoPE)
    const float* q_norm;  // [128]
    const float* k;       // [nb, nkv, 128] (non-null iff owns_kv)
    const float* k_norm;  // [128] (non-null iff owns_kv)
    const float* v;       // [nb, nkv, 128] (non-null iff owns_kv)
    uint8_t* kv;          // [max_ctx, 2, nkv, 72] NVFP4 KV cache
    float* raw_k0;        // [raw_cap, 128] raw K head 0 staging (non-null iff owns_kv)
    const kern::StepParams* step;
    int nh;
    int nkv;
    int owns_kv;
    int raw_cap;
    float eps;
};

__device__ __forceinline__ void head_rmsnorm_nope_128(const float* in, const float* w, float* s_x, float eps) {
    const int tid = threadIdx.x;  // 0..127
    const float v = in[tid];
    float ss = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[4];
    if ((tid & 31) == 0) wsum[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        const float tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        wsum[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();
    s_x[tid] = v * wsum[0] * (w ? w[tid] : 1.0f);
    __syncthreads();
}

// Grid: (nh + (owns_kv ? nkv : 0), nb), blockDim = 128.
static __global__ void k_kolibri_sparse_prep(SparsePrepArgs a) {
    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = a.step->pos + b;
    __shared__ float s_x[128];

    if (blk < a.nh) {
        float* qh = a.q + (static_cast<int64_t>(b) * a.nh + blk) * 128;
        head_rmsnorm_nope_128(qh, a.q_norm, s_x, a.eps);
        qh[tid] = s_x[tid];
        return;
    }
    if (!a.owns_kv) return;
    const int kh = blk - a.nh;
    const float* kin = a.k + (static_cast<int64_t>(b) * a.nkv + kh) * 128;
    const float* vin = a.v + (static_cast<int64_t>(b) * a.nkv + kh) * 128;
    head_rmsnorm_nope_128(kin, a.k_norm, s_x, a.eps);
    if (kh == 0 && a.raw_k0) {
        const int rslot = pos % a.raw_cap;
        a.raw_k0[static_cast<int64_t>(rslot) * 128 + tid] = s_x[tid];
    }
    if (tid == 0) {
        const int64_t kv_stride = static_cast<int64_t>(2) * a.nkv * kNvfp4HeadBytes;
        uint8_t* row = a.kv + static_cast<int64_t>(pos) * kv_stride;
        nvfp4_pack_head(s_x, row + static_cast<int64_t>(kh) * kNvfp4HeadBytes);
        nvfp4_pack_head(vin, row + static_cast<int64_t>(a.nkv + kh) * kNvfp4HeadBytes);
    }
}

struct SparseScoreArgs {
    const float* q;       // [nb, nh, 128]
    const uint8_t* kv;    // [max_ctx, 2, nkv, 72]
    uint8_t* blk_sum;     // [max_blk, 72]
    uint8_t* pool_mask;   // [nb, max_blk]
    float* scores;        // [nb, max_ctx]
    int32_t* cells;       // [nb, kKolibriMaxCells]
    int32_t* n_cells;     // [nb]
    uint8_t* q_route;     // [nb, kKolibriRouteMax, 72]
    const float* raw_k0;  // [raw_cap, 128] (non-null iff owns_kv)
    const kern::StepParams* step;
    int nh;
    int nkv;
    int is_pool;
    int owns_kv;
    int topk;
    int pblk;
    int pblks;
    int max_blk;
    int max_ctx;
    int raw_cap;
};

__device__ __forceinline__ void load_q_route_smem(const uint8_t* qr, int n_route, int32_t (&s_qm)[kKolibriRouteMax][32],
                                                  float (&s_qs)[kKolibriRouteMax][8]) {
    const int tid = threadIdx.x;
    for (int idx = tid; idx < n_route * 32; idx += blockDim.x) {
        const int h = idx >> 5, wi = idx & 31;
        const uint8_t* p = qr + static_cast<int64_t>(h) * kNvfp4HeadBytes + wi * 2;
        s_qm[h][wi] = pack4_e2m1_i8_x2(p[0], p[1]);
    }
    for (int idx = tid; idx < n_route * 8; idx += blockDim.x) {
        const int h = idx >> 3, blk = idx & 7;
        s_qs[h][blk] = e4m3_decode(qr[static_cast<int64_t>(h) * kNvfp4HeadBytes + 64 + blk]);
    }
    __syncthreads();
}

// Exact integer dp4a routing score: 2*e2m1 is integer in [-12,12], so 16-term sum is exact multiple of 0.25.
__device__ __forceinline__ float kolibri_route_score_smem(const int32_t (&s_qm)[kKolibriRouteMax][32],
                                                          const float (&s_qs)[kKolibriRouteMax][8], int n_route,
                                                          const uint8_t* k0, float inv) {
    float acc[kKolibriRouteMax];
    for (int h = 0; h < n_route; ++h) acc[h] = 0.0f;
    for (int blk = 0; blk < 8; ++blk) {
        const float sb = e4m3_decode(k0[64 + blk]);
        if (sb == 0.0f) continue;
        const uint2 raw = *reinterpret_cast<const uint2*>(k0 + blk * 8);
        const int32_t kb0 = pack4_e2m1_i8_x2(raw.x & 0xFFu, (raw.x >> 8) & 0xFFu);
        const int32_t kb1 = pack4_e2m1_i8_x2((raw.x >> 16) & 0xFFu, (raw.x >> 24) & 0xFFu);
        const int32_t kb2 = pack4_e2m1_i8_x2(raw.y & 0xFFu, (raw.y >> 8) & 0xFFu);
        const int32_t kb3 = pack4_e2m1_i8_x2((raw.y >> 16) & 0xFFu, (raw.y >> 24) & 0xFFu);
        for (int h = 0; h < n_route; ++h) {
            const float sc = s_qs[h][blk] * sb;
            if (sc == 0.0f) continue;
            const int32_t* qm = &s_qm[h][blk * 4];
            int32_t dp = __dp4a(qm[0], kb0, 0);
            dp = __dp4a(qm[1], kb1, dp);
            dp = __dp4a(qm[2], kb2, dp);
            dp = __dp4a(qm[3], kb3, dp);
            acc[h] = fmaf(sc, static_cast<float>(dp) * 0.25f, acc[h]);
        }
    }
    float tot = 0.0f;
    for (int h = 0; h < n_route; ++h) {
        if (acc[h] > 0.0f) tot += acc[h];
    }
    return tot * inv;
}

__device__ __forceinline__ void block_flush_summary(const float* raw_k0, int raw_cap, int pos, int pblk, uint8_t* dst) {
    const int tid = threadIdx.x;
    __shared__ float s_mean[128];
    if (tid < 128) {
        const int t0 = pos - pblk + 1;
        float acc = 0.0f;
        for (int j = 0; j < pblk; ++j) acc += raw_k0[static_cast<int64_t>((t0 + j) % raw_cap) * 128 + tid];
        s_mean[tid] = acc / static_cast<float>(pblk);
    }
    __syncthreads();
    if (tid == 0) nvfp4_pack_head(s_mean, dst);
    __syncthreads();
}

__device__ __forceinline__ uint32_t float_order_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

struct RadixSmem {
    uint32_t hist[256];
    uint32_t prefix;
    int rem;
    int out_n;
    int valid;
    int w_gt[8];
    int w_eq[8];
};

struct RadixScan {
    int gt_b;
    int eq_b;
    int tot_gt;
    int tot_eq;
};

__device__ __forceinline__ RadixScan radix_block_scan(uint8_t c, RadixSmem& sm) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, c == 2);
    const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, c == 1);
    const uint32_t low = (1u << lane) - 1u;
    if (lane == 0) {
        sm.w_gt[warp] = __popc(m_gt);
        sm.w_eq[warp] = __popc(m_eq);
    }
    __syncthreads();
    RadixScan r{__popc(m_gt & low), __popc(m_eq & low), 0, 0};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) {
            r.gt_b += sm.w_gt[w];
            r.eq_b += sm.w_eq[w];
        }
        r.tot_gt += sm.w_gt[w];
        r.tot_eq += sm.w_eq[w];
    }
    return r;
}

// Exact 4-pass 8-bit radix-select: finds the 32-bit order key of the k-th largest finite score in [lo, hi) in O(N)
// instead of O(k * N). Sets sm.prefix = threshold key and sm.rem = how many elements equal to sm.prefix to take.
__device__ __forceinline__ void radix_find_topk_thresh(const float* sc, int lo, int hi, int k, RadixSmem& sm) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        sm.prefix = 0u;
        sm.rem = k;
        sm.valid = 0;
    }
    __syncthreads();
    int total = 0;
    for (int i = lo + tid; i < hi; i += blockDim.x) total += (sc[i] > -INFINITY) ? 1 : 0;
    if (total) atomicAdd(&sm.valid, total);
    __syncthreads();
    if (sm.valid <= k) {
        if (tid == 0) {
            sm.prefix = 0u;
            sm.rem = 0;
        }
        __syncthreads();
        return;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        sm.hist[tid] = 0u;
        __syncthreads();
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        const uint32_t pref = sm.prefix;
        for (int i = lo + tid; i < hi; i += blockDim.x) {
            const float v = sc[i];
            if (v > -INFINITY) {
                const uint32_t key = float_order_key(v);
                if ((key & mask) == pref) atomicAdd(&sm.hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int bin = 255; bin >= 0; --bin) {
                const int c = static_cast<int>(sm.hist[bin]);
                if (acc + c >= sm.rem) {
                    sm.rem -= acc;
                    sm.prefix |= (static_cast<uint32_t>(bin) << shift);
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint8_t radix_classify(const float* sc, int idx, int hi, uint32_t thresh) {
    if (idx >= hi || !(sc[idx] > -INFINITY)) return 0;
    const uint32_t key = float_order_key(sc[idx]);
    return (key > thresh) ? 2 : ((key == thresh) ? 1 : 0);
}

__device__ __forceinline__ void radix_mark_pool_mask(const float* sc, int n_blk, uint8_t* pm, RadixSmem& sm) {
    const int tid = threadIdx.x;
    const uint32_t thresh = sm.prefix;
    for (int base = 0; base < n_blk; base += blockDim.x) {
        const uint8_t c = radix_classify(sc, base + tid, n_blk, thresh);
        const RadixScan r = radix_block_scan(c, sm);
        const int rem = sm.rem;
        if (c == 2 || (c == 1 && r.eq_b < rem)) pm[base + tid] = 1;
        __syncthreads();
        if (tid == 0) sm.rem = max(0, rem - r.tot_eq);
        __syncthreads();
    }
}

__device__ __forceinline__ void radix_emit_topk_cells(const float* sc, int lo, int hi, int32_t* cb, RadixSmem& sm) {
    const int tid = threadIdx.x;
    const uint32_t thresh = sm.prefix;
    for (int base = lo; base < hi; base += blockDim.x) {
        const uint8_t c = radix_classify(sc, base + tid, hi, thresh);
        const RadixScan r = radix_block_scan(c, sm);
        const int rem = sm.rem;
        const int out_base = sm.out_n;
        if (c == 2 || (c == 1 && r.eq_b < rem)) cb[out_base + r.gt_b + min(r.eq_b, rem)] = base + tid;
        __syncthreads();
        if (tid == 0) {
            sm.out_n = out_base + r.tot_gt + min(r.tot_eq, rem);
            sm.rem = max(0, rem - r.tot_eq);
        }
        __syncthreads();
    }
}

struct SparseFlushArgs {
    const float* raw_k0;  // [raw_cap, 128]
    uint8_t* blk_sum;     // [max_blk, 72]
    const kern::StepParams* step;
    int pblk;
    int raw_cap;
};

// Grid: (nb), blockDim = 128. Flushes completed block-16 summaries before sparse scoring reads blk_sum.
static __global__ void k_kolibri_sparse_flush_blk(SparseFlushArgs a) {
    const int b = blockIdx.x;
    const int pos = a.step->pos + b;
    if (!a.raw_k0 || !a.blk_sum || a.pblk <= 0 || (pos + 1) % a.pblk != 0) return;
    block_flush_summary(a.raw_k0, a.raw_cap, pos, a.pblk,
                        a.blk_sum + static_cast<int64_t>(pos / a.pblk) * kNvfp4HeadBytes);
}

// Stage 1: pack q_route, update pool_mask (if is_pool), and handle short-context fast path. Grid: (nb), blockDim = 256.
static __global__ void k_kolibri_sparse_score_pool(SparseScoreArgs a) {
    const int b = blockIdx.x, tid = threadIdx.x;
    const int ctx = a.step->pos + b + 1;
    const int n_route = min(a.nh / a.nkv, kKolibriRouteMax);
    const float inv = 1.0f / (static_cast<float>(n_route) * sqrtf(128.0f));

    uint8_t* qr = a.q_route + static_cast<int64_t>(b) * kKolibriRouteMax * kNvfp4HeadBytes;
    if (tid < n_route) {
        nvfp4_pack_head(a.q + (static_cast<int64_t>(b) * a.nh + tid) * 128,
                        qr + static_cast<int64_t>(tid) * kNvfp4HeadBytes);
    }
    __syncthreads();

    __shared__ int32_t s_qm[kKolibriRouteMax][32];
    __shared__ float s_qs[kKolibriRouteMax][8];
    __shared__ RadixSmem sm;
    if (a.is_pool && a.blk_sum && a.pool_mask) {
        uint8_t* pm = a.pool_mask + static_cast<int64_t>(b) * a.max_blk;
        const int n_full = ctx / a.pblk;
        const int n_blk = n_full + 1;
        if (ctx <= a.pblks * a.pblk) {
            for (int bi = tid; bi < n_blk; bi += blockDim.x) pm[bi] = 1;
        } else {
            load_q_route_smem(qr, n_route, s_qm, s_qs);
            float* sc = a.scores + static_cast<int64_t>(b) * a.max_ctx;
            for (int bi = tid; bi < n_full; bi += blockDim.x) {
                sc[bi] = kolibri_route_score_smem(s_qm, s_qs, n_route,
                                                  a.blk_sum + static_cast<int64_t>(bi) * kNvfp4HeadBytes, inv);
            }
            if (tid == 0) sc[n_full] = (ctx % a.pblk == 0) ? -INFINITY : 0.0f;
            for (int bi = tid; bi < n_blk; bi += blockDim.x) pm[bi] = 0;
            __syncthreads();
            const int want = (a.pblks < n_blk) ? a.pblks : n_blk;
            radix_find_topk_thresh(sc, 0, n_blk, want, sm);
            radix_mark_pool_mask(sc, n_blk, pm, sm);
        }
    }
    if (ctx <= a.topk + kKolibriSink + kKolibriRecent) {
        int32_t* cb = a.cells + static_cast<int64_t>(b) * kKolibriMaxCells;
        for (int j = tid; j < ctx; j += blockDim.x) cb[j] = j;
        if (tid == 0) a.n_cells[b] = ctx;
    }
}

// Stage 2: score all mid keys across multiple SMs per token with smem-cached Q and single-decode K0.
// Grid: (n_tiles, nb), blockDim = 256.
static __global__ void k_kolibri_sparse_score_keys(SparseScoreArgs a) {
    const int b = blockIdx.y, tid = threadIdx.x;
    const int ctx = a.step->pos + b + 1;
    if (ctx <= a.topk + kKolibriSink + kKolibriRecent) return;
    const int n_route = min(a.nh / a.nkv, kKolibriRouteMax);
    const float inv = 1.0f / (static_cast<float>(n_route) * sqrtf(128.0f));
    const uint8_t* qr = a.q_route + static_cast<int64_t>(b) * kKolibriRouteMax * kNvfp4HeadBytes;
    __shared__ int32_t s_qm[kKolibriRouteMax][32];
    __shared__ float s_qs[kKolibriRouteMax][8];
    load_q_route_smem(qr, n_route, s_qm, s_qs);

    const int64_t kv_stride = static_cast<int64_t>(2) * a.nkv * kNvfp4HeadBytes;
    float* sc = a.scores + static_cast<int64_t>(b) * a.max_ctx;
    const uint8_t* pm = a.pool_mask ? (a.pool_mask + static_cast<int64_t>(b) * a.max_blk) : nullptr;
    const int mid_hi = ctx - kKolibriRecent;
    const int stride = gridDim.x * blockDim.x;
    for (int j = kKolibriSink + blockIdx.x * blockDim.x + tid; j < mid_hi; j += stride) {
        sc[j] = (pm && !pm[j / a.pblk])
                    ? -INFINITY
                    : kolibri_route_score_smem(s_qm, s_qs, n_route, a.kv + static_cast<int64_t>(j) * kv_stride, inv);
    }
}

// Stage 3: 4-pass 8-bit radix top-k selection over scores[b]. Grid: (nb), blockDim = 256.
static __global__ void k_kolibri_sparse_score_select(SparseScoreArgs a) {
    const int b = blockIdx.x, tid = threadIdx.x;
    const int ctx = a.step->pos + b + 1;
    if (ctx <= a.topk + kKolibriSink + kKolibriRecent) return;
    float* sc = a.scores + static_cast<int64_t>(b) * a.max_ctx;
    int32_t* cb = a.cells + static_cast<int64_t>(b) * kKolibriMaxCells;
    const int mid_hi = ctx - kKolibriRecent;
    if (tid < kKolibriSink) cb[tid] = tid;
    __syncthreads();
    __shared__ RadixSmem sm;
    radix_find_topk_thresh(sc, kKolibriSink, mid_hi, a.topk, sm);
    if (tid == 0) sm.out_n = kKolibriSink;
    __syncthreads();
    radix_emit_topk_cells(sc, kKolibriSink, mid_hi, cb, sm);
    const int out_n = sm.out_n;
    for (int j = tid; j < kKolibriRecent; j += blockDim.x) cb[out_n + j] = mid_hi + j;
    if (tid == 0) a.n_cells[b] = out_n + kKolibriRecent;
}

inline void launch_kolibri_sparse_score(const SparseScoreArgs& sa, int nb, cudaStream_t s) {
    k_kolibri_sparse_score_pool<<<nb, 256, 0, s>>>(sa);
    const int tiles = (nb <= 2) ? 128 : ((nb <= 8) ? 64 : 4);
    k_kolibri_sparse_score_keys<<<dim3(tiles, nb), 256, 0, s>>>(sa);
    k_kolibri_sparse_score_select<<<nb, 256, 0, s>>>(sa);
}

struct SparseAttnArgs {
    const float* q;          // [nb, nh, 128]
    const uint8_t* kv;       // [max_ctx, 2, nkv, 72]
    const int32_t* cells;    // [nb, kKolibriMaxCells]
    const int32_t* n_cells;  // [nb]
    float* part_o;           // [nb, nh, splits, 128]
    float* part_m;           // [nb, nh, splits]
    float* part_l;           // [nb, nh, splits]
    float* out;              // [nb, nh, 128]
    int nh;
    int nkv;
    int splits;
    float scale;
};

// GQA-12 shared-KV tiled split-K NVFP4 sparse gather attention: 12 warps unpack 12 KV cells in parallel into smem.
// Grid: (nkv, nb, splits), blockDim = 384.
static __global__ void k_kolibri_sparse_attn_s1(SparseAttnArgs a) {
    constexpr int kTile = 12;
    const int kvh = blockIdx.x, b = blockIdx.y, sp = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gqa = a.nh / a.nkv, qh = kvh * gqa + warp;
    const bool valid = warp < gqa;
    const int nc = a.n_cells[b];
    const int chunk = (nc + a.splits - 1) / a.splits;
    const int s0 = sp * chunk, s1 = min(nc, s0 + chunk);
    const int32_t* cb = a.cells + static_cast<int64_t>(b) * kKolibriMaxCells;
    const int64_t kv_stride = static_cast<int64_t>(2) * a.nkv * kNvfp4HeadBytes;

    float qr[4] = {}, acc[4] = {};
    if (valid) {
        const float4 q4 =
            *reinterpret_cast<const float4*>(a.q + (static_cast<int64_t>(b) * a.nh + qh) * 128 + lane * 4);
        qr[0] = q4.x * a.scale, qr[1] = q4.y * a.scale, qr[2] = q4.z * a.scale, qr[3] = q4.w * a.scale;
    }
    __shared__ float s_k[kTile][128], s_v[kTile][128];
    float m_max = -INFINITY, l_sum = 0.0f;
    for (int ci = s0; ci < s1; ci += kTile) {
        const int cnt = min(kTile, s1 - ci);
        if (warp < cnt) {
            const uint8_t* row = a.kv + static_cast<int64_t>(cb[ci + warp]) * kv_stride;
            if (lane < 16) {
                nvfp4_unpack_warp_128(row + static_cast<int64_t>(kvh) * kNvfp4HeadBytes, s_k[warp], lane);
            } else {
                nvfp4_unpack_warp_128(row + static_cast<int64_t>(a.nkv + kvh) * kNvfp4HeadBytes, s_v[warp], lane - 16);
            }
        }
        __syncthreads();
        if (valid) {
            for (int r = 0; r < cnt; ++r) {
                const float4 k4 = *reinterpret_cast<const float4*>(s_k[r] + lane * 4);
                float dot = fmaf(qr[0], k4.x, fmaf(qr[1], k4.y, fmaf(qr[2], k4.z, qr[3] * k4.w)));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                const float nm = fmaxf(m_max, dot);
                const float al = (m_max == -INFINITY) ? 0.0f : expf(m_max - nm);
                const float pw = expf(dot - nm);
                l_sum = l_sum * al + pw;
                m_max = nm;
                const float4 v4 = *reinterpret_cast<const float4*>(s_v[r] + lane * 4);
                acc[0] = fmaf(pw, v4.x, acc[0] * al);
                acc[1] = fmaf(pw, v4.y, acc[1] * al);
                acc[2] = fmaf(pw, v4.z, acc[2] * al);
                acc[3] = fmaf(pw, v4.w, acc[3] * al);
            }
        }
        __syncthreads();
    }
    if (!valid) return;
    const int64_t ps = (static_cast<int64_t>(b) * a.nh + qh) * a.splits + sp;
    if (lane == 0) {
        a.part_m[ps] = m_max;
        a.part_l[ps] = l_sum;
    }
    *reinterpret_cast<float4*>(a.part_o + ps * 128 + lane * 4) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

}  // namespace tona::cuda::kolibri
