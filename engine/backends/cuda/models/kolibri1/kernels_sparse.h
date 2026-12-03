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

__device__ __forceinline__ float kolibri_route_score(const uint8_t* q_route, int n_route, const uint8_t* k0,
                                                     float inv) {
    float sum = 0.0f;
    for (int h = 0; h < n_route; ++h) {
        const float d = nvfp4_dot128(q_route + static_cast<int64_t>(h) * kNvfp4HeadBytes, k0);
        if (d > 0.0f) sum += d;
    }
    return sum * inv;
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
    uint8_t hit[256];
};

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
        sm.hit[tid] = radix_classify(sc, base + tid, n_blk, thresh);
        __syncthreads();
        if (tid == 0) {
            for (int t = 0; t < blockDim.x; ++t) {
                const uint8_t c = sm.hit[t];
                if (c == 2 || (c == 1 && sm.rem > 0)) {
                    pm[base + t] = 1;
                    if (c == 1) --sm.rem;
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void radix_emit_topk_cells(const float* sc, int lo, int hi, int32_t* cb, RadixSmem& sm) {
    const int tid = threadIdx.x;
    const uint32_t thresh = sm.prefix;
    for (int base = lo; base < hi; base += blockDim.x) {
        sm.hit[tid] = radix_classify(sc, base + tid, hi, thresh);
        __syncthreads();
        if (tid == 0) {
            for (int t = 0; t < blockDim.x; ++t) {
                const uint8_t c = sm.hit[t];
                if (c == 2 || (c == 1 && sm.rem > 0)) {
                    cb[sm.out_n++] = base + t;
                    if (c == 1) --sm.rem;
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void update_pool_parallel(const SparseScoreArgs& a, int b, int ctx, int n_route, float inv,
                                                     RadixSmem& sm) {
    const int tid = threadIdx.x;
    uint8_t* pm = a.pool_mask + static_cast<int64_t>(b) * a.max_blk;
    const int n_full = ctx / a.pblk;
    const int n_blk = n_full + 1;
    if (ctx <= a.pblks * a.pblk) {
        for (int bi = tid; bi < n_blk; bi += blockDim.x) pm[bi] = 1;
        __syncthreads();
        return;
    }
    float* sc = a.scores + static_cast<int64_t>(b) * a.max_ctx;
    const uint8_t* qr = a.q_route + static_cast<int64_t>(b) * kKolibriRouteMax * kNvfp4HeadBytes;
    for (int bi = tid; bi < n_full; bi += blockDim.x) {
        sc[bi] = kolibri_route_score(qr, n_route, a.blk_sum + static_cast<int64_t>(bi) * kNvfp4HeadBytes, inv);
    }
    if (tid == 0) sc[n_full] = (ctx % a.pblk == 0) ? -INFINITY : 0.0f;
    for (int bi = tid; bi < n_blk; bi += blockDim.x) pm[bi] = 0;
    __syncthreads();
    const int want = (a.pblks < n_blk) ? a.pblks : n_blk;
    radix_find_topk_thresh(sc, 0, n_blk, want, sm);
    radix_mark_pool_mask(sc, n_blk, pm, sm);
}

__device__ __forceinline__ void select_sparse_cells_parallel(const SparseScoreArgs& a, int b, int ctx, int n_route,
                                                             float inv, RadixSmem& sm) {
    const int tid = threadIdx.x;
    const int64_t kv_stride = static_cast<int64_t>(2) * a.nkv * kNvfp4HeadBytes;
    const uint8_t* qr = a.q_route + static_cast<int64_t>(b) * kKolibriRouteMax * kNvfp4HeadBytes;
    float* sc = a.scores + static_cast<int64_t>(b) * a.max_ctx;
    const uint8_t* pm = a.pool_mask ? (a.pool_mask + static_cast<int64_t>(b) * a.max_blk) : nullptr;
    int32_t* cb = a.cells + static_cast<int64_t>(b) * kKolibriMaxCells;
    const int mid_hi = ctx - kKolibriRecent;
    for (int j = kKolibriSink + tid; j < mid_hi; j += blockDim.x) {
        sc[j] = (pm && !pm[j / a.pblk])
                    ? -INFINITY
                    : kolibri_route_score(qr, n_route, a.kv + static_cast<int64_t>(j) * kv_stride, inv);
    }
    if (tid < kKolibriSink) cb[tid] = tid;
    __syncthreads();

    radix_find_topk_thresh(sc, kKolibriSink, mid_hi, a.topk, sm);
    if (tid == 0) sm.out_n = kKolibriSink;
    __syncthreads();
    radix_emit_topk_cells(sc, kKolibriSink, mid_hi, cb, sm);
    const int out_n = sm.out_n;
    for (int j = tid; j < kKolibriRecent; j += blockDim.x) cb[out_n + j] = mid_hi + j;
    if (tid == 0) a.n_cells[b] = out_n + kKolibriRecent;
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

// Grid: (nb), blockDim = 256. Updates pool mask if is_pool and selects top-k + sink + recent cells.
static __global__ void k_kolibri_sparse_score(SparseScoreArgs a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int ctx = a.step->pos + b + 1;
    const int n_route = min(a.nh / a.nkv, kKolibriRouteMax);
    const float inv = 1.0f / (static_cast<float>(n_route) * sqrtf(128.0f));

    uint8_t* qr = a.q_route + static_cast<int64_t>(b) * kKolibriRouteMax * kNvfp4HeadBytes;
    if (tid < n_route) {
        nvfp4_pack_head(a.q + (static_cast<int64_t>(b) * a.nh + tid) * 128,
                        qr + static_cast<int64_t>(tid) * kNvfp4HeadBytes);
    }
    __syncthreads();

    __shared__ RadixSmem sm;
    if (a.is_pool && a.blk_sum && a.pool_mask) update_pool_parallel(a, b, ctx, n_route, inv, sm);

    int32_t* cb = a.cells + static_cast<int64_t>(b) * kKolibriMaxCells;
    if (ctx <= a.topk + kKolibriSink + kKolibriRecent) {
        for (int j = tid; j < ctx; j += blockDim.x) cb[j] = j;
        if (tid == 0) a.n_cells[b] = ctx;
        return;
    }
    select_sparse_cells_parallel(a, b, ctx, n_route, inv, sm);
}

struct SparseAttnArgs {
    const float* q;          // [nb, nh, 128]
    const uint8_t* kv;       // [max_ctx, 2, nkv, 72]
    const int32_t* cells;    // [nb, kKolibriMaxCells]
    const int32_t* n_cells;  // [nb]
    float* out;              // [nb, nh, 128]
    int nh;
    int nkv;
    float scale;
};

// Gather attention over selected NVFP4 K/V cells. Grid: (nh, nb), blockDim = 32 (1 warp per head; 4 dims per lane).
static __global__ void k_kolibri_sparse_attn(SparseAttnArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int kvh = qh / (a.nh / a.nkv);
    const int64_t kv_stride = static_cast<int64_t>(2) * a.nkv * kNvfp4HeadBytes;

    const float* qp = a.q + (static_cast<int64_t>(b) * a.nh + qh) * 128;
    const float q0 = qp[lane] * a.scale;
    const float q1 = qp[lane + 32] * a.scale;
    const float q2 = qp[lane + 64] * a.scale;
    const float q3 = qp[lane + 96] * a.scale;

    const int nc = a.n_cells[b];
    const int32_t* cb = a.cells + static_cast<int64_t>(b) * kKolibriMaxCells;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int ci = 0; ci < nc; ++ci) {
        const uint8_t* row = a.kv + static_cast<int64_t>(cb[ci]) * kv_stride;
        const uint8_t* kh = row + static_cast<int64_t>(kvh) * kNvfp4HeadBytes;
        const uint8_t* vh = row + static_cast<int64_t>(a.nkv + kvh) * kNvfp4HeadBytes;
        float dot = fmaf(q0, nvfp4_read_val(kh, lane),
                         fmaf(q1, nvfp4_read_val(kh, lane + 32),
                              fmaf(q2, nvfp4_read_val(kh, lane + 64), q3 * nvfp4_read_val(kh, lane + 96))));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float p = 0.0f;
        if (dot > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - dot);
            l_sum = l_sum * alpha + 1.0f;
            a0 *= alpha;
            a1 *= alpha;
            a2 *= alpha;
            a3 *= alpha;
            m_max = dot;
            p = 1.0f;
        } else {
            p = expf(dot - m_max);
            l_sum += p;
        }
        a0 = fmaf(p, nvfp4_read_val(vh, lane), a0);
        a1 = fmaf(p, nvfp4_read_val(vh, lane + 32), a1);
        a2 = fmaf(p, nvfp4_read_val(vh, lane + 64), a2);
        a3 = fmaf(p, nvfp4_read_val(vh, lane + 96), a3);
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = a.out + (static_cast<int64_t>(b) * a.nh + qh) * 128;
    op[lane] = a0 * inv;
    op[lane + 32] = a1 * inv;
    op[lane + 64] = a2 * inv;
    op[lane + 96] = a3 * inv;
}

}  // namespace tona::cuda::kolibri
