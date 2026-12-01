// QSA sparse indexer, exact O(N) radix top-K block selector, and sparse-cell GQA kernels.
// Architecture-agnostic pure math kernels (no ArchId or model headers).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/ops.h"

namespace tona::cuda::kern {

__device__ __forceinline__ float q4_blk_rms_inv(const float* x, int d, float eps) {
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) ss += x[i] * x[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float ws[8];
    if ((tid & 31) == 0) ws[tid / 32] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < blockDim.x / 32; ++k) tot += ws[k];
        ws[0] = rsqrtf(tot / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float inv = ws[0];
    __syncthreads();
    return inv;
}

__device__ __forceinline__ void q4_rope_vec(float* s_x, const double* inv_freq, int rope_dims, int pos, float mscale) {
    const int half = rope_dims / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const double ang = static_cast<double>(pos) * inv_freq[i];
        const double c = cos(ang) * static_cast<double>(mscale);
        const double s = sin(ang) * static_cast<double>(mscale);
        const double x0 = static_cast<double>(s_x[i]);
        const double x1 = static_cast<double>(s_x[i + half]);
        s_x[i] = static_cast<float>(x0 * c - x1 * s);
        s_x[i + half] = static_cast<float>(x0 * s + x1 * c);
    }
    __syncthreads();
}

struct QsaIdxUpdateArgs {
    const float* raw_in;     // [nb, idim]
    const float* k_norm;     // [idim]
    const double* inv_freq;  // [rope_dims / 2]
    const StepParams* step;
    float* raw_ring;  // [blk, idim]
    float* pool;      // [max_blocks, idim]
    int idim;
    int blk;
    int rope_dims;
    float mscale;
    float eps;
};

// Sequential raw indexer key ring update + block pooling + RMSNorm + RoPE (1 block of 128 threads, bit-exact).
static __global__ void k_qsa_idx_update(QsaIdxUpdateArgs a) {
    const int tid = threadIdx.x;
    if (tid >= a.idim) return;
    __shared__ float s_x[256];
    const int pos0 = a.step->pos;
    const int nb = a.step->nb;
    for (int b = 0; b < nb; ++b) {
        const int pos = pos0 + b;
        const int rslot = pos % a.blk;
        a.raw_ring[rslot * a.idim + tid] = a.raw_in[static_cast<int64_t>(b) * a.idim + tid];
        __syncthreads();
        if ((pos + 1) % a.blk == 0) {
            float avg = 0.0f;
            for (int m = 0; m < a.blk; ++m) avg += a.raw_ring[m * a.idim + tid];
            s_x[tid] = avg / static_cast<float>(a.blk);
            __syncthreads();
            const float inv = q4_blk_rms_inv(s_x, a.idim, a.eps);
            s_x[tid] = s_x[tid] * inv * (a.k_norm ? a.k_norm[tid] : 1.0f);
            __syncthreads();
            const int b0 = pos + 1 - a.blk;
            q4_rope_vec(s_x, a.inv_freq, a.rope_dims, b0, a.mscale);
            const int blk_id = b0 / a.blk;
            a.pool[static_cast<int64_t>(blk_id) * a.idim + tid] = s_x[tid];
            __syncthreads();
        }
    }
}

struct QsaIdxQArgs {
    float* idx_q;            // [nb, idx_heads, idim] in-place
    const float* q_norm;     // [idim]
    const double* inv_freq;  // [rope_dims / 2]
    const StepParams* step;
    int idx_heads;
    int idim;
    int rope_dims;
    float mscale;
    float eps;
};

// RMSNorm + RoPE on indexer Q heads in-place. Grid: (idx_heads, nb), block = 128.
static __global__ void k_qsa_idx_q_prep(QsaIdxQArgs a) {
    const int hh = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid >= a.idim) return;
    float* qh = a.idx_q + (static_cast<int64_t>(b) * a.idx_heads + hh) * a.idim;
    __shared__ float s_x[256];
    s_x[tid] = qh[tid];
    __syncthreads();
    const float inv = q4_blk_rms_inv(s_x, a.idim, a.eps);
    s_x[tid] = s_x[tid] * inv * (a.q_norm ? a.q_norm[tid] : 1.0f);
    __syncthreads();
    q4_rope_vec(s_x, a.inv_freq, a.rope_dims, a.step->pos + b, a.mscale);
    qh[tid] = s_x[tid];
}

struct QsaScoreArgs {
    const float* idx_q;     // [nb, idx_heads, idim]
    const float* idx_pool;  // [max_blocks, idim]
    const StepParams* step;
    float* scores;     // [nb, score_stride]
    int32_t* cells;    // [nb, max_cells]
    int32_t* n_cells;  // [nb]
    int idx_heads;
    int idim;
    int blk;
    int top_k;
    int score_stride;
    int max_cells;
};

// Score all pooled blocks for token b. Grid: (ceil(max_blocks / 256), nb), block = 256.
static __global__ void k_qsa_score_blocks(QsaScoreArgs a) {
    const int blk_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    const int pos = a.step->pos + b;
    const int n_pool = (pos + 1) / a.blk;
    if (n_pool <= a.top_k / a.blk || blk_id >= n_pool) return;
    const float* pb = a.idx_pool + static_cast<int64_t>(blk_id) * a.idim;
    const float* qb = a.idx_q + static_cast<int64_t>(b) * a.idx_heads * a.idim;
    double sum = 0.0;
    for (int hh = 0; hh < a.idx_heads; ++hh) {
        const float* qh = qb + static_cast<int64_t>(hh) * a.idim;
        double dot = 0.0;
        for (int i = 0; i < a.idim; ++i) dot += static_cast<double>(qh[i]) * static_cast<double>(pb[i]);
        if (dot > 0.0) sum += dot;
    }
    float sc = static_cast<float>(sum * rsqrt(static_cast<double>(a.idim)));
    if (!isfinite(sc)) sc = -INFINITY;
    a.scores[static_cast<int64_t>(b) * a.score_stride + blk_id] = sc;
}

__device__ __forceinline__ uint32_t f32_to_ord(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint32_t q4_radix_kth_ord(const float* sc, int n_pool, int top_blks) {
    const int tid = threadIdx.x;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_need;
    if (tid == 0) {
        s_prefix = 0;
        s_need = top_blks;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        const uint32_t pref = s_prefix;
        for (int i = tid; i < n_pool; i += 256) {
            const uint32_t k = f32_to_ord(sc[i]);
            if ((k & mask) == pref) atomicAdd(&hist[(k >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int rem = s_need;
            for (int bin = 255; bin >= 0; --bin) {
                const int c = static_cast<int>(hist[bin]);
                if (rem <= c) {
                    s_prefix |= (static_cast<uint32_t>(bin) << shift);
                    s_need = rem;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
    }
    return s_prefix;
}

__device__ __forceinline__ int q4_collect_topk_blocks(const float* sc, int n_pool, int top_blks, uint32_t thresh,
                                                      int* s_blks, int cap) {
    int dst = 0;
    for (int i = 0; i < n_pool && dst < top_blks; ++i) {
        if (f32_to_ord(sc[i]) > thresh) {
            if (dst < cap) s_blks[dst] = i;
            ++dst;
        }
    }
    for (int i = 0; i < n_pool && dst < top_blks; ++i) {
        if (f32_to_ord(sc[i]) == thresh) {
            if (dst < cap) s_blks[dst] = i;
            ++dst;
        }
    }
    return dst;
}

__device__ __forceinline__ void q4_emit_topk_fallback(const float* sc, int n_pool, int top_blks, uint32_t thresh,
                                                      int blk, int32_t* out) {
    int dst = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < n_pool && dst < top_blks; ++i) {
            const uint32_t o = f32_to_ord(sc[i]);
            if ((pass == 0 && o > thresh) || (pass == 1 && o == thresh)) {
                for (int m = 0; m < blk; ++m) out[dst * blk + m] = i * blk + m;
                ++dst;
            }
        }
    }
}

// Exact O(n_pool) 4-pass 8-bit radix top-K block selector (deterministic ascending emission, tie-break smaller index) +
// tail cells. Grid: (nb), block=256.
static __global__ void k_qsa_topk_blocks(QsaScoreArgs a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = a.step->pos + b;
    const int n_pool = (pos + 1) / a.blk;
    const int top_blks = a.top_k / a.blk;
    int32_t* out = a.cells + static_cast<int64_t>(b) * a.max_cells;
    if (n_pool <= top_blks) {
        if (tid == 0) a.n_cells[b] = pos + 1;
        return;
    }
    const float* sc = a.scores + static_cast<int64_t>(b) * a.score_stride;
    const uint32_t thresh = q4_radix_kth_ord(sc, n_pool, top_blks);
    __shared__ int s_blks[256];
    __shared__ int s_nblk;
    if (tid == 0) s_nblk = q4_collect_topk_blocks(sc, n_pool, top_blks, thresh, s_blks, 256);
    __syncthreads();
    const int nblk = s_nblk;
    if (nblk <= 256) {
        const int total_sel = nblk * a.blk;
        for (int idx = tid; idx < total_sel; idx += 256) out[idx] = s_blks[idx / a.blk] * a.blk + (idx % a.blk);
    } else if (tid == 0) {
        q4_emit_topk_fallback(sc, n_pool, top_blks, thresh, a.blk, out);
    }
    if (tid == 0) {
        int cidx = nblk * a.blk;
        for (int p = n_pool * a.blk; p <= pos; ++p) out[cidx++] = p;
        a.n_cells[b] = cidx;
    }
}

struct QsaSparseAttnArgs {
    const float* q;        // [nb, n_head, HD]
    const __half* kv_k;    // [max_ctx, n_kv, HD]
    const __half* kv_v;    // [max_ctx, n_kv, HD]
    const int32_t* cells;  // [nb, max_cells]
    const int32_t* n_cells;
    const StepParams* step;
    float* part_o;   // [nb, n_head, splits, HD] (nullptr for single-block prefill)
    float* part_ml;  // [nb, n_head, splits, 2]
    float* out;      // [nb, n_head, HD]
    int n_head;
    int n_kv;
    int head_dim;
    int max_cells;
    int blk;
    int top_k;
    int splits = qsa_splits();
};

template <int HD, int TileC>
__device__ __forceinline__ void stage_sparse_tile(const QsaSparseAttnArgs& a, const int32_t* cptr, int kvh, int base,
                                                  int cnt, __half (&s_k)[TileC][HD], __half (&s_v)[TileC][HD]) {
    constexpr int kVecs = HD / 8;
    for (int idx = threadIdx.x; idx < cnt * kVecs; idx += blockDim.x) {
        const int t = idx / kVecs;
        const int v = idx % kVecs;
        const int pos = cptr ? cptr[base + t] : (base + t);
        const int64_t row_off = (static_cast<int64_t>(pos) * a.n_kv + kvh) * HD + v * 8;
        *reinterpret_cast<uint4*>(&s_k[t][v * 8]) = *reinterpret_cast<const uint4*>(a.kv_k + row_off);
        *reinterpret_cast<uint4*>(&s_v[t][v * 8]) = *reinterpret_cast<const uint4*>(a.kv_v + row_off);
    }
}

// Sparse-cell split-K GQA decode (HD = 256, fixed split count for width bit-identity).
template <int HD, int TileC>
__global__ void k_qsa_sparse_split_256(QsaSparseAttnArgs a) {
    constexpr int kElems = HD / 32;
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int b = blockIdx.z;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * group + warp;

    const int pos = a.step->pos + b;
    const bool sparse = ((pos + 1) / a.blk) > (a.top_k / a.blk);
    const int total = sparse ? a.n_cells[b] : (pos + 1);
    const int per_split = (total + a.splits - 1) / a.splits;
    const int c0 = split * per_split;
    const int c1 = min(total, c0 + per_split);
    const int64_t slot = (static_cast<int64_t>(b) * a.n_head + qh) * a.splits + split;
    if (c0 >= c1) {
        if (lane == 0) {
            a.part_ml[slot * 2] = -INFINITY;
            a.part_ml[slot * 2 + 1] = 0.0f;
        }
        return;
    }

    const float qscale = rsqrtf(static_cast<float>(HD));
    float qr[kElems];
    float acc[kElems];
    const float* qptr = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * HD + lane * kElems;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
        qr[i] = qptr[i] * qscale;
        acc[i] = 0.0f;
    }
    __shared__ __half s_k[TileC][HD];
    __shared__ __half s_v[TileC][HD];
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    const int32_t* cptr = sparse ? (a.cells + static_cast<int64_t>(b) * a.max_cells) : nullptr;

    for (int base = c0; base < c1; base += TileC) {
        const int cnt = min(TileC, c1 - base);
        stage_sparse_tile<HD, TileC>(a, cptr, kvh, base, cnt, s_k, s_v);
        __syncthreads();
        for (int t = 0; t < cnt; ++t) {
            gqa_accum_row(reinterpret_cast<const __half2*>(&s_k[t][lane * 8]),
                          reinterpret_cast<const __half2*>(&s_v[t][lane * 8]), qr, m_max, l_sum, acc);
        }
        __syncthreads();
    }
    float* po = a.part_o + slot * HD + lane * kElems;
#pragma unroll
    for (int i = 0; i < kElems; ++i) po[i] = acc[i];
    if (lane == 0) {
        a.part_ml[slot * 2] = m_max;
        a.part_ml[slot * 2 + 1] = l_sum;
    }
}

// Sparse-cell prefill GQA (HD = 256): grid = (n_tok, n_kv), blockDim = group * 32. Attends <= 2051 cells per token.
template <int HD, int TileC>
__global__ void k_qsa_sparse_prefill_256(QsaSparseAttnArgs a) {
    const int b = blockIdx.x;
    const int kvh = blockIdx.y;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * group + warp;
    const float qscale = rsqrtf(static_cast<float>(HD));

    float qr[8];
    float acc[8];
    const float* qptr = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * HD + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qr[i] = qptr[i] * qscale;
        acc[i] = 0.0f;
    }
    const int pos = a.step->pos + b;
    const bool sparse = ((pos + 1) / a.blk) > (a.top_k / a.blk);
    const int total = sparse ? a.n_cells[b] : (pos + 1);
    const int32_t* cptr = sparse ? (a.cells + static_cast<int64_t>(b) * a.max_cells) : nullptr;
    __shared__ __half s_k[TileC][HD];
    __shared__ __half s_v[TileC][HD];
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int base = 0; base < total; base += TileC) {
        const int cnt = min(TileC, total - base);
        stage_sparse_tile<HD, TileC>(a, cptr, kvh, base, cnt, s_k, s_v);
        __syncthreads();
        for (int t = 0; t < cnt; ++t) {
            gqa_accum_row(reinterpret_cast<const __half2*>(&s_k[t][lane * 8]),
                          reinterpret_cast<const __half2*>(&s_v[t][lane * 8]), qr, m_max, l_sum, acc);
        }
        __syncthreads();
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = a.out + (static_cast<int64_t>(b) * a.n_head + qh) * HD + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) op[i] = acc[i] * inv;
}

// General fallback for non-256 head_dim (e.g. synthetic mini qwen4exp models).
static __global__ void k_qsa_sparse_gen(QsaSparseAttnArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    if (qh >= a.n_head || threadIdx.x != 0) return;
    const int hd = a.head_dim;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int pos = a.step->pos + b;
    const bool sparse = ((pos + 1) / a.blk) > (a.top_k / a.blk);
    const int total = sparse ? a.n_cells[b] : (pos + 1);
    const int32_t* cptr = sparse ? (a.cells + static_cast<int64_t>(b) * a.max_cells) : nullptr;
    const float qscale = rsqrtf(static_cast<float>(hd));
    const float* qp = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * hd;
    float* op = a.out + (static_cast<int64_t>(b) * a.n_head + qh) * hd;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int i = 0; i < hd; ++i) op[i] = 0.0f;
    for (int idx = 0; idx < total; ++idx) {
        const int c = cptr ? cptr[idx] : idx;
        const int64_t off = (static_cast<int64_t>(c) * a.n_kv + kvh) * hd;
        float dot = 0.0f;
        for (int i = 0; i < hd; ++i) dot += qp[i] * __half2float(a.kv_k[off + i]);
        dot *= qscale;
        float p = 0.0f;
        if (dot > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - dot);
            l_sum = l_sum * alpha + 1.0f;
            for (int i = 0; i < hd; ++i) op[i] *= alpha;
            m_max = dot;
            p = 1.0f;
        } else {
            p = expf(dot - m_max);
            l_sum += p;
        }
        for (int i = 0; i < hd; ++i) op[i] = fmaf(p, __half2float(a.kv_v[off + i]), op[i]);
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int i = 0; i < hd; ++i) op[i] *= inv;
}

}  // namespace tona::cuda::kern
