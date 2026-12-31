// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefill scoring of the QSA indexer: for every token and pooled key block, the sum over the indexer heads of
// relu(q . k) / sqrt(dim). A register-tiled FP32 kernel; the per-token kernel of q4_qsa_ops.h accumulates every product
// in double, which a 4090 runs at 1/64 of the FP32 rate (research/measurements/2026-12-02-cuda-prefill-qsa-score.md).
#pragma once
#include "backends/cuda/kernels/q4_qsa_ops.h"

namespace tona::cuda::kern {

constexpr int kQsaTile = 64;   // tokens and pool blocks per thread block
constexpr int kQsaKStep = 32;  // dims staged in shared memory at a time
constexpr int kQsaDim = 128;   // dims of an indexer key

// Position of a thread block in the score matrix
struct QsaPos {
    int nb, n_pool_max, b0, j0;
};

struct QsaTiles {
    float q[kQsaKStep][kQsaTile + 4];
    float p[kQsaKStep][kQsaTile + 4];
};

// 64 rows x 32 dims of the query and pool operands into shared memory, k-major
__device__ __forceinline__ void qsa_load_tiles(const QsaScoreArgs& a, QsaTiles& t, const QsaPos& pos, int hh, int k0) {
    for (int r = threadIdx.x; r < kQsaTile * (kQsaKStep / 4); r += 256) {
        const int row = r >> 3, c4 = (r & 7) * 4;
        float4 qv = make_float4(0.f, 0.f, 0.f, 0.f), pv = qv;
        if (pos.b0 + row < pos.nb)
            qv = *reinterpret_cast<const float4*>(
                a.idx_q + (static_cast<int64_t>(pos.b0 + row) * a.idx_heads + hh) * kQsaDim + k0 + c4);
        if (pos.j0 + row < pos.n_pool_max)
            pv = *reinterpret_cast<const float4*>(a.idx_pool + static_cast<int64_t>(pos.j0 + row) * kQsaDim + k0 + c4);
        t.q[c4][row] = qv.x, t.q[c4 + 1][row] = qv.y, t.q[c4 + 2][row] = qv.z, t.q[c4 + 3][row] = qv.w;
        t.p[c4][row] = pv.x, t.p[c4 + 1][row] = pv.y, t.p[c4 + 2][row] = pv.z, t.p[c4 + 3][row] = pv.w;
    }
}

// The 4 x 4 products of this thread over the staged dims
__device__ __forceinline__ void qsa_dot_tiles(const QsaTiles& t, float (&dot)[4][4]) {
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
#pragma unroll
    for (int k = 0; k < kQsaKStep; ++k) {
        const float4 qv = *reinterpret_cast<const float4*>(&t.q[k][ty * 4]);
        const float4 pv = *reinterpret_cast<const float4*>(&t.p[k][tx * 4]);
        const float qa[4] = {qv.x, qv.y, qv.z, qv.w}, pa[4] = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) dot[i][j] = fmaf(qa[i], pa[j], dot[i][j]);
    }
}

// Scale, guard and store the scores of the tokens whose pool is long enough to need a selection
__device__ __forceinline__ void qsa_store_scores(const QsaScoreArgs& a, const float (&sum)[4][4], const QsaPos& pos) {
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const double scale = rsqrt(static_cast<double>(a.idim));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int b = pos.b0 + ty * 4 + i;
        const int n_pool = (a.step->pos + b + 1) / a.blk;
        if (b >= pos.nb || n_pool <= a.top_k / a.blk) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int blk_id = pos.j0 + tx * 4 + j;
            if (blk_id >= n_pool) continue;
            float sc = static_cast<float>(static_cast<double>(sum[i][j]) * scale);
            if (!isfinite(sc)) sc = -INFINITY;
            a.scores[static_cast<int64_t>(b) * a.score_stride + blk_id] = sc;
        }
    }
}

// Grid: (ceil(max_blocks / 64), ceil(nb / 64)), block = 256 threads as 16 x 16, each owning 4 x 4 scores
static __global__ void __launch_bounds__(256) k_qsa_score_tiled(QsaScoreArgs a, int nb, int n_pool_max) {
    __shared__ QsaTiles tiles;
    const QsaPos pos{nb, n_pool_max, static_cast<int>(blockIdx.y) * kQsaTile, static_cast<int>(blockIdx.x) * kQsaTile};
    const int pos_last = a.step->pos + min(pos.b0 + kQsaTile, nb) - 1;
    if (pos.j0 >= (pos_last + 1) / a.blk) return;  // beyond the causal range of every token of the tile
    float sum[4][4] = {};
    for (int hh = 0; hh < a.idx_heads; ++hh) {
        float dot[4][4] = {};
        for (int k0 = 0; k0 < kQsaDim; k0 += kQsaKStep) {
            qsa_load_tiles(a, tiles, pos, hh, k0);
            __syncthreads();
            qsa_dot_tiles(tiles, dot);
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (dot[i][j] > 0.f) sum[i][j] += dot[i][j];
    }
    qsa_store_scores(a, sum, pos);
}

// 1 warp (32 threads) scores 8 pooled blocks x 4 heads (idim = 128) in exact FP64 order.
// Coalesced float4 loads into shared memory; fills all SMs instead of ~4 blocks at 4K ctx.
static __global__ void k_qsa_score_blocks_h4(QsaScoreArgs a) {
    const int blk0 = static_cast<int>(blockIdx.x) * 8;
    const int b = static_cast<int>(blockIdx.y);
    const int pos = a.step->pos + b;
    const int n_pool = (pos + 1) / a.blk;
    if (n_pool <= a.top_k / a.blk || blk0 >= n_pool) return;
    const int tid = threadIdx.x;
    __shared__ float s_q[4][128];
    __shared__ float s_p[8][128];
    const float4* q4 = reinterpret_cast<const float4*>(a.idx_q + static_cast<int64_t>(b) * 4 * 128);
    float4* sq4 = reinterpret_cast<float4*>(&s_q[0][0]);
#pragma unroll
    for (int k = 0; k < 4; ++k) sq4[k * 32 + tid] = q4[k * 32 + tid];
    const int cnt = min(8, n_pool - blk0);
    const float4* p4 = reinterpret_cast<const float4*>(a.idx_pool + static_cast<int64_t>(blk0) * 128);
    float4* sp4 = reinterpret_cast<float4*>(&s_p[0][0]);
    for (int k = 0; k < cnt; ++k) sp4[k * 32 + tid] = p4[k * 32 + tid];
    __syncwarp();
    const int lb = tid >> 2;
    const int hh = tid & 3;
    double v = 0.0;
    if (lb < cnt) {
        double dot = 0.0;
        for (int i = 0; i < 128; ++i) dot += static_cast<double>(s_q[hh][i]) * static_cast<double>(s_p[lb][i]);
        if (dot > 0.0) v = dot;
    }
    __shared__ double s_dot[8][4];
    s_dot[lb][hh] = v;
    __syncwarp();
    if (hh == 0 && lb < cnt) {
        const double sum = ((s_dot[lb][0] + s_dot[lb][1]) + s_dot[lb][2]) + s_dot[lb][3];
        float sc = static_cast<float>(sum * rsqrt(128.0));
        if (!isfinite(sc)) sc = -INFINITY;
        a.scores[static_cast<int64_t>(b) * a.score_stride + blk0 + lb] = sc;
    }
}

inline void launch_qsa_score_blocks(const QsaScoreArgs& sa, int n_pool_max, int nb, cudaStream_t st) {
    if (sa.idx_heads == 4 && sa.idim == 128) {
        k_qsa_score_blocks_h4<<<dim3((n_pool_max + 7) / 8, nb), 32, 0, st>>>(sa);
    } else {
        k_qsa_score_blocks<<<dim3((n_pool_max + 255) / 256, nb), 256, 0, st>>>(sa);
    }
}

// Parallel prefill indexer block pooling (1 block per completed idx_block, bit-exact to k_qsa_idx_update).
static __global__ void k_qsa_idx_update_pool(QsaIdxUpdateArgs a) {
    const int tid = threadIdx.x;
    const bool active = (tid < a.idim);
    const int pos0 = a.step->pos;
    const int first_blk = pos0 / a.blk;
    const int blk_id = first_blk + static_cast<int>(blockIdx.x);
    const int b0 = blk_id * a.blk;
    const int cap = q4_idx_effective_cap(a.blk, a.ring_cap);
    __shared__ float s_x[kQ4QsaIdxMaxDim];
    if (active) {
        float avg = 0.0f;
        for (int m = 0; m < a.blk; ++m) {
            const int pos = b0 + m;
            const float v = (pos < pos0) ? a.raw_ring[static_cast<int64_t>(pos % cap) * a.idim + tid]
                                         : a.raw_in[static_cast<int64_t>(pos - pos0) * a.idim + tid];
            avg += v;
        }
        s_x[tid] = avg / static_cast<float>(a.blk);
    }
    __syncthreads();
    const float inv = q4_blk_rms_inv(s_x, a.idim, a.eps);
    if (active) s_x[tid] = s_x[tid] * inv * (a.k_norm ? a.k_norm[tid] : 1.0f);
    __syncthreads();
    // The token that completes the block carries the (t, h, w) of its first member (pool_axes)
    q4_rope_vec(s_x, a.inv_freq, a.rope_dims, b0 + a.step->rope_delta, a.mscale,
                a.pool_axes ? a.pool_axes + 3 * (b0 + a.blk - 1 - pos0) : nullptr);
    if (active) a.pool[static_cast<int64_t>(blk_id) * a.idim + tid] = s_x[tid];
}

// Updates raw_ring with the last min(nb, cap) tokens so the ring state is byte-equal to sequential k_qsa_idx_update.
static __global__ void k_qsa_idx_update_tail(QsaIdxUpdateArgs a) {
    const int tid = threadIdx.x;
    if (tid >= a.idim) return;
    const int pos0 = a.step->pos;
    const int nb = a.step->nb;
    const int cap = q4_idx_effective_cap(a.blk, a.ring_cap);
    const int start = max(0, nb - cap);
    for (int b = start; b < nb; ++b) {
        const int rslot = (pos0 + b) % cap;
        a.raw_ring[static_cast<int64_t>(rslot) * a.idim + tid] = a.raw_in[static_cast<int64_t>(b) * a.idim + tid];
    }
}

inline void launch_qsa_idx_update_batch(const QsaIdxUpdateArgs& ua, int64_t pos0, int n_tok, cudaStream_t st) {
    const int threads = q4_qsa_idx_threads(ua.idim);
    const int64_t first_blk = pos0 / ua.blk;
    const int64_t end_blk = (pos0 + n_tok) / ua.blk;
    const int n_blocks = static_cast<int>(end_blk - first_blk);
    if (n_blocks <= 1) {
        k_qsa_idx_update<<<1, threads, 0, st>>>(ua);
        return;
    }
    k_qsa_idx_update_pool<<<n_blocks, threads, 0, st>>>(ua);
    k_qsa_idx_update_tail<<<1, threads, 0, st>>>(ua);
}

}  // namespace tona::cuda::kern
