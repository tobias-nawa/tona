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

}  // namespace tona::cuda::kern
