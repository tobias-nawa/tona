// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// QSA sparse indexer shared device helpers, argument types, and host launch declarations (kernels/tu/q4_qsa_ops.cu).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/mrope.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/q4_idx_ring.h"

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

// axes: the (t, h, w) of the position (M-RoPE, kernels/mrope.h), or null for pos on every pair
__device__ __forceinline__ void q4_rope_vec(float* s_x, const double* inv_freq, int rope_dims, int pos, float mscale,
                                            const int32_t* axes = nullptr) {
    const int half = rope_dims / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const double ang = static_cast<double>(mrope_pair_pos(i, axes, pos)) * inv_freq[i];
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
    float* raw_ring;  // [ring_cap, idim] (defaults to blk when ring_cap <= 0)
    float* pool;      // [max_blocks, idim]
    int idim;
    int blk;
    int rope_dims;
    float mscale;
    float eps;
    int ring_cap = 0;
    // [nb][3]: the (t, h, w) of the first member of the block that token b completes (an image prompt), else null:
    // the block rotates at its first cache index plus the delta of the step
    const int32_t* pool_axes = nullptr;
};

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
    const int32_t* axes = nullptr;  // [nb][3] (t, h, w) of every token of an image prompt; null: pos + delta
};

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

void launch_qsa_idx_update(const QsaIdxUpdateArgs& a, cudaStream_t st);
void launch_qsa_idx_q_prep(const QsaIdxQArgs& a, int nb, cudaStream_t st);
void launch_qsa_score_blocks_gen(const QsaScoreArgs& a, int n_pool_max, int nb, cudaStream_t st);
void launch_qsa_topk_blocks(const QsaScoreArgs& a, int nb, cudaStream_t st);

}  // namespace tona::cuda::kern

#include "backends/cuda/kernels/q4_qsa_attn.h"
