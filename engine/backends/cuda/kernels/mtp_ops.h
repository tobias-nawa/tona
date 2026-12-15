// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA kernels for embedded MTP head (qwen35moe blk.<n_layer>): input norm/concat, KV-only prep, dynamic head row
// copy, and 2-phase GPU argmax + softmax probability pick.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/dequant_elem.h"
#include "backends/cuda/kernels/ops.h"

namespace tona::cuda::kern {

struct MtpInArgs {
    const uint8_t* emb_table;
    uint32_t emb_type;
    int64_t emb_row_bytes;
    const float* enorm;
    const float* hnorm;
    const float* hin;       // [nb, d]
    const uint8_t* hvalid;  // [nb]: 0 -> h is zero, 1 -> read hin[b]
    const int32_t* toks;    // [nb]
    float* mx;              // [nb, 2 * d]
    int d;
    int nb;
    float eps;
};

__device__ __forceinline__ float block_rmsnorm_inv(const float* x, int d, float eps) {
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        const float v = x[i];
        ss += v * v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid / 32] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < blockDim.x / 32; ++k) tot += wsum[k];
        wsum[0] = rsqrtf(tot / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float inv = wsum[0];
    __syncthreads();
    return inv;
}

// Grid: (2, nb), blockDim = 256. blockIdx.x == 0 writes enorm(embed(tok)), blockIdx.x == 1 writes hnorm(h).
static __global__ void k_mtp_in(MtpInArgs a) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    if (b >= a.nb) return;
    float* dst = a.mx + static_cast<int64_t>(b) * 2 * a.d + (blockIdx.x == 0 ? 0 : a.d);
    if (blockIdx.x == 0) {
        const uint8_t* row = a.emb_table + static_cast<int64_t>(a.toks[b]) * a.emb_row_bytes;
        for (int i = tid; i < a.d; i += blockDim.x) dst[i] = dequant_elem(a.emb_type, row, i);
        __syncthreads();
        const float inv = block_rmsnorm_inv(dst, a.d, a.eps);
        for (int i = tid; i < a.d; i += blockDim.x) dst[i] = dst[i] * inv * (a.enorm ? a.enorm[i] : 1.0f);
        return;
    }
    if (!a.hvalid[b]) {
        for (int i = tid; i < a.d; i += blockDim.x) dst[i] = 0.0f;
        return;
    }
    const float* hb = a.hin + static_cast<int64_t>(b) * a.d;
    const float inv = block_rmsnorm_inv(hb, a.d, a.eps);
    for (int i = tid; i < a.d; i += blockDim.x) dst[i] = hb[i] * inv * (a.hnorm ? a.hnorm[i] : 1.0f);
}

// Copy dynamic rows of the truncated MTP LM head from full VRAM output.weight (zero disk I/O).
// Grid: (n_rows), blockDim = 256.
static __global__ void k_copy_head_rows(const uint8_t* __restrict__ full_head, uint8_t* __restrict__ trunc_head,
                                        const int32_t* __restrict__ map_dev, int64_t dst_start, int64_t row_bytes,
                                        int n_rows) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int32_t tok = map_dev[dst_start + r];
    if (tok < 0) return;
    const uint8_t* src = full_head + static_cast<int64_t>(tok) * row_bytes;
    uint8_t* dst = trunc_head + (dst_start + r) * row_bytes;
    for (int64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) dst[i] = src[i];
}

__device__ __forceinline__ bool pick_better(int r, float v, int br, float bv) {
    return (r >= 0) && (br < 0 || v > bv || (v == bv && r < br));
}

__device__ __forceinline__ void block_reduce_pick(int best_r, float best_v, int (&s_r)[8], float (&s_v)[8]) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int orow = __shfl_xor_sync(0xFFFFFFFFu, best_r, off);
        const float oval = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        if (pick_better(orow, oval, best_r, best_v)) {
            best_r = orow;
            best_v = oval;
        }
    }
    if ((tid & 31) == 0) {
        s_r[tid / 32] = best_r;
        s_v[tid / 32] = best_v;
    }
    __syncthreads();
    if (tid == 0) {
        int br = -1;
        float bv = -FLT_MAX;
        for (int w = 0; w < 8; ++w) {
            if (pick_better(s_r[w], s_v[w], br, bv)) {
                br = s_r[w];
                bv = s_v[w];
            }
        }
        s_r[0] = br;
        s_v[0] = bv;
    }
    __syncthreads();
}

// Phase 1 of MTP argmax + softmax denominator over truncated head rows (skipping map_dev[r] < 0).
// Grid: (64), blockDim = 256. Writes 3 floats per block: {bits(best_row), max_val, sum_exp}.
static __global__ void k_mtp_pick_p1(const float* __restrict__ logits, const int32_t* __restrict__ map_dev, int n_rows,
                                     float* __restrict__ part) {
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    int best_r = -1;
    float best_v = -FLT_MAX;
    for (int r = blockIdx.x * blockDim.x + tid; r < n_rows; r += stride) {
        if (map_dev && map_dev[r] < 0) continue;
        float v = logits[r];
        v = isnan(v) ? -FLT_MAX : fminf(fmaxf(v, -FLT_MAX), FLT_MAX);
        if (pick_better(r, v, best_r, best_v)) {
            best_r = r;
            best_v = v;
        }
    }
    __shared__ int s_r[8];
    __shared__ float s_v[8];
    block_reduce_pick(best_r, best_v, s_r, s_v);
    const float bmax = s_v[0];
    __syncthreads();  // Finish reading s_v[0] before warps overwrite s_v below.
    float sum = 0.0f;
    if (s_r[0] >= 0) {
        for (int r = blockIdx.x * blockDim.x + tid; r < n_rows; r += stride) {
            if (map_dev && map_dev[r] < 0) continue;
            const float v = logits[r];
            if (!isnan(v)) sum += expf(fminf(fmaxf(v, -FLT_MAX), FLT_MAX) - bmax);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if ((tid & 31) == 0) s_v[tid / 32] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_v[w];
        part[blockIdx.x * 3 + 0] = __int_as_float(s_r[0]);
        part[blockIdx.x * 3 + 1] = bmax;
        part[blockIdx.x * 3 + 2] = tot;
    }
}

// Phase 2: merge 64 partial block picks into out[3] = {bits(best_row), max_val, sum_exp}.
static __global__ void k_mtp_pick_p2(const float* __restrict__ part, int n_blocks, float* __restrict__ out) {
    if (threadIdx.x != 0) return;
    int br = -1;
    float bv = -FLT_MAX;
    for (int i = 0; i < n_blocks; ++i) {
        const int r = __float_as_int(part[i * 3 + 0]);
        const float v = part[i * 3 + 1];
        if (r >= 0 && (br < 0 || v > bv || (v == bv && r < br))) {
            br = r;
            bv = v;
        }
    }
    double sum = 0.0;
    if (br >= 0) {
        for (int i = 0; i < n_blocks; ++i) {
            const int r = __float_as_int(part[i * 3 + 0]);
            if (r < 0) continue;
            sum += static_cast<double>(part[i * 3 + 2]) * exp(static_cast<double>(part[i * 3 + 1]) - bv);
        }
    }
    out[0] = __int_as_float(br);
    out[1] = bv;
    out[2] = static_cast<float>(sum);
}

}  // namespace tona::cuda::kern
