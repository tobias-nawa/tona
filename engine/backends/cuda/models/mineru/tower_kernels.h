// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA part of the MinerU reader tower that is not shared: the F16 matrix product on tensor cores and the inner tile of
// the segmented attention. Everything between two products is models/mineru/gpu/reader_kernels.h. Included by tower.cu
// only (there is no relocatable device code).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdint>

#include "models/mineru/gpu/reader_kernels.h"

namespace tona::cuda::reader {

using namespace tona::mineru::gpu;

// Y[T][N] (F32) = X[T][K] (F16) * W[N][K]^T (F16), K a multiple of 32. A block computes a 64 x 64 tile of Y with four
// warps of 32 x 32 (2 x 2 fragments of m16n16k16), K in steps of 32 through shared memory (rows padded to 40 halves so
// that the 16-byte copies and the fragment loads do not collide on banks). Rows of X beyond T and rows of W beyond N
// read as zero and are not written.
constexpr int kGemmTile = 64, kGemmK = 32, kGemmLd = kGemmK + 8, kGemmThreads = 128, kGemmCLd = kGemmTile + 4;

__device__ __forceinline__ void gemm_load_tile(__half (*dst)[kGemmLd], const __half* src, int rows_valid, int row0,
                                               int K, int k0) {
    for (int i = threadIdx.x; i < kGemmTile * (kGemmK / 8); i += kGemmThreads) {
        const int r = i / (kGemmK / 8), c = (i % (kGemmK / 8)) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row0 + r < rows_valid) v = *reinterpret_cast<const uint4*>(src + size_t(row0 + r) * K + k0 + c);
        *reinterpret_cast<uint4*>(&dst[r][c]) = v;
    }
}

__global__ __launch_bounds__(kGemmThreads) void k_gemm_f16(const __half* X, const __half* W, float* Y, int T, int N,
                                                           int K) {
    namespace wm = nvcuda::wmma;
    __shared__ __align__(32) __half As[kGemmTile][kGemmLd];
    __shared__ __align__(32) __half Bs[kGemmTile][kGemmLd];
    __shared__ __align__(32) float Cs[kGemmTile][kGemmCLd];
    const int t0 = blockIdx.y * kGemmTile, n0 = blockIdx.x * kGemmTile;
    const int warp = threadIdx.x / 32, wr = warp / 2, wc = warp % 2;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2][2];
    for (auto& row : acc)
        for (auto& f : row) wm::fill_fragment(f, 0.0f);
    for (int k0 = 0; k0 < K; k0 += kGemmK) {
        __syncthreads();
        gemm_load_tile(As, X, T, t0, K, k0);
        gemm_load_tile(Bs, W, N, n0, K, k0);
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kGemmK; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a[2];
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b[2];
            for (int i = 0; i < 2; ++i) wm::load_matrix_sync(a[i], &As[32 * wr + 16 * i][kk], kGemmLd);
            for (int j = 0; j < 2; ++j) wm::load_matrix_sync(b[j], &Bs[32 * wc + 16 * j][kk], kGemmLd);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) wm::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            wm::store_matrix_sync(&Cs[32 * wr + 16 * i][32 * wc + 16 * j], acc[i][j], kGemmCLd, wm::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < kGemmTile * kGemmTile; i += kGemmThreads) {
        const int r = i / kGemmTile, c = i % kGemmTile;
        if (t0 + r < T && n0 + c < N) Y[size_t(t0 + r) * N + n0 + c] = Cs[r][c];
    }
}

// Full attention of one image with an online softmax, one thread per query: a block is one group of up to kAttnQueries
// queries of one head (grid = groups x heads), the keys of the image go through shared memory in tiles. Q, K, V are the
// F16 rows [n][3 E] of k_qkv_post (q already scaled and rotated), the output is F16 [n][E]. The score and the weighted
// sum of V are F32; this is the plain form of the tile, the matrix-unit form is a later step.
constexpr int kAttnKeys = 32;

template <int HD>
__global__ __launch_bounds__(kAttnQueries) void k_vit_attention(const __half* qkv, __half* out, const AttnBlock* blocks,
                                                                int heads) {
    __shared__ __half Ks[kAttnKeys][HD], Vs[kAttnKeys][HD];
    const AttnBlock blk = blocks[blockIdx.x];
    const int head = blockIdx.y, E = heads * HD, row = threadIdx.x;
    const bool live = row < blk.qn;
    float q[HD], o[HD];
    if (live) {
        const __half* qp = qkv + size_t(blk.q0 + row) * 3 * E + size_t(head) * HD;
        for (int c = 0; c < HD; ++c) q[c] = __half2float(qp[c]), o[c] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int k0 = blk.k_begin; k0 < blk.k_end; k0 += kAttnKeys) {
        const int valid = min(kAttnKeys, blk.k_end - k0);
        __syncthreads();
        for (int i = threadIdx.x; i < valid * HD; i += blockDim.x) {
            const int j = i / HD, c = i % HD;
            const __half* base = qkv + size_t(k0 + j) * 3 * E + size_t(head) * HD + c;
            Ks[j][c] = base[E];
            Vs[j][c] = base[2 * E];
        }
        __syncthreads();
        if (!live) continue;
        for (int j = 0; j < valid; ++j) {
            float s = 0.0f;
            for (int c = 0; c < HD; ++c) s += q[c] * __half2float(Ks[j][c]);
            const float mn = fmaxf(m, s), alpha = m > -INFINITY ? __expf(m - mn) : 0.0f, p = __expf(s - mn);
            l = l * alpha + p;
            m = mn;
            for (int c = 0; c < HD; ++c) o[c] = o[c] * alpha + p * __half2float(Vs[j][c]);
        }
    }
    if (!live) return;
    __half* dst = out + size_t(blk.q0 + row) * E + size_t(head) * HD;
    const float inv = 1.0f / l;
    for (int c = 0; c < HD; ++c) dst[c] = __float2half(o[c] * inv);
}

}  // namespace tona::cuda::reader
