// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA part of the MinerU reader's text model that is not shared: the Q8_0 matrix product (tensor cores for prompt
// rows, a one-warp tile for the few rows of a decode step). The passes between the products (norms, rotary, cache rows,
// attention over the shared cache, activation) are models/mineru/gpu/reader_kernels.h.
// Included by text.cu only.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdint>

#include "models/mineru/gpu/reader_kernels.h"

namespace tona::cuda::reader {

// One Q8_0 block as stored: a half scale and 32 signed bytes (34 bytes, so only 2-byte aligned)
constexpr int kQ8Block = 32, kQ8Bytes = 34;

__device__ __forceinline__ float q8_value(const uint8_t* block, int i) {
    return __half2float(*reinterpret_cast<const __half*>(block)) * float(reinterpret_cast<const int8_t*>(block + 2)[i]);
}

// One k step of 32 is exactly one Q8_0 block of every weight row, so the tile load dequantizes one block per row
// into F16 and the matrix units see the same operands as in the F16 product (the F16 rounding of scale * q is the one
// step the CPU path does not have).
constexpr int kQ8Ld = kQ8Block + 8;

__device__ __forceinline__ void q8_load_tile(__half (*dst)[kQ8Ld], const uint8_t* W, int rows, int row0, int K,
                                             int k0) {
    const int threads = blockDim.x, tile = (threads == 32) ? 16 : 64;
    const int blocks_per_row = K / kQ8Block;
    for (int i = threadIdx.x; i < tile * 4; i += threads) {
        const int r = i / 4, c = (i % 4) * 8;
        __half v[8];
        if (row0 + r < rows) {
            const uint8_t* blk = W + (size_t(row0 + r) * blocks_per_row + k0 / kQ8Block) * kQ8Bytes;
            for (int j = 0; j < 8; ++j) v[j] = __float2half(q8_value(blk, c + j));
        } else {
            for (int j = 0; j < 8; ++j) v[j] = __float2half(0.0f);
        }
        *reinterpret_cast<uint4*>(&dst[r][c]) = *reinterpret_cast<uint4*>(v);
    }
}

// Rows [row0, row0 + tile) of X (F16, K wide) at k0 .. k0 + 31, rows beyond T as zeros; tile = 64 or 16 by the block
// size
__device__ __forceinline__ void x_load_tile(__half (*dst)[kQ8Ld], const __half* X, int T, int row0, int K, int k0) {
    const int tile = (blockDim.x == 32) ? 16 : 64;
    for (int i = threadIdx.x; i < tile * 4; i += blockDim.x) {
        const int r = i / 4, c = (i % 4) * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row0 + r < T) v = *reinterpret_cast<const uint4*>(X + size_t(row0 + r) * K + k0 + c);
        *reinterpret_cast<uint4*>(&dst[r][c]) = v;
    }
}

// Y[T][N] (F32) = X[T][K] (F16) * W[N][K]^T (W as Q8_0 blocks along K, K a multiple of 32). 64 x 64 tile per block,
// four warps of 32 x 32, as k_gemm_f16 of the tower.
constexpr int kQ8Tile = 64, kQ8Threads = 128, kQ8CLd = kQ8Tile + 4;

__global__ __launch_bounds__(kQ8Threads) void k_gemm_q8(const __half* X, const uint8_t* W, float* Y, int T, int N,
                                                        int K) {
    namespace wm = nvcuda::wmma;
    __shared__ __align__(32) __half As[kQ8Tile][kQ8Ld];
    __shared__ __align__(32) __half Bs[kQ8Tile][kQ8Ld];
    __shared__ __align__(32) float Cs[kQ8Tile][kQ8CLd];
    const int t0 = blockIdx.y * kQ8Tile, n0 = blockIdx.x * kQ8Tile;
    const int warp = threadIdx.x / 32, wr = warp / 2, wc = warp % 2;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2][2];
    for (auto& row : acc)
        for (auto& f : row) wm::fill_fragment(f, 0.0f);
    for (int k0 = 0; k0 < K; k0 += kQ8Block) {
        __syncthreads();
        x_load_tile(As, X, T, t0, K, k0);
        q8_load_tile(Bs, W, N, n0, K, k0);
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kQ8Block; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a[2];
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b[2];
            for (int i = 0; i < 2; ++i) wm::load_matrix_sync(a[i], &As[32 * wr + 16 * i][kk], kQ8Ld);
            for (int j = 0; j < 2; ++j) wm::load_matrix_sync(b[j], &Bs[32 * wc + 16 * j][kk], kQ8Ld);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) wm::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            wm::store_matrix_sync(&Cs[32 * wr + 16 * i][32 * wc + 16 * j], acc[i][j], kQ8CLd, wm::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < kQ8Tile * kQ8Tile; i += kQ8Threads) {
        const int r = i / kQ8Tile, c = i % kQ8Tile;
        if (t0 + r < T && n0 + c < N) Y[size_t(t0 + r) * N + n0 + c] = Cs[r][c];
    }
}

// The same product for at most 16 rows (a decode step of up to 16 sequences): one warp per block computes 16 columns of
// Y, so a 896-wide matrix still makes 56 blocks and every weight byte is read once. The warp is the 16 x 16 fragment.
constexpr int kQ8SmallRows = 16;

__global__ __launch_bounds__(32) void k_gemm_q8_small(const __half* X, const uint8_t* W, float* Y, int T, int N,
                                                      int K) {
    namespace wm = nvcuda::wmma;
    __shared__ __align__(32) __half As[kQ8SmallRows][kQ8Ld];
    __shared__ __align__(32) __half Bs[kQ8SmallRows][kQ8Ld];
    __shared__ __align__(32) float Cs[kQ8SmallRows][kQ8SmallRows + 4];
    const int n0 = blockIdx.x * 16;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.0f);
    for (int k0 = 0; k0 < K; k0 += kQ8Block) {
        __syncwarp();
        x_load_tile(As, X, T, 0, K, k0);
        q8_load_tile(Bs, W, N, n0, K, k0);
        __syncwarp();
#pragma unroll
        for (int kk = 0; kk < kQ8Block; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
            wm::load_matrix_sync(a, &As[0][kk], kQ8Ld);
            wm::load_matrix_sync(b, &Bs[0][kk], kQ8Ld);
            wm::mma_sync(acc, a, b, acc);
        }
    }
    wm::store_matrix_sync(&Cs[0][0], acc, kQ8SmallRows + 4, wm::mem_row_major);
    __syncwarp();
    for (int i = threadIdx.x; i < kQ8SmallRows * 16; i += 32) {
        const int r = i / 16, c = i % 16;
        if (r < T && n0 + c < N) Y[size_t(r) * N + n0 + c] = Cs[r][c];
    }
}

}  // namespace tona::cuda::reader
