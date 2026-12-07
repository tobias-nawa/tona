// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// IQ grids staged in shared memory for matvec and GEMM kernels (decode_iq2xxs in dequant_q8.h says why).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/dequant_q8_iq1.h"

namespace tona::cuda::kern {

// Stages the lookup grid in shared memory for compact IQ types (1..4 KiB); returns nullptr for other types.
// Call before any early return because it synchronizes the block.
template <uint32_t T>
__device__ __forceinline__ const void* stage_iq_grid() {
    if constexpr (T == 16) {
        __shared__ uint64_t grid[256];
        for (int i = threadIdx.x; i < 256; i += blockDim.x) grid[i] = c_iq2xxs_grid.v[i];
        __syncthreads();
        return grid;
    } else if constexpr (T == 17) {
        __shared__ uint64_t grid[512];
        for (int i = threadIdx.x; i < 512; i += blockDim.x) grid[i] = c_iq2xs_grid.v[i];
        __syncthreads();
        return grid;
    } else if constexpr (T == 18) {
        __shared__ uint32_t grid[256];
        for (int i = threadIdx.x; i < 256; i += blockDim.x) grid[i] = c_iq3xxs_grid.v[i];
        __syncthreads();
        return grid;
    } else if constexpr (T == 21) {
        __shared__ uint32_t grid[512];
        for (int i = threadIdx.x; i < 512; i += blockDim.x) grid[i] = c_iq3s_grid.v[i];
        __syncthreads();
        return grid;
    } else {
        return nullptr;
    }
}

// Stages IQ2_XXS (2 KiB) or IQ2_XS (4 KiB) for single-row kernels (larger grids hurt cold-DRAM B = 1).
template <uint32_t T>
__device__ __forceinline__ const void* stage_iq2xxs_grid() {
    if constexpr (T == 16) {
        __shared__ uint64_t grid[256];
        for (int i = threadIdx.x; i < 256; i += blockDim.x) grid[i] = c_iq2xxs_grid.v[i];
        __syncthreads();
        return grid;
    } else if constexpr (T == 17) {
        __shared__ uint64_t grid[512];
        for (int i = threadIdx.x; i < 512; i += blockDim.x) grid[i] = c_iq2xs_grid.v[i];
        __syncthreads();
        return grid;
    } else {
        return nullptr;
    }
}

// decode_sub_q8<T> with the staged shared-memory grid (falls back to __ldg read-only global when grid == nullptr).
template <uint32_t T>
__device__ __forceinline__ void decode_sub_g(const uint8_t* row, int sub, Dec32& o, const void* grid) {
    if constexpr (T == 16)
        decode_iq2xxs(row, sub, o, grid ? static_cast<const uint64_t*>(grid) : c_iq2xxs_grid.v);
    else if constexpr (T == 17) {
        if (grid)
            decode_iq2xs<true>(row, sub, o, static_cast<const uint64_t*>(grid));
        else
            decode_sub_q8<17>(row, sub, o);
    } else if constexpr (T == 18) {
        if (grid)
            decode_iq3xxs<true>(row, sub, o, static_cast<const uint32_t*>(grid));
        else
            decode_sub_q8<18>(row, sub, o);
    } else if constexpr (T == 21) {
        if (grid)
            decode_iq3s<true>(row, sub, o, static_cast<const uint32_t*>(grid));
        else
            decode_sub_q8<21>(row, sub, o);
    } else
        decode_sub_q8<T>(row, sub, o);
}

}  // namespace tona::cuda::kern
