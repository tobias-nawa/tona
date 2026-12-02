// IQ2_XXS grid staged in shared memory for the matvec kernels (decode_iq2xxs in dequant_q8.h says why).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"

namespace tona::cuda::kern {

// The IQ2_XXS grid in shared memory for kernels of type T == 16 (nullptr otherwise). Call it before any early return:
// it synchronizes the block.
template <uint32_t T>
__device__ __forceinline__ const uint64_t* stage_iq2xxs_grid() {
    if constexpr (T == 16) {
        __shared__ uint64_t grid[256];
        for (int i = threadIdx.x; i < 256; i += blockDim.x) grid[i] = c_iq2xxs_grid.v[i];
        __syncthreads();
        return grid;
    } else {
        return nullptr;
    }
}

// decode_sub_q8<T> with the staged grid for IQ2_XXS
template <uint32_t T>
__device__ __forceinline__ void decode_sub_g(const uint8_t* row, int sub, Dec32& o, const uint64_t* grid) {
    if constexpr (T == 16)
        decode_iq2xxs(row, sub, o, grid);
    else
        decode_sub_q8<T>(row, sub, o);
}

}  // namespace tona::cuda::kern
