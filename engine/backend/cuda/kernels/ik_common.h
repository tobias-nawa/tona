// Helpers shared by the Inkling kernels.
#pragma once
#include <cuda_runtime.h>

namespace tona::cuda {

// Sum of one double per thread over the block (warp shuffles, then the warps in order: deterministic); smem holds one
// double per warp. Every thread gets the total.
__device__ inline double ik_block_sum(double v, double* smem) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    double t = 0;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) t += smem[w];
    __syncthreads();
    return t;
}

}  // namespace tona::cuda
