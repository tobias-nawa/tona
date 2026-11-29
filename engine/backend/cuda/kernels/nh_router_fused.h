// F32 router matvec and sigmoid top-k routing in one kernel, with a device-side barrier between the two stages
// (research/89-cuda-persistent-kernel.md). The arithmetic is the code of the two separate kernels: the matvec body
// matvec_f32_v4_warp and the routing body nh_router_topk_token, so the bits are identical by construction.
//
// The barrier is a monotonic counter per layer: every block adds 1 once per launch, a block waits until the counter
// reaches the next multiple of the block count. Launches on one stream are ordered, so no reset is needed. All blocks
// must be resident at once (a spinning block waits for blocks that have not started otherwise): the grid is at most
// one block per SM (checked by the host) and the wait is capped, then the kernel traps (GPU safety: the wait is on
// device memory written by this same kernel, never on the host, and ends within kWaitCycles).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backend/cuda/kernels/matvec.h"
#include "backend/cuda/kernels/nh_ops.h"

namespace tona::cuda::kern {

// 50 ms at 2.5 GHz: the barrier of a healthy launch takes microseconds; a longer wait is a deadlock
constexpr long long kBarrierWaitCycles = 125000000LL;

__device__ __forceinline__ unsigned ld_acquire_gpu(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// All threads of the block call it after their stores; thread 0 arrives and waits.
__device__ __forceinline__ void grid_barrier_counter(unsigned* ctr, unsigned nblk) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned t = atomicAdd(ctr, 1u);
        const unsigned target = (t / nblk + 1u) * nblk;
        const long long t0 = clock64();
        while (static_cast<int>(ld_acquire_gpu(ctr) - target) < 0) {
            if (clock64() - t0 > kBarrierWaitCycles) __trap();
        }
        __threadfence();
    }
    __syncthreads();
}

template <int NB>
__global__ void __launch_bounds__(256) k_router_fused(MatvecArgs mv, SigmoidRouterArgs ra, unsigned* ctr) {
    matvec_f32_v4_warp<32, NB>(mv, blockIdx.x * 8 + (threadIdx.x >> 5), threadIdx.x & 31);
    grid_barrier_counter(ctr, gridDim.x);
    if (blockIdx.x < mv.nb) nh_router_topk_token(ra, blockIdx.x);
}

// true when the fused kernel can run this router: F32 weights, k a multiple of 4 and at least 128 (the v4 path),
// 1 to 8 tokens, at least one block per token
inline bool router_fused_usable(const MatvecArgs& a) {
    const int blocks = (a.out_rows + 7) / 8;
    return (a.k & 3) == 0 && a.k >= 128 && a.nb >= 1 && a.nb <= 8 && blocks >= a.nb && !a.exp_ids;
}

inline void launch_router_fused(const MatvecArgs& a, const SigmoidRouterArgs& ra, unsigned* ctr, cudaStream_t st) {
    const int blocks = (a.out_rows + 7) / 8;
    switch (a.nb) {
        case 1:
            k_router_fused<1><<<blocks, 256, 0, st>>>(a, ra, ctr);
            return;
        case 2:
            k_router_fused<2><<<blocks, 256, 0, st>>>(a, ra, ctr);
            return;
        case 3:
            k_router_fused<3><<<blocks, 256, 0, st>>>(a, ra, ctr);
            return;
        case 4:
            k_router_fused<4><<<blocks, 256, 0, st>>>(a, ra, ctr);
            return;
        case 5:
            k_router_fused<5><<<blocks, 256, 0, st>>>(a, ra, ctr);
            return;
        case 6:
            k_router_fused<6><<<blocks, 256, 0, st>>>(a, ra, ctr);
            return;
        case 7:
            k_router_fused<7><<<blocks, 256, 0, st>>>(a, ra, ctr);
            return;
        default:
            k_router_fused<8><<<blocks, 256, 0, st>>>(a, ra, ctr);
            return;
    }
}

}  // namespace tona::cuda::kern
