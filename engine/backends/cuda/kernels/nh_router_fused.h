// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Router matvec, sigmoid top-k routing and the latent-down matvec of a MoE layer in one kernel at one token, without
// any wait: the last block to finish its rows runs the top-k ("last block done", the threadFenceReduction pattern),
// so no block spins, no residency of the whole grid is needed and nothing can hang
// (research/89-cuda-persistent-kernel.md, research/measurements/2026-11-30-cuda-bolt-persistent-4090.md).
//
// Bits: the matvec rows are the device bodies of the separate kernels (matvec_f32_v4_warp, matvec_q8_warp) and the
// top-k is nh_router_topk_token itself, so the arithmetic is the same code; only the launch boundaries move.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/matvec/matvec_warp.h"
#include "backends/cuda/kernels/nh_ops.h"

namespace tona::cuda::kern {

// Blocks [0, nr) run router rows, blocks [nr, nr + nl) the latent-down rows (Lat only). A block that is not the last
// returns after its rows; the last one runs the top-k. One token: the top-k is a chain of n_used block reductions
// (6.7 us); for two tokens it would run twice in one block (measured +1.9 % pass time at width 2), so the base
// kernels serve every width above 1.
template <bool Lat>
__global__ void __launch_bounds__(256)
    k_router_fused(MatvecArgs mv, SigmoidRouterArgs ra, MatvecArgs lat, unsigned* ctr) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nr = (mv.out_rows + 7) / 8;
    if (blockIdx.x < nr)
        matvec_f32_v4_warp<32, 1>(mv, blockIdx.x * 8 + warp, lane);
    else if constexpr (Lat)
        matvec_q8_warp<8, 16, 1>(lat, (blockIdx.x - nr) * 8 + warp, lane);
    __threadfence();
    __syncthreads();
    __shared__ unsigned s_last;
    if (threadIdx.x == 0) {
        const unsigned t = atomicAdd(ctr, 1u);
        s_last = (t == gridDim.x - 1u);
        if (s_last) *ctr = 0u;  // every block has arrived: the next launch (stream order) starts from zero
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    nh_router_topk_token(ra, 0);
}

// F32 weights, one token, k a multiple of 4 and at least 128 (the v4 path)
inline bool router_fused_usable(const MatvecArgs& a) { return (a.k & 3) == 0 && a.k >= 128 && a.nb == 1 && !a.exp_ids; }

// The latent-down matvec joins when it is Q8_0 with k above 512 (16 lanes per row: 2 rows per warp)
inline bool latent_fused_usable(const MatvecArgs& a, uint32_t type) {
    return type == 8 && a.nb == 1 && a.k > 512 && !a.exp_ids;
}

// lat: the latent-down matvec when latent_fused_usable, else nullptr
inline void launch_router_fused(const MatvecArgs& a, const SigmoidRouterArgs& ra, const MatvecArgs* lat, unsigned* ctr,
                                cudaStream_t st) {
    const int nr = (a.out_rows + 7) / 8;
    if (lat)
        k_router_fused<true><<<nr + (lat->out_rows + 15) / 16, 256, 0, st>>>(a, ra, *lat, ctr);
    else
        k_router_fused<false><<<nr, 256, 0, st>>>(a, ra, a, ctr);
}

}  // namespace tona::cuda::kern
