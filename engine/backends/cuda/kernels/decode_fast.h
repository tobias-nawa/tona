// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Thin host-callable declaration header for fused decode Q8 activations and paired matvecs (kernels/tu/decode_fast.cu).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/matvec.h"

namespace tona::cuda::kern {

__device__ __forceinline__ void quantize_warp_q8(float v, int sub_global, int lane, int8_t* xq, Q8Meta* meta) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = __fdiv_rn(amax, 127.0f);
    const int32_t q = (d > 0.0f) ? max(-127, min(127, __float2int_rn(__fdiv_rn(v, d)))) : 0;
    xq[sub_global * 32 + lane] = static_cast<int8_t>(q);
    int32_t hsum = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, off);
    const int32_t s0 = __shfl_sync(0xFFFFFFFFu, hsum, 0);
    const int32_t s1 = __shfl_sync(0xFFFFFFFFu, hsum, 16);
    if (lane == 0) meta[sub_global] = {d, static_cast<int16_t>(s0), static_cast<int16_t>(s1)};
}

struct SiluMulQ8Args {
    const float* g;
    const float* u;
    float* act;
    int8_t* xq;
    Q8Meta* meta;
    int k;
    int n_vecs;
};

struct AttnGateQ8Args {
    float* out;
    const float* gate;
    int8_t* xq;
    Q8Meta* meta;
    int k;
    int nb;
};

struct MatvecPairArgs {
    MatvecArgs a0;
    const uint8_t* w1;
    float* y1;
    int64_t row_bytes1;
    int64_t exp_bytes1;
    int out_rows1;
};

void launch_silu_mul_q8(bool det, const SiluMulQ8Args& a, cudaStream_t st);
void launch_attn_gate_q8(const AttnGateQ8Args& g, cudaStream_t st);
void launch_matvec_pair(uint32_t type0, uint32_t type1, const MatvecPairArgs& p, cudaStream_t st);

}  // namespace tona::cuda::kern
