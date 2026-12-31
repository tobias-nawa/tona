// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared HD = 128 tensor-core FlashAttention-2 device helpers and host launch declaration
// (kernels/tu/nh_fattn_128.cu).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/flash_attn_tc.h"
#include "backends/cuda/kernels/prefill_ops.h"

namespace tona::cuda::kern {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ int tc_swz128(int row, int col_half) { return (row << 7) | (col_half ^ ((row & 7) << 3)); }

__device__ __forceinline__ void tc_softmax_pack_128(const float (&s)[4][4], float (&m_max)[2], float (&l_sum)[2],
                                                    float (&o)[16][4], uint32_t (&p_frag)[2][4]) {
    float mt0 = -INFINITY;
    float mt1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        mt0 = fmaxf(mt0, fmaxf(s[nt][0], s[nt][1]));
        mt1 = fmaxf(mt1, fmaxf(s[nt][2], s[nt][3]));
    }
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));
    const bool ok0 = (mt0 > -INFINITY);
    const bool ok1 = (mt1 > -INFINITY);
    if (ok0) {
        const float nm0 = fmaxf(m_max[0], mt0);
        const float al0 = (m_max[0] == -INFINITY) ? 0.0f : exp2f(m_max[0] - nm0);
        m_max[0] = nm0;
        l_sum[0] *= al0;
        if (al0 != 1.0f) {
#pragma unroll
            for (int d = 0; d < 16; ++d) o[d][0] *= al0, o[d][1] *= al0;
        }
    }
    if (ok1) {
        const float nm1 = fmaxf(m_max[1], mt1);
        const float al1 = (m_max[1] == -INFINITY) ? 0.0f : exp2f(m_max[1] - nm1);
        m_max[1] = nm1;
        l_sum[1] *= al1;
        if (al1 != 1.0f) {
#pragma unroll
            for (int d = 0; d < 16; ++d) o[d][2] *= al1, o[d][3] *= al1;
        }
    }
    float ps0 = 0.0f;
    float ps1 = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const float p0 = ok0 ? exp2f(s[nt][0] - m_max[0]) : 0.0f;
        const float p1 = ok0 ? exp2f(s[nt][1] - m_max[0]) : 0.0f;
        const float p2 = ok1 ? exp2f(s[nt][2] - m_max[1]) : 0.0f;
        const float p3 = ok1 ? exp2f(s[nt][3] - m_max[1]) : 0.0f;
        ps0 += p0 + p1;
        ps1 += p2 + p3;
        p_frag[nt >> 1][(nt & 1) << 1] = tc_pack_h2(p0, p1);
        p_frag[nt >> 1][((nt & 1) << 1) + 1] = tc_pack_h2(p2, p3);
    }
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
    l_sum[0] += ps0;
    l_sum[1] += ps1;
}

__device__ __forceinline__ void tc_pv_gemm_128(const uint32_t (&p_frag)[2][4], const __half* s_v, int lane,
                                               float (&o)[16][4]) {
    const int vr_off = lane & 15;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t bf[2];
            tc_ldm_x2_trans(bf, tc_smem_u32(&s_v[tc_swz128(kt * 16 + vr_off, dt * 8)]));
            tc_mma_m16n8k16(o[dt], p_frag[kt], bf);
        }
    }
}

#endif

void launch_gqa_prefill_tc_128(const AttnPrefillArgs& a, cudaStream_t st);

}  // namespace tona::cuda::kern
