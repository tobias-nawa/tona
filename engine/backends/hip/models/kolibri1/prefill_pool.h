// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Stage-1 block-summary pool selection for Kolibri 1.1 prefill above pool_blocks * pool_block context (16,384 tokens).
// Included by models/kolibri1/prefill_kernels.hip; matches mega_op_sparse.h and ref_kolibri1_select.cpp bit-for-bit.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/hip/models/kolibri1/nvfp4_dev.h"
#include "backends/hip/models/kolibri1/prefill.h"
#include "backends/hip/models/kolibri1/radix_select.h"

namespace tona::gpu {
namespace {

constexpr int kPoolRouteMax = 12;

// Per-token Stage-1 pool selection: scores blk_sum[0..n_full-1] against NVFP4-packed routing queries and marks the
// top-pblks blocks (smallest-index tiebreak, partial trailing block competing at 0.0f) in pool_mask[b * max_blk].
__global__ void __launch_bounds__(256) k_kolibri_pool_select(KolibriSparsePfArgs a) {
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x, nt = (int)blockDim.x;
    if (b >= a.n) return;
    const int n_keys = (int)(a.pos0 + b + 1);
    const int n_full = n_keys / a.pblk;
    const int n_blk = n_full + 1;
    uint8_t* const pm = a.pool_mask + (int64_t)b * a.max_blk;
    if (n_keys <= a.pblks * a.pblk) {
        for (int bi = tid; bi < n_blk; bi += nt) pm[bi] = 1;
        return;
    }
    const int n_route = a.nh / a.nkv < kPoolRouteMax ? a.nh / a.nkv : kPoolRouteMax;
    const float inv = 1.0f / ((float)n_route * sqrtf(128.0f));
    __shared__ uint8_t qr[kPoolRouteMax * kolibri::kNvfp4HeadBytes];
    __shared__ kolibri::RadixSmem rsm;
    if (tid < n_route)
        kolibri::nvfp4_pack_head(a.q + ((int64_t)b * a.nh + tid) * 128, qr + (int64_t)tid * kolibri::kNvfp4HeadBytes);
    __syncthreads();
    float* const sc = a.scores + (int64_t)b * a.max_ctx;
    for (int bi = tid; bi < n_full; bi += nt) {
        float tot = 0.0f;
        const uint8_t* const bs = a.blk_sum + (int64_t)bi * kolibri::kNvfp4HeadBytes;
        for (int h = 0; h < n_route; h++)
            tot += fmaxf(kolibri::nvfp4_dot128(qr + (int64_t)h * kolibri::kNvfp4HeadBytes, bs), 0.0f);
        sc[bi] = tot * inv;
    }
    if (tid == 0) sc[n_full] = (n_keys % a.pblk == 0) ? -INFINITY : 0.0f;
    for (int bi = tid; bi < n_blk; bi += nt) pm[bi] = 0;
    __syncthreads();
    kolibri::radix_find_topk_thresh(sc, 0, n_blk, a.pblks, rsm);
    kolibri::radix_mark_mask(sc, 0, n_blk, pm, rsm);
}

}  // namespace
}  // namespace tona::gpu
