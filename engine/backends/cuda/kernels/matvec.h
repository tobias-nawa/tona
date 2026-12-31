// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Thin host-callable declaration header for deterministic CUDA dense and expert matvec kernels
// (kernels/tu/matvec_{wide,std,iq}.cu). Contains zero __global__ kernels so callers do not recompile matvec TUs.
#pragma once
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/subwarp_mask.h"
#include "base/env.h"

namespace tona::cuda::kern {

struct MatvecArgs {
    const uint8_t* w;
    const int8_t* xq;
    const Q8Meta* meta;
    const float* xf;
    float* y;
    const int* exp_ids;     // nullptr for dense; [n_work] device slot/expert IDs
    const int* work_x_idx;  // optional [n_work] input vector index; nullptr uses work_idx / x_div
    int64_t row_bytes;
    int64_t exp_bytes;
    int k;
    int out_rows;
    int n_used;  // 1 for dense; n_expert_used for resident experts
    int nb;
    int x_div;                                 // input vector index = blockIdx.y / x_div when work_x_idx == nullptr
    int n_work;                                // > 0 overrides nb * n_used grid.y for sparse offload hit worklists
    const uint8_t* const* exp_ptrs = nullptr;  // optional [n_expert] device pointer table (zero-copy offload)
    const uint8_t* host_lo = nullptr;          // the mapped host block of the experts: a pick inside [lo, hi) is staged
    const uint8_t* host_hi = nullptr;
};

struct ExpPairArgs {
    MatvecArgs a0;
    const uint8_t* w1;
    float* y1;
    int64_t row_bytes1;
    int64_t exp_bytes1;
    int out_rows1;
};

__device__ __forceinline__ const uint8_t* exp_base(const MatvecArgs& a, int exp_id) {
    return a.exp_ptrs ? a.exp_ptrs[exp_id] : a.w + static_cast<int64_t>(exp_id) * a.exp_bytes;
}

template <int L, int NB>
__device__ __forceinline__ void reduce_lanes(float (&acc)[NB]) {
    const uint32_t mask = subwarp_lane_mask(L, threadIdx.x & 31);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#pragma unroll
        for (int off = L / 2; off > 0; off >>= 1) acc[b] += __shfl_xor_sync(mask, acc[b], off);
    }
}

__device__ __forceinline__ void load_x_sub(const int8_t* xb, int sub, int32_t (&xi)[8]) {
    const uint4* xp = reinterpret_cast<const uint4*>(xb + sub * 32);
    const uint4 v0 = xp[0];
    const uint4 v1 = xp[1];
    xi[0] = static_cast<int32_t>(v0.x);
    xi[1] = static_cast<int32_t>(v0.y);
    xi[2] = static_cast<int32_t>(v0.z);
    xi[3] = static_cast<int32_t>(v0.w);
    xi[4] = static_cast<int32_t>(v1.x);
    xi[5] = static_cast<int32_t>(v1.y);
    xi[6] = static_cast<int32_t>(v1.z);
    xi[7] = static_cast<int32_t>(v1.w);
}

inline bool wide_mv_enabled() {
    static const bool on = env::integer("TONA_CUDA_WIDE_MV", 1) != 0;
    return on;
}

inline bool is_q4k_aligned(const MatvecArgs& a) {
    return (a.k & 255) == 0 && (reinterpret_cast<uintptr_t>(a.w) & 15u) == 0 && (a.row_bytes & 15) == 0 &&
           (!a.exp_ids || (a.exp_bytes & 15) == 0);
}

inline bool is_q6k_aligned(const MatvecArgs& a) {
    return (a.k & 511) == 0 && (reinterpret_cast<uintptr_t>(a.w) & 3u) == 0 && (a.row_bytes & 3) == 0 &&
           (!a.exp_ids || (a.exp_bytes & 3) == 0);
}

inline bool is_f16_v8_aligned(const MatvecArgs& a) {
    return !a.exp_ids && (a.k & 7) == 0 && a.k >= 128 && (reinterpret_cast<uintptr_t>(a.w) & 15u) == 0 &&
           (reinterpret_cast<uintptr_t>(a.xf) & 15u) == 0;
}

// Threads per block of the quantized matvecs; the per-row reduction order does not depend on it. More, smaller blocks
// keep all SMs busy on small matrices: 64 measured best on the 128-SM RTX 4090, 128 on the 36..48-SM parts.
inline int matvec_block_threads() {
    static const int threads = [] {
        int dev = 0;
        int sms = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        return sms >= 100 ? 64 : 128;
    }();
    return threads;
}

// True when launch_matvec takes a coalesced dense kernel for this matrix; callers that fuse launches must then keep
// the same kernel so that the reduction order does not depend on the batch width.
inline bool q8_dense_fast_applies(uint32_t type, const MatvecArgs& a) {
    if (a.exp_ids) return false;
    return (type == 12 && a.k >= 512 && is_q4k_aligned(a)) || (type == 14 && is_q6k_aligned(a));
}

// Launches of the staged host-row expert kernels so far (a test asserts that host experts took this path).
std::atomic<long>& host_rows_launches();

// Internal TU dispatchers called by launch_matvec.
bool launch_matvec_wide(uint32_t type, const MatvecArgs& a, cudaStream_t st);
void launch_matvec_f16(bool is_bf16, const MatvecArgs& a, cudaStream_t st);
bool launch_matvec_std(uint32_t type, const MatvecArgs& a, cudaStream_t st);
bool launch_matvec_iq(uint32_t type, const MatvecArgs& a, cudaStream_t st);

void launch_matvec(uint32_t type, const MatvecArgs& a, cudaStream_t st);
void launch_f16_matvec_pair(uint32_t ta, const MatvecArgs& a, uint32_t tb, const MatvecArgs& b, cudaStream_t st);
bool launch_sb256_exp_w32_pair(uint32_t t0, uint32_t t1, const ExpPairArgs& p, cudaStream_t st);

}  // namespace tona::cuda::kern
