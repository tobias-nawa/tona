// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compiled-once launch TU for Q8_1 input quantization and fused RMSNorm + Q8_1 quantization (dequant_q8.h).
#include "backends/cuda/kernels/dequant_q8.h"

namespace tona::cuda::kern {

namespace {

__global__ void k_quantize_x_q8(const float* __restrict__ x, int8_t* __restrict__ xq, Q8Meta* __restrict__ meta, int k,
                                int n_vecs) {
    const int sub_global = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int subs_per_vec = k / 32;
    if (sub_global >= n_vecs * subs_per_vec) return;
    const int lane = threadIdx.x & 31;
    const float v = x[sub_global * 32 + lane];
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

template <bool AddRes>
__device__ __forceinline__ float rmsnorm_load_elem(const RmsNormQ8Args& a, int64_t off_b, int idx) {
    if constexpr (AddRes) {
        const float v = a.res_io[off_b + idx] + a.add_y[off_b + idx];
        a.res_io[off_b + idx] = v;
        return v;
    }
    return a.x[off_b + idx];
}

constexpr int kRmsCacheSubs = 128;  // d <= 4096 stays in registers (one global read)

// Fused [optional residual add +] RMSNorm + Q8_1 quantization, NWarps warps per row (bit-identical per NWarps).
template <bool AddRes, int NWarps>
__global__ void k_rmsnorm_q8_t(RmsNormQ8Args a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t off_b = static_cast<int64_t>(b) * a.d;
    const int subs = a.d >> 5;
    float cached[kRmsCacheSubs / NWarps];
    const bool use_cache = (subs <= kRmsCacheSubs);
    float ss = 0.0f;
    if (use_cache) {
        int slot = 0;
        for (int sub = warp; sub < subs; sub += NWarps) {
            const float v = rmsnorm_load_elem<AddRes>(a, off_b, sub * 32 + lane);
            cached[slot++] = v;
            ss = fmaf(v, v, ss);
        }
    } else {
        for (int i = tid; i < a.d; i += NWarps * 32) {
            const float v = rmsnorm_load_elem<AddRes>(a, off_b, i);
            ss = fmaf(v, v, ss);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[NWarps];
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < NWarps; ++k) tot += wsum[k];
        wsum[0] = rsqrtf(tot / static_cast<float>(a.d) + a.eps);
    }
    __syncthreads();
    const float inv = wsum[0];
    const float* src = AddRes ? (a.res_io + off_b) : (a.x + off_b);
    float* yb = a.y + off_b;
    int8_t* xqb = a.xq + off_b;
    Q8Meta* mb = a.meta + static_cast<int64_t>(b) * subs;
    int slot = 0;
    for (int sub = warp; sub < subs; sub += NWarps) {
        const int idx = sub * 32 + lane;
        const float raw_x = use_cache ? cached[slot++] : src[idx];
        const float v = raw_x * inv * (a.w ? a.w[idx] : 1.0f);
        yb[idx] = v;
        q8_quant_warp_sub(v, lane, xqb + sub * 32, mb + sub);
    }
}

}  // namespace

void launch_quantize_q8(const float* x, int8_t* xq, Q8Meta* meta, int k, int n_vecs, cudaStream_t st) {
    if (k < 32 || (k % 32) != 0) return;
    const int total_subs = n_vecs * (k / 32);
    const int warps_per_blk = 8;
    const int blocks = (total_subs + warps_per_blk - 1) / warps_per_blk;
    k_quantize_x_q8<<<blocks, warps_per_blk * 32, 0, st>>>(x, xq, meta, k, n_vecs);
}

void launch_rmsnorm_q8(const RmsNormQ8Args& a, int nb, cudaStream_t st) {
    const bool add = (a.res_io && a.add_y);
    if (a.d > 2048) {
        if (add)
            k_rmsnorm_q8_t<true, 16><<<nb, 512, 0, st>>>(a);
        else
            k_rmsnorm_q8_t<false, 16><<<nb, 512, 0, st>>>(a);
    } else if (add) {
        k_rmsnorm_q8_t<true, 8><<<nb, 256, 0, st>>>(a);
    } else {
        k_rmsnorm_q8_t<false, 8><<<nb, 256, 0, st>>>(a);
    }
}

}  // namespace tona::cuda::kern
