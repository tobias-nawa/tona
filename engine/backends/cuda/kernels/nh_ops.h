// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sigmoid+bias router device helpers, argument types, and host launch declarations (kernels/tu/nh_ops.cu).
// Architecture-agnostic pure math (no ArchId or model headers).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/moe_ops.h"
#include "backends/cuda/kernels/nh_fattn_128.h"
#include "backends/cuda/kernels/ops.h"

namespace tona::cuda::kern {

__device__ __forceinline__ float nh_route_clean(float r) {
    return isnan(r) ? -FLT_MAX : fminf(fmaxf(r, -FLT_MAX), FLT_MAX);
}

__device__ __forceinline__ float nh_route_score(float r) { return 1.0f / (1.0f + expf(-nh_route_clean(r))); }

__device__ __forceinline__ float nh_route_key(float s, float bias) {
    const float k = s + bias;
    return isnan(k) ? -FLT_MAX : k;
}

__device__ __forceinline__ float nh_route_weight(float s, float sum, float scale) {
    constexpr float kMinSum = 6.103515625e-5f;
    return (s / fmaxf(sum, kMinSum)) * scale;
}

struct SigmoidRouterArgs {
    const float* logits;  // [nb, n_expert]
    const float* bias;    // [n_expert]
    int* out_ids;         // [nb, n_used]
    float* out_w;         // [nb, n_used]
    int* nan_rows;
    int n_expert;
    int n_used;
    float scale;
};

struct RouteCand {
    float val;
    int idx;
    float score;
};

__device__ __forceinline__ bool nh_cand_better(const RouteCand& a, const RouteCand& b) {
    constexpr int kNone = 1 << 30;
    if (b.idx == kNone) return a.idx != kNone;
    return a.idx != kNone && (a.val > b.val || (a.val == b.val && a.idx < b.idx));
}

template <int StartOff>
__device__ __forceinline__ RouteCand nh_warp_best(RouteCand c) {
#pragma unroll
    for (int off = StartOff; off > 0; off >>= 1) {
        RouteCand o{__shfl_xor_sync(0xFFFFFFFFu, c.val, off), __shfl_xor_sync(0xFFFFFFFFu, c.idx, off),
                    __shfl_xor_sync(0xFFFFFFFFu, c.score, off)};
        if (nh_cand_better(o, c)) c = o;
    }
    return c;
}

__device__ __forceinline__ RouteCand nh_block_best(RouteCand c, int warp, int lane, float* swv, int* swi, float* sws) {
    c = nh_warp_best<16>(c);
    if (lane == 0) swv[warp] = c.val, swi[warp] = c.idx, sws[warp] = c.score;
    __syncthreads();
    if (warp == 0) {
        RouteCand g{(lane < 8) ? swv[lane] : -INFINITY, (lane < 8) ? swi[lane] : (1 << 30),
                    (lane < 8) ? sws[lane] : 0.0f};
        g = nh_warp_best<4>(g);
        if (lane == 0) swi[0] = g.idx, sws[0] = g.score;
    }
    __syncthreads();
    const RouteCand out{0.0f, swi[0], sws[0]};
    __syncthreads();
    return out;
}

__device__ __forceinline__ RouteCand nh_load_route_item(const float* row, const float* bias, int idx, int n_expert,
                                                        int& has_nan) {
    if (idx >= n_expert) return {-INFINITY, 1 << 30, 0.0f};
    const float r = row[idx];
    has_nan |= isnan(r) ? 1 : 0;
    const float sc = nh_route_score(r);
    return {nh_route_key(sc, bias ? bias[idx] : 0.0f), idx, sc};
}

__device__ __forceinline__ int nh_valid_expert(int idx, int n_expert) {
    return (idx >= 0 && idx < n_expert) ? idx : -1;
}

// Body of one token's routing: a block of 256 threads, b is the token. Shared by the standalone kernel and
// nh_router_fused.h.
static __device__ __forceinline__ void nh_router_topk_token(const SigmoidRouterArgs& a, int b) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = a.logits + static_cast<int64_t>(b) * a.n_expert;

    int has_nan = 0;
    RouteCand c0 = nh_load_route_item(row, a.bias, tid, a.n_expert, has_nan);
    RouteCand c1 = nh_load_route_item(row, a.bias, tid + 256, a.n_expert, has_nan);
    __shared__ float s_wv[8], s_ws[8];
    __shared__ int s_wi[8], s_nan;
    if (tid == 0) s_nan = 0;
    __syncthreads();
    if (__any_sync(0xFFFFFFFFu, has_nan) && lane == 0) atomicOr(&s_nan, 1);
    __syncthreads();
    if (tid == 0 && s_nan && a.nan_rows) atomicAdd(a.nan_rows, 1);

    int* ids = a.out_ids + static_cast<int64_t>(b) * a.n_used;
    float* ws = a.out_w + static_cast<int64_t>(b) * a.n_used;
    float sum = 0.0f, my_sc = 0.0f;
    for (int k = 0; k < a.n_used; ++k) {
        const RouteCand c = nh_cand_better(c1, c0) ? c1 : c0;
        const RouteCand best = nh_block_best(c, warp, lane, s_wv, s_wi, s_ws);
        if (best.idx == c0.idx) c0.idx = 1 << 30;
        if (best.idx == c1.idx) c1.idx = 1 << 30;
        if (warp == 0) {
            sum += best.score;
            if (lane == k) ids[k] = nh_valid_expert(best.idx, a.n_expert), my_sc = best.score;
        }
    }
    if (tid < a.n_used) ws[tid] = nh_route_weight(my_sc, sum, a.scale);
}

struct ReluSqQ8Args {
    const float* in;
    float* act_out;
    int8_t* xq;
    Q8Meta* meta;
    int k;
    int n_rows;
};

struct LatentCombineArgs {
    float* y_lat;            // [nb, lat] output
    const float* exp_down;   // [n_work, lat]
    const float* exp_w;      // [nb, n_used]
    const int* tok_map;      // optional [nb, n_used]: >=0 GPU work index, -1 CPU
    const int64_t* cpu_fix;  // optional [nb, lat]
    int lat;
    int n_used;
};

struct KvStorePlainArgs {
    const float* k_in;
    const float* v_in;
    __half* kv_k;
    __half* kv_v;
    const StepParams* step;
    int n_kv;
    int hd;
    __half* kv_k_cold = nullptr;  // cells from kv_hot on, in mapped pinned host memory (kv_split.h)
    __half* kv_v_cold = nullptr;
    int64_t kv_hot = kKvAllHot;
    int kv_row8 = 0;  // bytes of an int8 row (kv_int8_dev.h): kv_k holds K and V of every head, kv_v is unused
};

void launch_router_sigmoid_topk(const SigmoidRouterArgs& a, int nb, cudaStream_t st);
void launch_relu_sq_q8(const ReluSqQ8Args& a, cudaStream_t st);
void launch_add2_residual(float* dst, const float* a, const float* b, int n, cudaStream_t st);
void launch_relu_sq(const float* in, float* out, int n, cudaStream_t st);
void launch_relu_sq_to_f16(const float* in, __half* out, int n, cudaStream_t st);
void launch_latent_moe_combine(const LatentCombineArgs& a, int nb, cudaStream_t st);
void launch_kv_store_plain(const KvStorePlainArgs& a, int nb, cudaStream_t st);
void launch_gqa_split_128(const AttnDecodeArgs& a, int nb, cudaStream_t st);
void launch_gqa_combine_128(const AttnDecodeArgs& a, int nb, cudaStream_t st);
void launch_gqa_plain_gen(const AttnDecodeArgs& a, int nb, cudaStream_t st);

}  // namespace tona::cuda::kern
