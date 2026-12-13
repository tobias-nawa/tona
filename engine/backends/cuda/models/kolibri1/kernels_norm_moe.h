// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 CUDA kernels: fused sandwich RMSNorm + Q8 quantize, Gate::SigmoidRaw router, ungated MoE fixed-point sum.
#pragma once

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/decode_fast.h"
#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/moe_ops.h"
#include "backends/cuda/kernels/nh_ops.h"

namespace tona::cuda::kolibri {

struct SandwichNormArgs {
    const float* r_in;     // [nb, d]
    const float* y_in;     // optional [nb, d]; when non-null: R_out = R_in + rmsnorm(y_in, post_w)
    const float* post_w;   // [d] when y_in != nullptr
    const float* next_w;   // [d]
    float* r_out;          // [nb, d] (may alias r_in)
    float* xn_out;         // [nb, d]
    int8_t* xq_out;        // [nb, d]
    kern::Q8Meta* xm_out;  // [nb, d/32]
    int d;
    float eps;
};

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; ++k) tot += smem[k];
        smem[0] = tot;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

// Grid: (nb), blockDim = 256 (8 warps). Requires d % 32 == 0.
static __global__ void k_kolibri_sandwich_norm(SandwichNormArgs a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t off = static_cast<int64_t>(b) * a.d;
    const float* ri = a.r_in + off;
    float* ro = a.r_out + off;
    float* xn = a.xn_out + off;

    __shared__ float smem[8];
    float inv_post = 0.0f;
    const float* yi = a.y_in ? (a.y_in + off) : nullptr;
    if (yi) {
        float sy = 0.0f;
        for (int i = tid; i < a.d; i += blockDim.x) {
            const float v = yi[i];
            sy = fmaf(v, v, sy);
        }
        const float tot_y = block_reduce_sum(sy, smem);
        inv_post = rsqrtf(tot_y / static_cast<float>(a.d) + a.eps);
    }

    float sr = 0.0f;
    for (int i = tid; i < a.d; i += blockDim.x) {
        float rv = ri[i];
        if (yi) {
            const float pw = a.post_w ? a.post_w[i] : 1.0f;
            rv += yi[i] * inv_post * pw;
        }
        ro[i] = rv;
        sr = fmaf(rv, rv, sr);
    }
    const float tot_r = block_reduce_sum(sr, smem);
    const float inv_r = rsqrtf(tot_r / static_cast<float>(a.d) + a.eps);

    const int subs = a.d >> 5;
    const int nw = blockDim.x >> 5;
    for (int sub = warp; sub < subs; sub += nw) {
        const int idx = sub * 32 + lane;
        const float nw_val = a.next_w ? a.next_w[idx] : 1.0f;
        const float v = ro[idx] * inv_r * nw_val;
        xn[idx] = v;
        if (a.xq_out && a.xm_out) {
            kern::quantize_warp_q8(v, b * subs + sub, lane, a.xq_out, a.xm_out);
        }
    }
}

struct SigmoidRawRouterArgs {
    const float* logits;  // [nb, n_expert]
    const float* bias;    // [n_expert]
    int* out_ids;         // [nb, n_used]
    float* out_w;         // [nb, n_used]
    int* nan_rows;
    int n_expert;
    int n_used;
};

__device__ __forceinline__ kern::RouteCand load_raw_route_item(const float* row, const float* bias, int idx,
                                                               int n_expert, int& has_nan) {
    if (idx >= n_expert) return {-INFINITY, 1 << 30, 0.0f};
    const float r = row[idx];
    has_nan |= isnan(r) ? 1 : 0;
    const float rc = kern::nh_route_clean(r);
    const float sc = 1.0f / (1.0f + expf(-rc));
    const float key = kern::nh_route_key(rc, bias ? bias[idx] : 0.0f);
    return {key, idx, sc};
}

// Exact Gate::SigmoidRaw top-k router: selects by clean(logit) + bias (tie-break smaller index), outputs
// unrenormalized sigmoid(clean(logit)). Grid: (nb), blockDim = 256 (supports n_expert <= 512, n_used <= 32).
static __global__ void k_kolibri_router_sigmoid_raw(SigmoidRawRouterArgs a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = a.logits + static_cast<int64_t>(b) * a.n_expert;

    int has_nan = 0;
    kern::RouteCand c0 = load_raw_route_item(row, a.bias, tid, a.n_expert, has_nan);
    kern::RouteCand c1 = load_raw_route_item(row, a.bias, tid + 256, a.n_expert, has_nan);
    __shared__ float s_wv[8], s_ws[8];
    __shared__ int s_wi[8], s_nan;
    if (tid == 0) s_nan = 0;
    __syncthreads();
    if (__any_sync(0xFFFFFFFFu, has_nan) && lane == 0) atomicOr(&s_nan, 1);
    __syncthreads();
    if (tid == 0 && s_nan && a.nan_rows) atomicAdd(a.nan_rows, 1);

    int* ids = a.out_ids + static_cast<int64_t>(b) * a.n_used;
    float* ws = a.out_w + static_cast<int64_t>(b) * a.n_used;
    for (int k = 0; k < a.n_used; ++k) {
        const kern::RouteCand c = kern::nh_cand_better(c1, c0) ? c1 : c0;
        const kern::RouteCand best = kern::nh_block_best(c, warp, lane, s_wv, s_wi, s_ws);
        if (best.idx == c0.idx) c0.idx = 1 << 30;
        if (best.idx == c1.idx) c1.idx = 1 << 30;
        if (tid == 0) {
            ids[k] = best.idx;
            ws[k] = best.score;
        }
    }
}

struct MoeSumUngatedArgs {
    float* y_out;            // [nb, d]
    const float* exp_down;   // [n_work, d]
    const float* exp_w;      // [nb, n_used]
    const int* tok_map;      // nullptr (resident) or [nb, n_used] GPU work index (-1 = CPU miss)
    const int64_t* cpu_fix;  // nullptr (resident) or [nb, d] fixed-point sum from CPU experts
    const float* sh_down;    // [nb, d] ungated shared expert output
    int d;
    int n_used;
};

// Grid: ((d + 255) / 256, nb), blockDim = 256. Placement-invariant int64 fixed-point combine + ungated shared expert.
static __global__ void k_kolibri_moe_sum_ungated(MoeSumUngatedArgs a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (i >= a.d) return;
    const float* ew = a.exp_w + static_cast<int64_t>(b) * a.n_used;
    const int* tmap = a.tok_map ? (a.tok_map + static_cast<int64_t>(b) * a.n_used) : nullptr;
    const int64_t* cfix = a.cpu_fix ? (a.cpu_fix + static_cast<int64_t>(b) * a.d) : nullptr;
    int64_t acc = cfix ? cfix[i] : 0;
    for (int k = 0; k < a.n_used; ++k) {
        const int widx = tmap ? tmap[k] : (b * a.n_used + k);
        if (widx < 0) continue;
        acc += kern::det_to_fix(__fmul_rn(ew[k], a.exp_down[static_cast<int64_t>(widx) * a.d + i]));
    }
    a.y_out[static_cast<int64_t>(b) * a.d + i] = kern::det_from_fix(acc) + a.sh_down[static_cast<int64_t>(b) * a.d + i];
}

}  // namespace tona::cuda::kolibri
