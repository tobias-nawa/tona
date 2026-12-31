// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sigmoid+bias MoE router, squared-ReLU, latent fixed-point MoE combine, and plain GQA (HD=128 TC FA2 + decode)
// kernels. Architecture-agnostic pure math (no ArchId or model headers).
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

// Bit-exact 256-thread (8-warp, <=2 items/thread) sigmoid + bias top-k routing (n_expert <= 512, n_used <= 32).
// Body of one token's routing: a block of 256 threads, b is the token. Shared by the standalone kernel and the fused
// router kernel (nh_router_fused.h).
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

static __global__ void k_router_sigmoid_topk(SigmoidRouterArgs a) { nh_router_topk_token(a, blockIdx.x); }

// Fused ReLU^2 + Q8_1 quantization (bit-exact with k_relu_sq + k_quantize_x_q8). Grid: ((subs+3)/4, n_rows), blk=128.
static __global__ void k_relu_sq_q8(const float* __restrict__ in, float* __restrict__ act_out, int8_t* __restrict__ xq,
                                    Q8Meta* __restrict__ meta, int k, int n_rows) {
    const int subs = k >> 5;
    const int sub = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (sub >= subs || row >= n_rows) return;
    const int64_t base = static_cast<int64_t>(row) * k + sub * 32;
    const float x = in[base + lane];
    const float v = (x > 0.0f) ? (x * x) : 0.0f;
    if (act_out) act_out[base + lane] = v;
    q8_quant_warp_sub(v, lane, xq + base, meta + static_cast<int64_t>(row) * subs + sub);
}

static __global__ void k_add2_residual(float* __restrict__ dst, const float* __restrict__ a,
                                       const float* __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += a[i] + b[i];
}

static __global__ void k_relu_sq(const float* __restrict__ in, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = in[i];
    out[i] = (v > 0.0f) ? (v * v) : 0.0f;
}

static __global__ void k_relu_sq_to_f16(const float* __restrict__ in, __half* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = in[i];
    out[i] = __float2half_rn((v > 0.0f) ? (v * v) : 0.0f);
}

struct LatentCombineArgs {
    float* y_lat;            // [nb, lat] output
    const float* exp_down;   // [n_work, lat]
    const float* exp_w;      // [nb, n_used]
    const int* tok_map;      // optional [nb, n_used]: >=0 GPU work index, -1 CPU
    const int64_t* cpu_fix;  // optional [nb, lat]
    int lat;
    int n_used;
};

// Fixed-point int64_t combine of GPU + CPU experts in latent space (placement-invariant bit-identity). Grid: (nb), 256.
static __global__ void k_latent_moe_combine(LatentCombineArgs a) {
    const int b = blockIdx.x;
    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= a.lat) return;
    const float* wb = a.exp_w + static_cast<int64_t>(b) * a.n_used;
    const int* tmap = a.tok_map ? (a.tok_map + static_cast<int64_t>(b) * a.n_used) : nullptr;
    const int64_t* cfix = a.cpu_fix ? (a.cpu_fix + static_cast<int64_t>(b) * a.lat) : nullptr;
    int64_t acc = cfix ? cfix[i] : 0;
    for (int k = 0; k < a.n_used; ++k) {
        const int widx = tmap ? tmap[k] : (b * a.n_used + k);
        if (widx >= 0) acc += det_to_fix(wb[k] * a.exp_down[static_cast<int64_t>(widx) * a.lat + i]);
    }
    a.y_lat[static_cast<int64_t>(b) * a.lat + i] = det_from_fix(acc);
}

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

// Store plain F16 K/V rows (no RoPE, no QK-norm) into kv_k/kv_v at step->pos + b. Grid: (n_kv, nb), block = 128.
static __global__ void k_kv_store_plain(KvStorePlainArgs a) {
    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    const int pos = a.step->pos + b;
    const int64_t src_off = (static_cast<int64_t>(b) * a.n_kv + kvh) * a.hd;
    if (a.kv_row8 > 0) {  // int8 row: one thread per group of 32 values
        if (threadIdx.x < a.hd / tona::kv8::kGroup) {
            const KvRowOut out{reinterpret_cast<uint8_t*>(a.kv_k), reinterpret_cast<uint8_t*>(a.kv_k_cold), a.kv_hot,
                               a.kv_row8};
            kv8_store_head(out.row(pos), a.k_in + src_off, a.v_in + src_off, {a.n_kv, a.hd, kvh}, threadIdx.x);
        }
        return;
    }
    const int64_t cell_elems = static_cast<int64_t>(a.n_kv) * a.hd;
    __half* kdst = kv_cell_ptr(a.kv_k, a.kv_k_cold, a.kv_hot, pos, cell_elems) + kvh * a.hd;
    __half* vdst = kv_cell_ptr(a.kv_v, a.kv_v_cold, a.kv_hot, pos, cell_elems) + kvh * a.hd;
    for (int i = threadIdx.x; i < a.hd; i += blockDim.x) {
        kdst[i] = __float2half_rn(a.k_in[src_off + i]);
        vdst[i] = __float2half_rn(a.v_in[src_off + i]);
    }
}

__device__ __forceinline__ void gqa_accum_row_4(const __half2* kh, const __half2* vh, const float (&qr)[4],
                                                float& m_max, float& l_sum, float (&acc)[4]) {
    float dot = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float2 kf = __half22float2(kh[p]);
        dot = fmaf(qr[2 * p], kf.x, fmaf(qr[2 * p + 1], kf.y, dot));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    float p = 0.0f;
    if (dot > m_max) {
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - dot);
        l_sum = l_sum * alpha + 1.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] *= alpha;
        m_max = dot;
        p = 1.0f;
    } else {
        p = expf(dot - m_max);
        l_sum += p;
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const float2 vf = __half22float2(vh[q]);
        acc[2 * q] = fmaf(p, vf.x, acc[2 * q]);
        acc[2 * q + 1] = fmaf(p, vf.y, acc[2 * q + 1]);
    }
}

// Split-K FlashDecoding GQA for HD = 128, fixed split count. Grid: (splits, n_kv, nb), blk =
// (n_head/n_kv)*32.
template <int TileC>
static __global__ void k_gqa_split_128(AttnDecodeArgs a) {
    constexpr int HD = 128;
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int b = blockIdx.z;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * group + warp;
    const int ctx_b = a.step->pos + b + 1;
    const int per_split = (ctx_b + a.splits - 1) / a.splits;
    const int c0 = split * per_split;
    const int c1 = min(ctx_b, c0 + per_split);
    const int64_t slot = (static_cast<int64_t>(b) * a.n_head + qh) * a.splits + split;
    if (c0 >= c1) {
        if (lane == 0) {
            a.part_ml[slot * 2] = -INFINITY;
            a.part_ml[slot * 2 + 1] = 0.0f;
        }
        return;
    }
    const float qscale = rsqrtf(128.0f);
    float qr[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* qptr = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * HD + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = qptr[i] * qscale;

    __shared__ __half s_k[TileC][HD];
    __shared__ __half s_v[TileC][HD];
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int base = c0; base < c1; base += TileC) {
        const int cnt = min(TileC, c1 - base);
        stage_f16_tile<HD, TileC>(a, kvh, base, cnt, s_k, s_v);
        __syncthreads();
        for (int t = 0; t < cnt; ++t) {
            gqa_accum_row_4(reinterpret_cast<const __half2*>(&s_k[t][lane * 4]),
                            reinterpret_cast<const __half2*>(&s_v[t][lane * 4]), qr, m_max, l_sum, acc);
        }
        __syncthreads();
    }
    float* po = a.part_o + slot * HD + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) po[i] = acc[i];
    if (lane == 0) {
        a.part_ml[slot * 2] = m_max;
        a.part_ml[slot * 2 + 1] = l_sum;
    }
}

static __global__ void k_gqa_combine_128(AttnDecodeArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int i = threadIdx.x;
    if (i >= 128) return;
    const int64_t base = (static_cast<int64_t>(b) * a.n_head + qh) * a.splits;
    float gm = -INFINITY;
    for (int s = 0; s < a.splits; ++s) gm = fmaxf(gm, a.part_ml[(base + s) * 2]);
    float gl = 0.0f;
    float go = 0.0f;
    for (int s = 0; s < a.splits; ++s) {
        const float ms = a.part_ml[(base + s) * 2];
        const float ls = a.part_ml[(base + s) * 2 + 1];
        if (ls <= 0.0f) continue;
        const float w = expf(ms - gm);
        gl += ls * w;
        go = fmaf(a.part_o[(base + s) * 128 + i], w, go);
    }
    a.out[(static_cast<int64_t>(b) * a.n_head + qh) * 128 + i] = (gl > 0.0f) ? (go / gl) : 0.0f;
}

// General single-warp causal GQA fallback for arbitrary head_dim (mini-models). Grid: (n_head, nb), block = 32.
static __global__ void k_gqa_plain_gen(AttnDecodeArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int ctx_b = a.step->pos + b + 1;
    const float qscale = rsqrtf(static_cast<float>(a.head_dim));
    const float* qp = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * a.head_dim;
    float* op = a.out + (static_cast<int64_t>(b) * a.n_head + qh) * a.head_dim;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    const KvRef kv = kv_ref_of(a, a.n_kv, a.head_dim);
    for (int i = lane; i < a.head_dim; i += 32) op[i] = 0.0f;
    for (int t = 0; t < ctx_b; ++t) {
        float dot = 0.0f;
        for (int i = lane; i < a.head_dim; i += 32) dot = fmaf(qp[i] * qscale, kv.load1(false, t, kvh, i), dot);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float p = 0.0f;
        if (dot > m_max) {
            const float al = (m_max == -INFINITY) ? 0.0f : expf(m_max - dot);
            l_sum = l_sum * al + 1.0f;
            for (int i = lane; i < a.head_dim; i += 32) op[i] *= al;
            m_max = dot;
            p = 1.0f;
        } else {
            p = expf(dot - m_max);
            l_sum += p;
        }
        for (int i = lane; i < a.head_dim; i += 32) op[i] = fmaf(p, kv.load1(true, t, kvh, i), op[i]);
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int i = lane; i < a.head_dim; i += 32) op[i] *= inv;
}

}  // namespace tona::cuda::kern
