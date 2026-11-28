// Elementwise, norm, conv1d, RoPE, KV-store, routing, and MoE combine CUDA kernels for qwen35moe.
// All dynamic per-pass inputs (tokens, pos) are read from device-side StepParams so CUDA Graphs need zero re-capture.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backend/cuda/kernels/dequant_elem.h"

namespace tona::cuda::kern {

struct StepParams {
    int32_t tokens[8];
    int32_t pos;
    int32_t nb;
};

__device__ __forceinline__ float op_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float op_silu(float x) { return x / (1.0f + expf(-x)); }

__global__ void k_embed(const uint8_t* __restrict__ table, uint32_t type, int64_t row_bytes, int d,
                        const StepParams* __restrict__ step, float* __restrict__ out) {
    const int b = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= step->nb || i >= d) return;
    const int32_t tok = step->tokens[b];
    const uint8_t* row = table + static_cast<int64_t>(tok) * row_bytes;
    out[static_cast<int64_t>(b) * d + i] = dequant_elem(type, row, i);
}

// General RMSNorm for any vector length d >= 1 (1 block of 256 threads per token).
__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int d,
                          float eps) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xb = x + static_cast<int64_t>(b) * d;
    float* yb = y + static_cast<int64_t>(b) * d;
    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        const float v = xb[i];
        ss += v * v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid / 32] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < blockDim.x / 32; ++k) tot += wsum[k];
        wsum[0] = rsqrtf(tot / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float inv = wsum[0];
    for (int i = tid; i < d; i += blockDim.x) yb[i] = xb[i] * inv * (w ? w[i] : 1.0f);
}

__global__ void k_add_residual(float* __restrict__ r, const float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] += y[i];
}

// Causal depthwise conv1d + SiLU over nb tokens sequentially per channel, updating conv_state [K-1, ch] in place.
// Executing b = 0..nb-1 per channel in registers is bit-identical to running nb separate passes of 1 token.
struct ConvSiluArgs {
    const float* qkv;
    const float* cw;
    float* conv_state;
    float* conv_out;
    int ch;
    int k_size;
    int nb;
};

__global__ void k_dn_conv_silu(ConvSiluArgs a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.ch) return;
    const int km1 = a.k_size - 1;
    float s[7];
    for (int k = 0; k < km1; ++k) s[k] = a.conv_state[static_cast<int64_t>(k) * a.ch + c];
    const float* wc = a.cw + static_cast<int64_t>(c) * a.k_size;
    for (int b = 0; b < a.nb; ++b) {
        const float cur = a.qkv[static_cast<int64_t>(b) * a.ch + c];
        float acc = 0.0f;
        for (int k = 0; k < km1; ++k) acc += wc[k] * s[k];
        acc += wc[km1] * cur;
        a.conv_out[static_cast<int64_t>(b) * a.ch + c] = op_silu(acc);
        for (int k = 0; k + 1 < km1; ++k) s[k] = s[k + 1];
        if (km1 > 0) s[km1 - 1] = cur;
    }
    for (int k = 0; k < km1; ++k) a.conv_state[static_cast<int64_t>(k) * a.ch + c] = s[k];
}

// Per-head L2 norm on Q and K slices of conv_out matching ref_blocks.cpp: rms_norm(p, S, eps/S) * (1/sqrt(S)).
// Grid: (2 * k_heads, nb), blockDim = 128.
struct DnL2Args {
    float* conv_out;
    float* q_out;
    float* k_out;
    float* v_out;
    int k_dim;
    int v_dim;
    int k_heads;
    int head_dim;
    float eps;
};

__global__ void k_dn_split_l2norm(DnL2Args a) {
    const int b = blockIdx.y;
    const int ch = 2 * a.k_dim + a.v_dim;
    const float* src = a.conv_out + static_cast<int64_t>(b) * ch;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    if (blk < 2 * a.k_heads) {
        const bool is_k = blk >= a.k_heads;
        const int kh = is_k ? (blk - a.k_heads) : blk;
        const float* in = src + (is_k ? a.k_dim : 0) + static_cast<int64_t>(kh) * a.head_dim;
        float* out = (is_k ? a.k_out : a.q_out) + (static_cast<int64_t>(b) * a.k_heads + kh) * a.head_dim;
        float ss = 0.0f;
        for (int i = tid; i < a.head_dim; i += blockDim.x) ss += in[i] * in[i];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        __shared__ float wsum[4];
        if ((tid & 31) == 0) wsum[tid / 32] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int k = 0; k < blockDim.x / 32; ++k) tot += wsum[k];
            const float r = rsqrtf(tot / static_cast<float>(a.head_dim) + a.eps / static_cast<float>(a.head_dim));
            wsum[0] = r * rsqrtf(static_cast<float>(a.head_dim));
        }
        __syncthreads();
        for (int i = tid; i < a.head_dim; i += blockDim.x) out[i] = in[i] * wsum[0];
        return;
    }
    const int v_blk = blk - 2 * a.k_heads;
    const int idx = v_blk * blockDim.x + tid;
    if (idx < a.v_dim) a.v_out[static_cast<int64_t>(b) * a.v_dim + idx] = src[2 * a.k_dim + idx];
}

struct AttnPrepArgs {
    const float* qfull;
    const float* k_in;
    const float* v_in;
    const float* q_norm;
    const float* k_norm;
    const double* inv_freq;  // [rope_dims / 2] (with YaRN multiplier baked in)
    const StepParams* step;
    float* q_out;
    float* gate_out;
    __half* kv_k;  // [max_ctx, n_kv, head_dim]
    __half* kv_v;  // [max_ctx, n_kv, head_dim]
    int n_head;
    int n_kv;
    int head_dim;
    int rope_dims;
    float mscale;
    float eps;
};

__device__ __forceinline__ void apply_head_norm_rope(const AttnPrepArgs& a, const float* in, const float* w, float* s_x,
                                                     int pos) {
    const int tid = threadIdx.x;
    const int hd = a.head_dim;
    float ss = 0.0f;
    for (int i = tid; i < hd; i += blockDim.x) ss += in[i] * in[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid / 32] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < blockDim.x / 32; ++k) tot += wsum[k];
        wsum[0] = rsqrtf(tot / static_cast<float>(hd) + a.eps);
    }
    __syncthreads();
    const float inv = wsum[0];
    for (int i = tid; i < hd; i += blockDim.x) s_x[i] = in[i] * inv * (w ? w[i] : 1.0f);
    __syncthreads();
    const int half = a.rope_dims / 2;
    for (int i = tid; i < half; i += blockDim.x) {
        const double ang = static_cast<double>(pos) * a.inv_freq[i];
        const double c = cos(ang) * static_cast<double>(a.mscale);
        const double s = sin(ang) * static_cast<double>(a.mscale);
        const double x0 = static_cast<double>(s_x[i]);
        const double x1 = static_cast<double>(s_x[i + half]);
        s_x[i] = static_cast<float>(x0 * c - x1 * s);
        s_x[i + half] = static_cast<float>(x0 * s + x1 * c);
    }
    __syncthreads();
}

// De-interleave [q_h, gate_h], RMSNorm + partial NeoX/YaRN RoPE on Q. Grid: (n_head, nb), blockDim = 256.
__global__ void k_attn_prep_q(AttnPrepArgs a) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int hd = a.head_dim;
    const float* qsrc = a.qfull + (static_cast<int64_t>(b) * a.n_head + h) * (2 * hd);
    float* gdst = a.gate_out + (static_cast<int64_t>(b) * a.n_head + h) * hd;
    for (int i = tid; i < hd; i += blockDim.x) gdst[i] = qsrc[hd + i];
    __shared__ float s_x[256];
    apply_head_norm_rope(a, qsrc, a.q_norm, s_x, a.step->pos + b);
    float* qdst = a.q_out + (static_cast<int64_t>(b) * a.n_head + h) * hd;
    for (int i = tid; i < hd; i += blockDim.x) qdst[i] = s_x[i];
}

// RMSNorm + partial NeoX/YaRN RoPE on K, then store K and V as F16 into KV cache at (step->pos + b).
// Grid: (n_kv, nb), blockDim = 256.
__global__ void k_attn_prep_kv(AttnPrepArgs a) {
    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int hd = a.head_dim;
    const int pos = a.step->pos + b;
    const float* ksrc = a.k_in + (static_cast<int64_t>(b) * a.n_kv + kvh) * hd;
    const float* vsrc = a.v_in + (static_cast<int64_t>(b) * a.n_kv + kvh) * hd;
    __shared__ float s_x[256];
    apply_head_norm_rope(a, ksrc, a.k_norm, s_x, pos);
    const int64_t dst_off = (static_cast<int64_t>(pos) * a.n_kv + kvh) * hd;
    for (int i = tid; i < hd; i += blockDim.x) {
        a.kv_k[dst_off + i] = __float2half(s_x[i]);
        a.kv_v[dst_off + i] = __float2half(vsrc[i]);
    }
}

__global__ void k_attn_gate(float* __restrict__ o, const float* __restrict__ gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] *= op_sigmoid(gate[i]);
}

__global__ void k_silu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ o, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = op_silu(g[i]) * u[i];
}

struct RouterArgs {
    const float* logits;
    int* exp_ids;
    float* exp_w;
    int* nan_rows;
    int n_expert;
    int n_used;
};

__device__ __forceinline__ void warp_argmax(float& v, int& idx) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ void block_argmax(float v, int idx, float* s_bv, int* s_bi, int& out_i, float& out_v) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    warp_argmax(v, idx);
    if (lane == 0) {
        s_bv[warp] = v;
        s_bi[warp] = idx;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = -2.0f;
        int bi = 1 << 30;
        for (int w = 0; w < 8; ++w) {
            if (s_bv[w] > bv || (s_bv[w] == bv && s_bi[w] < bi)) {
                bv = s_bv[w];
                bi = s_bi[w];
            }
        }
        out_i = bi;
        out_v = bv;
    }
}

__device__ __forceinline__ double router_clean_max(const RouterArgs& a, int b, float* s_p) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    const float* row = a.logits + static_cast<int64_t>(b) * a.n_expert;
    __shared__ float s_wmax[8];
    __shared__ int s_nan;
    if (tid == 0) s_nan = 0;
    __syncthreads();
    float lmax = -INFINITY;
    for (int e = tid; e < a.n_expert; e += 256) {
        float v = row[e];
        if (!isfinite(v)) {
            v = 0.0f;
            atomicOr(&s_nan, 1);
        }
        s_p[e] = v;
        if (v > lmax) lmax = v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    if (lane == 0) s_wmax[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
        float mx = -INFINITY;
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_wmax[w]);
        s_wmax[0] = mx;
        if (s_nan && a.nan_rows) atomicAdd(a.nan_rows, 1);
    }
    __syncthreads();
    return static_cast<double>(s_wmax[0]);
}

__device__ __forceinline__ void router_softmax(const RouterArgs& a, int b, float* s_p, double* s_ex) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    const double mx_d = router_clean_max(a, b, s_p);
    __shared__ double s_wsum[8];
    double lsum = 0.0;
    for (int e = tid; e < a.n_expert; e += 256) {
        const double ex = exp(static_cast<double>(s_p[e]) - mx_d);
        s_ex[e] = ex;
        lsum += ex;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
    if (lane == 0) s_wsum[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        s_wsum[0] = tot;
    }
    __syncthreads();
    const double sum = s_wsum[0];
    for (int e = tid; e < a.n_expert; e += 256) s_p[e] = static_cast<float>(s_ex[e] / sum);
    __syncthreads();
}

// 256-thread block per token: parallel NaN clean, double softmax, and exact top-k (tie-break smaller index).
__global__ void k_router_topk(RouterArgs a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_p[512];
    __shared__ double s_ex[512];
    __shared__ float s_bv[8];
    __shared__ int s_bi[8];
    router_softmax(a, b, s_p, s_ex);

    int* out_id = a.exp_ids + static_cast<int64_t>(b) * a.n_used;
    float* out_w = a.exp_w + static_cast<int64_t>(b) * a.n_used;
    double wsum = 0.0;
    for (int k = 0; k < a.n_used; ++k) {
        float bv = -2.0f;
        int bi = 1 << 30;
        for (int e = tid; e < a.n_expert; e += 256) {
            const float pv = s_p[e];
            if (pv > bv || (pv == bv && e < bi)) {
                bv = pv;
                bi = e;
            }
        }
        int best_i = 0;
        float best_v = 0.0f;
        block_argmax(bv, bi, s_bv, s_bi, best_i, best_v);
        if (tid == 0) {
            s_p[best_i] = -2.0f;
            out_id[k] = best_i;
            out_w[k] = best_v;
            wsum += static_cast<double>(best_v);
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int k = 0; k < a.n_used; ++k) out_w[k] = static_cast<float>(static_cast<double>(out_w[k]) / wsum);
    }
}

struct MoeCombineArgs {
    float* residual;
    const float* exp_down;     // [nb, n_used, d]
    const float* exp_w;        // [nb, n_used]
    const float* sh_down;      // [nb, d]
    const float* sh_gate_inp;  // [d]
    const float* x_norm;       // [nb, d]
    int d;
    int n_used;
};

// Grid: nb blocks of 256 threads: compute shared-expert sigmoid gate once per token, combine routed + shared into R.
__global__ void k_moe_combine(MoeCombineArgs a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xb = a.x_norm + static_cast<int64_t>(b) * a.d;
    double gd = 0.0;
    for (int i = tid; i < a.d; i += blockDim.x)
        gd += static_cast<double>(a.sh_gate_inp[i]) * static_cast<double>(xb[i]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) gd += __shfl_xor_sync(0xFFFFFFFFu, gd, off);
    __shared__ double wsum[8];
    if ((tid & 31) == 0) wsum[tid / 32] = gd;
    __syncthreads();
    __shared__ float s_gate;
    if (tid == 0) {
        double tot = 0.0;
        for (int k = 0; k < blockDim.x / 32; ++k) tot += wsum[k];
        s_gate = op_sigmoid(static_cast<float>(tot));
    }
    __syncthreads();
    const float gate = s_gate;
    float* rb = a.residual + static_cast<int64_t>(b) * a.d;
    const float* sh = a.sh_down + static_cast<int64_t>(b) * a.d;
    const float* ew = a.exp_w + static_cast<int64_t>(b) * a.n_used;
    const float* ed = a.exp_down + static_cast<int64_t>(b) * a.n_used * a.d;
    for (int i = tid; i < a.d; i += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < a.n_used; ++k) acc += ew[k] * ed[static_cast<int64_t>(k) * a.d + i];
        rb[i] += acc + sh[i] * gate;
    }
}

}  // namespace tona::cuda::kern
