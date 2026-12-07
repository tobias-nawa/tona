// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Multi-stream hyper-connection (HC), per-layer embedding (PLE), and MTP input kernels.
// Architecture-agnostic pure math kernels (no ArchId or model headers).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/dequant_elem.h"
#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/moe_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/q4_qsa_ops.h"

namespace tona::cuda::kern {

__device__ __forceinline__ void q4_warp_q8(float v, int64_t sub_global, int lane, int8_t* xq, Q8Meta* meta) {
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

// Broadcast single-stream embeddings [nb, d] into n_hc residual streams [nb, n_hc, d].
static __global__ void k_bcast_hc(const float* __restrict__ emb, float* __restrict__ R, int d, int n_hc, int nb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= nb || i >= d) return;
    const float v = emb[static_cast<int64_t>(b) * d + i];
    float* rb = R + static_cast<int64_t>(b) * n_hc * d;
    for (int c = 0; c < n_hc; ++c) rb[static_cast<int64_t>(c) * d + i] = v;
}

// Per-stream RMSNorm on R[nb, n_hc, d] -> xn[nb, n_hc, d] (plus optional F16 output). Grid: (n_hc, nb), block = 256.
// Keeps R values in registers when d <= 2048 to avoid a second DRAM read of R; exact same reduction order.
static __global__ void k_hc_norm(const float* __restrict__ R, const float* __restrict__ w, float* __restrict__ xn,
                                 __half* __restrict__ xn16, int d, float eps) {
    const int c = blockIdx.x;
    const int b = blockIdx.y;
    const int n_hc = gridDim.x;
    const int tid = threadIdx.x;
    const int64_t off = (static_cast<int64_t>(b) * n_hc + c) * d;
    const float* xb = R + off;
    const float* wc = w ? (w + static_cast<int64_t>(c) * d) : nullptr;
    float* dst = xn + off;
    __half* dst16 = xn16 ? (xn16 + off) : nullptr;
    if (d <= 2048) {
        float xr[8];
        float ss = 0.0f;
        int n = 0;
        for (int i = tid; i < d; i += 256, ++n) {
            const float x = xb[i];
            xr[n] = x;
            ss += x * x;
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, s);
        __shared__ float ws[8];
        if ((tid & 31) == 0) ws[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int k = 0; k < 8; ++k) tot += ws[k];
            ws[0] = rsqrtf(tot / static_cast<float>(d) + eps);
        }
        __syncthreads();
        const float inv = ws[0];
        for (int k = 0, i = tid; i < d; i += 256, ++k) {
            const float v = xr[k] * inv * (wc ? wc[i] : 1.0f);
            dst[i] = v;
            if (dst16) dst16[i] = __float2half_rn(v);
        }
        return;
    }
    const float inv = q4_blk_rms_inv(xb, d, eps);
    for (int i = tid; i < d; i += blockDim.x) {
        const float v = xb[i] * inv * (wc ? wc[i] : 1.0f);
        dst[i] = v;
        if (dst16) dst16[i] = __float2half_rn(v);
    }
}

struct HcNormQ8Args {
    const float* R;
    const float* w;
    float* xn;
    int8_t* xq;
    Q8Meta* xmeta;
    int d;
    float eps;
};

// Fused per-stream RMSNorm + Q8_1 quantization directly from registers (d <= 2048, d % 32 == 0). Grid: (n_hc, nb),
// 256t. Thread tid = warp*32 + lane visits sub = warp + 8*k -> i = sub*32 + lane = tid + 256*k (bit-exact to k_hc_norm
// + Q8).
static __global__ void k_hc_norm_q8(HcNormQ8Args a) {
    const int c = blockIdx.x;
    const int b = blockIdx.y;
    const int n_hc = gridDim.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t row_idx = static_cast<int64_t>(b) * n_hc + c;
    const int64_t off = row_idx * a.d;
    const float* xb = a.R + off;
    const float* wc = a.w ? (a.w + static_cast<int64_t>(c) * a.d) : nullptr;
    float xr[8];
    float ss = 0.0f;
    int n = 0;
    for (int i = tid; i < a.d; i += 256, ++n) {
        const float x = xb[i];
        xr[n] = x;
        ss += x * x;
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, s);
    __shared__ float ws[8];
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += ws[k];
        ws[0] = rsqrtf(tot / static_cast<float>(a.d) + a.eps);
    }
    __syncthreads();
    const float inv = ws[0];
    const int subs = a.d >> 5;
    const int64_t sub_base = row_idx * subs;
    float* dst = a.xn + off;
    for (int k = 0, sub = warp; sub < subs; sub += 8, ++k) {
        const int i = sub * 32 + lane;
        const float v = xr[k] * inv * (wc ? wc[i] : 1.0f);
        dst[i] = v;
        q4_warp_q8(v, sub_base + sub, lane, a.xq, a.xmeta);
    }
}

static __global__ void k_hc_silu_div(float* __restrict__ lo, __half* __restrict__ lo16, int n, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = op_silu(lo[i] * inv_hc);
    lo[i] = v;
    if (lo16) lo16[i] = __float2half_rn(v);
}

// Fused SiLU(lo * inv_hc) + Q8_1 quantization (rank % 32 == 0). Grid: ceil(nb * (rank/32) / 4), block = 128.
static __global__ void k_hc_silu_div_q8(float* __restrict__ lo, int8_t* __restrict__ xq, Q8Meta* __restrict__ xmeta,
                                        int total_subs, float inv_hc) {
    const int sub_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (sub_global >= total_subs) return;
    const int lane = threadIdx.x & 31;
    const int idx = sub_global * 32 + lane;
    const float v = op_silu(lo[idx] * inv_hc);
    lo[idx] = v;
    q4_warp_q8(v, sub_global, lane, xq, xmeta);
}

// Mixed stream: mixed[b, i] = (sum_c xn[b, c, i] * sigmoid(gate[b, c, i])) / n_hc.
static __global__ void k_hc_mix_gate(const float* __restrict__ xn, const float* __restrict__ gate,
                                     float* __restrict__ mixed, __half* __restrict__ mixed16, int d, int n_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (i >= d) return;
    const int64_t base = static_cast<int64_t>(b) * n_hc * d + i;
    float acc = 0.0f;
    for (int c = 0; c < n_hc; ++c) {
        const int64_t o = base + static_cast<int64_t>(c) * d;
        acc += xn[o] * op_sigmoid(gate[o]);
    }
    const float v = acc / static_cast<float>(n_hc);
    mixed[static_cast<int64_t>(b) * d + i] = v;
    if (mixed16) mixed16[static_cast<int64_t>(b) * d + i] = __float2half_rn(v);
}

struct HcMixQ8Args {
    const float* xn;
    const float* gate;
    float* mixed;
    int8_t* xq;
    Q8Meta* xmeta;
    int d;
    int n_hc;
};

// Fused 4-stream HC mix + Q8_1 quantization directly from registers (d % 32 == 0). Grid: (d/256, nb), block = 256.
static __global__ void k_hc_mix_gate_q8(HcMixQ8Args a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (i >= a.d) return;
    const int64_t base = static_cast<int64_t>(b) * a.n_hc * a.d + i;
    float acc = 0.0f;
    for (int c = 0; c < a.n_hc; ++c) {
        const int64_t o = base + static_cast<int64_t>(c) * a.d;
        acc += a.xn[o] * op_sigmoid(a.gate[o]);
    }
    const float v = acc / static_cast<float>(a.n_hc);
    a.mixed[static_cast<int64_t>(b) * a.d + i] = v;
    const int sub = i >> 5;
    const int lane = threadIdx.x & 31;
    q4_warp_q8(v, static_cast<int64_t>(b) * (a.d >> 5) + sub, lane, a.xq, a.xmeta);
}

// Write-back combine: R[b, c, i] += y[b, i] * (2 * sigmoid(inject[b, c] / n_hc)).
static __global__ void k_hc_combine(float* __restrict__ R, const float* __restrict__ y,
                                    const float* __restrict__ inject, int d, int n_hc, int nb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= nb || i >= d) return;
    const float yv = y[static_cast<int64_t>(b) * d + i];
    const float inv_hc = 1.0f / static_cast<float>(n_hc);
    const float* inj = inject + static_cast<int64_t>(b) * n_hc;
    float* rb = R + static_cast<int64_t>(b) * n_hc * d;
    for (int c = 0; c < n_hc; ++c) {
        const float s = 2.0f * op_sigmoid(inj[c] * inv_hc);
        rb[static_cast<int64_t>(c) * d + i] += yv * s;
    }
}

// Vectorized float4 write-back combine (d % 4 == 0). Grid: (ceil(d/4 / 256), nb), block = 256.
static __global__ void k_hc_combine_v4(float* __restrict__ R, const float* __restrict__ y,
                                       const float* __restrict__ inject, int d, int n_hc, int nb) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    const int d4 = d >> 2;
    if (b >= nb || v >= d4) return;
    const float4 yv = reinterpret_cast<const float4*>(y + static_cast<int64_t>(b) * d)[v];
    const float inv_hc = 1.0f / static_cast<float>(n_hc);
    const float* inj = inject + static_cast<int64_t>(b) * n_hc;
    float* rb = R + static_cast<int64_t>(b) * n_hc * d;
    for (int c = 0; c < n_hc; ++c) {
        const float s = 2.0f * op_sigmoid(inj[c] * inv_hc);
        float4* dst = reinterpret_cast<float4*>(rb + static_cast<int64_t>(c) * d) + v;
        float4 rv = *dst;
        rv.x += yv.x * s;
        rv.y += yv.y * s;
        rv.z += yv.z * s;
        rv.w += yv.w * s;
        *dst = rv;
    }
}

struct HcCombineArgs {
    float* R;
    const float* y;
    const float* inject;
    int d;
    int n_hc;
    int nb;
};

inline void launch_hc_combine(const HcCombineArgs& a, cudaStream_t st) {
    if ((a.d & 3) == 0) {
        k_hc_combine_v4<<<dim3(((a.d >> 2) + 255) / 256, a.nb), 256, 0, st>>>(a.R, a.y, a.inject, a.d, a.n_hc, a.nb);
    } else {
        k_hc_combine<<<dim3((a.d + 255) / 256, a.nb), 256, 0, st>>>(a.R, a.y, a.inject, a.d, a.n_hc, a.nb);
    }
}

struct MoeHcCombineArgs {
    MoeCombineArgs mc;
    float* R;
    const float* inject;
    int n_hc;
};

// Fused MoE fixed-point combine + 4-stream HC write-back (bit-exact to k_moe_combine + k_hc_combine).
static __global__ void k_moe_hc_combine(MoeHcCombineArgs h) {
    const MoeCombineArgs& a = h.mc;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xb = a.x_norm + static_cast<int64_t>(b) * a.d;
    float gd = 0.0f;
    for (int i = tid; i < a.d; i += blockDim.x) gd = fmaf(a.sh_gate_inp[i], xb[i], gd);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) gd += __shfl_xor_sync(0xFFFFFFFFu, gd, off);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid / 32] = gd;
    __syncthreads();
    __shared__ float s_gate;
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < blockDim.x / 32; ++k) tot += wsum[k];
        s_gate = 1.0f / (1.0f + expf(-tot));
    }
    __syncthreads();
    const float gate = s_gate;
    const float* sh = a.sh_down + static_cast<int64_t>(b) * a.d;
    const float* ew = a.exp_w + static_cast<int64_t>(b) * a.n_used;
    const int* tmap = a.tok_map ? (a.tok_map + static_cast<int64_t>(b) * a.n_used) : nullptr;
    const int64_t* cfix = a.cpu_fix ? (a.cpu_fix + static_cast<int64_t>(b) * a.d) : nullptr;
    const float inv_hc = 1.0f / static_cast<float>(h.n_hc);
    const float* inj = h.inject + static_cast<int64_t>(b) * h.n_hc;
    float* rb = h.R + static_cast<int64_t>(b) * h.n_hc * a.d;
    const int i0 = blockIdx.y * blockDim.x + tid;
    const int stride = gridDim.y * blockDim.x;
    for (int i = i0; i < a.d; i += stride) {
        int64_t acc_fix = cfix ? cfix[i] : 0;
        for (int k = 0; k < a.n_used; ++k) {
            const int widx = tmap ? tmap[k] : (b * a.n_used + k);
            if (widx < 0) continue;
            acc_fix += det_to_fix(__fmul_rn(ew[k], a.exp_down[static_cast<int64_t>(widx) * a.d + i]));
        }
        const float out = det_from_fix(acc_fix) + sh[i] * gate;
        for (int c = 0; c < h.n_hc; ++c) {
            rb[static_cast<int64_t>(c) * a.d + i] += out * (2.0f * op_sigmoid(inj[c] * inv_hc));
        }
    }
}

struct PleGateArgs {
    const float* R;
    const float* key;
    const float* val;
    const float* w_key;
    const float* w_qry;
    const float* w_conv;
    float* gated;
    float* normed;
    int d;
    int n_hc;
    float eps;
};

// Per-stream PLE gating + RMSNorm before dilated conv. Grid: (n_hc, nb), block = 256.
static __global__ void k_ple_gate_norm(PleGateArgs a) {
    const int c = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t off = (static_cast<int64_t>(b) * a.n_hc + c) * a.d;
    const float* kb = a.key + off;
    const float* qb = a.R + off;
    const float* wk = a.w_key + static_cast<int64_t>(c) * a.d;
    const float* wq = a.w_qry + static_cast<int64_t>(c) * a.d;
    const float* wc = a.w_conv + static_cast<int64_t>(c) * a.d;
    const float inv_k = q4_blk_rms_inv(kb, a.d, a.eps);
    const float inv_q = q4_blk_rms_inv(qb, a.d, a.eps);

    double dot = 0.0;
    for (int i = tid; i < a.d; i += blockDim.x) {
        dot += static_cast<double>(kb[i] * inv_k * wk[i]) * static_cast<double>(qb[i] * inv_q * wq[i]);
    }
#pragma unroll
    for (int off_s = 16; off_s > 0; off_s >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off_s);
    __shared__ double wd[8];
    if ((tid & 31) == 0) wd[tid / 32] = dot;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int k = 0; k < 8; ++k) tot += wd[k];
        const float s = static_cast<float>(tot) * rsqrtf(static_cast<float>(a.d));
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        wd[0] = static_cast<double>(op_sigmoid(sgn * mag));
    }
    __syncthreads();
    const float g = static_cast<float>(wd[0]);
    const float* vb = a.val + static_cast<int64_t>(b) * a.d;
    float* gd = a.gated + off;
    for (int i = tid; i < a.d; i += blockDim.x) gd[i] = vb[i] * g;
    __syncthreads();
    const float inv_c = q4_blk_rms_inv(gd, a.d, a.eps);
    float* nd = a.normed + off;
    for (int i = tid; i < a.d; i += blockDim.x) nd[i] = gd[i] * inv_c * wc[i];
}

struct PleConvArgs {
    float* R;
    const float* gated;
    const float* normed;
    const float* cw;
    float* hist;  // [(K-1)*dil, hc_dim], oldest first
    int hc_dim;
    int k_size;
    int dil;
    int nb;
};

// Causal dilated depthwise conv1d over nb tokens per channel (bit-identical across nb = 1..8 and prefill).
static __global__ void k_ple_conv_silu(PleConvArgs a) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= a.hc_dim) return;
    const int hlen = (a.k_size - 1) * a.dil;
    float ring[16];
    for (int i = 0; i < hlen; ++i) ring[i] = a.hist[static_cast<int64_t>(i) * a.hc_dim + ch];
    const float* wc = a.cw + static_cast<int64_t>(ch) * a.k_size;
    for (int b = 0; b < a.nb; ++b) {
        const int64_t idx = static_cast<int64_t>(b) * a.hc_dim + ch;
        const float cur = a.normed[idx];
        float acc = 0.0f;
        for (int k = 0; k < a.k_size; ++k) {
            const int back = (a.k_size - 1 - k) * a.dil;
            const float x = (back == 0) ? cur : ring[hlen - back];
            acc += wc[k] * x;
        }
        a.R[idx] += a.gated[idx] + op_silu(acc);
        for (int i = 0; i + 1 < hlen; ++i) ring[i] = ring[i + 1];
        if (hlen > 0) ring[hlen - 1] = cur;
    }
    for (int i = 0; i < hlen; ++i) a.hist[static_cast<int64_t>(i) * a.hc_dim + ch] = ring[i];
}

// Fast recurrent rollback helper: shift PLE history ring by nb tokens without touching R.
static __global__ void k_ple_hist_only(const float* __restrict__ normed, float* __restrict__ hist, int hc_dim,
                                       int k_size, int dil, int nb) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;
    const int hlen = (k_size - 1) * dil;
    if (hlen <= 0) return;
    float ring[16];
    for (int i = 0; i < hlen; ++i) ring[i] = hist[static_cast<int64_t>(i) * hc_dim + ch];
    for (int b = 0; b < nb; ++b) {
        const float cur = normed[static_cast<int64_t>(b) * hc_dim + ch];
        for (int i = 0; i + 1 < hlen; ++i) ring[i] = ring[i + 1];
        ring[hlen - 1] = cur;
    }
    for (int i = 0; i < hlen; ++i) hist[static_cast<int64_t>(i) * hc_dim + ch] = ring[i];
}

struct Q4MtpInArgs {
    const uint8_t* emb_table;
    uint32_t emb_type;
    int64_t emb_row_bytes;
    const float* enorm;      // [d]
    const float* hnorm;      // [n_hc * d]
    const float* h_in;       // [nb, n_hc, d]
    const uint8_t* h_valid;  // [nb]
    const int32_t* toks;     // [nb]
    float* mx_out;           // [nb, n_hc, 2*d]
    __half* mx_f16;          // optional [nb, n_hc, 2*d]
    int d;
    int n_hc;
    int nb;
    float eps;
};

__device__ __forceinline__ void q4_norm_store(const float* src, const float* w, float* dst, __half* dst16, int d,
                                              float eps) {
    const float inv = q4_blk_rms_inv(src, d, eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = src[i] * inv * (w ? w[i] : 1.0f);
        dst[i] = v;
        if (dst16) dst16[i] = __float2half_rn(v);
    }
}

// Multi-stream MTP input: mx[b, c] = [enorm(embed(tok_b)) | hnorm(h[b, c])]. Grid: (n_hc, nb), block = 256.
static __global__ void k_q4_mtp_in(Q4MtpInArgs a) {
    const int c = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    if (b >= a.nb || c >= a.n_hc) return;
    __shared__ float s_emb[4096];
    const uint8_t* row = a.emb_table + static_cast<int64_t>(a.toks[b]) * a.emb_row_bytes;
    for (int i = tid; i < a.d; i += blockDim.x) s_emb[i] = dequant_elem(a.emb_type, row, i);
    __syncthreads();
    const int64_t dst_off = (static_cast<int64_t>(b) * a.n_hc + c) * (2 * a.d);
    float* dst = a.mx_out + dst_off;
    __half* dst16 = a.mx_f16 ? (a.mx_f16 + dst_off) : nullptr;
    q4_norm_store(s_emb, a.enorm, dst, dst16, a.d, a.eps);
    if (!a.h_valid || !a.h_valid[b]) {
        for (int i = tid; i < a.d; i += blockDim.x) {
            dst[a.d + i] = 0.0f;
            if (dst16) dst16[a.d + i] = __float2half_rn(0.0f);
        }
        return;
    }
    const float* hc = a.h_in + (static_cast<int64_t>(b) * a.n_hc + c) * a.d;
    const float* hn = a.hnorm ? (a.hnorm + static_cast<int64_t>(c) * a.d) : nullptr;
    q4_norm_store(hc, hn, dst + a.d, dst16 ? (dst16 + a.d) : nullptr, a.d, a.eps);
}

}  // namespace tona::cuda::kern
