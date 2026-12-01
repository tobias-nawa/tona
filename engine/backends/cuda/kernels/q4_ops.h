// Multi-stream hyper-connection (HC), per-layer embedding (PLE), and MTP input kernels.
// Architecture-agnostic pure math kernels (no ArchId or model headers).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/dequant_elem.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/q4_qsa_ops.h"

namespace tona::cuda::kern {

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
static __global__ void k_hc_norm(const float* __restrict__ R, const float* __restrict__ w, float* __restrict__ xn,
                                 __half* __restrict__ xn16, int d, float eps) {
    const int c = blockIdx.x;
    const int b = blockIdx.y;
    const int n_hc = gridDim.x;
    const int64_t off = (static_cast<int64_t>(b) * n_hc + c) * d;
    const float* xb = R + off;
    const float* wc = w ? (w + static_cast<int64_t>(c) * d) : nullptr;
    const float inv = q4_blk_rms_inv(xb, d, eps);
    float* dst = xn + off;
    __half* dst16 = xn16 ? (xn16 + off) : nullptr;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = xb[i] * inv * (wc ? wc[i] : 1.0f);
        dst[i] = v;
        if (dst16) dst16[i] = __float2half_rn(v);
    }
}

static __global__ void k_hc_silu_div(float* __restrict__ lo, __half* __restrict__ lo16, int n, float inv_hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = op_silu(lo[i] * inv_hc);
    lo[i] = v;
    if (lo16) lo16[i] = __float2half_rn(v);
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
