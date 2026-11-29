// Mamba-2 SSM kernels: causal conv1d+bias+SiLU, coalesced decode scan, register-resident prefill scan,
// and fused SiLU-gated group RMSNorm. Architecture-agnostic pure math (no ArchId or model headers).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backend/cuda/kernels/ops.h"

namespace tona::cuda::kern {

struct MambaConvArgs {
    const float* zxbcdt;  // [nb, in_proj_dim], xbc starts at offset inner
    const float* cw;      // [conv_dim, k_size]
    const float* cb;      // [conv_dim]
    float* state;         // [k_size - 1, conv_dim]
    float* out;           // [nb, conv_dim]
    int inner;
    int conv_dim;
    int in_proj_dim;
    int k_size;
    int nb;
    float in_scale;
};

// Causal depthwise conv1d + bias + SiLU over nb tokens (bit-identical across decode nb=1..8 and prefill).
static __global__ void k_mamba_conv_silu(MambaConvArgs a) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= a.conv_dim) return;
    const int km1 = a.k_size - 1;
    float hist[8];
    for (int i = 0; i < km1; ++i) hist[i] = a.state[static_cast<int64_t>(i) * a.conv_dim + ch];
    const float* wc = a.cw + static_cast<int64_t>(ch) * a.k_size;
    const float bias = a.cb[ch];
    for (int b = 0; b < a.nb; ++b) {
        const float cur = a.zxbcdt[static_cast<int64_t>(b) * a.in_proj_dim + a.inner + ch] * a.in_scale;
        float acc = 0.0f;
        for (int k = 0; k < km1; ++k) acc += wc[k] * hist[k];
        acc += wc[km1] * cur;
        a.out[static_cast<int64_t>(b) * a.conv_dim + ch] = op_silu(acc + bias);
        for (int i = 0; i + 1 < km1; ++i) hist[i] = hist[i + 1];
        if (km1 > 0) hist[km1 - 1] = cur;
    }
    for (int i = 0; i < km1; ++i) a.state[static_cast<int64_t>(i) * a.conv_dim + ch] = hist[i];
}

struct MambaScanArgs {
    const float* conv;     // [nb, conv_dim]: [x (inner) | B (G*N) | C (G*N)]
    const float* dt_in;    // [nb, dt_stride] + dt_off = raw_dt[b, h]
    const float* dt_bias;  // [heads]
    const float* a_vec;    // [heads]
    const float* d_skip;   // [heads]
    float* state;          // [inner, state_size]
    float* y_out;          // [nb, inner] (optional: nullptr during rollback)
    int inner;
    int heads;
    int head_dim;
    int state_size;
    int groups;
    int conv_dim;
    int dt_stride;
    int dt_off;
    int nb;
    float in_scale;
};

__device__ __forceinline__ float mamba_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

__device__ __forceinline__ double blk_reduce_d(double v, double* sm) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    const int tid = threadIdx.x;
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    __syncthreads();
    double tot = 0.0;
    if (tid == 0) {
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) tot += sm[w];
    }
    __syncthreads();
    return tot;
}

// Coalesced Mamba-2 decode scan for state_size == 128, nb <= 8. Grid: (heads, 4), block = 128 (16 head_dim rows/blk).
static __global__ void k_mamba_scan_decode_128(MambaScanArgs a) {
    const int h = blockIdx.x;
    const int slice = blockIdx.y;
    const int n = threadIdx.x;
    if (h >= a.heads) return;
    const int per_blk = (a.head_dim + gridDim.y - 1) / gridDim.y;
    const int i0 = slice * per_blk;
    const int i1 = min(a.head_dim, i0 + per_blk);
    const int g = h / (a.heads / a.groups);
    const float a_val = a.a_vec[h];
    const float d_val = a.d_skip[h];
    const float dtb = a.dt_bias[h];

    float dt[8];
    float dec[8];
    float br[8];
    float cr[8];
    const int b_off = a.inner + g * a.state_size + n;
    const int c_off = a.inner + (a.groups + g) * a.state_size + n;
    for (int b = 0; b < a.nb; ++b) {
        const float raw_dt = a.dt_in[static_cast<int64_t>(b) * a.dt_stride + a.dt_off + h] * a.in_scale + dtb;
        dt[b] = mamba_softplus(raw_dt);
        dec[b] = expf(dt[b] * a_val);
        const float* cb = a.conv + static_cast<int64_t>(b) * a.conv_dim;
        br[b] = cb[b_off];
        cr[b] = cb[c_off];
    }

    __shared__ double sm[4];
    for (int i = i0; i < i1; ++i) {
        const int at = h * a.head_dim + i;
        float* srow = a.state + static_cast<int64_t>(at) * 128;
        float sv = srow[n];
        for (int b = 0; b < a.nb; ++b) {
            const float xv = a.conv[static_cast<int64_t>(b) * a.conv_dim + at];
            sv = sv * dec[b] + br[b] * (xv * dt[b]);
            if (a.y_out) {
                const double acc = blk_reduce_d(static_cast<double>(sv) * static_cast<double>(cr[b]), sm);
                if (n == 0) a.y_out[static_cast<int64_t>(b) * a.inner + at] = static_cast<float>(acc) + xv * d_val;
            }
        }
        srow[n] = sv;
    }
}

// Register-resident exact sequential Mamba-2 prefill scan (state_size == 128, up to 8 rows/blk). Grid: (heads, 8),
// block = 128. Keeps all 8 state rows in registers across the entire chunk (zero intermediate VRAM state traffic).
static __global__ void k_mamba_scan_prefill_128(MambaScanArgs a) {
    const int h = blockIdx.x;
    const int slice = blockIdx.y;
    const int n = threadIdx.x;
    if (h >= a.heads) return;
    const int per_blk = (a.head_dim + gridDim.y - 1) / gridDim.y;
    const int i0 = slice * per_blk;
    const int i1 = min(a.head_dim, i0 + per_blk);
    const int cnt = i1 - i0;
    const int g = h / (a.heads / a.groups);
    const float a_val = a.a_vec[h];
    const float d_val = a.d_skip[h];
    const float dtb = a.dt_bias[h];
    const int b_off = a.inner + g * 128 + n;
    const int c_off = a.inner + (a.groups + g) * 128 + n;

    float sv[8];
    for (int r = 0; r < cnt; ++r) sv[r] = a.state[static_cast<int64_t>(h * a.head_dim + i0 + r) * 128 + n];

    __shared__ double sm[4];
    for (int t = 0; t < a.nb; ++t) {
        const float raw_dt = a.dt_in[static_cast<int64_t>(t) * a.dt_stride + a.dt_off + h] * a.in_scale + dtb;
        const float dt = mamba_softplus(raw_dt);
        const float dec = expf(dt * a_val);
        const float* cb = a.conv + static_cast<int64_t>(t) * a.conv_dim;
        const float bv = cb[b_off];
        const float cv = cb[c_off];
        for (int r = 0; r < cnt; ++r) {
            const int at = h * a.head_dim + i0 + r;
            const float xv = cb[at];
            sv[r] = sv[r] * dec + bv * (xv * dt);
            const double acc = blk_reduce_d(static_cast<double>(sv[r]) * static_cast<double>(cv), sm);
            if (n == 0) a.y_out[static_cast<int64_t>(t) * a.inner + at] = static_cast<float>(acc) + xv * d_val;
        }
    }
    for (int r = 0; r < cnt; ++r) a.state[static_cast<int64_t>(h * a.head_dim + i0 + r) * 128 + n] = sv[r];
}

// General fallback Mamba-2 scan for arbitrary state_size (e.g. mini-models with state_size < 128). Grid: (heads),
// blk=32.
static __global__ void k_mamba_scan_gen(MambaScanArgs a) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    if (h >= a.heads) return;
    const int g = h / (a.heads / a.groups);
    const float a_val = a.a_vec[h];
    const float d_val = a.d_skip[h];
    const float dtb = a.dt_bias[h];
    for (int t = 0; t < a.nb; ++t) {
        const float raw_dt = a.dt_in[static_cast<int64_t>(t) * a.dt_stride + a.dt_off + h] * a.in_scale + dtb;
        const float dt = mamba_softplus(raw_dt);
        const float dec = expf(dt * a_val);
        const float* cb = a.conv + static_cast<int64_t>(t) * a.conv_dim;
        const float* B = cb + a.inner + g * a.state_size;
        const float* C = cb + a.inner + (a.groups + g) * a.state_size;
        for (int i = 0; i < a.head_dim; ++i) {
            const int at = h * a.head_dim + i;
            const float xv = cb[at];
            const float x_dt = xv * dt;
            float* srow = a.state + static_cast<int64_t>(at) * a.state_size;
            double acc = 0.0;
            for (int n = lane; n < a.state_size; n += 32) {
                const float sv = srow[n] * dec + B[n] * x_dt;
                srow[n] = sv;
                acc += static_cast<double>(sv) * static_cast<double>(C[n]);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0 && a.y_out)
                a.y_out[static_cast<int64_t>(t) * a.inner + at] = static_cast<float>(acc) + xv * d_val;
        }
    }
}

inline void launch_mamba_scan(const MambaScanArgs& a, bool prefill, cudaStream_t st) {
    if (a.state_size == 128 && a.head_dim <= 64) {
        if (prefill) {
            const int slices = (a.head_dim + 7) / 8;
            k_mamba_scan_prefill_128<<<dim3(a.heads, slices), 128, 0, st>>>(a);
        } else {
            const int slices = (a.head_dim + 15) / 16;
            k_mamba_scan_decode_128<<<dim3(a.heads, slices), 128, 0, st>>>(a);
        }
    } else {
        k_mamba_scan_gen<<<a.heads, 32, 0, st>>>(a);
    }
}

struct MambaGateNormArgs {
    float* y;             // [nb, inner] in-place
    const float* zxbcdt;  // [nb, in_proj_dim], z is [0..inner)
    const float* norm_w;  // [inner]
    __half* y_f16;        // optional [nb, inner] F16 output for prefill
    int inner;
    int groups;
    int in_proj_dim;
    float eps;
    float in_scale;
};

// Fused y *= silu(z * in_scale) + per-group RMSNorm. Grid: (groups, nb), block = 256.
static __global__ void k_mamba_gate_gnorm(MambaGateNormArgs a) {
    const int g = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int gsz = a.inner / a.groups;
    const int off = g * gsz;
    float* yg = a.y + static_cast<int64_t>(b) * a.inner + off;
    const float* zg = a.zxbcdt + static_cast<int64_t>(b) * a.in_proj_dim + off;
    const float* wg = a.norm_w + off;
    float ss = 0.0f;
    for (int i = tid; i < gsz; i += blockDim.x) {
        const float v = yg[i] * op_silu(zg[i] * a.in_scale);
        yg[i] = v;
        ss += v * v;
    }
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, sh);
    __shared__ float ws[8];
    if ((tid & 31) == 0) ws[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += ws[k];
        ws[0] = rsqrtf(tot / static_cast<float>(gsz) + a.eps);
    }
    __syncthreads();
    const float inv = ws[0];
    __half* y16 = a.y_f16 ? (a.y_f16 + static_cast<int64_t>(b) * a.inner + off) : nullptr;
    for (int i = tid; i < gsz; i += blockDim.x) {
        const float v = yg[i] * inv * wg[i];
        yg[i] = v;
        if (y16) y16[i] = __float2half_rn(v);
    }
}

static __global__ void k_add_scaled(float* __restrict__ dst, const float* __restrict__ src, float scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i] * scale;
}

}  // namespace tona::cuda::kern
