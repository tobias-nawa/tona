#include <cmath>

#include "backends/hip/models/ministral3/kernels.h"

namespace tona::gpu::ministral3 {

namespace {

__device__ __forceinline__ float wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ void wave_quantize_32(float v, int64_t idx, int lane, int8_t* q, Q8Meta* meta) {
    const float d = wave_max(fabsf(v)) / 127.0f;
    const int qi = d > 0.0f ? (int)rintf(v / d) : 0;
    int s = qi;
    for (int off = 8; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
    q[idx] = (int8_t)qi;
    if (lane == 0) meta[idx / 32].d = d, meta[idx / 32].s0 = (int16_t)s;
    if (lane == 16) meta[idx / 32].s1 = (int16_t)s;
}

__global__ void k_m3_rmsnorm(const float* x, const float* w, float* y, _Float16* y16, int d, float eps) {
    __shared__ float smem[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* xr = x + (int64_t)row * d;
    float* yr = y + (int64_t)row * d;
    _Float16* yr16 = y16 ? y16 + (int64_t)row * d : nullptr;
    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) ss += xr[i] * xr[i];
    ss = wave_sum(ss);
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < (int)(blockDim.x / 32); ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float)d + eps);
    }
    __syncthreads();
    const float sc = smem[0];
    for (int i = tid; i < d; i += blockDim.x) {
        const float val = xr[i] * sc * w[i];
        yr[i] = val;
        if (yr16) yr16[i] = (_Float16)val;
    }
}

// Single-token fused (optional residual add) + RMSNorm + Q8 quantization: 1 launch instead of 3, wave-aligned blocks
// of 32 so quantization uses warp shuffles with zero extra LDS.
__global__ void k_m3_rmsnorm_q8(FuseNormQ8Args a) {
    __shared__ float smem[8];
    const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5, nw = blockDim.x >> 5;
    const int nblk = a.d >> 5;
    float ss = 0.0f;
    if (a.add_y) {
        for (int blk = wv; blk < nblk; blk += nw) {
            const int i = (blk << 5) + lane;
            const float xv = a.x[i] + a.add_y[i];
            a.x[i] = xv;
            ss += xv * xv;
        }
    } else {
        for (int blk = wv; blk < nblk; blk += nw) {
            const float xv = a.x[(blk << 5) + lane];
            ss += xv * xv;
        }
    }
    ss = wave_sum(ss);
    if (lane == 0) smem[wv] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < nw; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float)a.d + a.eps);
    }
    __syncthreads();
    const float sc = smem[0];
    for (int blk = wv; blk < nblk; blk += nw) {
        const int i = (blk << 5) + lane;
        const float val = a.x[i] * sc * a.w[i];
        if (a.y) a.y[i] = val;
        wave_quantize_32(val, i, lane, a.xq, a.xm);
    }
}

__global__ void k_m3_rope_kv(RopeKvArgs a) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;  // 0 .. hd/2 - 1
    const int64_t pos = (a.pos_dev ? *a.pos_dev : a.pos0) + t;
    const int half = a.n_rot / 2;
    const bool is_q = h < a.nh;
    float q_scale = 1.0f;
    if (is_q && a.temp_scale > 0.0f && a.orig_ctx > 0 && pos >= a.orig_ctx) {
        const double blk = floor((double)pos / (double)a.orig_ctx);
        q_scale = (float)(1.0 + (double)a.temp_scale * log(1.0 + blk));
    }
    if (is_q) {
        float* qp = a.q + ((int64_t)t * a.nh + h) * a.hd;
        if (i < half) {
            const double ang = (double)pos * a.inv_freq[i];
            const float c = (float)cos(ang) * q_scale, s = (float)sin(ang) * q_scale;
            const float x0 = qp[2 * i], x1 = qp[2 * i + 1];
            qp[2 * i] = x0 * c - x1 * s, qp[2 * i + 1] = x0 * s + x1 * c;
        } else if (2 * i + 1 < a.hd) {
            qp[2 * i] *= q_scale, qp[2 * i + 1] *= q_scale;
        }
        return;
    }
    const int kh = h - a.nh;
    float* kp = a.k + ((int64_t)t * a.nkv + kh) * a.hd;
    const float* vp = a.v + ((int64_t)t * a.nkv + kh) * a.hd;
    _Float16* kdst = a.kc + (pos * a.nkv + kh) * a.hd;
    _Float16* vdst = a.vc + (pos * a.nkv + kh) * a.hd;
    if (i < half) {
        const double ang = (double)pos * a.inv_freq[i];
        const float c = (float)cos(ang), s = (float)sin(ang);
        const float x0 = kp[2 * i], x1 = kp[2 * i + 1];
        kdst[2 * i] = (_Float16)(x0 * c - x1 * s);
        kdst[2 * i + 1] = (_Float16)(x0 * s + x1 * c);
    } else if (2 * i + 1 < a.hd) {
        kdst[2 * i] = (_Float16)kp[2 * i], kdst[2 * i + 1] = (_Float16)kp[2 * i + 1];
    }
    if (2 * i + 1 < a.hd) vdst[2 * i] = (_Float16)vp[2 * i], vdst[2 * i + 1] = (_Float16)vp[2 * i + 1];
}

__global__ void k_m3_swiglu(const float* g, const float* u, float* y, _Float16* y16, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    const float val = (gv / (1.0f + expf(-gv))) * u[i];
    y[i] = val;
    if (y16) y16[i] = (_Float16)val;
}

__global__ void k_m3_swiglu_q8(const float* g, const float* u, float* y, int8_t* xq, Q8Meta* xm, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const float gv = i < n ? g[i] : 0.0f;
    const float val = i < n ? (gv / (1.0f + expf(-gv))) * u[i] : 0.0f;
    if (y && i < n) y[i] = val;
    if (i < n) wave_quantize_32(val, i, lane, xq, xm);
}

// Wide prefill SwiGLU reading merged gate+up output [nt][2 * ff] produced by one fused gemm_q call.
__global__ void k_m3_swiglu_gu_wide(const float* gu, float* y, _Float16* y16, int nt, int ff) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)nt * ff;
    if (idx >= total) return;
    const int64_t t = idx / ff, j = idx % ff;
    const float* row = gu + t * (2 * (int64_t)ff);
    const float gv = row[j];
    const float val = (gv / (1.0f + expf(-gv))) * row[ff + j];
    if (y) y[idx] = val;
    if (y16) y16[idx] = (_Float16)val;
}

__global__ void k_m3_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

}  // namespace

void launch_rmsnorm(const RmsNormArgs& a, hipStream_t st) {
    k_m3_rmsnorm<<<a.nt, 256, 0, st>>>(a.x, a.w, a.y, a.y16, a.d, a.eps);
}

void launch_rmsnorm_q8(const FuseNormQ8Args& a, hipStream_t st) { k_m3_rmsnorm_q8<<<1, 256, 0, st>>>(a); }

void launch_rope_kv(const RopeKvArgs& a, hipStream_t st) {
    const int threads = (a.hd + 1) / 2;
    k_m3_rope_kv<<<dim3(a.nh + a.nkv, a.nt), threads, 0, st>>>(a);
}

void launch_swiglu(const float* g, const float* u, float* y, _Float16* y16, int64_t n, hipStream_t st) {
    k_m3_swiglu<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(g, u, y, y16, n);
}

void launch_swiglu_q8(const float* g, const float* u, float* y, Q8Vec q8, int64_t n, hipStream_t st) {
    k_m3_swiglu_q8<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(g, u, y, q8.q, q8.meta, n);
}

void launch_swiglu_gu_wide(const float* gu, float* y, _Float16* y16, int nt, int ff, hipStream_t st) {
    const int64_t total = (int64_t)nt * ff;
    k_m3_swiglu_gu_wide<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(gu, y, y16, nt, ff);
}

void launch_add(float* x, const float* y, int64_t n, hipStream_t st) {
    k_m3_add<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, y, n);
}

}  // namespace tona::gpu::ministral3
