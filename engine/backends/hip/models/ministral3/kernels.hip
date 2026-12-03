#include <cmath>

#include "backends/hip/models/ministral3/kernels.h"

namespace tona::gpu::ministral3 {

namespace {

__device__ __forceinline__ float wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* smem) {
    const int tid = threadIdx.x;
    v = wave_sum(v);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) smem[0] = smem[0] + smem[1] + smem[2] + smem[3];
    __syncthreads();
    return smem[0];
}

__global__ void k_m3_rmsnorm(const float* x, const float* w, float* y, _Float16* y16, int d, float eps) {
    __shared__ float smem[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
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

__global__ void k_m3_rope_kv(RopeKvArgs a) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x;  // 0 .. hd/2 - 1
    const int64_t pos = a.pos0 + t;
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
            const float c = (float)cos(ang) * q_scale;
            const float s = (float)sin(ang) * q_scale;
            const float x0 = qp[2 * i], x1 = qp[2 * i + 1];
            qp[2 * i] = x0 * c - x1 * s;
            qp[2 * i + 1] = x0 * s + x1 * c;
        } else if (2 * i + 1 < a.hd) {
            qp[2 * i] *= q_scale;
            qp[2 * i + 1] *= q_scale;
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
        const float c = (float)cos(ang);
        const float s = (float)sin(ang);
        const float x0 = kp[2 * i], x1 = kp[2 * i + 1];
        const float r0 = x0 * c - x1 * s;
        const float r1 = x0 * s + x1 * c;
        kdst[2 * i] = (_Float16)r0;
        kdst[2 * i + 1] = (_Float16)r1;
    } else if (2 * i + 1 < a.hd) {
        kdst[2 * i] = (_Float16)kp[2 * i];
        kdst[2 * i + 1] = (_Float16)kp[2 * i + 1];
    }
    if (2 * i + 1 < a.hd) {
        vdst[2 * i] = (_Float16)vp[2 * i];
        vdst[2 * i + 1] = (_Float16)vp[2 * i + 1];
    }
}

__global__ void k_m3_attn_decode_s1(AttnArgs a) {
    __shared__ float qs[128];
    __shared__ float red[4];
    const int qh = blockIdx.x, sp = blockIdx.y, d = threadIdx.x;
    const int kvh = qh / (a.nh / a.nkv);
    const float scale = rsqrtf((float)a.hd);
    qs[d] = (d < a.hd) ? a.q[(int64_t)qh * a.hd + d] * scale : 0.0f;
    __syncthreads();
    const int64_t seq = a.pos0 + 1;
    const int64_t chunk = (seq + a.splits - 1) / a.splits;
    const int64_t p0 = sp * chunk;
    const int64_t p1 = (p0 + chunk < seq) ? (p0 + chunk) : seq;
    float mx = -INFINITY, sum = 0.0f, acc = 0.0f;
    for (int64_t p = p0; p < p1; ++p) {
        const int64_t off = (p * a.nkv + kvh) * a.hd + d;
        const float kv = (d < a.hd) ? (float)a.kc[off] : 0.0f;
        const float dot = block_sum_128(qs[d] * kv, red);
        const float nm = fmaxf(mx, dot);
        const float os = expf(mx - nm), cs = expf(dot - nm);
        const float vv = (d < a.hd) ? (float)a.vc[off] : 0.0f;
        acc = acc * os + cs * vv;
        sum = sum * os + cs;
        mx = nm;
    }
    if (a.splits == 1) {
        if (d < a.hd) a.out[(int64_t)qh * a.hd + d] = sum > 0.0f ? acc / sum : 0.0f;
        return;
    }
    const int64_t pidx = (int64_t)qh * a.splits + sp;
    if (d < a.hd) a.part_o[pidx * a.hd + d] = acc;
    if (d == 0) a.part_m[pidx] = mx, a.part_s[pidx] = sum;
}

__global__ void k_m3_attn_decode_s2(AttnArgs a) {
    const int qh = blockIdx.x, d = threadIdx.x;
    if (d >= a.hd) return;
    const int64_t base = (int64_t)qh * a.splits;
    float mx = -INFINITY;
    for (int sp = 0; sp < a.splits; ++sp) mx = fmaxf(mx, a.part_m[base + sp]);
    float sum = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < a.splits; ++sp) {
        const float s = a.part_s[base + sp];
        if (s <= 0.0f) continue;
        const float w = expf(a.part_m[base + sp] - mx);
        acc += w * a.part_o[(base + sp) * a.hd + d];
        sum += w * s;
    }
    a.out[(int64_t)qh * a.hd + d] = sum > 0.0f ? acc / sum : 0.0f;
}

__global__ void k_m3_attn_prefill(AttnArgs a) {
    __shared__ float qs[128];
    __shared__ float red[4];
    const int qh = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int kvh = qh / (a.nh / a.nkv);
    const float scale = rsqrtf((float)a.hd);
    const int64_t qoff = ((int64_t)t * a.nh + qh) * a.hd + d;
    qs[d] = (d < a.hd) ? a.q[qoff] * scale : 0.0f;
    __syncthreads();
    const int64_t seq = a.pos0 + t + 1;
    float mx = -INFINITY, sum = 0.0f, acc = 0.0f;
    for (int64_t p = 0; p < seq; ++p) {
        const int64_t off = (p * a.nkv + kvh) * a.hd + d;
        const float kv = (d < a.hd) ? (float)a.kc[off] : 0.0f;
        const float dot = block_sum_128(qs[d] * kv, red);
        const float nm = fmaxf(mx, dot);
        const float os = expf(mx - nm), cs = expf(dot - nm);
        const float vv = (d < a.hd) ? (float)a.vc[off] : 0.0f;
        acc = acc * os + cs * vv;
        sum = sum * os + cs;
        mx = nm;
    }
    if (d < a.hd) {
        const float val = sum > 0.0f ? acc / sum : 0.0f;
        a.out[qoff] = val;
        if (a.out16) a.out16[qoff] = (_Float16)val;
    }
}

__global__ void k_m3_swiglu(const float* g, const float* u, float* y, _Float16* y16, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    const float val = (gv / (1.0f + expf(-gv))) * u[i];
    y[i] = val;
    if (y16) y16[i] = (_Float16)val;
}

__global__ void k_m3_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

}  // namespace

void launch_rmsnorm(const RmsNormArgs& a, hipStream_t st) {
    k_m3_rmsnorm<<<a.nt, 256, 0, st>>>(a.x, a.w, a.y, a.y16, a.d, a.eps);
}

void launch_rope_kv(const RopeKvArgs& a, hipStream_t st) {
    const int threads = (a.hd + 1) / 2;
    k_m3_rope_kv<<<dim3(a.nh + a.nkv, a.nt), threads, 0, st>>>(a);
}

void launch_attn_decode(const AttnArgs& a, hipStream_t st) {
    k_m3_attn_decode_s1<<<dim3(a.nh, a.splits), 128, 0, st>>>(a);
    if (a.splits > 1) k_m3_attn_decode_s2<<<a.nh, 128, 0, st>>>(a);
}

void launch_attn_prefill(const AttnArgs& a, hipStream_t st) { k_m3_attn_prefill<<<dim3(a.nh, a.nt), 128, 0, st>>>(a); }

void launch_swiglu(const float* g, const float* u, float* y, _Float16* y16, int64_t n, hipStream_t st) {
    k_m3_swiglu<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(g, u, y, y16, n);
}

void launch_add(float* x, const float* y, int64_t n, hipStream_t st) {
    k_m3_add<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, y, n);
}

}  // namespace tona::gpu::ministral3
