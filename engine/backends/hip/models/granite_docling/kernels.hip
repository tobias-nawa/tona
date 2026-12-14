// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Core HIP kernels for Granite Docling V2: RMSNorm, muP residual-scaled add+RMSNorm+FP8, NeoX split-half 1D RoPE +
// FP16 KV store, fallback attention, SwiGLU+FP8, DeepStack additive injection, and logits scaling.
#include <cmath>
#include <stdexcept>

#include "backends/hip/models/granite_docling/kernels.h"

namespace tona::gpu::granite_docling {

namespace {

__device__ __forceinline__ float wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    const int tid = (int)threadIdx.x;
    v = wave_sum(v);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = tot;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_max_256(float v, float* smem) {
    const int tid = (int)threadIdx.x;
    v = wave_max(v);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        for (int k = 0; k < 8; ++k) mx = fmaxf(mx, smem[k]);
        smem[0] = mx;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_sum_128(float v, float* smem) {
    const int tid = (int)threadIdx.x;
    v = wave_sum(v);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) smem[0] = smem[0] + smem[1] + smem[2] + smem[3];
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d, float inv) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    (void)a;
    (void)b;
    (void)c;
    (void)d;
    (void)inv;
    return 0u;
#else
    int p = __builtin_amdgcn_cvt_pk_fp8_f32(a * inv, b * inv, 0, false);
    p = __builtin_amdgcn_cvt_pk_fp8_f32(c * inv, d * inv, p, true);
    return (uint32_t)p;
#endif
}

struct Half4 {
    _Float16 x, y, z, w;
};

__device__ __forceinline__ Half4 to_half4(float4 v) {
    return {(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
}

__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + __expf(-x)); }

__global__ void k_gd_rmsnorm(const float* x, const float* w, float* y, _Float16* y16, int d, float eps) {
    __shared__ float smem[8];
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float* xr = x + (int64_t)row * d;
    float* yr = y + (int64_t)row * d;
    _Float16* yr16 = y16 ? y16 + (int64_t)row * d : nullptr;
    float ss = 0.0f;
    for (int i = tid; i < d; i += (int)blockDim.x) ss += xr[i] * xr[i];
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
    for (int i = tid; i < d; i += (int)blockDim.x) {
        const float val = xr[i] * sc * w[i];
        yr[i] = val;
        if (yr16) yr16[i] = (_Float16)val;
    }
}

// NeoX split-half 1D RoPE (pairs (i, i + half)) + FP16 KV store; cos/sin computed once per token in LDS.
__global__ void __launch_bounds__(256) k_gd_rope_kv_shared(RopeKvArgs a) {
    __shared__ float cs[128], sn[128];
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int64_t pos = (a.pos_dev ? *a.pos_dev : a.pos0) + t;
    const int half = a.n_rot / 2;
    if (tid < half) {
        const double ang = (double)pos * a.inv_freq[tid];
        cs[tid] = (float)cos(ang);
        sn[tid] = (float)sin(ang);
    }
    __syncthreads();
    const int q_rot = a.nh * half;
    float* const qbase = a.q + (int64_t)t * a.nh * a.hd;
    for (int idx = tid; idx < q_rot; idx += 256) {
        const int h = idx / half, i = idx % half;
        float* const qp = qbase + (int64_t)h * a.hd;
        const float c = cs[i], s = sn[i];
        const float x0 = qp[i], x1 = qp[i + half];
        qp[i] = x0 * c - x1 * s;
        qp[i + half] = x0 * s + x1 * c;
    }
    const int kv_total = a.nkv * a.hd;
    const float* const kbase = a.k + (int64_t)t * a.nkv * a.hd;
    const float* const vbase = a.v + (int64_t)t * a.nkv * a.hd;
    _Float16* const kcbase = a.kc + pos * a.nkv * a.hd;
    _Float16* const vcbase = a.vc + pos * a.nkv * a.hd;
    for (int idx = tid; idx < kv_total; idx += 256) {
        const int kh = idx / a.hd, d = idx % a.hd;
        const int64_t off = (int64_t)kh * a.hd + d;
        float kv = kbase[off];
        if (d < half) {
            const float x1 = kbase[(int64_t)kh * a.hd + d + half];
            kv = kv * cs[d] - x1 * sn[d];
        } else if (d < a.n_rot) {
            const int i = d - half;
            const float x0 = kbase[(int64_t)kh * a.hd + i];
            kv = x0 * sn[i] + kv * cs[i];
        }
        kcbase[off] = (_Float16)kv;
        vcbase[off] = (_Float16)vbase[off];
    }
}

__global__ void k_gd_attn_decode_s1(AttnArgs a) {
    __shared__ float qs[128];
    __shared__ float red[4];
    const int qh = (int)blockIdx.x, sp = (int)blockIdx.y, d = (int)threadIdx.x;
    const int kvh = qh / (a.nh / a.nkv);
    qs[d] = (d < a.hd) ? a.q[(int64_t)qh * a.hd + d] * a.attn_scale : 0.0f;
    __syncthreads();
    const int64_t pos = a.pos_dev ? *a.pos_dev : a.pos0;
    const int64_t seq = pos + 1;
    const int64_t chunk = (seq + a.splits - 1) / a.splits;
    const int64_t p0 = (int64_t)sp * chunk;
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

__global__ void k_gd_attn_decode_s2(AttnArgs a) {
    const int qh = (int)blockIdx.x, d = (int)threadIdx.x;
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

__global__ void k_gd_attn_prefill(AttnArgs a) {
    __shared__ float qs[128];
    __shared__ float red[4];
    const int qh = (int)blockIdx.x, t = (int)blockIdx.y, d = (int)threadIdx.x;
    const int kvh = qh / (a.nh / a.nkv);
    const int64_t qoff = ((int64_t)t * a.nh + qh) * a.hd + d;
    qs[d] = (d < a.hd) ? a.q[qoff] * a.attn_scale : 0.0f;
    __syncthreads();
    const int64_t seq = (a.pos_dev ? *a.pos_dev : a.pos0) + t + 1;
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
        if (a.out) a.out[qoff] = val;
        if (a.out16) a.out16[qoff] = (_Float16)val;
    }
}

__global__ void __launch_bounds__(256) k_gd_add_rmsnorm_fp8(AddRmsNormFp8Args a) {
    __shared__ float smem[8];
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x, d4 = a.d >> 2;
    float4* const xr = reinterpret_cast<float4*>(a.x + (int64_t)row * a.d);
    const float4* const ar = a.add ? reinterpret_cast<const float4*>(a.add + (int64_t)row * a.d) : nullptr;
    const float4* const wr = reinterpret_cast<const float4*>(a.w);
    const float rs = a.residual_scale;
    float ss = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        float4 v = xr[i];
        if (ar) {
            const float4 dv = ar[i];
            v = {v.x + dv.x * rs, v.y + dv.y * rs, v.z + dv.z * rs, v.w + dv.w * rs};
            xr[i] = v;
        }
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float sc = rsqrtf(block_sum_256(ss, smem) / (float)a.d + a.eps);
    float mx = 0.0f;
    if (a.y8) {
        for (int i = tid; i < d4; i += 256) {
            const float4 v = xr[i], w = wr[i];
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x * sc * w.x), fabsf(v.y * sc * w.y)),
                                 fmaxf(fabsf(v.z * sc * w.z), fabsf(v.w * sc * w.w))));
        }
        mx = block_max_256(mx, smem);
    }
    const float fp8_sc = mx > 0.0f ? mx / 448.0f : 1.0f;
    const float inv = 1.0f / fp8_sc;
    if (a.scale && tid == 0) a.scale[row] = fp8_sc;
    Half4* const o16 = a.y16 ? reinterpret_cast<Half4*>(a.y16 + (int64_t)row * a.d) : nullptr;
    uint32_t* const o8 = a.y8 ? reinterpret_cast<uint32_t*>(a.y8 + (int64_t)row * a.d) : nullptr;
    for (int i = tid; i < d4; i += 256) {
        const float4 v = xr[i], w = wr[i];
        const float4 r{v.x * sc * w.x, v.y * sc * w.y, v.z * sc * w.z, v.w * sc * w.w};
        if (o16) o16[i] = to_half4(r);
        if (o8) o8[i] = pack_fp8x4(r.x, r.y, r.z, r.w, inv);
    }
}

__global__ void __launch_bounds__(256) k_gd_swiglu_fp8(SwiGluFp8Args a) {
    __shared__ float smem[8];
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x, ff4 = a.ff >> 2;
    const float4* const gr = reinterpret_cast<const float4*>(a.g + (int64_t)row * a.ff);
    const float4* const ur = reinterpret_cast<const float4*>(a.u + (int64_t)row * a.ff);
    float mx = 0.0f;
    if (a.y8) {
        for (int i = tid; i < ff4; i += 256) {
            const float4 g = gr[i], u = ur[i];
            const float4 r{silu_f32(g.x) * u.x, silu_f32(g.y) * u.y, silu_f32(g.z) * u.z, silu_f32(g.w) * u.w};
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
        }
        mx = block_max_256(mx, smem);
    }
    const float fp8_sc = mx > 0.0f ? mx / 448.0f : 1.0f;
    const float inv = 1.0f / fp8_sc;
    if (a.scale && tid == 0) a.scale[row] = fp8_sc;
    Half4* const o16 = a.y16 ? reinterpret_cast<Half4*>(a.y16 + (int64_t)row * a.ff) : nullptr;
    uint32_t* const o8 = a.y8 ? reinterpret_cast<uint32_t*>(a.y8 + (int64_t)row * a.ff) : nullptr;
    for (int i = tid; i < ff4; i += 256) {
        const float4 g = gr[i], u = ur[i];
        const float4 r{silu_f32(g.x) * u.x, silu_f32(g.y) * u.y, silu_f32(g.z) * u.z, silu_f32(g.w) * u.w};
        if (o16) o16[i] = to_half4(r);
        if (o8) o8[i] = pack_fp8x4(r.x, r.y, r.z, r.w, inv);
    }
}

__global__ void k_gd_swiglu(const float* g, const float* u, float* y, _Float16* y16, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    const float val = (gv / (1.0f + expf(-gv))) * u[i];
    y[i] = val;
    if (y16) y16[i] = (_Float16)val;
}

__global__ void k_gd_scaled_add(float* x, const float* y, float scale, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i] * scale;
}

__global__ void k_gd_scale(float* x, float scale, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

// Add DeepStack visual residual vectors directly (unscaled) into image token positions of x[nt][d].
__global__ void k_gd_deepstack_add(float* x, const float* ds, const int32_t* img_slot, int d) {
    const int t = (int)blockIdx.x;
    const int slot = img_slot[t];
    if (slot < 0) return;
    float* xr = x + (int64_t)t * d;
    const float* dr = ds + (int64_t)slot * d;
    for (int i = (int)threadIdx.x; i < d; i += (int)blockDim.x) xr[i] += dr[i];
}

}  // namespace

void launch_rmsnorm(const RmsNormArgs& a, hipStream_t st) {
    k_gd_rmsnorm<<<a.nt, 256, 0, st>>>(a.x, a.w, a.y, a.y16, a.d, a.eps);
}

void launch_add_rmsnorm_fp8(const AddRmsNormFp8Args& a, hipStream_t st) {
    k_gd_add_rmsnorm_fp8<<<a.nt, 256, 0, st>>>(a);
}

void launch_rope_kv(const RopeKvArgs& a, hipStream_t st) {
    if (a.n_rot < 0 || a.n_rot > 256 || a.n_rot > a.hd || (a.n_rot & 1) != 0)
        throw std::runtime_error("HIP granite_docling: unsupported RoPE n_rot");
    k_gd_rope_kv_shared<<<a.nt, 256, 0, st>>>(a);
}

void launch_attn_decode(const AttnArgs& a, hipStream_t st) {
    k_gd_attn_decode_s1<<<dim3(a.nh, a.splits), 128, 0, st>>>(a);
    if (a.splits > 1) k_gd_attn_decode_s2<<<a.nh, 128, 0, st>>>(a);
}

void launch_attn_prefill(const AttnArgs& a, hipStream_t st) {
    if (launch_attn_prefill_fast(a, st)) return;
    k_gd_attn_prefill<<<dim3(a.nh, a.nt), 128, 0, st>>>(a);
}

void launch_swiglu(const float* g, const float* u, float* y, _Float16* y16, int64_t n, hipStream_t st) {
    k_gd_swiglu<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(g, u, y, y16, n);
}

void launch_swiglu_fp8(const SwiGluFp8Args& a, hipStream_t st) { k_gd_swiglu_fp8<<<a.nt, 256, 0, st>>>(a); }

void launch_scaled_add(float* x, const float* y, float scale, int64_t n, hipStream_t st) {
    k_gd_scaled_add<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, y, scale, n);
}

void launch_scale(float* x, float scale, int64_t n, hipStream_t st) {
    k_gd_scale<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, scale, n);
}

void launch_deepstack_add(float* x, const float* ds, const int32_t* img_slot, int nt, int d, hipStream_t st) {
    if (nt <= 0) return;
    k_gd_deepstack_add<<<nt, 256, 0, st>>>(x, ds, img_slot, d);
}

}  // namespace tona::gpu::granite_docling
