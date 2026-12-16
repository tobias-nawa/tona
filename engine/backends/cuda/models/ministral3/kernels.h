// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA kernels for mistral3 (Ministral 3 14B Instruct): RMSNorm->F16, NORM YaRN RoPE + Llama-4 query scaling +
// FP16 KV store, Split-K GQA FlashDecoding (fixed split count for width bit-identity), SwiGLU, residual add, and
// F32->F16 cast.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace tona::cuda::ministral3 {

constexpr int kM3AttnSplitsDefault = 16;
constexpr int kM3AttnSplitsMax = 64;

struct RmsNormF16Args {
    const float* x;
    const float* w;
    __half* y16;
    int d;
    int nt;
    float eps;
    float* y32 = nullptr;
};

struct RopeKvArgs {
    float* q;                // [nt][nh][hd]
    float* k;                // [nt][nkv][hd]
    const float* v;          // [nt][nkv][hd]
    __half* kc;              // [max_ctx][nkv][hd]
    __half* vc;              // [max_ctx][nkv][hd]
    const double* inv_freq;  // [n_rot / 2]
    const int64_t* pos_dev;  // optional device pos0 (used by n == 1 CUDA Graph)
    int nh, nkv, hd, n_rot, nt;
    int64_t pos0;
    int64_t orig_ctx;
    float temp_scale;
};

struct AttnDecArgs {
    const float* q;          // [nt][nh][hd]
    const __half* kc;        // [max_ctx][nkv][hd]
    const __half* vc;        // [max_ctx][nkv][hd]
    float* part_o;           // [nt][nh][splits][hd]
    float* part_m;           // [nt][nh][splits]
    float* part_s;           // [nt][nh][splits]
    float* out;              // [nt][nh][hd]
    const int64_t* pos_dev;  // optional device pos0 (used by n == 1 CUDA Graph)
    int nh, nkv, hd, nt, splits;
    int64_t pos0;
};

static __global__ void k_m3_rmsnorm_f16(RmsNormF16Args a) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xp = a.x + static_cast<int64_t>(t) * a.d;
    float ss = 0.0f;
    for (int i = tid; i < a.d; i += blockDim.x) ss += xp[i] * xp[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += sm[k];
        sm[0] = rsqrtf(tot / static_cast<float>(a.d) + a.eps);
    }
    __syncthreads();
    const float inv = sm[0];
    __half* y16 = a.y16 ? (a.y16 + static_cast<int64_t>(t) * a.d) : nullptr;
    float* y32 = a.y32 ? (a.y32 + static_cast<int64_t>(t) * a.d) : nullptr;
    for (int i = tid; i < a.d; i += blockDim.x) {
        const float v = xp[i] * inv * a.w[i];
        if (y16) y16[i] = __float2half_rn(v);
        if (y32) y32[i] = v;
    }
}

// NORM interleaved YaRN RoPE + Llama-4 query temperature scale + FP16 KV store.
// Grid: (nh + nkv, nt), blockDim = hd / 2 (64 threads for hd = 128).
static __global__ void k_m3_rope_kv(RopeKvArgs a) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int i = threadIdx.x;
    const int64_t pos = (a.pos_dev ? *a.pos_dev : a.pos0) + t;
    const int half = a.n_rot >> 1;
    double c = 1.0, s = 0.0;
    if (i < half) {
        const double ang = static_cast<double>(pos) * a.inv_freq[i];
        sincos(ang, &s, &c);
    }
    if (h < a.nh) {
        float q_scale = 1.0f;
        if (a.temp_scale > 0.0f && a.orig_ctx > 0 && pos >= a.orig_ctx) {
            q_scale = 1.0f + a.temp_scale * logf(1.0f + static_cast<float>(pos / a.orig_ctx));
        }
        float* qp = a.q + (static_cast<int64_t>(t) * a.nh + h) * a.hd;
        const float x0 = qp[2 * i], x1 = qp[2 * i + 1];
        if (i < half) {
            const float cf = static_cast<float>(c) * q_scale, sf = static_cast<float>(s) * q_scale;
            qp[2 * i] = x0 * cf - x1 * sf;
            qp[2 * i + 1] = x0 * sf + x1 * cf;
        } else {
            qp[2 * i] = x0 * q_scale;
            qp[2 * i + 1] = x1 * q_scale;
        }
        return;
    }
    const int kh = h - a.nh;
    const float* kp = a.k + (static_cast<int64_t>(t) * a.nkv + kh) * a.hd;
    const float* vp = a.v + (static_cast<int64_t>(t) * a.nkv + kh) * a.hd;
    const int64_t dst = (pos * a.nkv + kh) * a.hd;
    const float x0 = kp[2 * i], x1 = kp[2 * i + 1];
    float k0 = x0, k1 = x1;
    if (i < half) {
        const float cf = static_cast<float>(c), sf = static_cast<float>(s);
        k0 = x0 * cf - x1 * sf;
        k1 = x0 * sf + x1 * cf;
    }
    a.kc[dst + 2 * i] = __float2half_rn(k0);
    a.kc[dst + 2 * i + 1] = __float2half_rn(k1);
    a.vc[dst + 2 * i] = __float2half_rn(vp[2 * i]);
    a.vc[dst + 2 * i + 1] = __float2half_rn(vp[2 * i + 1]);
}

// Split-K GQA FlashDecoding stage 1: grid (nh, splits, nt), blockDim = 128 (4 warps).
// Fixed split count across widths guarantees 100 % width-1..8 bit-identity.
static __global__ void k_m3_attn_decode_s1(AttnDecArgs a) {
    const int qh = blockIdx.x;
    const int sp = blockIdx.y;
    const int tok = blockIdx.z;
    const int tid = threadIdx.x;
    const int kvh = qh / (a.nh / a.nkv);
    const int64_t seq = (a.pos_dev ? *a.pos_dev : a.pos0) + tok + 1;
    const int64_t chunk = (seq + a.splits - 1) / a.splits;
    const int64_t t0 = static_cast<int64_t>(sp) * chunk;
    const int64_t t1 = (t0 + chunk < seq) ? (t0 + chunk) : seq;
    const int64_t p_idx = (static_cast<int64_t>(tok) * a.nh + qh) * a.splits + sp;
    if (t0 >= t1) {
        if (tid == 0) {
            a.part_m[p_idx] = -INFINITY;
            a.part_s[p_idx] = 0.0f;
        }
        return;
    }
    const float scale = rsqrtf(static_cast<float>(a.hd));
    const float qv = (tid < a.hd) ? a.q[(static_cast<int64_t>(tok) * a.nh + qh) * a.hd + tid] * scale : 0.0f;
    const int64_t kv_stride = static_cast<int64_t>(a.nkv) * a.hd;
    const int64_t kv_off = static_cast<int64_t>(kvh) * a.hd + tid;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float sm[4];
    float m = -INFINITY, s = 0.0f, acc = 0.0f;
    for (int64_t t = t0; t < t1; ++t) {
        float dot = (tid < a.hd) ? qv * __half2float(a.kc[t * kv_stride + kv_off]) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0) sm[warp] = dot;
        __syncthreads();
        if (tid == 0) sm[0] = sm[0] + sm[1] + sm[2] + sm[3];
        __syncthreads();
        const float sc = sm[0];
        __syncthreads();
        const float nm = fmaxf(m, sc);
        const float al = (m == -INFINITY) ? 0.0f : expf(m - nm);
        const float pw = expf(sc - nm);
        s = s * al + pw;
        m = nm;
        if (tid < a.hd) acc = fmaf(pw, __half2float(a.vc[t * kv_stride + kv_off]), acc * al);
    }
    if (tid == 0) {
        a.part_m[p_idx] = m;
        a.part_s[p_idx] = s;
    }
    if (tid < a.hd) a.part_o[p_idx * a.hd + tid] = acc;
}

// Warp-per-head GQA-4 Split-K decode stage 1 (hd = 128, gqa = 4): 4 warps share 1 KV head in L1,
// 8-byte vectorized KV loads (4 halfs/lane), zero __syncthreads() in the KV loop. Grid: (nkv, splits, nt), 128 thr.
static __global__ void k_m3_attn_decode_gqa4_s1(AttnDecArgs a) {
    const int kvh = blockIdx.x, sp = blockIdx.y, tok = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int qh = kvh * 4 + warp;
    const int64_t seq = (a.pos_dev ? *a.pos_dev : a.pos0) + tok + 1;
    const int64_t chunk = (seq + a.splits - 1) / a.splits;
    const int64_t t0 = static_cast<int64_t>(sp) * chunk;
    const int64_t t1 = (t0 + chunk < seq) ? (t0 + chunk) : seq;
    const int64_t p_idx = (static_cast<int64_t>(tok) * a.nh + qh) * a.splits + sp;
    if (t0 >= t1) {
        if (lane == 0) {
            a.part_m[p_idx] = -INFINITY;
            a.part_s[p_idx] = 0.0f;
        }
        return;
    }
    const float scale = rsqrtf(128.0f);
    const float4 q4 = *reinterpret_cast<const float4*>(a.q + (static_cast<int64_t>(tok) * a.nh + qh) * 128 + lane * 4);
    const float q0 = q4.x * scale, q1 = q4.y * scale, q2 = q4.z * scale, q3 = q4.w * scale;
    const int64_t kv_stride = static_cast<int64_t>(a.nkv) * 128;
    const int64_t kv_off = static_cast<int64_t>(kvh) * 128 + lane * 4;
    float m = -INFINITY, s = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int64_t t = t0; t < t1; ++t) {
        const uint2 kv = *reinterpret_cast<const uint2*>(a.kc + t * kv_stride + kv_off);
        const float2 ka = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        const float2 kb = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        float dot = fmaf(q0, ka.x, fmaf(q1, ka.y, fmaf(q2, kb.x, q3 * kb.y)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float nm = fmaxf(m, dot);
        const float al = (m == -INFINITY) ? 0.0f : __expf(m - nm);
        const float pw = __expf(dot - nm);
        s = s * al + pw;
        m = nm;
        const uint2 vv = *reinterpret_cast<const uint2*>(a.vc + t * kv_stride + kv_off);
        const float2 va = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
        const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
        o0 = fmaf(pw, va.x, o0 * al);
        o1 = fmaf(pw, va.y, o1 * al);
        o2 = fmaf(pw, vb.x, o2 * al);
        o3 = fmaf(pw, vb.y, o3 * al);
    }
    if (lane == 0) {
        a.part_m[p_idx] = m;
        a.part_s[p_idx] = s;
    }
    *reinterpret_cast<float4*>(a.part_o + p_idx * 128 + lane * 4) = make_float4(o0, o1, o2, o3);
}

// Split-K GQA FlashDecoding stage 2: grid (nh, nt), blockDim = 128.
static __global__ void k_m3_attn_decode_s2(AttnDecArgs a) {
    const int qh = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid >= a.hd) return;
    const int64_t base = (static_cast<int64_t>(tok) * a.nh + qh) * a.splits;
    float m = -INFINITY;
    for (int sp = 0; sp < a.splits; ++sp) m = fmaxf(m, a.part_m[base + sp]);
    float s = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < a.splits; ++sp) {
        const float sp_s = a.part_s[base + sp];
        if (sp_s <= 0.0f) continue;
        const float al = expf(a.part_m[base + sp] - m);
        s += sp_s * al;
        acc += a.part_o[(base + sp) * a.hd + tid] * al;
    }
    a.out[(static_cast<int64_t>(tok) * a.nh + qh) * a.hd + tid] = (s > 0.0f) ? (acc / s) : 0.0f;
}

static __global__ void k_m3_swiglu(const float* g, const float* u, float* y, __half* y16, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    const float val = (gv / (1.0f + expf(-gv))) * u[i];
    if (y) y[i] = val;
    if (y16) y16[i] = __float2half_rn(val);
}

static __global__ void k_m3_add(float* x, const float* y, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

static __global__ void k_m3_f32_to_f16(const float* src, __half* dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

inline void launch_rmsnorm_f16(const RmsNormF16Args& a, cudaStream_t st) { k_m3_rmsnorm_f16<<<a.nt, 256, 0, st>>>(a); }

inline void launch_rope_kv(const RopeKvArgs& a, cudaStream_t st) {
    k_m3_rope_kv<<<dim3(a.nh + a.nkv, a.nt), (a.hd + 1) / 2, 0, st>>>(a);
}

inline void launch_attn_decode(const AttnDecArgs& a, cudaStream_t st) {
    if (a.hd == 128 && a.nh == a.nkv * 4) {
        k_m3_attn_decode_gqa4_s1<<<dim3(a.nkv, a.splits, a.nt), 128, 0, st>>>(a);
    } else {
        k_m3_attn_decode_s1<<<dim3(a.nh, a.splits, a.nt), 128, 0, st>>>(a);
    }
    k_m3_attn_decode_s2<<<dim3(a.nh, a.nt), 128, 0, st>>>(a);
}

inline void launch_swiglu(const float* g, const float* u, float* y, __half* y16, int64_t n, cudaStream_t st) {
    k_m3_swiglu<<<static_cast<unsigned>((n + 255) / 256), 256, 0, st>>>(g, u, y, y16, n);
}

inline void launch_add(float* x, const float* y, int64_t n, cudaStream_t st) {
    k_m3_add<<<static_cast<unsigned>((n + 255) / 256), 256, 0, st>>>(x, y, n);
}

inline void launch_f32_to_f16(const float* src, __half* dst, int64_t n, cudaStream_t st) {
    k_m3_f32_to_f16<<<static_cast<unsigned>((n + 255) / 256), 256, 0, st>>>(src, dst, n);
}

}  // namespace tona::cuda::ministral3
