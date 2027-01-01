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

#include "backends/cuda/kernels/inkling/ik_kv8.h"
#include "models/kv_int8.h"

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
    // The int8 cache of the layer (kv_int8.h) instead of kc and vc: the rope kernel leaves the rotated K in k and
    // launch_kv8_write quantizes k and v into the rows
    uint8_t* kv8 = nullptr;
    tona::kv8::RowFormat kv8_fmt = tona::kv8::kInt8;  // bits of K and V in the rows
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
    const uint8_t* kv8 = nullptr;                     // the quantized cache of the layer instead of kc and vc
    tona::kv8::RowFormat kv8_fmt = tona::kv8::kInt8;  // bits of K and V in those rows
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
    float* kp = a.k + (static_cast<int64_t>(t) * a.nkv + kh) * a.hd;
    const float* vp = a.v + (static_cast<int64_t>(t) * a.nkv + kh) * a.hd;
    const int64_t dst = (pos * a.nkv + kh) * a.hd;
    const float x0 = kp[2 * i], x1 = kp[2 * i + 1];
    float k0 = x0, k1 = x1;
    if (i < half) {
        const float cf = static_cast<float>(c), sf = static_cast<float>(s);
        k0 = x0 * cf - x1 * sf;
        k1 = x0 * sf + x1 * cf;
    }
    if (a.kv8) {  // the rotated K stays in k for launch_kv8_write
        kp[2 * i] = k0, kp[2 * i + 1] = k1;
        return;
    }
    a.kc[dst + 2 * i] = __float2half_rn(k0);
    a.kc[dst + 2 * i + 1] = __float2half_rn(k1);
    a.vc[dst + 2 * i] = __float2half_rn(vp[2 * i]);
    a.vc[dst + 2 * i + 1] = __float2half_rn(vp[2 * i + 1]);
}

// The rows of the int8 cache (kv_int8.h) for the tokens of a pass: block (t, job) takes the K (job 0) or the V (job 1)
// of token t, thread i takes value i, so each warp holds one group of 32. The rotated K is in k (rope with kv8 set).
template <class Fm>
static __global__ void __launch_bounds__(256) k_m3_kv8_write(RopeKvArgs a) {
    const bool is_v = blockIdx.y != 0;
    const int64_t pos = (a.pos_dev ? *a.pos_dev : a.pos0) + blockIdx.x;
    const int n = a.nkv * a.hd;
    const float* rows = (is_v ? a.v : a.k) + static_cast<int64_t>(blockIdx.x) * n;
    uint8_t* row = a.kv8 + pos * tona::kv8::row_bytes(a.nkv, a.hd, ik_fmt<Fm>());
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        ik_kv8_store<Fm>(rows[i], {row, a.nkv, a.hd, i / a.hd, is_v}, i % a.hd);
}

// The cells [0, n_cells) of an int8 cache as F16 K and V tensors [cell][nkv][hd]: the prefill attention reads F16
template <class Fm>
static __global__ void k_m3_kv8_to_f16(const uint8_t* rows, int64_t n_cells, tona::kv8::RowShape s, __half* k,
                                       __half* v) {
    const int nkv = s.nkv, hd = s.hd;
    const int64_t per = static_cast<int64_t>(nkv) * (hd / 8);
    for (int64_t it = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; it < n_cells * per;
         it += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t cell = it / per;
        const int head = static_cast<int>(it % per) / (hd / 8), d0 = (static_cast<int>(it % per) % (hd / 8)) * 8;
        const uint8_t* r = rows + cell * tona::kv8::row_bytes(nkv, hd, ik_fmt<Fm>());
        for (int is_v = 0; is_v < 2; ++is_v) {
            __half* dst = (is_v ? v : k) + (cell * nkv + head) * hd + d0;
            for (int j = 0; j < 8; j += 4) {
                const float4 f = ik_kv8_float4(ik_kv8_load4<Fm>(r, s, head, is_v != 0, d0 + j));
                reinterpret_cast<__half2*>(dst + j)[0] = __floats2half2_rn(f.x, f.y);
                reinterpret_cast<__half2*>(dst + j)[1] = __floats2half2_rn(f.z, f.w);
            }
        }
    }
}

// K (is_v false) or V of position t, head kvh, dimension d from the int8 cache
template <class Fm>
__device__ inline float m3_kv8_at(const AttnDecArgs& a, bool is_v, int64_t t, int kvh, int d) {
    return tona::kv8::read_value(a.kv8 + t * tona::kv8::row_bytes(a.nkv, a.hd, ik_fmt<Fm>()),
                                 {a.nkv, a.hd, ik_fmt<Fm>()}, kvh, is_v, d);
}

// K or V of position t, head kvh, dimension d from the cache in use (F16 tensors or int8 rows)
template <class Fm>
__device__ inline float m3_kv_val(const AttnDecArgs& a, bool is_v, int64_t t, int kvh, int d) {
    if (a.kv8) return m3_kv8_at<Fm>(a, is_v, t, kvh, d);
    return __half2float((is_v ? a.vc : a.kc)[t * a.nkv * a.hd + static_cast<int64_t>(kvh) * a.hd + d]);
}

// Split-K GQA FlashDecoding stage 1: grid (nh, splits, nt), blockDim = 128 (4 warps).
// Fixed split count across widths guarantees 100 % width-1..8 bit-identity.
template <class Fm>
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
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float sm[4];
    float m = -INFINITY, s = 0.0f, acc = 0.0f;
    for (int64_t t = t0; t < t1; ++t) {
        const float kval = (tid >= a.hd) ? 0.0f : m3_kv_val<Fm>(a, false, t, kvh, tid);
        float dot = qv * kval;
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
        if (tid < a.hd) acc = fmaf(pw, m3_kv_val<Fm>(a, true, t, kvh, tid), acc * al);
    }
    if (tid == 0) {
        a.part_m[p_idx] = m;
        a.part_s[p_idx] = s;
    }
    if (tid < a.hd) a.part_o[p_idx * a.hd + tid] = acc;
}

// Warp-per-head GQA-4 Split-K decode stage 1 (hd = 128, gqa = 4): 4 warps share 1 KV head in L1,
// 8-byte vectorized KV loads (4 halfs/lane), zero __syncthreads() in the KV loop. Grid: (nkv, splits, nt), 128 thr.
template <class Fm>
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
    const int64_t row8 = tona::kv8::row_bytes(a.nkv, 128, ik_fmt<Fm>());
    const tona::kv8::RowShape shape{a.nkv, 128};
    float m = -INFINITY, s = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int64_t t = t0; t < t1; ++t) {
        float2 ka, kb;
        if (a.kv8) {
            const float4 f = ik_kv8_float4(ik_kv8_load4<Fm>(a.kv8 + t * row8, shape, kvh, false, lane * 4));
            ka = make_float2(f.x, f.y), kb = make_float2(f.z, f.w);
        } else {
            const uint2 kv = *reinterpret_cast<const uint2*>(a.kc + t * kv_stride + kv_off);
            ka = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
            kb = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        }
        float dot = fmaf(q0, ka.x, fmaf(q1, ka.y, fmaf(q2, kb.x, q3 * kb.y)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float nm = fmaxf(m, dot);
        const float al = (m == -INFINITY) ? 0.0f : __expf(m - nm);
        const float pw = __expf(dot - nm);
        s = s * al + pw;
        m = nm;
        float2 va, vb;
        if (a.kv8) {
            const float4 f = ik_kv8_float4(ik_kv8_load4<Fm>(a.kv8 + t * row8, shape, kvh, true, lane * 4));
            va = make_float2(f.x, f.y), vb = make_float2(f.z, f.w);
        } else {
            const uint2 vv = *reinterpret_cast<const uint2*>(a.vc + t * kv_stride + kv_off);
            va = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
            vb = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
        }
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

inline void launch_kv8_write(const RopeKvArgs& a, cudaStream_t st) {
    if (ik_ministral_kv_kind(true, a.kv8_fmt) == IkKvKind::k8v4)
        k_m3_kv8_write<IkFmtK8V4><<<dim3(a.nt, 2), 256, 0, st>>>(a);
    else
        k_m3_kv8_write<IkFmtI8><<<dim3(a.nt, 2), 256, 0, st>>>(a);
}

// An int8 cache of n_cells positions of one layer
struct Kv8View {
    const uint8_t* rows;
    int64_t n_cells;
    int nkv, hd;
    tona::kv8::RowFormat fmt = tona::kv8::kInt8;
};

inline void launch_kv8_to_f16(const Kv8View& c, __half* k, __half* v, cudaStream_t st) {
    if (ik_ministral_kv_kind(true, c.fmt) == IkKvKind::k8v4)
        k_m3_kv8_to_f16<IkFmtK8V4><<<1024, 256, 0, st>>>(c.rows, c.n_cells, {c.nkv, c.hd}, k, v);
    else
        k_m3_kv8_to_f16<IkFmtI8><<<1024, 256, 0, st>>>(c.rows, c.n_cells, {c.nkv, c.hd}, k, v);
}

template <class Fm>
inline void launch_attn_decode_stage1(const AttnDecArgs& a, cudaStream_t st) {
    if (a.hd == 128 && a.nh == a.nkv * 4) {
        k_m3_attn_decode_gqa4_s1<Fm><<<dim3(a.nkv, a.splits, a.nt), 128, 0, st>>>(a);
    } else {
        k_m3_attn_decode_s1<Fm><<<dim3(a.nh, a.splits, a.nt), 128, 0, st>>>(a);
    }
}

inline void launch_attn_decode(const AttnDecArgs& a, cudaStream_t st) {
    if (ik_ministral_kv_kind(a.kv8 != nullptr, a.kv8_fmt) == IkKvKind::k8v4)
        launch_attn_decode_stage1<IkFmtK8V4>(a, st);
    else
        launch_attn_decode_stage1<IkFmtI8>(a, st);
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
