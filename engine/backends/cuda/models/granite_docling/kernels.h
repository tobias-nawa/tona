// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA kernels for Granite Docling V2 (500M and 2B): RMSNorm (F16 and F32 fallback), NeoX split-half 1D RoPE +
// FP16 KV store, Split-K GQA FlashDecoding (hd=64 and hd=128) with Granite attention_multiplier, causal FlashAttention
// prefill for hd=64 (and generic fallback), SwiGLU, scaled residual add, logits scaling, and DeepStack injection.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace tona::cuda::granite_docling {

struct RmsNormF16Args {
    const float* x;
    const float* w;
    __half* y16;
    float* y32;
    int d;
    int nt;
    float eps;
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
    float q_scale;  // 1.0f normally; attn_scale * sqrt(128) when feeding nh_fattn_128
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
    float attn_scale;  // Granite muP attention_multiplier (e.g. 1/64 or 1/128)
};

struct AttnPrefillArgs {
    const float* q;    // [nt][nh][hd]
    const __half* kc;  // [max_ctx][nkv][hd]
    const __half* vc;  // [max_ctx][nkv][hd]
    float* out;        // [nt][nh][hd]
    int nh, nkv, hd, nt;
    int64_t pos0;
    float attn_scale;  // Granite muP attention_multiplier
};

static __global__ void k_gd_rmsnorm(RmsNormF16Args a) {
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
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
    __half* y16 = a.y16 ? a.y16 + static_cast<int64_t>(t) * a.d : nullptr;
    float* y32 = a.y32 ? a.y32 + static_cast<int64_t>(t) * a.d : nullptr;
    for (int i = tid; i < a.d; i += blockDim.x) {
        const float v = xp[i] * inv * a.w[i];
        if (y16) y16[i] = __float2half_rn(v);
        if (y32) y32[i] = v;
    }
}

// NeoX split-half 1D RoPE (pairs (i, i + n_rot / 2)) + FP16 KV store.
// Grid: (nh + nkv, nt), blockDim = hd / 2.
static __global__ void k_gd_rope_kv(RopeKvArgs a) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int64_t pos = (a.pos_dev ? *a.pos_dev : a.pos0) + t;
    const int half = a.n_rot >> 1;
    double c = 1.0, s = 0.0;
    if (i < half) {
        const double ang = static_cast<double>(pos) * a.inv_freq[i];
        sincos(ang, &s, &c);
    }
    if (h < a.nh) {
        float* qp = a.q + (static_cast<int64_t>(t) * a.nh + h) * a.hd;
        if (i < half) {
            const float x0 = qp[i], x1 = qp[i + half];
            const float cf = static_cast<float>(c) * a.q_scale;
            const float sf = static_cast<float>(s) * a.q_scale;
            qp[i] = x0 * cf - x1 * sf;
            qp[i + half] = x0 * sf + x1 * cf;
        } else {
            const int j0 = a.n_rot + 2 * (i - half);
            if (j0 < a.hd) qp[j0] *= a.q_scale;
            if (j0 + 1 < a.hd) qp[j0 + 1] *= a.q_scale;
        }
        return;
    }
    const int kh = h - a.nh;
    const float* kp = a.k + (static_cast<int64_t>(t) * a.nkv + kh) * a.hd;
    const float* vp = a.v + (static_cast<int64_t>(t) * a.nkv + kh) * a.hd;
    const int64_t dst = (pos * a.nkv + kh) * a.hd;
    if (i < half) {
        const float x0 = kp[i], x1 = kp[i + half];
        const float cf = static_cast<float>(c), sf = static_cast<float>(s);
        a.kc[dst + i] = __float2half_rn(x0 * cf - x1 * sf);
        a.kc[dst + i + half] = __float2half_rn(x0 * sf + x1 * cf);
        a.vc[dst + i] = __float2half_rn(vp[i]);
        a.vc[dst + i + half] = __float2half_rn(vp[i + half]);
    } else {
        const int j0 = a.n_rot + 2 * (i - half);
        if (j0 < a.hd) {
            a.kc[dst + j0] = __float2half_rn(kp[j0]);
            a.vc[dst + j0] = __float2half_rn(vp[j0]);
        }
        if (j0 + 1 < a.hd) {
            a.kc[dst + j0 + 1] = __float2half_rn(kp[j0 + 1]);
            a.vc[dst + j0 + 1] = __float2half_rn(vp[j0 + 1]);
        }
    }
}

// Generic Split-K GQA FlashDecoding stage 1 (any hd <= 128, any GQA ratio): grid (nh, splits, nt), blockDim = 128.
static __global__ void k_gd_attn_decode_s1(AttnDecArgs a) {
    const int qh = blockIdx.x, sp = blockIdx.y, tok = blockIdx.z, tid = threadIdx.x;
    const int kvh = qh / (a.nh / a.nkv);
    const int64_t seq = (a.pos_dev ? *a.pos_dev : a.pos0) + tok + 1;
    const int64_t chunk = (seq + a.splits - 1) / a.splits;
    const int64_t t0 = static_cast<int64_t>(sp) * chunk;
    const int64_t t1 = (t0 + chunk < seq) ? (t0 + chunk) : seq;
    const int64_t p_idx = (static_cast<int64_t>(tok) * a.nh + qh) * a.splits + sp;
    if (t0 >= t1) {
        if (tid == 0) a.part_m[p_idx] = -INFINITY, a.part_s[p_idx] = 0.0f;
        return;
    }
    const float qv = (tid < a.hd) ? a.q[(static_cast<int64_t>(tok) * a.nh + qh) * a.hd + tid] * a.attn_scale : 0.0f;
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
    if (tid == 0) a.part_m[p_idx] = m, a.part_s[p_idx] = s;
    if (tid < a.hd) a.part_o[p_idx * a.hd + tid] = acc;
}

// Warp-per-head GQA-4 Split-K decode stage 1 for hd = 128 (2B preset): 4 warps share 1 KV head, 4 halfs/lane.
static __global__ void k_gd_attn_decode_gqa4_hd128_s1(AttnDecArgs a) {
    const int kvh = blockIdx.x, sp = blockIdx.y, tok = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int qh = kvh * 4 + warp;
    const int64_t seq = (a.pos_dev ? *a.pos_dev : a.pos0) + tok + 1;
    const int64_t chunk = (seq + a.splits - 1) / a.splits;
    const int64_t t0 = static_cast<int64_t>(sp) * chunk;
    const int64_t t1 = (t0 + chunk < seq) ? (t0 + chunk) : seq;
    const int64_t p_idx = (static_cast<int64_t>(tok) * a.nh + qh) * a.splits + sp;
    if (t0 >= t1) {
        if (lane == 0) a.part_m[p_idx] = -INFINITY, a.part_s[p_idx] = 0.0f;
        return;
    }
    const float4 q4 = *reinterpret_cast<const float4*>(a.q + (static_cast<int64_t>(tok) * a.nh + qh) * 128 + lane * 4);
    const float q0 = q4.x * a.attn_scale, q1 = q4.y * a.attn_scale;
    const float q2 = q4.z * a.attn_scale, q3 = q4.w * a.attn_scale;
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
        o0 = fmaf(pw, va.x, o0 * al), o1 = fmaf(pw, va.y, o1 * al);
        o2 = fmaf(pw, vb.x, o2 * al), o3 = fmaf(pw, vb.y, o3 * al);
    }
    if (lane == 0) a.part_m[p_idx] = m, a.part_s[p_idx] = s;
    *reinterpret_cast<float4*>(a.part_o + p_idx * 128 + lane * 4) = make_float4(o0, o1, o2, o3);
}

// Warp-per-head GQA-4 Split-K decode stage 1 for hd = 64 (500M preset): 4 warps share 1 KV head, 2 halfs/lane.
static __global__ void k_gd_attn_decode_gqa4_hd64_s1(AttnDecArgs a) {
    const int kvh = blockIdx.x, sp = blockIdx.y, tok = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int qh = kvh * 4 + warp;
    const int64_t seq = (a.pos_dev ? *a.pos_dev : a.pos0) + tok + 1;
    const int64_t chunk = (seq + a.splits - 1) / a.splits;
    const int64_t t0 = static_cast<int64_t>(sp) * chunk;
    const int64_t t1 = (t0 + chunk < seq) ? (t0 + chunk) : seq;
    const int64_t p_idx = (static_cast<int64_t>(tok) * a.nh + qh) * a.splits + sp;
    if (t0 >= t1) {
        if (lane == 0) a.part_m[p_idx] = -INFINITY, a.part_s[p_idx] = 0.0f;
        return;
    }
    const float2 q2 = *reinterpret_cast<const float2*>(a.q + (static_cast<int64_t>(tok) * a.nh + qh) * 64 + lane * 2);
    const float q0 = q2.x * a.attn_scale, q1 = q2.y * a.attn_scale;
    const int64_t kv_stride = static_cast<int64_t>(a.nkv) * 64;
    const int64_t kv_off = static_cast<int64_t>(kvh) * 64 + lane * 2;
    float m = -INFINITY, s = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (int64_t t = t0; t < t1; ++t) {
        const float2 ka = __half22float2(*reinterpret_cast<const __half2*>(a.kc + t * kv_stride + kv_off));
        float dot = fmaf(q0, ka.x, q1 * ka.y);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float nm = fmaxf(m, dot);
        const float al = (m == -INFINITY) ? 0.0f : __expf(m - nm);
        const float pw = __expf(dot - nm);
        s = s * al + pw;
        m = nm;
        const float2 va = __half22float2(*reinterpret_cast<const __half2*>(a.vc + t * kv_stride + kv_off));
        o0 = fmaf(pw, va.x, o0 * al), o1 = fmaf(pw, va.y, o1 * al);
    }
    if (lane == 0) a.part_m[p_idx] = m, a.part_s[p_idx] = s;
    *reinterpret_cast<float2*>(a.part_o + p_idx * 64 + lane * 2) = make_float2(o0, o1);
}

// Split-K GQA FlashDecoding stage 2: grid (nh, nt), blockDim = 128.
static __global__ void k_gd_attn_decode_s2(AttnDecArgs a) {
    const int qh = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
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

// Warp-per-head causal FlashAttention prefill for hd = 64 (500M preset): 8 warps share 32-row LDS K/V tiles.
template <int G>
static __global__ void k_gd_attn_prefill_hd64(AttnPrefillArgs a) {
    constexpr int HD = 64, W = 8, TT = W / G, CCB = 32, STRIDE = 72;
    __shared__ __align__(16) __half Ks[CCB][STRIDE];
    __shared__ __align__(16) __half Vs[CCB][STRIDE];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int ntile = (a.nt + TT - 1) / TT;
    const int tile = ntile - 1 - static_cast<int>(blockIdx.x) / a.nkv;
    const int kvh = static_cast<int>(blockIdx.x) % a.nkv;
    const int tb = tile * TT, tok = tb + w / G, qh = kvh * G + w % G;
    const bool row_ok = tok < a.nt;
    float q0 = 0.0f, q1 = 0.0f;
    if (row_ok) {
        const float* qp = a.q + (static_cast<int64_t>(tok) * a.nh + qh) * HD;
        q0 = qp[lane] * a.attn_scale;
        q1 = qp[lane + 32] * a.attn_scale;
    }
    const int64_t n_keys = a.pos0 + ((tb + TT < a.nt) ? (tb + TT) : a.nt);
    const int64_t row_pos = a.pos0 + tok;
    float m = -INFINITY, l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    const int s_cc = tid >> 3, s_gq = tid & 7;  // 256 threads = 32 rows * 8 groups of 8 halfs
    for (int64_t c0 = 0; c0 < n_keys; c0 += CCB) {
        const int cn = static_cast<int>((n_keys - c0 < CCB) ? (n_keys - c0) : CCB);
        uint4 kh{0, 0, 0, 0}, vh{0, 0, 0, 0};
        if (s_cc < cn) {
            const int64_t off = ((c0 + s_cc) * a.nkv + kvh) * HD + s_gq * 8;
            kh = *reinterpret_cast<const uint4*>(a.kc + off);
            vh = *reinterpret_cast<const uint4*>(a.vc + off);
        }
        *reinterpret_cast<uint4*>(&Ks[s_cc][s_gq * 8]) = kh;
        *reinterpret_cast<uint4*>(&Vs[s_cc][s_gq * 8]) = vh;
        __syncthreads();
        if (row_ok) {
            const int64_t rem = row_pos - c0 + 1;
            const int lim = static_cast<int>((rem < cn) ? rem : cn);
            for (int cc = 0; cc < lim; ++cc) {
                float dot = q0 * __half2float(Ks[cc][lane]) + q1 * __half2float(Ks[cc][lane + 32]);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
                const float mn = fmaxf(m, dot);
                const float al = (l > 0.0f) ? expf(m - mn) : 0.0f;
                const float p = expf(dot - mn);
                acc0 = acc0 * al + p * __half2float(Vs[cc][lane]);
                acc1 = acc1 * al + p * __half2float(Vs[cc][lane + 32]);
                l = l * al + p;
                m = mn;
            }
        }
        __syncthreads();
    }
    if (!row_ok) return;
    const int64_t base = (static_cast<int64_t>(tok) * a.nh + qh) * HD;
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    a.out[base + lane] = acc0 * inv_l;
    a.out[base + lane + 32] = acc1 * inv_l;
}

static __global__ void k_gd_swiglu(const float* g, const float* u, float* y, __half* y16, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    const float val = (gv / (1.0f + expf(-gv))) * u[i];
    if (y) y[i] = val;
    if (y16) y16[i] = __float2half_rn(val);
}

static __global__ void k_gd_scaled_add(float* x, const float* y, float scale, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fmaf(y[i], scale, x[i]);
}

static __global__ void k_gd_scale(float* x, float scale, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

static __global__ void k_gd_f32_to_f16(const float* src, __half* dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

static __global__ void k_gd_deepstack_add(float* x, const float* ds, const int32_t* img_slot, int nt, int d) {
    const int t = blockIdx.x;
    if (t >= nt) return;
    const int32_t slot = img_slot[t];
    if (slot < 0) return;
    float* xr = x + static_cast<int64_t>(t) * d;
    const float* dr = ds + static_cast<int64_t>(slot) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) xr[i] += dr[i];
}

inline void launch_rmsnorm(const RmsNormF16Args& a, cudaStream_t st) { k_gd_rmsnorm<<<a.nt, 256, 0, st>>>(a); }

inline void launch_rope_kv(const RopeKvArgs& a, cudaStream_t st) {
    k_gd_rope_kv<<<dim3(a.nh + a.nkv, a.nt), (a.hd + 1) / 2, 0, st>>>(a);
}

inline void launch_attn_decode(const AttnDecArgs& a, cudaStream_t st) {
    if (a.hd == 128 && a.nh == a.nkv * 4)
        k_gd_attn_decode_gqa4_hd128_s1<<<dim3(a.nkv, a.splits, a.nt), 128, 0, st>>>(a);
    else if (a.hd == 64 && a.nh == a.nkv * 4)
        k_gd_attn_decode_gqa4_hd64_s1<<<dim3(a.nkv, a.splits, a.nt), 128, 0, st>>>(a);
    else
        k_gd_attn_decode_s1<<<dim3(a.nh, a.splits, a.nt), 128, 0, st>>>(a);
    k_gd_attn_decode_s2<<<dim3(a.nh, a.nt), 128, 0, st>>>(a);
}

template <int G>
inline void launch_prefill_hd64_g(const AttnPrefillArgs& a, cudaStream_t st) {
    constexpr int TT = 8 / G;
    const unsigned grid = static_cast<unsigned>((a.nt + TT - 1) / TT * a.nkv);
    k_gd_attn_prefill_hd64<G><<<grid, 256, 0, st>>>(a);
}

inline bool launch_attn_prefill_hd64(const AttnPrefillArgs& a, cudaStream_t st) {
    if (a.hd != 64 || a.nkv <= 0 || a.nh % a.nkv != 0) return false;
    const int g = a.nh / a.nkv;
    if (g == 1) return launch_prefill_hd64_g<1>(a, st), true;
    if (g == 2) return launch_prefill_hd64_g<2>(a, st), true;
    if (g == 4) return launch_prefill_hd64_g<4>(a, st), true;
    if (g == 8) return launch_prefill_hd64_g<8>(a, st), true;
    return false;
}

inline void launch_swiglu(const float* g, const float* u, float* y, __half* y16, int64_t n, cudaStream_t st) {
    k_gd_swiglu<<<static_cast<unsigned>((n + 255) / 256), 256, 0, st>>>(g, u, y, y16, n);
}

inline void launch_scaled_add(float* x, const float* y, float scale, int64_t n, cudaStream_t st) {
    k_gd_scaled_add<<<static_cast<unsigned>((n + 255) / 256), 256, 0, st>>>(x, y, scale, n);
}

inline void launch_scale(float* x, float scale, int64_t n, cudaStream_t st) {
    k_gd_scale<<<static_cast<unsigned>((n + 255) / 256), 256, 0, st>>>(x, scale, n);
}

inline void launch_f32_to_f16(const float* src, __half* dst, int64_t n, cudaStream_t st) {
    k_gd_f32_to_f16<<<static_cast<unsigned>((n + 255) / 256), 256, 0, st>>>(src, dst, n);
}

inline void launch_deepstack_add(float* x, const float* ds, const int32_t* img_slot, int nt, int d, cudaStream_t st) {
    k_gd_deepstack_add<<<static_cast<unsigned>(nt), 256, 0, st>>>(x, ds, img_slot, nt, d);
}

}  // namespace tona::cuda::granite_docling
