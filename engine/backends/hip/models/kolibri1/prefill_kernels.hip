// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 prefill GPU kernels: sandwich RMSNorm, sliding-window ring attention, NVFP4 token-level sparse
// attention, raw-logit sigmoid+bias routing, and ungated MoE sum.
#include <hip/hip_runtime.h>

#include <cmath>

#include "backends/hip/kernels/prefill_check.h"
#include "backends/hip/models/kolibri1/nvfp4_dev.h"
#include "backends/hip/models/kolibri1/prefill.h"
#include "backends/hip/models/kolibri1/prefill_pool.h"
#include "backends/hip/models/kolibri1/radix_select.h"
#include "models/nemotron_h/route_policy.h"

namespace tona::gpu {
namespace {

constexpr int kWave = 32;
constexpr int kSink = 8;
constexpr int kRecent = 128;
constexpr int kRouteMax = 12;

__device__ __forceinline__ float pf_wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, kWave);
    return v;
}

__device__ __forceinline__ void pf_neox_pair(float& x0, float& x1, int i, int64_t pos, float base) {
    const double theta = (double)pos * pow((double)base, -2.0 * (double)i / 128.0);
    const double c = cos(theta), s = sin(theta);
    const double a = x0, b = x1;
    x0 = (float)(a * c - b * s);
    x1 = (float)(a * s + b * c);
}

struct PfHeadNormCfg {
    float eps, base;
    int64_t pos;
    bool do_rope;
};

__device__ __forceinline__ void pf_norm_head128(float* x, const float* w, const PfHeadNormCfg& cfg, int lane) {
    float a0 = x[lane], a1 = x[lane + 64], b0 = x[lane + 32], b1 = x[lane + 96];
    const float ss = pf_wave_sum(a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + cfg.eps);
    a0 *= inv * w[lane];
    a1 *= inv * w[lane + 64];
    b0 *= inv * w[lane + 32];
    b1 *= inv * w[lane + 96];
    if (cfg.do_rope) {
        pf_neox_pair(a0, a1, lane, cfg.pos, cfg.base);
        pf_neox_pair(b0, b1, lane + 32, cfg.pos, cfg.base);
    }
    x[lane] = a0, x[lane + 64] = a1, x[lane + 32] = b0, x[lane + 96] = b1;
}

__device__ __forceinline__ float pf_reduce_rms(float ss, int d, float eps, float* sm, int tid) {
    ss = pf_wave_sum(ss);
    if (tid % kWave == 0) sm[tid / kWave] = ss;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < (int)(blockDim.x / kWave); w++) t += sm[w];
        sm[0] = rsqrtf(t / (float)d + eps);
    }
    __syncthreads();
    const float out = sm[0];
    __syncthreads();
    return out;
}

__global__ void __launch_bounds__(256) k_kolibri_sandwich16(KolibriSandwichPfArgs a) {
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x;
    __shared__ float sm[8];
    float* const R = a.R + (int64_t)row * a.d;
    const float* const y = a.y ? a.y + (int64_t)row * a.d : nullptr;
    const int d4 = a.d >> 2;
    float4* const R4 = reinterpret_cast<float4*>(R);
    const float4* const y4 = reinterpret_cast<const float4*>(y);
    const float4* const wp4 = reinterpret_cast<const float4*>(a.w_post);
    float y_scale = 1.0f;
    if (y && a.w_post) {
        float ss = 0.0f;
        for (int i = tid; i < d4; i += blockDim.x) {
            const float4 v = y4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        y_scale = pf_reduce_rms(ss, a.d, a.eps, sm, tid);
    }
    float ss_r = 0.0f;
    for (int i = tid; i < d4; i += blockDim.x) {
        float4 r = R4[i];
        if (y) {
            const float4 yv = y4[i];
            if (a.w_post) {
                const float4 w = wp4[i];
                r.x += yv.x * y_scale * w.x;
                r.y += yv.y * y_scale * w.y;
                r.z += yv.z * y_scale * w.z;
                r.w += yv.w * y_scale * w.w;
            } else {
                r.x += yv.x, r.y += yv.y, r.z += yv.z, r.w += yv.w;
            }
            R4[i] = r;
        }
        ss_r += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    }
    if (!a.w_next || !a.out16) return;
    const float r_scale = pf_reduce_rms(ss_r, a.d, a.eps, sm, tid);
    const float4* const wn4 = reinterpret_cast<const float4*>(a.w_next);
    _Float16* const out = a.out16 + (int64_t)row * a.d;
    for (int i = tid; i < d4; i += blockDim.x) {
        const float4 r = R4[i], w = wn4[i];
        const int j = i << 2;
        out[j] = (_Float16)(r.x * r_scale * w.x);
        out[j + 1] = (_Float16)(r.y * r_scale * w.y);
        out[j + 2] = (_Float16)(r.z * r_scale * w.z);
        out[j + 3] = (_Float16)(r.w * r_scale * w.w);
    }
}

// Token-shared FP64 RoPE + per-head RMSNorm: computes pow/cos/sin once per token in LDS and reuses across all
// nh + nkv heads (52x less FP64 trig on Kolibri 1.1, bit-identical to pf_neox_pair).
__device__ __forceinline__ void pf_norm_head128_trig(float* x, const float* w, float eps, const double* cs,
                                                     const double* sn, int lane) {
    float a0 = x[lane], a1 = x[lane + 64], b0 = x[lane + 32], b1 = x[lane + 96];
    const float ss = pf_wave_sum(a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    a0 *= inv * w[lane];
    a1 *= inv * w[lane + 64];
    b0 *= inv * w[lane + 32];
    b1 *= inv * w[lane + 96];
    const double c0 = cs[lane], s0 = sn[lane], c1 = cs[lane + 32], s1 = sn[lane + 32];
    const double da0 = a0, da1 = a1, db0 = b0, db1 = b1;
    x[lane] = (float)(da0 * c0 - da1 * s0);
    x[lane + 64] = (float)(da0 * s0 + da1 * c0);
    x[lane + 32] = (float)(db0 * c1 - db1 * s1);
    x[lane + 96] = (float)(db0 * s1 + db1 * c1);
}

__global__ void __launch_bounds__(256) k_kolibri_sliding_prep(KolibriSlidingPfArgs a) {
    __shared__ double cs[64], sn[64];
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int64_t pos = a.pos0 + b;
    if (tid < 64) {
        const double theta = (double)pos * pow((double)a.rope_base, -2.0 * (double)tid / 128.0);
        cs[tid] = cos(theta);
        sn[tid] = sin(theta);
    }
    __syncthreads();
    const int total = a.nh + a.nkv;
    for (int h = wave; h < total; h += 8) {
        if (h < a.nh) {
            pf_norm_head128_trig(a.q + ((int64_t)b * a.nh + h) * 128, a.q_norm, a.eps, cs, sn, lane);
        } else {
            const int kh = h - a.nh;
            pf_norm_head128_trig(a.k + ((int64_t)b * a.nkv + kh) * 128, a.k_norm, a.eps, cs, sn, lane);
        }
    }
}

__global__ void k_kolibri_sliding_attn(KolibriSlidingPfArgs a) {
    const int id = (int)blockIdx.x, lane = (int)threadIdx.x;
    const int b = id / a.nh, h = id % a.nh, kvh = h / (a.nh / a.nkv);
    const float* qh = a.q + ((int64_t)b * a.nh + h) * 128;
    const float q0 = qh[lane], q1 = qh[lane + 32], q2 = qh[lane + 64], q3 = qh[lane + 96];
    const float scale = rsqrtf(128.0f);
    const int64_t pos = a.pos0 + b;
    const int64_t c0 = pos - a.win + 1 > 0 ? pos - a.win + 1 : 0;
    float m = -INFINITY, s = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t p = c0; p <= pos; p++) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (p < a.pos0) {
            const int64_t slot = p % a.rcap;
            const _Float16* kh = a.ring + (slot * 2 * a.nkv + kvh) * 128;
            const _Float16* vh = a.ring + (slot * 2 * a.nkv + a.nkv + kvh) * 128;
            k0 = (float)kh[lane], k1 = (float)kh[lane + 32], k2 = (float)kh[lane + 64], k3 = (float)kh[lane + 96];
            v0 = (float)vh[lane], v1 = (float)vh[lane + 32], v2 = (float)vh[lane + 64], v3 = (float)vh[lane + 96];
        } else {
            const int64_t rel = p - a.pos0;
            const float* kh = a.k + (rel * a.nkv + kvh) * 128;
            const float* vh = a.v + (rel * a.nkv + kvh) * 128;
            k0 = (float)(_Float16)kh[lane], k1 = (float)(_Float16)kh[lane + 32];
            k2 = (float)(_Float16)kh[lane + 64], k3 = (float)(_Float16)kh[lane + 96];
            v0 = (float)(_Float16)vh[lane], v1 = (float)(_Float16)vh[lane + 32];
            v2 = (float)(_Float16)vh[lane + 64], v3 = (float)(_Float16)vh[lane + 96];
        }
        float dot = pf_wave_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * scale;
        const float nm = fmaxf(m, dot);
        const float alpha = expf(m - nm), beta = expf(dot - nm);
        s = s * alpha + beta;
        a0 = a0 * alpha + beta * v0;
        a1 = a1 * alpha + beta * v1;
        a2 = a2 * alpha + beta * v2;
        a3 = a3 * alpha + beta * v3;
        m = nm;
    }
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    _Float16* oh = a.o16 + ((int64_t)b * a.nh + h) * 128;
    oh[lane] = (_Float16)(a0 * inv);
    oh[lane + 32] = (_Float16)(a1 * inv);
    oh[lane + 64] = (_Float16)(a2 * inv);
    oh[lane + 96] = (_Float16)(a3 * inv);
}

// Store only the trailing min(n, rcap) tokens into the ring after attention so chunks > rcap never overwrite earlier
// keys.
__global__ void k_kolibri_sliding_store(KolibriSlidingPfArgs a, int b0) {
    const int id = (int)blockIdx.x, lane = (int)threadIdx.x;
    const int b = b0 + id / a.nkv, h = id % a.nkv;
    const float* kh = a.k + ((int64_t)b * a.nkv + h) * 128;
    const float* vh = a.v + ((int64_t)b * a.nkv + h) * 128;
    const int64_t slot = (a.pos0 + b) % a.rcap;
    _Float16* dk = a.ring + (slot * 2 * a.nkv + h) * 128;
    _Float16* dv = a.ring + (slot * 2 * a.nkv + a.nkv + h) * 128;
    for (int off = lane; off < 128; off += kWave) dk[off] = (_Float16)kh[off], dv[off] = (_Float16)vh[off];
}

__global__ void k_kolibri_sparse_prep(KolibriSparsePfArgs a) {
    const int id = (int)blockIdx.x, lane = (int)threadIdx.x;
    const int total_q = a.n * a.nh;
    const int64_t kv_stride = (int64_t)2 * a.nkv * kolibri::kNvfp4HeadBytes;
    if (id < total_q) {
        const int b = id / a.nh, h = id % a.nh;
        pf_norm_head128(a.q + ((int64_t)b * a.nh + h) * 128, a.q_norm, {a.eps, 0.0f, 0, false}, lane);
    } else if (a.owns_kv) {
        const int kid = id - total_q, b = kid / a.nkv, h = kid % a.nkv;
        float* kh = a.k + ((int64_t)b * a.nkv + h) * 128;
        const float* vh = a.v + ((int64_t)b * a.nkv + h) * 128;
        pf_norm_head128(kh, a.k_norm, {a.eps, 0.0f, 0, false}, lane);
        kolibri::wave_mem_fence();
        uint8_t* row = a.kv + (a.pos0 + b) * kv_stride;
        kolibri::nvfp4_pack_head_wave(kh, row + (int64_t)h * kolibri::kNvfp4HeadBytes, lane);
        kolibri::nvfp4_pack_head_wave(vh, row + (int64_t)(a.nkv + h) * kolibri::kNvfp4HeadBytes, lane);
    }
}

// Block-parallel pool block summary: one block (128 threads) per completed pblk in [pos0, pos0 + n).
__global__ void __launch_bounds__(128) k_kolibri_blk_sum_emit(KolibriSparsePfArgs a, int64_t blk0) {
    __shared__ float mean[128];
    const int64_t blk = blk0 + (int64_t)blockIdx.x;
    const int i = (int)threadIdx.x;
    const int raw_cap = a.pblk + MEGA_BMAX;
    const int64_t start = blk * a.pblk;
    float acc = 0.0f;
    for (int j = 0; j < a.pblk; j++) {
        const int64_t p = start + j;
        acc += (p >= a.pos0) ? a.k[(p - a.pos0) * a.nkv * 128 + i] : a.raw_k0[(p % raw_cap) * 128 + i];
    }
    mean[i] = acc * (1.0f / (float)a.pblk);
    __syncthreads();
    if (i < kWave) kolibri::nvfp4_pack_head_wave(mean, a.blk_sum + blk * kolibri::kNvfp4HeadBytes, i);
}

// Copy the trailing min(n, raw_cap) tokens of head 0 into raw_k0 ring for future chunks/decode.
__global__ void __launch_bounds__(128) k_kolibri_raw_k0_store(KolibriSparsePfArgs a, int b0) {
    const int b = b0 + (int)blockIdx.x, i = (int)threadIdx.x;
    const int raw_cap = a.pblk + MEGA_BMAX;
    const int64_t pos = a.pos0 + b;
    a.raw_k0[(pos % raw_cap) * 128 + i] = a.k[(int64_t)b * a.nkv * 128 + i];
}

// Per-token sparse attention during prefill (exact match to Kolibri1Oracle::sparse_attention)
__global__ void k_kolibri_sparse_attn(KolibriSparsePfArgs a) {
    const int id = (int)blockIdx.x, lane = (int)threadIdx.x;
    const int b = id / a.nh, h = id % a.nh, kvh = h / (a.nh / a.nkv);
    const int n_keys = (int)(a.pos0 + b + 1);
    const float* qh = a.q + ((int64_t)b * a.nh + h) * 128;
    const float q0 = qh[lane], q1 = qh[lane + 32], q2 = qh[lane + 64], q3 = qh[lane + 96];
    const float scale = rsqrtf(128.0f);
    const int64_t kv_stride = (int64_t)2 * a.nkv * kolibri::kNvfp4HeadBytes;
    const bool all_keys = n_keys <= a.topk + kSink + kRecent;
    const uint8_t* sel = all_keys ? nullptr : a.sel_mask + (int64_t)b * a.max_ctx;
    float m = -INFINITY, s = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int j = 0; j < n_keys; j++) {
        if (sel && !sel[j]) continue;
        const uint8_t* row = a.kv + (int64_t)j * kv_stride;
        const uint8_t* kh = row + (int64_t)kvh * kolibri::kNvfp4HeadBytes;
        const uint8_t* vh = row + (int64_t)(a.nkv + kvh) * kolibri::kNvfp4HeadBytes;
        float dot = q0 * kolibri::nvfp4_read_val(kh, lane) + q1 * kolibri::nvfp4_read_val(kh, lane + 32) +
                    q2 * kolibri::nvfp4_read_val(kh, lane + 64) + q3 * kolibri::nvfp4_read_val(kh, lane + 96);
        dot = pf_wave_sum(dot) * scale;
        const float nm = fmaxf(m, dot);
        const float alpha = expf(m - nm), beta = expf(dot - nm);
        s = s * alpha + beta;
        a0 = a0 * alpha + beta * kolibri::nvfp4_read_val(vh, lane);
        a1 = a1 * alpha + beta * kolibri::nvfp4_read_val(vh, lane + 32);
        a2 = a2 * alpha + beta * kolibri::nvfp4_read_val(vh, lane + 64);
        a3 = a3 * alpha + beta * kolibri::nvfp4_read_val(vh, lane + 96);
        m = nm;
    }
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    _Float16* oh = a.o16 + ((int64_t)b * a.nh + h) * 128;
    oh[lane] = (_Float16)(a0 * inv);
    oh[lane + 32] = (_Float16)(a1 * inv);
    oh[lane + 64] = (_Float16)(a2 * inv);
    oh[lane + 96] = (_Float16)(a3 * inv);
}

__device__ __forceinline__ const uint8_t* pool_mask_row(const KolibriSparsePfArgs& a, int b, int n_keys) {
    if (!a.pool_mask || a.pblk <= 0 || a.pblks <= 0 || n_keys <= a.pblks * a.pblk) return nullptr;
    return a.pool_mask + (int64_t)b * a.max_blk;
}

__global__ void k_kolibri_sparse_select(KolibriSparsePfArgs a) {
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x, nt = (int)blockDim.x;
    if (b >= a.n) return;
    const int n_keys = (int)(a.pos0 + b + 1);
    if (n_keys <= a.topk + kSink + kRecent) return;
    const int n_route = a.nh / a.nkv < kRouteMax ? a.nh / a.nkv : kRouteMax;
    const float inv = 1.0f / ((float)n_route * sqrtf(128.0f));
    const int64_t kv_stride = (int64_t)2 * a.nkv * kolibri::kNvfp4HeadBytes;
    __shared__ uint8_t qr[kRouteMax * kolibri::kNvfp4HeadBytes];
    __shared__ kolibri::RadixSmem rsm;
    if (tid < n_route)
        kolibri::nvfp4_pack_head(a.q + ((int64_t)b * a.nh + tid) * 128, qr + (int64_t)tid * kolibri::kNvfp4HeadBytes);
    __syncthreads();
    float* sc = a.scores + (int64_t)b * a.max_ctx;
    uint8_t* sel = a.sel_mask + (int64_t)b * a.max_ctx;
    const uint8_t* pm = pool_mask_row(a, b, n_keys);
    const int lo = kSink, hi = n_keys - kRecent;
    for (int j = tid; j < n_keys; j += nt) sel[j] = (j < lo || j >= hi) ? 1 : 0;
    for (int j = lo + tid; j < hi; j += nt) {
        if (pm && !pm[j / a.pblk]) {
            sc[j] = -INFINITY;
            continue;
        }
        float tot = 0.0f;
        const uint8_t* k0 = a.kv + (int64_t)j * kv_stride;
        for (int h = 0; h < n_route; h++)
            tot += fmaxf(kolibri::nvfp4_dot128(qr + (int64_t)h * kolibri::kNvfp4HeadBytes, k0), 0.0f);
        sc[j] = tot * inv;
    }
    __syncthreads();
    kolibri::radix_find_topk_thresh(sc, lo, hi, a.topk, rsm);
    kolibri::radix_mark_mask(sc, lo, hi, sel, rsm);
}

__global__ void __launch_bounds__(256) k_kolibri_sparse_radix(KolibriSparsePfArgs a) {
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x, nt = (int)blockDim.x;
    if (b >= a.n) return;
    const int n_keys = (int)(a.pos0 + b + 1);
    if (n_keys <= a.topk + kSink + kRecent) return;
    __shared__ kolibri::RadixSmem rsm;
    const float* const sc = a.scores + (int64_t)b * a.max_ctx;
    uint8_t* const sel = a.sel_mask + (int64_t)b * a.max_ctx;
    const int lo = kSink, hi = n_keys - kRecent;
    for (int j = tid; j < n_keys; j += nt) sel[j] = (j < lo || j >= hi) ? 1 : 0;
    __syncthreads();
    kolibri::radix_find_topk_thresh(sc, lo, hi, a.topk, rsm);
    kolibri::radix_mark_mask(sc, lo, hi, sel, rsm);
}

__device__ __forceinline__ int route_argmax256(const float* keys, int E, float* wval, int* widx) {
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
    float bv = -INFINITY;
    int bi = E;
    for (int e = tid; e < E; e += 256) {
        const float kv = keys[e];
        if (kv > bv || (kv == bv && e < bi)) bv = kv, bi = e;
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const int oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (lane == 0) wval[wave] = bv, widx[wave] = bi;
    __syncthreads();
    int gi = 0;
    if (tid == 0) {
        float gv = -INFINITY;
        for (int w = 0; w < 8; w++) {
            if (wval[w] > gv || (wval[w] == gv && widx[w] < gi)) gv = wval[w], gi = widx[w];
        }
    }
    return gi;
}

// Parallel 256-thread raw-logit sigmoid+bias router: scores/keys in LDS, deterministic smallest-index tiebreak.
__global__ void __launch_bounds__(256) k_kolibri_route_raw(KolibriRoutePfArgs a) {
    __shared__ float keys[512], scs[512];
    __shared__ float wval[8];
    __shared__ int widx[8];
    const int tok = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (tok >= a.n) return;
    const float* const r = a.rl + (int64_t)tok * a.E;
    int bad = 0;
    for (int e = tid; e < a.E; e += 256) {
        const float v = r[e];
        bad += !(v == v) || v == INFINITY;
        scs[e] = tona::backend::sigmoid_route::score(v);
        keys[e] = tona::backend::sigmoid_route::key_raw(v, a.bias ? a.bias[e] : 0.0f);
    }
    if (bad > 0) atomicAdd(a.cnt + route_nan_word(a.max_e), bad);
    __syncthreads();
    int32_t* const sel = a.sel + (int64_t)tok * a.ne;
    float* const sw = a.sw + (int64_t)tok * a.ne;
    for (int k = 0; k < a.ne; k++) {
        const int gi = route_argmax256(keys, a.E, wval, widx);
        if (tid == 0) {
            sel[k] = gi;
            sw[k] = scs[gi];
            keys[gi] = -INFINITY;
            atomicAdd(a.cnt + gi, 1);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_kolibri_moe_sum(KolibriMoeSumPfArgs a) {
    __shared__ int s_row[16];
    __shared__ float s_sw[16];
    const int tok = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (tid < a.ne) {
        s_row[tid] = a.rowmap[(int64_t)tok * a.ne + tid];
        s_sw[tid] = a.sw[(int64_t)tok * a.ne + tid];
    }
    __syncthreads();
    const int d4 = a.d >> 2;
    const float4* const sho4 = reinterpret_cast<const float4*>(a.sho + (int64_t)tok * a.d);
    float4* const y4 = reinterpret_cast<float4*>(a.y + (int64_t)tok * a.d);
    const float4* const O4 = reinterpret_cast<const float4*>(a.O);
    for (int c = tid; c < d4; c += blockDim.x) {
        float4 acc = sho4[c];
        for (int k = 0; k < a.ne; k++) {
            const float w = s_sw[k];
            const float4 v = O4[(int64_t)s_row[k] * d4 + c];
            acc.x += w * v.x;
            acc.y += w * v.y;
            acc.z += w * v.z;
            acc.w += w * v.w;
        }
        y4[c] = acc;
    }
}

void launch_kolibri_blk_sum(const KolibriSparsePfArgs& a, hipStream_t st) {
    if (!a.owns_kv || !a.raw_k0 || !a.blk_sum || a.pblk <= 0) return;
    const int64_t blk0 = a.pos0 / a.pblk;
    const int64_t blk1 = (a.pos0 + a.n) / a.pblk;
    if (blk1 > blk0)
        hipLaunchKernelGGL(k_kolibri_blk_sum_emit, dim3((unsigned)(blk1 - blk0)), dim3(128), 0, st, a, blk0);
    const int raw_cap = a.pblk + MEGA_BMAX;
    const int b0 = a.n > raw_cap ? a.n - raw_cap : 0;
    if (a.n > b0) hipLaunchKernelGGL(k_kolibri_raw_k0_store, dim3((unsigned)(a.n - b0)), dim3(128), 0, st, a, b0);
}

void launch_kolibri_pool_stage(const KolibriSparsePfArgs& a, hipStream_t st) {
    if (!a.is_pool || !a.pool_mask || !a.blk_sum || a.pblk <= 0 || a.pblks <= 0) return;
    if (a.pos0 + a.n > (int64_t)a.pblks * a.pblk)
        hipLaunchKernelGGL(k_kolibri_pool_select, dim3((unsigned)a.n), dim3(256), 0, st, a);
}

}  // namespace

void launch_kolibri_sandwich16(const KolibriSandwichPfArgs& a, int n, hipStream_t st) {
    hipLaunchKernelGGL(k_kolibri_sandwich16, dim3(n), dim3(256), 0, st, a);
}

void launch_kolibri_sliding_prefill(const KolibriSlidingPfArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_kolibri_sliding_prep, dim3((unsigned)a.n), dim3(256), 0, st, a);
    if (!launch_kolibri_sliding_wmma(a, st))
        hipLaunchKernelGGL(k_kolibri_sliding_attn, dim3(a.n * a.nh), dim3(kWave), 0, st, a);
    const int b0 = a.n > a.rcap ? a.n - a.rcap : 0;
    hipLaunchKernelGGL(k_kolibri_sliding_store, dim3((a.n - b0) * a.nkv), dim3(kWave), 0, st, a, b0);
}

void launch_kolibri_sparse_prefill(const KolibriSparsePfArgs& a, hipStream_t st) {
    const int prep_blocks = a.n * (a.nh + (a.owns_kv ? a.nkv : 0));
    hipLaunchKernelGGL(k_kolibri_sparse_prep, dim3(prep_blocks), dim3(kWave), 0, st, a);
    launch_kolibri_blk_sum(a, st);
    launch_kolibri_pool_stage(a, st);
    if (a.pos0 + a.n > a.topk + kSink + kRecent) {
        if (launch_kolibri_sparse_score_wmma(a, st))
            hipLaunchKernelGGL(k_kolibri_sparse_radix, dim3((unsigned)a.n), dim3(256), 0, st, a);
        else
            hipLaunchKernelGGL(k_kolibri_sparse_select, dim3((unsigned)a.n), dim3(256), 0, st, a);
    }
    if (!launch_kolibri_sparse_attn_wmma(a, st))
        hipLaunchKernelGGL(k_kolibri_sparse_attn, dim3(a.n * a.nh), dim3(kWave), 0, st, a);
}

void launch_kolibri_route_raw(const KolibriRoutePfArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_kolibri_route_raw, dim3((unsigned)a.n), dim3(256), 0, st, a);
}

void launch_kolibri_moe_sum(const KolibriMoeSumPfArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_kolibri_moe_sum, dim3((unsigned)a.n), dim3(256), 0, st, a);
}

}  // namespace tona::gpu
