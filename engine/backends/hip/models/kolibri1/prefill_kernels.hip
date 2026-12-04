// Kolibri 1.1 prefill GPU kernels: sandwich RMSNorm, sliding-window ring attention, NVFP4 token-level sparse
// attention, raw-logit sigmoid+bias routing, and ungated MoE sum.
#include <hip/hip_runtime.h>

#include <cmath>

#include "backends/hip/kernels/prefill_check.h"
#include "backends/hip/models/kolibri1/nvfp4_dev.h"
#include "backends/hip/models/kolibri1/prefill.h"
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
    return sm[0];
}

__global__ void k_kolibri_sandwich16(KolibriSandwichPfArgs a) {
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x;
    __shared__ float sm[8];
    float* R = a.R + (int64_t)row * a.d;
    const float* y = a.y ? a.y + (int64_t)row * a.d : nullptr;
    float y_scale = 1.0f;
    if (y && a.w_post) {
        float ss = 0.0f;
        for (int i = tid; i < a.d; i += blockDim.x) ss += y[i] * y[i];
        y_scale = pf_reduce_rms(ss, a.d, a.eps, sm, tid);
    }
    float ss_r = 0.0f;
    for (int i = tid; i < a.d; i += blockDim.x) {
        const float add = y ? (a.w_post ? y[i] * y_scale * a.w_post[i] : y[i]) : 0.0f;
        const float v = R[i] + add;
        R[i] = v;
        ss_r += v * v;
    }
    if (!a.w_next || !a.out16) return;
    const float r_scale = pf_reduce_rms(ss_r, a.d, a.eps, sm, tid);
    _Float16* out = a.out16 + (int64_t)row * a.d;
    for (int i = tid; i < a.d; i += blockDim.x) out[i] = (_Float16)(R[i] * r_scale * a.w_next[i]);
}

__global__ void k_kolibri_sliding_prep(KolibriSlidingPfArgs a) {
    const int id = (int)blockIdx.x, lane = (int)threadIdx.x;
    const int total_q = a.n * a.nh;
    if (id < total_q) {
        const int b = id / a.nh, h = id % a.nh;
        pf_norm_head128(a.q + ((int64_t)b * a.nh + h) * 128, a.q_norm, {a.eps, a.rope_base, a.pos0 + b, true}, lane);
    } else {
        const int kid = id - total_q, b = kid / a.nkv, h = kid % a.nkv;
        float* kh = a.k + ((int64_t)b * a.nkv + h) * 128;
        pf_norm_head128(kh, a.k_norm, {a.eps, a.rope_base, a.pos0 + b, true}, lane);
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
        if (lane == 0) {
            uint8_t* row = a.kv + (a.pos0 + b) * kv_stride;
            kolibri::nvfp4_pack_head(kh, row + (int64_t)h * kolibri::kNvfp4HeadBytes);
            kolibri::nvfp4_pack_head(vh, row + (int64_t)(a.nkv + h) * kolibri::kNvfp4HeadBytes);
        }
    }
}

__global__ void k_kolibri_sparse_blk_sum(KolibriSparsePfArgs a) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || !a.owns_kv || !a.raw_k0 || !a.blk_sum || a.pblk <= 0) return;
    const int raw_cap = a.pblk + MEGA_BMAX;
    for (int b = 0; b < a.n; b++) {
        const int64_t pos = a.pos0 + b;
        const float* kh = a.k + (int64_t)b * a.nkv * 128;
        float* dst = a.raw_k0 + (pos % raw_cap) * 128;
        for (int i = 0; i < 128; i++) dst[i] = kh[i];
        if ((pos + 1) % a.pblk == 0) {
            float mean[128];
            const float inv = 1.0f / (float)a.pblk;
            const int64_t start = pos - a.pblk + 1;
            for (int i = 0; i < 128; i++) {
                float acc = 0.0f;
                for (int j = 0; j < a.pblk; j++) acc += a.raw_k0[((start + j) % raw_cap) * 128 + i];
                mean[i] = acc * inv;
            }
            kolibri::nvfp4_pack_head(mean, a.blk_sum + (pos / a.pblk) * kolibri::kNvfp4HeadBytes);
        }
    }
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
    const uint8_t* sel = all_keys ? nullptr : a.pool_mask + (int64_t)b * a.max_ctx;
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
    uint8_t* sel = a.pool_mask + (int64_t)b * a.max_ctx;
    const int lo = kSink, hi = n_keys - kRecent;
    for (int j = tid; j < n_keys; j += nt) sel[j] = (j < lo || j >= hi) ? 1 : 0;
    for (int j = lo + tid; j < hi; j += nt) {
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

__global__ void k_kolibri_route_raw(KolibriRoutePfArgs a) {
    const int tok = (int)blockIdx.x;
    if (threadIdx.x != 0 || tok >= a.n) return;
    const float* r = a.rl + (int64_t)tok * a.E;
    int32_t* sel = a.sel + (int64_t)tok * a.ne;
    float* sw = a.sw + (int64_t)tok * a.ne;
    int bad = 0;
    float keys[512];
    float scs[512];
    for (int e = 0; e < a.E; e++) {
        const float v = r[e];
        bad += !(v == v) || v == INFINITY;
        scs[e] = tona::backend::sigmoid_route::score(v);
        keys[e] = tona::backend::sigmoid_route::key_raw(v, a.bias ? a.bias[e] : 0.0f);
    }
    if (bad > 0) atomicAdd(a.cnt + route_nan_word(a.max_e), 1);
    for (int k = 0; k < a.ne; k++) {
        int best = 0;
        float bv = -INFINITY;
        for (int e = 0; e < a.E; e++)
            if (keys[e] > bv) bv = keys[e], best = e;
        sel[k] = best;
        sw[k] = scs[best];
        keys[best] = -INFINITY;
        atomicAdd(a.cnt + best, 1);
    }
}

__global__ void k_kolibri_moe_sum(KolibriMoeSumPfArgs a) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)a.n * a.d;
    if (idx >= total) return;
    const int tok = (int)(idx / a.d), col = (int)(idx % a.d);
    float acc = a.sho[idx];
    for (int k = 0; k < a.ne; k++) {
        const int r = a.rowmap[(int64_t)tok * a.ne + k];
        acc += a.sw[(int64_t)tok * a.ne + k] * a.O[(int64_t)r * a.d + col];
    }
    a.y[idx] = acc;
}

}  // namespace

void launch_kolibri_sandwich16(const KolibriSandwichPfArgs& a, int n, hipStream_t st) {
    hipLaunchKernelGGL(k_kolibri_sandwich16, dim3(n), dim3(256), 0, st, a);
}

void launch_kolibri_sliding_prefill(const KolibriSlidingPfArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_kolibri_sliding_prep, dim3(a.n * (a.nh + a.nkv)), dim3(kWave), 0, st, a);
    hipLaunchKernelGGL(k_kolibri_sliding_attn, dim3(a.n * a.nh), dim3(kWave), 0, st, a);
    const int b0 = a.n > a.rcap ? a.n - a.rcap : 0;
    hipLaunchKernelGGL(k_kolibri_sliding_store, dim3((a.n - b0) * a.nkv), dim3(kWave), 0, st, a, b0);
}

void launch_kolibri_sparse_prefill(const KolibriSparsePfArgs& a, hipStream_t st) {
    const int prep_blocks = a.n * (a.nh + (a.owns_kv ? a.nkv : 0));
    hipLaunchKernelGGL(k_kolibri_sparse_prep, dim3(prep_blocks), dim3(kWave), 0, st, a);
    if (a.owns_kv) hipLaunchKernelGGL(k_kolibri_sparse_blk_sum, dim3(1), dim3(1), 0, st, a);
    if (a.pos0 + a.n > a.topk + kSink + kRecent)
        hipLaunchKernelGGL(k_kolibri_sparse_select, dim3(a.n), dim3(256), 0, st, a);
    hipLaunchKernelGGL(k_kolibri_sparse_attn, dim3(a.n * a.nh), dim3(kWave), 0, st, a);
}

void launch_kolibri_route_raw(const KolibriRoutePfArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_kolibri_route_raw, dim3(a.n), dim3(1), 0, st, a);
}

void launch_kolibri_moe_sum(const KolibriMoeSumPfArgs& a, hipStream_t st) {
    const int64_t total = (int64_t)a.n * a.d;
    hipLaunchKernelGGL(k_kolibri_moe_sum, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, st, a);
}

}  // namespace tona::gpu
