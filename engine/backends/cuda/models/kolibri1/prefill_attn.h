// Kolibri 1.1 CUDA batched prefill kernels: fused sandwich RMSNorm->FP16, contiguous sliding-window KV staging +
// GQA-12 shared-KV sliding attention, and GQA-12 shared-KV NVFP4 sparse attention + block-16 flush.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/models/kolibri1/kernels_norm_moe.h"
#include "backends/cuda/models/kolibri1/kernels_sliding.h"
#include "backends/cuda/models/kolibri1/kernels_sparse.h"

namespace tona::cuda::kolibri {

struct SandwichF16Args {
    float* r_io;
    const float* y_in;
    const float* post_w;
    const float* next_w;
    __half* out16;
    int d;
    float eps;
};

// Fused sandwich RMSNorm -> FP16 output (supports arbitrary n tokens). Grid: (n), blockDim = 256.
static __global__ void k_kolibri_sandwich_f16(SandwichF16Args a) {
    const int b = blockIdx.x, tid = threadIdx.x;
    const int64_t off = static_cast<int64_t>(b) * a.d;
    float* ro = a.r_io + off;
    __shared__ float smem[8];
    float inv_post = 0.0f;
    const float* yi = a.y_in ? (a.y_in + off) : nullptr;
    if (yi) {
        float sy = 0.0f;
        for (int i = tid; i < a.d; i += blockDim.x) sy = fmaf(yi[i], yi[i], sy);
        inv_post = rsqrtf(block_reduce_sum(sy, smem) / static_cast<float>(a.d) + a.eps);
    }
    float sr = 0.0f;
    for (int i = tid; i < a.d; i += blockDim.x) {
        float rv = ro[i];
        if (yi) rv += yi[i] * inv_post * (a.post_w ? a.post_w[i] : 1.0f);
        ro[i] = rv;
        sr = fmaf(rv, rv, sr);
    }
    if (!a.out16) return;
    const float inv_r = rsqrtf(block_reduce_sum(sr, smem) / static_cast<float>(a.d) + a.eps);
    __half* o16 = a.out16 + off;
    for (int i = tid; i < a.d; i += blockDim.x) {
        o16[i] = __float2half_rn(ro[i] * inv_r * (a.next_w ? a.next_w[i] : 1.0f));
    }
}

struct RingPfArgs {
    __half* ring;
    __half* pf_k;
    __half* pf_v;
    int64_t pos;
    int count;
    int total;
    int nkv;
    int rcap;
};

// Copy previous `count` ring entries into contiguous pf_k/pf_v [count + n, nkv, 128]. Grid: (nkv, count), 128 thr.
static __global__ void k_kolibri_ring_to_pf(RingPfArgs a) {
    const int kh = blockIdx.x, j = blockIdx.y, tid = threadIdx.x;
    const int slot = static_cast<int>((a.pos - a.count + j) % a.rcap);
    const int64_t src = (static_cast<int64_t>(slot) * 2 * a.nkv) * 128;
    const int64_t dst = (static_cast<int64_t>(j) * a.nkv + kh) * 128;
    a.pf_k[dst + tid] = a.ring[src + static_cast<int64_t>(kh) * 128 + tid];
    a.pf_v[dst + tid] = a.ring[src + static_cast<int64_t>(a.nkv + kh) * 128 + tid];
}

// Copy final `count` entries of pf_k/pf_v back into ring. Grid: (nkv, count), 128 thr.
static __global__ void k_kolibri_pf_to_ring(RingPfArgs a) {
    const int kh = blockIdx.x, j = blockIdx.y, tid = threadIdx.x;
    const int slot = static_cast<int>((a.pos - a.count + j) % a.rcap);
    const int64_t src = (static_cast<int64_t>(a.total - a.count + j) * a.nkv + kh) * 128;
    const int64_t dst = (static_cast<int64_t>(slot) * 2 * a.nkv) * 128;
    a.ring[dst + static_cast<int64_t>(kh) * 128 + tid] = a.pf_k[src + tid];
    a.ring[dst + static_cast<int64_t>(a.nkv + kh) * 128 + tid] = a.pf_v[src + tid];
}

struct SlidePrepPfArgs {
    float* q;
    const float* q_norm;
    const float* k;
    const float* k_norm;
    const float* v;
    __half* pf_k;
    __half* pf_v;
    int64_t pos0;
    int prev, nh, nkv;
    float eps, base;
};

// RMSNorm + NeoX RoPE for sliding prefill: Q in-place, K/V -> pf_k/pf_v[prev + b]. Grid: (nh + nkv, n), 128 thr.
static __global__ void k_kolibri_sliding_prep_pf(SlidePrepPfArgs a) {
    const int blk = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int pos = static_cast<int>(a.pos0) + b;
    __shared__ float s_x[128];
    if (blk < a.nh) {
        float* qh = a.q + (static_cast<int64_t>(b) * a.nh + blk) * 128;
        head_rmsnorm_neox_128(qh, a.q_norm, s_x, pos, a.eps, a.base);
        qh[tid] = s_x[tid];
        return;
    }
    const int kh = blk - a.nh;
    const float* kin = a.k + (static_cast<int64_t>(b) * a.nkv + kh) * 128;
    const float* vin = a.v + (static_cast<int64_t>(b) * a.nkv + kh) * 128;
    head_rmsnorm_neox_128(kin, a.k_norm, s_x, pos, a.eps, a.base);
    const int64_t dst = (static_cast<int64_t>(a.prev + b) * a.nkv + kh) * 128;
    a.pf_k[dst + tid] = __float2half_rn(s_x[tid]);
    a.pf_v[dst + tid] = __float2half_rn(vin[tid]);
}

struct SlideAttnPfArgs {
    const float* q;
    const __half* pf_k;
    const __half* pf_v;
    __half* out16;
    int prev, n, nh, nkv, win;
    float scale;
};

__device__ __forceinline__ void slide_pf_step(const float (&qr)[4], float (&acc)[4], float& m_max, float& l_sum,
                                              float2 ka, float2 kb, float2 va, float2 vb) {
    float dot = fmaf(qr[0], ka.x, fmaf(qr[1], ka.y, fmaf(qr[2], kb.x, qr[3] * kb.y)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    const float nm = fmaxf(m_max, dot);
    const float al = (m_max == -INFINITY) ? 0.0f : __expf(m_max - nm);
    const float pw = __expf(dot - nm);
    l_sum = l_sum * al + pw;
    m_max = nm;
    acc[0] = fmaf(pw, va.x, acc[0] * al);
    acc[1] = fmaf(pw, va.y, acc[1] * al);
    acc[2] = fmaf(pw, vb.x, acc[2] * al);
    acc[3] = fmaf(pw, vb.y, acc[3] * al);
}

__device__ __forceinline__ void slide_pf_write(const SlideAttnPfArgs& a, int qh, int t_base, int lane,
                                               const float (&acc)[4][4], const float (&l_sum)[4]) {
    for (int s = 0; s < 4; ++s) {
        const int b = t_base + s;
        if (b >= a.n) continue;
        const float inv = (l_sum[s] > 0.0f) ? (1.0f / l_sum[s]) : 0.0f;
        __half* dst = a.out16 + (static_cast<int64_t>(b) * a.nh + qh) * 128 + lane * 4;
        dst[0] = __float2half_rn(acc[s][0] * inv), dst[1] = __float2half_rn(acc[s][1] * inv);
        dst[2] = __float2half_rn(acc[s][2] * inv), dst[3] = __float2half_rn(acc[s][3] * inv);
    }
}

// GQA-12 shared-KV tiled sliding-window prefill attention (4 tokens x 12 Q heads reuse each KV tile).
// Grid: (nkv, (n + 3) / 4), blockDim = 384 (12 warps = 12 Q heads per KV head; 4 dims/lane).
static __global__ void k_kolibri_sliding_attn_pf(SlideAttnPfArgs a) {
    constexpr int kTile = 32;
    const int kvh = blockIdx.x, t_base = blockIdx.y * 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gqa = a.nh / a.nkv, qh = kvh * gqa + warp;
    const bool valid_h = warp < gqa;

    float qr[4][4] = {}, acc[4][4] = {};
    float m_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_h) {
        for (int s = 0; s < 4; ++s) {
            const int b = t_base + s;
            if (b >= a.n) continue;
            const float4 q4 =
                *reinterpret_cast<const float4*>(a.q + (static_cast<int64_t>(b) * a.nh + qh) * 128 + lane * 4);
            qr[s][0] = q4.x * a.scale, qr[s][1] = q4.y * a.scale, qr[s][2] = q4.z * a.scale, qr[s][3] = q4.w * a.scale;
        }
    }

    const int k_start = max(0, a.prev + t_base - a.win + 1);
    const int k_end = min(a.prev + a.n, a.prev + t_base + 4);
    __shared__ __half s_k[kTile][128], s_v[kTile][128];

    for (int kt = k_start; kt < k_end; kt += kTile) {
        const int cnt = min(kTile, k_end - kt);
        for (int idx = threadIdx.x; idx < cnt * 32; idx += blockDim.x) {
            const int r = idx >> 5, c4 = (idx & 31) * 4;
            const int64_t src = (static_cast<int64_t>(kt + r) * a.nkv + kvh) * 128 + c4;
            *reinterpret_cast<uint2*>(&s_k[r][c4]) = *reinterpret_cast<const uint2*>(a.pf_k + src);
            *reinterpret_cast<uint2*>(&s_v[r][c4]) = *reinterpret_cast<const uint2*>(a.pf_v + src);
        }
        __syncthreads();
        if (valid_h) {
            for (int r = 0; r < cnt; ++r) {
                const int kpos = kt + r;
                const uint2 kv = *reinterpret_cast<const uint2*>(&s_k[r][lane * 4]);
                const uint2 vv = *reinterpret_cast<const uint2*>(&s_v[r][lane * 4]);
                const float2 ka = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
                const float2 kb = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
                const float2 va = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
                const float2 vb = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int b = t_base + s, qpos = a.prev + b;
                    if (b < a.n && kpos <= qpos && kpos >= qpos - a.win + 1)
                        slide_pf_step(qr[s], acc[s], m_max[s], l_sum[s], ka, kb, va, vb);
                }
            }
        }
        __syncthreads();
    }
    if (valid_h) slide_pf_write(a, qh, t_base, lane, acc, l_sum);
}

// Sparse prefill: flush completed pblk-token summaries using prefix raw_k0 + current chunk pf_k0 [n, 128].
// Grid: (n), blockDim = 128.
static __global__ void k_kolibri_sparse_flush_pf(const float* raw_k0, const float* pf_k0, uint8_t* blk_sum,
                                                 int64_t pos0, int pblk, int raw_cap) {
    const int b = blockIdx.x, tid = threadIdx.x;
    const int pos = static_cast<int>(pos0) + b;
    if (((pos + 1) % pblk) != 0) return;
    __shared__ float s_mean[128];
    const int t0 = pos - pblk + 1;
    float acc = 0.0f;
    for (int j = 0; j < pblk; ++j) {
        const int p = t0 + j;
        if (p < static_cast<int>(pos0)) {
            acc += raw_k0[static_cast<int64_t>(p % raw_cap) * 128 + tid];
        } else {
            acc += pf_k0[static_cast<int64_t>(p - static_cast<int>(pos0)) * 128 + tid];
        }
    }
    s_mean[tid] = acc / static_cast<float>(pblk);
    __syncthreads();
    if (tid == 0) nvfp4_pack_head(s_mean, blk_sum + static_cast<int64_t>(pos / pblk) * kNvfp4HeadBytes);
}

// Copy trailing `keep` entries of pf_k0 into raw_k0 ring for subsequent decode continuation. Grid: (keep), 128 thr.
static __global__ void k_kolibri_pf_k0_to_raw(const float* pf_k0, float* raw_k0, int64_t pos0, int n, int keep,
                                              int raw_cap) {
    const int j = blockIdx.x, tid = threadIdx.x;
    const int b = n - keep + j;
    const int pos = static_cast<int>(pos0) + b;
    raw_k0[static_cast<int64_t>(pos % raw_cap) * 128 + tid] = pf_k0[static_cast<int64_t>(b) * 128 + tid];
}

struct SparsePrepPfArgs {
    float* q;
    const float* q_norm;
    const float* k;
    const float* k_norm;
    const float* v;
    uint8_t* kv;
    float* pf_k0;
    int64_t pos0;
    int nh, nkv, owns_kv;
    float eps;
};

// Sparse prep for prefill: writes normalized K head 0 to pf_k0 [n, 128] instead of wrapping raw_k0.
// Grid: (nh + (owns_kv ? nkv : 0), n), blockDim = 128.
static __global__ void k_kolibri_sparse_prep_pf(SparsePrepPfArgs a) {
    const int blk = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int pos = static_cast<int>(a.pos0) + b;
    __shared__ float s_x[128];
    if (blk < a.nh) {
        float* qh = a.q + (static_cast<int64_t>(b) * a.nh + blk) * 128;
        head_rmsnorm_nope_128(qh, a.q_norm, s_x, a.eps);
        qh[tid] = s_x[tid];
        return;
    }
    if (!a.owns_kv) return;
    const int kh = blk - a.nh;
    const float* kin = a.k + (static_cast<int64_t>(b) * a.nkv + kh) * 128;
    const float* vin = a.v + (static_cast<int64_t>(b) * a.nkv + kh) * 128;
    head_rmsnorm_nope_128(kin, a.k_norm, s_x, a.eps);
    if (kh == 0 && a.pf_k0) a.pf_k0[static_cast<int64_t>(b) * 128 + tid] = s_x[tid];
    if (tid == 0) {
        const int64_t kv_stride = static_cast<int64_t>(2) * a.nkv * kNvfp4HeadBytes;
        uint8_t* row = a.kv + static_cast<int64_t>(pos) * kv_stride;
        nvfp4_pack_head(s_x, row + static_cast<int64_t>(kh) * kNvfp4HeadBytes);
        nvfp4_pack_head(vin, row + static_cast<int64_t>(a.nkv + kh) * kNvfp4HeadBytes);
    }
}

struct SparseAttnPfArgs {
    const float* q;
    const uint8_t* kv;
    const int32_t* cells;
    const int32_t* n_cells;
    __half* out16;
    int nh, nkv;
    float scale;
};

// GQA-12 shared-KV NVFP4 sparse attention -> FP16 output: 12 warps unpack each NVFP4 K/V head ONCE into smem.
// Grid: (nkv, n), blockDim = 384 (12 warps).
static __global__ void k_kolibri_sparse_attn_pf(SparseAttnPfArgs a) {
    const int kvh = blockIdx.x, b = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gqa = a.nh / a.nkv, qh = kvh * gqa + warp;
    const bool valid_h = warp < gqa;
    const int nc = a.n_cells[b];
    const int32_t* cl = a.cells + static_cast<int64_t>(b) * kKolibriMaxCells;
    const int64_t kv_stride = static_cast<int64_t>(2) * a.nkv * kNvfp4HeadBytes;

    float qr[4] = {}, acc[4] = {};
    if (valid_h) {
        const float4 q4 =
            *reinterpret_cast<const float4*>(a.q + (static_cast<int64_t>(b) * a.nh + qh) * 128 + lane * 4);
        qr[0] = q4.x * a.scale, qr[1] = q4.y * a.scale, qr[2] = q4.z * a.scale, qr[3] = q4.w * a.scale;
    }
    __shared__ float s_k[128], s_v[128];
    float m_max = -INFINITY, l_sum = 0.0f;
    for (int i = 0; i < nc; ++i) {
        const uint8_t* row = a.kv + static_cast<int64_t>(cl[i]) * kv_stride;
        if (threadIdx.x < 128) {
            s_k[threadIdx.x] = nvfp4_read_val(row + static_cast<int64_t>(kvh) * kNvfp4HeadBytes, threadIdx.x);
            s_v[threadIdx.x] = nvfp4_read_val(row + static_cast<int64_t>(a.nkv + kvh) * kNvfp4HeadBytes, threadIdx.x);
        }
        __syncthreads();
        if (valid_h) {
            const float4 k4 = *reinterpret_cast<const float4*>(s_k + lane * 4);
            float dot = fmaf(qr[0], k4.x, fmaf(qr[1], k4.y, fmaf(qr[2], k4.z, qr[3] * k4.w)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            const float nm = fmaxf(m_max, dot);
            const float al = (m_max == -INFINITY) ? 0.0f : __expf(m_max - nm);
            const float pw = __expf(dot - nm);
            l_sum = l_sum * al + pw;
            m_max = nm;
            const float4 v4 = *reinterpret_cast<const float4*>(s_v + lane * 4);
            acc[0] = fmaf(pw, v4.x, acc[0] * al), acc[1] = fmaf(pw, v4.y, acc[1] * al);
            acc[2] = fmaf(pw, v4.z, acc[2] * al), acc[3] = fmaf(pw, v4.w, acc[3] * al);
        }
        __syncthreads();
    }
    if (!valid_h) return;
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __half* dst = a.out16 + (static_cast<int64_t>(b) * a.nh + qh) * 128 + lane * 4;
    dst[0] = __float2half_rn(acc[0] * inv), dst[1] = __float2half_rn(acc[1] * inv);
    dst[2] = __float2half_rn(acc[2] * inv), dst[3] = __float2half_rn(acc[3] * inv);
}

// Convert fixed-point MoE accumulator + shared expert output -> y_f32 [n, d].
static __global__ void k_kolibri_moe_fix_add(const int64_t* acc, const float* sh_d, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = kern::det_from_fix(acc[i]) + sh_d[i];
}

}  // namespace tona::cuda::kolibri
