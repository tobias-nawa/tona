// Sigmoid+bias MoE router, squared-ReLU, latent fixed-point MoE combine, and plain GQA (HD=128 TC FA2 + decode)
// kernels. Architecture-agnostic pure math (no ArchId or model headers).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "backend/cuda/kernels/attn.h"
#include "backend/cuda/kernels/flash_attn_tc.h"
#include "backend/cuda/kernels/moe_ops.h"
#include "backend/cuda/kernels/ops.h"

namespace tona::cuda::kern {

__device__ __forceinline__ float nh_route_clean(float r) {
    return isnan(r) ? -FLT_MAX : fminf(fmaxf(r, -FLT_MAX), FLT_MAX);
}

__device__ __forceinline__ float nh_route_score(float r) { return 1.0f / (1.0f + expf(-nh_route_clean(r))); }

__device__ __forceinline__ float nh_route_key(float s, float bias) {
    const float k = s + bias;
    return isnan(k) ? -FLT_MAX : k;
}

__device__ __forceinline__ float nh_route_weight(float s, float sum, float scale) {
    constexpr float kMinSum = 6.103515625e-5f;
    return (s / fmaxf(sum, kMinSum)) * scale;
}

struct SigmoidRouterArgs {
    const float* logits;  // [nb, n_expert]
    const float* bias;    // [n_expert]
    int* out_ids;         // [nb, n_used]
    float* out_w;         // [nb, n_used]
    int* nan_rows;
    int n_expert;
    int n_used;
    float scale;
};

// Bit-exact sigmoid + bias top-k routing matching backend/route_policy.h (n_expert <= 512). Grid: (nb), block = 256.
static __global__ void k_router_sigmoid_topk(SigmoidRouterArgs a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = a.logits + static_cast<int64_t>(b) * a.n_expert;
    __shared__ float s_score[512];
    __shared__ float s_key[512];
    __shared__ uint8_t s_used[512];
    __shared__ int s_has_nan;
    if (tid == 0) s_has_nan = 0;
    __syncthreads();
    for (int e = tid; e < a.n_expert; e += blockDim.x) {
        const float r = row[e];
        if (isnan(r)) atomicOr(&s_has_nan, 1);
        const float sc = nh_route_score(r);
        s_score[e] = sc;
        s_key[e] = nh_route_key(sc, a.bias ? a.bias[e] : 0.0f);
        s_used[e] = 0;
    }
    __syncthreads();
    if (tid != 0) return;
    if (s_has_nan && a.nan_rows) atomicAdd(a.nan_rows, 1);
    int* ids = a.out_ids + static_cast<int64_t>(b) * a.n_used;
    float* ws = a.out_w + static_cast<int64_t>(b) * a.n_used;
    float sum = 0.0f;
    for (int k = 0; k < a.n_used; ++k) {
        int best = -1;
        float bv = -INFINITY;
        for (int e = 0; e < a.n_expert; ++e) {
            if (s_used[e]) continue;
            const float kv = s_key[e];
            if (best < 0 || kv > bv) {
                bv = kv;
                best = e;
            }
        }
        s_used[best] = 1;
        ids[k] = best;
        sum += s_score[best];
    }
    for (int k = 0; k < a.n_used; ++k) ws[k] = nh_route_weight(s_score[ids[k]], sum, a.scale);
}

static __global__ void k_relu_sq(const float* __restrict__ in, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = in[i];
    out[i] = (v > 0.0f) ? (v * v) : 0.0f;
}

static __global__ void k_relu_sq_to_f16(const float* __restrict__ in, __half* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = in[i];
    out[i] = __float2half_rn((v > 0.0f) ? (v * v) : 0.0f);
}

struct LatentCombineArgs {
    float* y_lat;            // [nb, lat] output
    const float* exp_down;   // [n_work, lat]
    const float* exp_w;      // [nb, n_used]
    const int* tok_map;      // optional [nb, n_used]: >=0 GPU work index, -1 CPU
    const int64_t* cpu_fix;  // optional [nb, lat]
    int lat;
    int n_used;
};

// Fixed-point int64_t combine of GPU + CPU experts in latent space (placement-invariant bit-identity). Grid: (nb), 256.
static __global__ void k_latent_moe_combine(LatentCombineArgs a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* wb = a.exp_w + static_cast<int64_t>(b) * a.n_used;
    const int* tmap = a.tok_map ? (a.tok_map + static_cast<int64_t>(b) * a.n_used) : nullptr;
    const int64_t* cfix = a.cpu_fix ? (a.cpu_fix + static_cast<int64_t>(b) * a.lat) : nullptr;
    float* yb = a.y_lat + static_cast<int64_t>(b) * a.lat;
    for (int i = tid; i < a.lat; i += blockDim.x) {
        int64_t acc = cfix ? cfix[i] : 0;
        for (int k = 0; k < a.n_used; ++k) {
            const int widx = tmap ? tmap[k] : (b * a.n_used + k);
            if (widx >= 0) acc += det_to_fix(wb[k] * a.exp_down[static_cast<int64_t>(widx) * a.lat + i]);
        }
        yb[i] = det_from_fix(acc);
    }
}

struct KvStorePlainArgs {
    const float* k_in;
    const float* v_in;
    __half* kv_k;
    __half* kv_v;
    const StepParams* step;
    int n_kv;
    int hd;
};

// Store plain F16 K/V rows (no RoPE, no QK-norm) into kv_k/kv_v at step->pos + b. Grid: (n_kv, nb), block = 128.
static __global__ void k_kv_store_plain(KvStorePlainArgs a) {
    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    const int pos = a.step->pos + b;
    const int64_t src_off = (static_cast<int64_t>(b) * a.n_kv + kvh) * a.hd;
    const int64_t dst_off = (static_cast<int64_t>(pos) * a.n_kv + kvh) * a.hd;
    for (int i = threadIdx.x; i < a.hd; i += blockDim.x) {
        a.kv_k[dst_off + i] = __float2half_rn(a.k_in[src_off + i]);
        a.kv_v[dst_off + i] = __float2half_rn(a.v_in[src_off + i]);
    }
}

__device__ __forceinline__ void gqa_accum_row_4(const __half2* kh, const __half2* vh, const float (&qr)[4],
                                                float& m_max, float& l_sum, float (&acc)[4]) {
    float dot = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float2 kf = __half22float2(kh[p]);
        dot = fmaf(qr[2 * p], kf.x, fmaf(qr[2 * p + 1], kf.y, dot));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    float p = 0.0f;
    if (dot > m_max) {
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - dot);
        l_sum = l_sum * alpha + 1.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] *= alpha;
        m_max = dot;
        p = 1.0f;
    } else {
        p = expf(dot - m_max);
        l_sum += p;
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const float2 vf = __half22float2(vh[q]);
        acc[2 * q] = fmaf(p, vf.x, acc[2 * q]);
        acc[2 * q + 1] = fmaf(p, vf.y, acc[2 * q + 1]);
    }
}

// Split-K FlashDecoding GQA for HD = 128, fixed kAttnSplits = 64. Grid: (kAttnSplits, n_kv, nb), blk =
// (n_head/n_kv)*32.
template <int TileC>
static __global__ void k_gqa_split_128(AttnDecodeArgs a) {
    constexpr int HD = 128;
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int b = blockIdx.z;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * group + warp;
    const int ctx_b = a.step->pos + b + 1;
    const int per_split = (ctx_b + kAttnSplits - 1) / kAttnSplits;
    const int c0 = split * per_split;
    const int c1 = min(ctx_b, c0 + per_split);
    const int64_t slot = (static_cast<int64_t>(b) * a.n_head + qh) * kAttnSplits + split;
    if (c0 >= c1) {
        if (lane == 0) {
            a.part_ml[slot * 2] = -INFINITY;
            a.part_ml[slot * 2 + 1] = 0.0f;
        }
        return;
    }
    const float qscale = rsqrtf(128.0f);
    float qr[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* qptr = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * HD + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = qptr[i] * qscale;

    __shared__ __half s_k[TileC][HD];
    __shared__ __half s_v[TileC][HD];
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int base = c0; base < c1; base += TileC) {
        const int cnt = min(TileC, c1 - base);
        stage_f16_tile<HD, TileC>(a, kvh, base, cnt, s_k, s_v);
        __syncthreads();
        for (int t = 0; t < cnt; ++t) {
            gqa_accum_row_4(reinterpret_cast<const __half2*>(&s_k[t][lane * 4]),
                            reinterpret_cast<const __half2*>(&s_v[t][lane * 4]), qr, m_max, l_sum, acc);
        }
        __syncthreads();
    }
    float* po = a.part_o + slot * HD + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) po[i] = acc[i];
    if (lane == 0) {
        a.part_ml[slot * 2] = m_max;
        a.part_ml[slot * 2 + 1] = l_sum;
    }
}

static __global__ void k_gqa_combine_128(AttnDecodeArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int i = threadIdx.x;
    if (i >= 128) return;
    const int64_t base = (static_cast<int64_t>(b) * a.n_head + qh) * kAttnSplits;
    float gm = -INFINITY;
    for (int s = 0; s < kAttnSplits; ++s) gm = fmaxf(gm, a.part_ml[(base + s) * 2]);
    float gl = 0.0f;
    float go = 0.0f;
    for (int s = 0; s < kAttnSplits; ++s) {
        const float ms = a.part_ml[(base + s) * 2];
        const float ls = a.part_ml[(base + s) * 2 + 1];
        if (ls <= 0.0f) continue;
        const float w = expf(ms - gm);
        gl += ls * w;
        go = fmaf(a.part_o[(base + s) * 128 + i], w, go);
    }
    a.out[(static_cast<int64_t>(b) * a.n_head + qh) * 128 + i] = (gl > 0.0f) ? (go / gl) : 0.0f;
}

// General single-warp causal GQA fallback for arbitrary head_dim (mini-models). Grid: (n_head, nb), block = 32.
static __global__ void k_gqa_plain_gen(AttnDecodeArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int lane = threadIdx.x;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int ctx_b = a.step->pos + b + 1;
    const float qscale = rsqrtf(static_cast<float>(a.head_dim));
    const float* qp = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * a.head_dim;
    float* op = a.out + (static_cast<int64_t>(b) * a.n_head + qh) * a.head_dim;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int i = lane; i < a.head_dim; i += 32) op[i] = 0.0f;
    for (int t = 0; t < ctx_b; ++t) {
        const __half* kp = a.kv_k + (static_cast<int64_t>(t) * a.n_kv + kvh) * a.head_dim;
        const __half* vp = a.kv_v + (static_cast<int64_t>(t) * a.n_kv + kvh) * a.head_dim;
        float dot = 0.0f;
        for (int i = lane; i < a.head_dim; i += 32) dot = fmaf(qp[i] * qscale, __half2float(kp[i]), dot);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float p = 0.0f;
        if (dot > m_max) {
            const float al = (m_max == -INFINITY) ? 0.0f : expf(m_max - dot);
            l_sum = l_sum * al + 1.0f;
            for (int i = lane; i < a.head_dim; i += 32) op[i] *= al;
            m_max = dot;
            p = 1.0f;
        } else {
            p = expf(dot - m_max);
            l_sum += p;
        }
        for (int i = lane; i < a.head_dim; i += 32) op[i] = fmaf(p, __half2float(vp[i]), op[i]);
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int i = lane; i < a.head_dim; i += 32) op[i] *= inv;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ int tc_swz128(int row, int col_half) { return (row << 7) | (col_half ^ ((row & 7) << 3)); }

__device__ __forceinline__ void tc_load_q_128(const AttnPrefillArgs& a, int q_base, int qh, __half* s_q) {
    constexpr float kScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;  // 1/sqrt(128) * log2(e)
    for (int idx = threadIdx.x; idx < 64 * 16; idx += 128) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        uint4 v{0, 0, 0, 0};
        const int qi = q_base + r;
        if (qi < a.n_tok) {
            const float* qp = a.q + (static_cast<int64_t>(qi) * a.n_head + qh) * 128 + c8;
            const float4 f0 = reinterpret_cast<const float4*>(qp)[0];
            const float4 f1 = reinterpret_cast<const float4*>(qp)[1];
            v.x = tc_pack_h2(f0.x * kScaleLog2, f0.y * kScaleLog2);
            v.y = tc_pack_h2(f0.z * kScaleLog2, f0.w * kScaleLog2);
            v.z = tc_pack_h2(f1.x * kScaleLog2, f1.y * kScaleLog2);
            v.w = tc_pack_h2(f1.z * kScaleLog2, f1.w * kScaleLog2);
        }
        *reinterpret_cast<uint4*>(&s_q[tc_swz128(r, c8)]) = v;
    }
}

__device__ __forceinline__ void tc_load_kv_128(const __half* kv, int kv_base, int cnt, int n_kv, int kvh,
                                               __half* s_kv) {
    for (int idx = threadIdx.x; idx < 32 * 16; idx += 128) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        uint4 v{0, 0, 0, 0};
        if (r < cnt)
            v = *reinterpret_cast<const uint4*>(kv + (static_cast<int64_t>(kv_base + r) * n_kv + kvh) * 128 + c8);
        *reinterpret_cast<uint4*>(&s_kv[tc_swz128(r, c8)]) = v;
    }
}

__device__ __forceinline__ void tc_softmax_pack_128(const float (&s)[4][4], float (&m_max)[2], float (&l_sum)[2],
                                                    float (&o)[16][4], uint32_t (&p_frag)[2][4]) {
    float mt0 = -INFINITY;
    float mt1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        mt0 = fmaxf(mt0, fmaxf(s[nt][0], s[nt][1]));
        mt1 = fmaxf(mt1, fmaxf(s[nt][2], s[nt][3]));
    }
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));
    const bool ok0 = (mt0 > -INFINITY);
    const bool ok1 = (mt1 > -INFINITY);
    if (ok0) {
        const float nm0 = fmaxf(m_max[0], mt0);
        const float al0 = (m_max[0] == -INFINITY) ? 0.0f : exp2f(m_max[0] - nm0);
        m_max[0] = nm0;
        l_sum[0] *= al0;
        if (al0 != 1.0f) {
#pragma unroll
            for (int d = 0; d < 16; ++d) o[d][0] *= al0, o[d][1] *= al0;
        }
    }
    if (ok1) {
        const float nm1 = fmaxf(m_max[1], mt1);
        const float al1 = (m_max[1] == -INFINITY) ? 0.0f : exp2f(m_max[1] - nm1);
        m_max[1] = nm1;
        l_sum[1] *= al1;
        if (al1 != 1.0f) {
#pragma unroll
            for (int d = 0; d < 16; ++d) o[d][2] *= al1, o[d][3] *= al1;
        }
    }
    float ps0 = 0.0f;
    float ps1 = 0.0f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const float p0 = ok0 ? exp2f(s[nt][0] - m_max[0]) : 0.0f;
        const float p1 = ok0 ? exp2f(s[nt][1] - m_max[0]) : 0.0f;
        const float p2 = ok1 ? exp2f(s[nt][2] - m_max[1]) : 0.0f;
        const float p3 = ok1 ? exp2f(s[nt][3] - m_max[1]) : 0.0f;
        ps0 += p0 + p1;
        ps1 += p2 + p3;
        p_frag[nt >> 1][(nt & 1) << 1] = tc_pack_h2(p0, p1);
        p_frag[nt >> 1][((nt & 1) << 1) + 1] = tc_pack_h2(p2, p3);
    }
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
    ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
    ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
    l_sum[0] += ps0;
    l_sum[1] += ps1;
}

__device__ __forceinline__ void tc_qk_gemm_128(const __half* s_q, const __half* s_k, int warp, int lane,
                                               float (&s)[4][4]) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
    const int ar = warp * 16 + (lane & 15);
    const int ac_off = (lane >> 4) << 3;
    const int br_off = lane & 7;
    const int bc_off = ((lane >> 3) & 1) << 3;
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
        uint32_t af[4];
        tc_ldm_x4(af, tc_smem_u32(&s_q[tc_swz128(ar, k + ac_off)]));
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint32_t bf[2];
            tc_ldm_x2(bf, tc_smem_u32(&s_k[tc_swz128(nt * 8 + br_off, k + bc_off)]));
            tc_mma_m16n8k16(s[nt], af, bf);
        }
    }
}

__device__ __forceinline__ void tc_pv_gemm_128(const uint32_t (&p_frag)[2][4], const __half* s_v, int lane,
                                               float (&o)[16][4]) {
    const int vr_off = lane & 15;
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t bf[2];
            tc_ldm_x2_trans(bf, tc_smem_u32(&s_v[tc_swz128(kt * 16 + vr_off, dt * 8)]));
            tc_mma_m16n8k16(o[dt], p_frag[kt], bf);
        }
    }
}

__device__ __forceinline__ void tc_store_out_128(const AttnPrefillArgs& a, int q_base, int qh, int row0, int tid,
                                                 const float (&l_sum)[2], const float (&o)[16][4]) {
    const float inv0 = (l_sum[0] > 0.0f) ? (1.0f / l_sum[0]) : 0.0f;
    const float inv1 = (l_sum[1] > 0.0f) ? (1.0f / l_sum[1]) : 0.0f;
    const int r0 = q_base + row0;
    const int r1 = r0 + 8;
    float* op0 = (r0 < a.n_tok) ? (a.out + (static_cast<int64_t>(r0) * a.n_head + qh) * 128) : nullptr;
    float* op1 = (r1 < a.n_tok) ? (a.out + (static_cast<int64_t>(r1) * a.n_head + qh) * 128) : nullptr;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int c = dt * 8 + tid * 2;
        if (op0) op0[c] = o[dt][0] * inv0, op0[c + 1] = o[dt][1] * inv0;
        if (op1) op1[c] = o[dt][2] * inv1, op1[c + 1] = o[dt][3] * inv1;
    }
}

// Tensor-Core FlashAttention-2 (mma.sync.aligned.m16n8k16) for HD = 128 (24 KiB smem -> 4 blocks/SM on sm_120).
static __global__ void __launch_bounds__(128, 4) k_gqa_prefill_tc_128(AttnPrefillArgs a) {
    const int qh = blockIdx.x;
    const int q_base = blockIdx.y * 64;
    if (qh >= a.n_head || q_base >= a.n_tok) return;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    __shared__ __half s_q[64 * 128];
    __shared__ __half s_kv[32 * 128];
    tc_load_q_128(a, q_base, qh, s_q);
    float o[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.0f;
    float m_max[2] = {-INFINITY, -INFINITY};
    float l_sum[2] = {0.0f, 0.0f};
    const int kv_end = a.pos0 + min(a.n_tok, q_base + 64);
    const int full_end = a.pos0 + q_base;
    const int qpos0 = a.pos0 + q_base + warp * 16 + gid;
    for (int kv_base = 0; kv_base < kv_end; kv_base += 32) {
        const int cnt = min(32, kv_end - kv_base);
        tc_load_kv_128(a.kv_k, kv_base, cnt, a.n_kv, kvh, s_kv);
        __syncthreads();
        float s[4][4];
        tc_qk_gemm_128(s_q, s_kv, warp, lane, s);
        __syncthreads();
        tc_load_kv_128(a.kv_v, kv_base, cnt, a.n_kv, kvh, s_kv);
        if (kv_base + 31 > full_end) tc_apply_causal(s, qpos0, kv_base, tid);
        uint32_t p_frag[2][4];
        tc_softmax_pack_128(s, m_max, l_sum, o, p_frag);
        __syncthreads();
        tc_pv_gemm_128(p_frag, s_kv, lane, o);
        __syncthreads();
    }
    tc_store_out_128(a, q_base, qh, warp * 16 + gid, tid, l_sum, o);
}

#else

static __global__ void k_gqa_prefill_tc_128(AttnPrefillArgs) {}

#endif

inline void launch_gqa_prefill_tc_128(const AttnPrefillArgs& a, cudaStream_t st) {
    dim3 grid(a.n_head, (a.n_tok + 63) / 64);
    k_gqa_prefill_tc_128<<<grid, 128, 0, st>>>(a);
}

}  // namespace tona::cuda::kern
