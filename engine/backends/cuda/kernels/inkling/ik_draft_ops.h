// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA kernels for the Inkling-2-Mini DSpark drafter (3-layer non-causal GQA backbone with per-layer target feature
// mixing + RNN Markov head). All sums in FP32; single-pass GPU argmax + softmax max-prob over the 200K vocab.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/inkling/ik_common.h"

namespace tona::cuda {

constexpr int kIkDraftHd = 128;
constexpr int kIkDraftTaps = 4;
constexpr int kIkDraftMarkovBlocks = 512;
constexpr int kIkDraftAttnSplits = 16;

// Copies src [nt][d] into dst [nt][n_taps][d] at tap slot `tap`. grid (ceil(nt*d / 256)), 256 threads
static __global__ void k_ik_copy_tap(const float* src, float* dst, int d, int n_taps, int tap, int nt) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)nt * d) return;
    const int t = (int)(idx / d), c = (int)(idx % d);
    dst[((int64_t)t * n_taps + tap) * d + c] = src[idx];
}

// Mixes feats [nt][4][d] with mix_w[4] and applies RMSNorm with norm_w[d] -> out [nt][d]. grid nt, 256 threads
static __global__ void k_ik_dspark_ctx_mix(const float* feats, const float* mix_w, const float* norm_w, float* out,
                                           int d, float eps) {
    __shared__ double red[8];
    const int t = blockIdx.x;
    const float* ft = feats + (int64_t)t * kIkDraftTaps * d;
    float* o = out + (int64_t)t * d;
    const float w0 = mix_w[0], w1 = mix_w[1], w2 = mix_w[2], w3 = mix_w[3];
    float sq = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = w0 * ft[i] + w1 * ft[d + i] + w2 * ft[2 * d + i] + w3 * ft[3 * d + i];
        o[i] = v;
        sq += v * v;
    }
    const double ss = ik_block_sum((double)sq, red);
    const float sc = 1.0f / sqrtf((float)(ss / d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) o[i] = o[i] * sc * norm_w[i];
}

struct IkDraftRopeArgs {
    float* x;
    const float* norm_w;
    __half* dst_kv;
    int n_head, ring;
    int64_t pos_start;
    float rope_base, eps;
};

// Per-head RMSNorm (hd=128) + NeoX RoPE on x [nt][n_head][128]. If dst_kv != null, writes F16 to cache[slot][h][128]
// instead of modifying x in place. grid (n_head, nt), 128 threads
static __global__ void k_ik_dspark_qk_rope(IkDraftRopeArgs a) {
    __shared__ float sm[kIkDraftHd];
    __shared__ double red[4];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    float* row = a.x + ((int64_t)t * a.n_head + h) * kIkDraftHd;
    const float v = row[i];
    const double ss = ik_block_sum((double)(v * v), red);
    const float sc = 1.0f / sqrtf((float)(ss / kIkDraftHd) + a.eps);
    sm[i] = v * sc * a.norm_w[i];
    __syncthreads();
    const int half = kIkDraftHd / 2;
    const int pair = i < half ? i : i - half;
    const double theta = (double)(a.pos_start + t) * pow((double)a.rope_base, -2.0 * pair / kIkDraftHd);
    const float c = (float)cos(theta), s = (float)sin(theta);
    const float va = sm[pair], vb = sm[pair + half];
    const float r = i < half ? (va * c - vb * s) : (va * s + vb * c);
    if (a.dst_kv) {
        const int64_t p = a.pos_start + t;
        const int64_t slot = a.ring > 0 ? (p % a.ring) : p;
        a.dst_kv[(slot * a.n_head + h) * kIkDraftHd + i] = __float2half(r);
    } else {
        row[i] = r;
    }
}

// Writes F32 V [nt][n_kv][128] to F16 cache[slot][h][128]. grid (n_kv, nt), 128 threads
static __global__ void k_ik_dspark_write_v(const float* v, __half* dst_kv, int n_kv, int64_t pos_start, int ring) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int64_t p = pos_start + t;
    const int64_t slot = ring > 0 ? (p % ring) : p;
    dst_kv[(slot * n_kv + h) * kIkDraftHd + i] = __float2half(v[((int64_t)t * n_kv + h) * kIkDraftHd + i]);
}

struct IkDraftAttnArgs {
    const float *q, *k_blk, *v_blk;   // [nb][nh/nkv][128]
    const __half *kc, *vc;            // [cache_len][nkv][128]
    float *part_o, *part_m, *part_s;  // [nb][nh][splits][128], [nb][nh][splits]
    float* out;                       // [nb][nh][128]
    int nh, nkv, nb, ring, swa, splits;
    int64_t pos;  // number of cached context positions before this draft block
};

// Split-K stage 1: each block (h, t, sp) attends over its slice of [c0..pos) plus (on sp==0) the nb block tokens.
// grid (nh, nb, splits), 128 threads
static __global__ void k_ik_dspark_attn_s1(IkDraftAttnArgs a) {
    __shared__ float q_s[kIkDraftHd];
    __shared__ float red[4];
    const int h = blockIdx.x, t = blockIdx.y, sp = blockIdx.z, i = threadIdx.x;
    const int kvh = h / (a.nh / a.nkv);
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
    q_s[i] = a.q[((int64_t)t * a.nh + h) * kIkDraftHd + i] * scale;
    __syncthreads();
    const int64_t c0 = a.swa > 0 && a.pos + 1 > a.swa ? a.pos + 1 - a.swa : 0;
    const int64_t total = a.pos - c0;
    const int64_t chunk = (total + a.splits - 1) / a.splits;
    const int64_t p_beg = c0 + sp * chunk, p_end = min(a.pos, p_beg + chunk);
    float mx = -INFINITY, sum = 0.0f, acc = 0.0f;
    for (int64_t p = p_beg; p < p_end; ++p) {
        const int64_t slot = a.ring > 0 ? (p % a.ring) : p;
        const int64_t off = (slot * a.nkv + kvh) * kIkDraftHd + i;
        const float dot = ik_block_sum_f(q_s[i] * __half2float(a.kc[off]), red);
        const float nm = fmaxf(mx, dot);
        const float old_s = expf(mx - nm), cur_s = expf(dot - nm);
        acc = acc * old_s + cur_s * __half2float(a.vc[off]);
        sum = sum * old_s + cur_s;
        mx = nm;
    }
    if (sp == 0) {
        for (int b = 0; b < a.nb; ++b) {
            const int64_t off = ((int64_t)b * a.nkv + kvh) * kIkDraftHd + i;
            const float dot = ik_block_sum_f(q_s[i] * a.k_blk[off], red);
            const float nm = fmaxf(mx, dot);
            const float old_s = expf(mx - nm), cur_s = expf(dot - nm);
            acc = acc * old_s + cur_s * a.v_blk[off];
            sum = sum * old_s + cur_s;
            mx = nm;
        }
    }
    if (a.splits == 1) {
        a.out[((int64_t)t * a.nh + h) * kIkDraftHd + i] = sum > 0.0f ? acc / sum : 0.0f;
        return;
    }
    const int64_t pidx = ((int64_t)t * a.nh + h) * a.splits + sp;
    a.part_o[pidx * kIkDraftHd + i] = acc;
    if (i == 0) a.part_m[pidx] = mx, a.part_s[pidx] = sum;
}

// Split-K stage 2: merges a.splits partials per (h, t). grid (nh, nb), 128 threads
static __global__ void k_ik_dspark_attn_s2(IkDraftAttnArgs a) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int64_t base = ((int64_t)t * a.nh + h) * a.splits;
    float mx = -INFINITY;
    for (int sp = 0; sp < a.splits; ++sp) mx = fmaxf(mx, a.part_m[base + sp]);
    float sum = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < a.splits; ++sp) {
        const float s = a.part_s[base + sp];
        if (s <= 0.0f) continue;
        const float w = expf(a.part_m[base + sp] - mx);
        acc += w * a.part_o[(base + sp) * kIkDraftHd + i];
        sum += w * s;
    }
    a.out[((int64_t)t * a.nh + h) * kIkDraftHd + i] = sum > 0.0f ? acc / sum : 0.0f;
}

// SwiGLU: out[i] = silu(g[i]) * u[i]. grid ceil(n/256), 256 threads
static __global__ void k_ik_dspark_swiglu(const float* g, const float* u, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    out[i] = (gv / (1.0f + expf(-gv))) * u[i];
}

struct IkDraftJointArgs {
    const float* state;
    const __nv_bfloat16* w1;
    const int32_t* prev_tok;
    const float *hidden, *f_rnn;
    float* dst;
    int rank, d;
};

// Assemble joint_in[5120] = [state[R], markov_w1[prev_tok][R], hidden[d], f_rnn[d]]. grid ceil((2R+2d)/256), 256
static __global__ void k_ik_dspark_joint_cat(IkDraftJointArgs a) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = 2 * a.rank + 2 * a.d;
    if (i >= total) return;
    if (i < a.rank)
        a.dst[i] = a.state[i];
    else if (i < 2 * a.rank)
        a.dst[i] = __bfloat162float(a.w1[(int64_t)(*a.prev_tok) * a.rank + (i - a.rank)]);
    else if (i < 2 * a.rank + a.d)
        a.dst[i] = a.hidden[i - 2 * a.rank];
    else
        a.dst[i] = a.f_rnn[i - 2 * a.rank - a.d];
}

__device__ __forceinline__ float ik_bf16x8_dot(uint4 u, float4 ma, float4 mb) {
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    return fmaf(
        b0.x, ma.x,
        fmaf(b0.y, ma.y,
             fmaf(b1.x, ma.z, fmaf(b1.y, ma.w, fmaf(b2.x, mb.x, fmaf(b2.y, mb.y, fmaf(b3.x, mb.z, b3.y * mb.w)))))));
}

// joint_proj (BF16 [768][5120]) * joint_in [5120] + bias [768] -> joint_out [768]. grid 768, 128 threads
static __global__ void k_ik_dspark_joint_mv(const __nv_bfloat16* w, const float* b, const float* x, float* y, int in) {
    __shared__ float red[4];
    const int row = blockIdx.x;
    const __nv_bfloat16* wr = w + (int64_t)row * in;
    float acc = 0.0f;
    if ((in & 7) == 0) {
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int n8 = in >> 3;
        for (int i = threadIdx.x; i < n8; i += blockDim.x)
            acc += ik_bf16x8_dot(__ldg(&w4[i]), __ldg(&x4[2 * i]), __ldg(&x4[2 * i + 1]));
    } else {
        for (int i = threadIdx.x; i < in; i += blockDim.x) acc += __bfloat162float(wr[i]) * x[i];
    }
    const float sum = ik_block_sum_f(acc, red);
    if (threadIdx.x == 0) y[row] = sum + b[row];
}

// Update RNN state[rank] and emit markov[rank] from joint[3 * rank]. grid 1, 256 threads
static __global__ void k_ik_dspark_rnn_gate(const float* joint, float* state, float* markov, int rank) {
    const int i = threadIdx.x;
    if (i >= rank) return;
    const float g = 1.0f / (1.0f + expf(-joint[i]));
    const float c = tanhf(joint[rank + i]);
    state[i] = c + g * (state[i] - c);
    markov[i] = tanhf(joint[2 * rank + i]);
}

struct IkMarkovPart {
    float best_val, sum_exp;
    int32_t best_id;
};

struct IkMarkovPickArgs {
    const float* base_logits;  // [vocab]
    const __nv_bfloat16* w2;   // [vocab][rank]
    const float* w2_b;         // [vocab]
    const float* markov;       // [rank]
    IkMarkovPart* parts;       // [kIkDraftMarkovBlocks]
    int32_t* out_tok;          // single slot for this draft step
    float* out_prob;           // single slot for this draft step
    int32_t* prev_tok;         // updated with chosen token for next step
    int vocab, rank;
    float softcap;
};

__device__ __forceinline__ void ik_markov_merge_one(float lg, int32_t v, float& best_v, float& sum_e,
                                                    int32_t& best_id) {
    if (sum_e == 0.0f) {
        best_v = lg, sum_e = 1.0f, best_id = v;
        return;
    }
    if (lg > best_v) {
        sum_e = sum_e * expf(best_v - lg) + 1.0f;
        best_v = lg, best_id = v;
    } else {
        sum_e += expf(lg - best_v);
    }
}

// Merges two online-softmax partials while skipping empty entries (sum_exp == 0) so -INF - (-INF) never yields NaN.
__device__ __forceinline__ void ik_markov_merge_part(IkMarkovPart in, IkMarkovPart& acc) {
    if (in.sum_exp == 0.0f) return;
    if (acc.sum_exp == 0.0f) {
        acc = in;
        return;
    }
    if (in.best_val > acc.best_val) {
        acc.sum_exp = acc.sum_exp * expf(acc.best_val - in.best_val) + in.sum_exp;
        acc.best_val = in.best_val, acc.best_id = in.best_id;
    } else {
        acc.sum_exp += in.sum_exp * expf(in.best_val - acc.best_val);
    }
}

__device__ __forceinline__ void ik_markov_reduce_block(const IkMarkovPickArgs& a, float best_v, float sum_e,
                                                       int32_t best_id) {
    __shared__ float sm_max[8], sm_sum[8];
    __shared__ int32_t sm_id[8];
    IkMarkovPart acc{best_v, sum_e, best_id};
    for (int o = 16; o > 0; o >>= 1) {
        const IkMarkovPart other{__shfl_down_sync(0xffffffffu, acc.best_val, o),
                                 __shfl_down_sync(0xffffffffu, acc.sum_exp, o),
                                 __shfl_down_sync(0xffffffffu, acc.best_id, o)};
        ik_markov_merge_part(other, acc);
    }
    if ((threadIdx.x & 31) == 0)
        sm_max[threadIdx.x >> 5] = acc.best_val, sm_sum[threadIdx.x >> 5] = acc.sum_exp,
                              sm_id[threadIdx.x >> 5] = acc.best_id;
    __syncthreads();
    if (threadIdx.x == 0) {
        IkMarkovPart blk{sm_max[0], sm_sum[0], sm_id[0]};
        for (int w = 1; w < 8; ++w) ik_markov_merge_part({sm_max[w], sm_sum[w], sm_id[w]}, blk);
        a.parts[blockIdx.x] = blk;
    }
}

__device__ __forceinline__ float ik_markov_chunk32(const __nv_bfloat16* w2, int v0, int lim, int lane, float4 ma,
                                                   float4 mb) {
    float my_dot = 0.0f;
    if (lim == 32) {
        for (int r0 = 0; r0 < 32; r0 += 4) {
            const uint4* w0 = reinterpret_cast<const uint4*>(w2 + (int64_t)(v0 + r0) * 256);
            float d[4] = {ik_bf16x8_dot(__ldg(&w0[lane]), ma, mb), ik_bf16x8_dot(__ldg(&w0[32 + lane]), ma, mb),
                          ik_bf16x8_dot(__ldg(&w0[64 + lane]), ma, mb), ik_bf16x8_dot(__ldg(&w0[96 + lane]), ma, mb)};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) d[k] += __shfl_xor_sync(0xffffffffu, d[k], o);
                if (lane == r0 + k) my_dot = d[k];
            }
        }
        return my_dot;
    }
    for (int r = 0; r < lim; ++r) {
        const uint4* wp = reinterpret_cast<const uint4*>(w2 + (int64_t)(v0 + r) * 256);
        float d = ik_bf16x8_dot(__ldg(&wp[lane]), ma, mb);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (lane == r) my_dot = d;
    }
    return my_dot;
}

// Stage 1: single pass over vocab rows; for rank == 256 each warp processes 32-row chunks with 100% coalesced 512 B
// w2 bursts (1 uint4/lane, markov vector held in registers), then all 32 lanes run softcap + online softmax in
// parallel. grid kIkDraftMarkovBlocks, 256 threads
static __global__ void k_ik_dspark_markov_s1(IkMarkovPickArgs a) {
    float best_v = -INFINITY, sum_e = 0.0f;
    int32_t best_id = 0;
    if (a.rank == 256) {
        const int lane = threadIdx.x & 31;
        const int wid = blockIdx.x * 8 + (threadIdx.x >> 5);
        const int wstride = gridDim.x * 8;
        const float4 ma = reinterpret_cast<const float4*>(a.markov)[lane * 2];
        const float4 mb = reinterpret_cast<const float4*>(a.markov)[lane * 2 + 1];
        for (int v0 = wid * 32; v0 < a.vocab; v0 += wstride * 32) {
            const int lim = min(32, a.vocab - v0);
            const float my_dot = ik_markov_chunk32(a.w2, v0, lim, lane, ma, mb);
            if (lane < lim) {
                const int v = v0 + lane;
                float lg = a.base_logits[v] + my_dot + a.w2_b[v];
                if (a.softcap > 0.0f) lg = a.softcap * tanhf(lg / a.softcap);
                ik_markov_merge_one(lg, v, best_v, sum_e, best_id);
            }
        }
        ik_markov_reduce_block(a, best_v, sum_e, best_id);
        return;
    }
    __shared__ float mv[256];
    if (threadIdx.x < a.rank) mv[threadIdx.x] = a.markov[threadIdx.x];
    __syncthreads();
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int v = tid; v < a.vocab; v += stride) {
        const uint4* wp = reinterpret_cast<const uint4*>(a.w2 + (int64_t)v * a.rank);
        float dot = 0.0f;
        for (int k = 0; k < a.rank; k += 8) {
            const float4 ma{mv[k], mv[k + 1], mv[k + 2], mv[k + 3]};
            const float4 mb{mv[k + 4], mv[k + 5], mv[k + 6], mv[k + 7]};
            dot += ik_bf16x8_dot(wp[k >> 3], ma, mb);
        }
        float lg = a.base_logits[v] + dot + a.w2_b[v];
        if (a.softcap > 0.0f) lg = a.softcap * tanhf(lg / a.softcap);
        ik_markov_merge_one(lg, v, best_v, sum_e, best_id);
    }
    ik_markov_reduce_block(a, best_v, sum_e, best_id);
}

// Stage 2: merges kIkDraftMarkovBlocks partials -> writes out_tok, out_prob, prev_tok. grid 1, 256 threads
static __global__ void k_ik_dspark_markov_s2(IkMarkovPickArgs a) {
    __shared__ float sm_max[8], sm_sum[8];
    __shared__ int32_t sm_id[8];
    IkMarkovPart acc{-INFINITY, 0.0f, 0};
    for (int i = threadIdx.x; i < kIkDraftMarkovBlocks; i += blockDim.x) ik_markov_merge_part(a.parts[i], acc);
    for (int o = 16; o > 0; o >>= 1) {
        const IkMarkovPart other{__shfl_down_sync(0xffffffffu, acc.best_val, o),
                                 __shfl_down_sync(0xffffffffu, acc.sum_exp, o),
                                 __shfl_down_sync(0xffffffffu, acc.best_id, o)};
        ik_markov_merge_part(other, acc);
    }
    if ((threadIdx.x & 31) == 0)
        sm_max[threadIdx.x >> 5] = acc.best_val, sm_sum[threadIdx.x >> 5] = acc.sum_exp,
                              sm_id[threadIdx.x >> 5] = acc.best_id;
    __syncthreads();
    if (threadIdx.x == 0) {
        IkMarkovPart fin{sm_max[0], sm_sum[0], sm_id[0]};
        for (int w = 1; w < 8; ++w) ik_markov_merge_part({sm_max[w], sm_sum[w], sm_id[w]}, fin);
        *a.out_tok = fin.best_id;
        *a.out_prob = fin.sum_exp > 0.0f ? 1.0f / fin.sum_exp : 0.0f;
        *a.prev_tok = fin.best_id;
    }
}

}  // namespace tona::cuda
