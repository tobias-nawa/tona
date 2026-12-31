// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling attention without RoPE (block 2): the L2 clips and the rank-16 relative bias replace the positions, a sink
// joins the softmax as a key of logit 0 without a value, the 20 local layers see a window, the 4 global layers a
// log-scaled tau. Three kernels: clip Q, K, R and norm V; attention in fixed key splits (partial softmax per split);
// the merge of the splits with the sink. A token's result depends only on its own position, never on the other tokens
// of the call (width bit-identity). K and V are F16 in the cache; local layers use a ring of ring_len slots
// (window + the widest call), global layers a linear cache.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/inkling/ik_common.h"
#include "backends/cuda/kernels/inkling/ik_kv8.h"

namespace tona::cuda {

constexpr int kIkSplits = 64;
constexpr int kIkBiasMax = 1024;  // distances with a shared-memory bias table (the model's extent)

struct IkClipArgs {
    float *q, *k, *v, *r;            // [n_tok][n_head x hd], [n_tok][n_head_kv x hd] (k, v), [n_tok][n_head x rel]
    const float *q_scale, *r_scale;  // per channel: [n_head x hd], [n_head x rel]
    const float* tau;                // per token, null on local layers
    int n_tok, n_head, n_head_kv, head_dim, rel;
    float qk_clip, rel_clip, rms_eps;
    // The F16 cache of K and V written by the same block (null: not)
    uint16_t *kc = nullptr, *vc = nullptr;
    uint8_t* kv8 = nullptr;  // the quantized cache of a global visit instead of kc and vc (kv_int8.h), no ring
    tona::kv8::RowFormat kv8_fmt = tona::kv8::kInt8;
    const int64_t* pos = nullptr;
    int ring = 0;       // slots of the ring (0: linear)
    bool fast = false;  // float sums of squares (wide passes); the narrow passes sum in double
};

struct IkRow {
    float* x;
    const float* scale;  // null: none
    int n;
    float clip;
    bool is_kv, use_tau;
};

__device__ inline IkRow ik_row(const IkClipArgs& a, int row, int t) {
    if (row < a.n_head)
        return {a.q + ((int64_t)t * a.n_head + row) * a.head_dim,
                a.q_scale + (int64_t)row * a.head_dim,
                a.head_dim,
                a.qk_clip,
                false,
                a.tau != nullptr};
    if (row < a.n_head + a.n_head_kv)
        return {a.k + ((int64_t)t * a.n_head_kv + (row - a.n_head)) * a.head_dim,
                nullptr,
                a.head_dim,
                a.qk_clip,
                true,
                false};
    const int rh = row - a.n_head - a.n_head_kv;
    return {a.r + ((int64_t)t * a.n_head + rh) * a.rel,
            a.r_scale + (int64_t)rh * a.rel,
            a.rel,
            a.rel_clip,
            false,
            a.tau != nullptr};
}

// One block per row (a Q head, a KV head or an R head of one token); 128 threads, element i on thread i
template <class Fm>
static __global__ void k_ik_clip_qkvr(IkClipArgs a) {
    __shared__ double red[4];
    const int t = blockIdx.y, i = threadIdx.x;
    const IkRow row = ik_row(a, blockIdx.x, t);
    float val = i < row.n ? row.x[i] : 0.0f;
    if (row.scale && i < row.n) val *= row.scale[i];
    const double ss = a.fast ? (double)ik_block_sum_f(val * val, reinterpret_cast<float*>(red))
                             : ik_block_sum((double)val * val, red);
    const float f = row.clip / fmaxf((float)sqrt(ss), row.clip);
    const float res = row.use_tau ? val * f * a.tau[t] : val * f;
    if (i < row.n) row.x[i] = res;
    if (!row.is_kv) return;
    int64_t at = 0;
    if (a.kc) {
        const int64_t p = *a.pos + t, slot = a.ring ? p % a.ring : p;
        at = slot * a.n_head_kv * a.head_dim + (int64_t)(blockIdx.x - a.n_head) * a.head_dim + i;
        reinterpret_cast<__half*>(a.kc)[at] = __float2half(res);
    }
    const int kvh = blockIdx.x - a.n_head;
    uint8_t* const row8 =
        a.kv8 ? a.kv8 + (*a.pos + t) * tona::kv8::row_bytes(a.n_head_kv, a.head_dim, ik_fmt<Fm>()) : nullptr;
    if (row8) ik_kv8_store<Fm>(res, {row8, a.n_head_kv, a.head_dim, kvh, false}, i);
    float* v = a.v + ((int64_t)t * a.n_head_kv + (blockIdx.x - a.n_head)) * a.head_dim;
    const float vv = v[i];
    const double vs =
        a.fast ? (double)ik_block_sum_f(vv * vv, reinterpret_cast<float*>(red)) : ik_block_sum((double)vv * vv, red);
    const float vres = vv * (1.0f / sqrtf((float)(vs / row.n) + a.rms_eps));
    v[i] = vres;
    if (a.vc) reinterpret_cast<__half*>(a.vc)[at] = __float2half(vres);
    if (row8) ik_kv8_store<Fm>(vres, {row8, a.n_head_kv, a.head_dim, kvh, true}, i);
}

inline void launch_ik_clip_qkvr(const IkClipArgs& a, cudaStream_t s) {
    const dim3 grid(2 * a.n_head + a.n_head_kv, a.n_tok);
    if (ik_inkling_kv_kind(a.kv8 != nullptr, a.kv8_fmt) == IkKvKind::i4)
        k_ik_clip_qkvr<IkFmtI4><<<grid, 128, 0, s>>>(a);
    else
        k_ik_clip_qkvr<IkFmtI8><<<grid, 128, 0, s>>>(a);
}

struct IkAttnArgs {
    const float *q, *r, *sink;        // [n_tok][n_head x hd], [n_tok][n_head x rel], [n_tok][n_head]
    const uint16_t *kc, *vc;          // F16 cache [slots][n_head_kv x hd]
    const float* rel_bias;            // [extent][rel]
    float *part_o, *part_m, *part_s;  // [n_tok][n_head][kIkSplits][hd] and [n_tok][n_head][kIkSplits]
    float* out;                       // [n_tok][n_head x hd]
    int n_head, n_head_kv, head_dim, rel, extent, n_tok;
    int window;                        // keys a query sees (0: all)
    int ring_len;                      // slots of the cache ring (0: linear)
    int64_t pos0;                      // position of token 0 of the call
    const int64_t* pos_dev = nullptr;  // when set, read from the device instead of pos0 (graph replay)
    // Fused into the merge (null: not): out *= sigmoid(gate), then out quantized to int8 per 32 values
    const float* gate = nullptr;
    int8_t* xq = nullptr;
    kern::Q8Meta* meta = nullptr;
    int n_split = kIkSplits;       // key splits per head; the passes of up to 8 tokens keep kIkSplits (bit-identity)
    const uint8_t* kv8 = nullptr;  // the quantized cache of a global visit instead of kc and vc (kv_int8.h), no ring
    tona::kv8::RowFormat kv8_fmt = tona::kv8::kInt8;
    bool kv8_ahead = true;  // tensor-core pass: load the int8 tiles into registers ahead of the products (test switch)
};

__device__ inline float ik_bias(const IkAttnArgs& a, const float* r, int64_t dist) {
    if (dist >= a.extent) return 0.0f;
    float acc = 0.0f;
    for (int i = 0; i < a.rel; ++i) acc = __fadd_rn(acc, __fmul_rn(a.rel_bias[dist * a.rel + i], r[i]));
    return acc;
}

__device__ inline int64_t ik_slot(const IkAttnArgs& a, int64_t pos) { return a.ring_len ? pos % a.ring_len : pos; }

// Online softmax of one warp over its keys: lane owns 4 of the 128 dims
struct IkWarpAcc {
    float m = -INFINITY, s = 0.0f, o[4] = {0, 0, 0, 0};
};

// What one query head keeps while it walks over the keys
struct IkQuery {
    const float* r;  // the R row of the head (shared memory)
    float sink;
    float4 q;  // this lane's 4 dims
    int64_t last;
    int kvh;
    float inv_sqrt_hd;  // 1 / sqrt(head_dim), once per query head and not once per key
    const float* bias;  // bias of the distances this block needs (shared memory, indexed by distance), or null
};

// The K and V row of one key as this lane reads them (4 of the 128 dims)
struct IkKV {
    uint2 k, v;                            // 4 halves each; with the int8 cache the packed int8 in .x
    float k_scale = 0.0f, v_scale = 0.0f;  // int8 cache only
};

template <class Fm>
__device__ inline IkKV ik_load_key(const IkAttnArgs& a, const IkQuery& qy, int64_t pos) {
    const int lane = threadIdx.x & 31;
    if (a.kv8) {
        const tona::kv8::RowShape shape{a.n_head_kv, a.head_dim};
        const uint8_t* row = a.kv8 + pos * tona::kv8::row_bytes(a.n_head_kv, a.head_dim, ik_fmt<Fm>());
        const IkKv8x4 k = ik_kv8_load4<Fm>(row, shape, qy.kvh, false, lane * 4);
        const IkKv8x4 v = ik_kv8_load4<Fm>(row, shape, qy.kvh, true, lane * 4);
        return {make_uint2(k.q, 0u), make_uint2(v.q, 0u), k.scale, v.scale};
    }
    const int64_t base = ik_slot(a, pos) * a.n_head_kv * a.head_dim + (int64_t)qy.kvh * a.head_dim + lane * 4;
    return {*reinterpret_cast<const uint2*>(a.kc + base), *reinterpret_cast<const uint2*>(a.vc + base), 0.0f, 0.0f};
}

__device__ inline void ik_warp_key(const IkAttnArgs& a, const IkQuery& qy, int64_t pos, const IkKV& kv, IkWarpAcc& w) {
    float2 k01, k23, v01, v23;
    if (a.kv8) {
        const float4 k = ik_kv8_float4({kv.k.x, kv.k_scale}), v = ik_kv8_float4({kv.v.x, kv.v_scale});
        k01 = make_float2(k.x, k.y), k23 = make_float2(k.z, k.w);
        v01 = make_float2(v.x, v.y), v23 = make_float2(v.z, v.w);
    } else {
        k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv.k.x));
        k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv.k.y));
        v01 = __half22float2(*reinterpret_cast<const __half2*>(&kv.v.x));
        v23 = __half22float2(*reinterpret_cast<const __half2*>(&kv.v.y));
    }
    float dot = qy.q.x * k01.x + qy.q.y * k01.y + qy.q.z * k23.x + qy.q.w * k23.y;
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    const float lg = dot * qy.inv_sqrt_hd + ((qy.bias ? (qy.last - pos >= a.extent ? 0.0f : qy.bias[qy.last - pos])
                                                      : ik_bias(a, qy.r, qy.last - pos)) -
                                             qy.sink);
    const float mn = fmaxf(w.m, lg);
    // The running maximum mostly stays: then exp(0) is exactly 1 and the factor needs no exponential. The whole warp
    // takes the same branch (the logit is the same on every lane after the reduction). The updates are explicit fmaf
    // because the compiler otherwise fuses another product when the factor is the constant 1.
    const float al = mn == w.m ? 1.0f : expf(w.m - mn), p = expf(lg - mn);
    w.s = fmaf(w.s, al, p);
    w.o[0] = fmaf(w.o[0], al, p * v01.x);
    w.o[1] = fmaf(w.o[1], al, p * v01.y);
    w.o[2] = fmaf(w.o[2], al, p * v23.x);
    w.o[3] = fmaf(w.o[3], al, p * v23.y);
    w.m = mn;
}

// The keys pos, pos + 4, ... below hi of one warp, kIkAhead rows loaded before the first is used (the softmax of a key
// waits for its own K, the loads of the next ones are already on their way); the keys are processed in the same order
constexpr int kIkAhead = 4;

template <class Fm>
__device__ inline void ik_warp_keys(const IkAttnArgs& a, const IkQuery& qy, int64_t first, int64_t hi, IkWarpAcc& w) {
    for (int64_t pos = first; pos < hi; pos += 4 * kIkAhead) {
        IkKV kv[kIkAhead];
#pragma unroll
        for (int i = 0; i < kIkAhead; ++i)
            if (pos + 4 * i < hi) kv[i] = ik_load_key<Fm>(a, qy, pos + 4 * i);
#pragma unroll
        for (int i = 0; i < kIkAhead; ++i)
            if (pos + 4 * i < hi) ik_warp_key(a, qy, pos + 4 * i, kv[i], w);
    }
}

// The bias of the distances of the keys [lo, hi) of the query at position last, once per block instead of once per key
// and lane (the same products in the same order as ik_bias)
__device__ inline void ik_fill_bias(const IkAttnArgs& a, const float* rsh, float* bsm, int64_t last, int64_t lo,
                                    int64_t hi) {
    if (hi <= lo) return;
    for (int64_t d = last - hi + 1 + threadIdx.x; d <= last - lo && d < a.extent; d += blockDim.x)
        bsm[d] = ik_bias(a, rsh, d);
}

// The four warps' online softmax states into one, in warp order: m and s per warp, o [warp][dim]
__device__ inline void ik_merge_warps(const float* sm, const float* ss, float (*so)[128], int d, float& S, float& O,
                                      float& M) {
    M = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    S = 0.0f, O = 0.0f;
    for (int wi = 0; wi < 4; ++wi) {
        const float e = sm[wi] == -INFINITY ? 0.0f : expf(sm[wi] - M);
        S += ss[wi] * e;
        O += so[wi][d] * e;
    }
}

// grid (kIkSplits, n_head, n_tok), 128 threads: 4 warps take the keys of the split in turn, then merge in warp order
template <class Fm>
static __global__ void k_ik_attn_part(IkAttnArgs a) {
    __shared__ float sm[4], ss[4], so[4][128];
    __shared__ float rsh[32];
    const int sp = blockIdx.x, h = blockIdx.y, t = blockIdx.z, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t last = (a.pos_dev ? *a.pos_dev : a.pos0) + t;
    const int64_t first = a.window ? (last - a.window + 1 > 0 ? last - a.window + 1 : 0) : 0;
    const int64_t n = last - first + 1, chunk = (n + a.n_split - 1) / a.n_split;
    const int64_t lo = first + sp * chunk, hi = lo + chunk < last + 1 ? lo + chunk : last + 1;
    if (threadIdx.x < a.rel) rsh[threadIdx.x] = a.r[((int64_t)t * a.n_head + h) * a.rel + threadIdx.x];
    __syncthreads();
    __shared__ float bsm[kIkBiasMax];
    const bool tabled = a.extent <= kIkBiasMax;
    if (tabled) ik_fill_bias(a, rsh, bsm, last, lo, hi);
    __syncthreads();
    const IkQuery qy{rsh,
                     a.sink[(int64_t)t * a.n_head + h],
                     *reinterpret_cast<const float4*>(a.q + ((int64_t)t * a.n_head + h) * a.head_dim + lane * 4),
                     last,
                     h / (a.n_head / a.n_head_kv),
                     1.0f / sqrtf((float)a.head_dim),
                     tabled ? bsm : nullptr};
    IkWarpAcc w;
    ik_warp_keys<Fm>(a, qy, lo + warp, hi, w);
    if (lane == 0) sm[warp] = w.m, ss[warp] = w.s;
    for (int j = 0; j < 4; ++j) so[warp][lane * 4 + j] = w.o[j];
    __syncthreads();
    const int d = threadIdx.x;
    float M, S, O;
    ik_merge_warps(sm, ss, so, d, S, O, M);
    const int64_t pi = ((int64_t)t * a.n_head + h) * a.n_split + sp;
    a.part_o[pi * a.head_dim + d] = O;
    if (d == 0) a.part_m[pi] = M, a.part_s[pi] = S;
}

// grid (n_head, n_tok), 128 threads: the splits in index order plus the sink (logit 0, no value)
static __global__ void k_ik_attn_merge(IkAttnArgs a) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int64_t base = ((int64_t)t * a.n_head + h) * a.n_split;
    float M = 0.0f;
    for (int s = 0; s < a.n_split; ++s) M = fmaxf(M, a.part_m[base + s]);
    float S = expf(0.0f - M), O = 0.0f;
    for (int s = 0; s < a.n_split; ++s) {
        const float m = a.part_m[base + s];
        const float e = m == -INFINITY ? 0.0f : expf(m - M);
        S += a.part_s[base + s] * e;
        O += a.part_o[(base + s) * a.head_dim + d] * e;
    }
    float res = O / S;
    if (a.gate) res = res * (1.0f / (1.0f + expf(-a.gate[((int64_t)t * a.n_head + h) * a.head_dim + d])));
    const int64_t at = ((int64_t)t * a.n_head + h) * a.head_dim + d;
    a.out[at] = res;
    if (a.xq) ik_quant_warp(res, a.xq + (at & ~31LL), a.meta + (at >> 5));
}

inline void launch_ik_attention(const IkAttnArgs& a, cudaStream_t s) {
    const dim3 grid(a.n_split, a.n_head, a.n_tok);
    if (ik_inkling_kv_kind(a.kv8 != nullptr, a.kv8_fmt) == IkKvKind::i4)
        k_ik_attn_part<IkFmtI4><<<grid, 128, 0, s>>>(a);
    else
        k_ik_attn_part<IkFmtI8><<<grid, 128, 0, s>>>(a);
    k_ik_attn_merge<<<dim3(a.n_head, a.n_tok), 128, 0, s>>>(a);
}

// o[i] *= sigmoid(g[i])
static __global__ void k_ik_gate_mul(float* o, const float* g, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = o[i] * (1.0f / (1.0f + expf(-g[i])));
}

}  // namespace tona::cuda
