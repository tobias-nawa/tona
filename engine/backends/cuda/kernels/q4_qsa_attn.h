// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Sparse-cell GQA attention of the QSA layers (decode, prefill, fallback): reads the cells that the top-K block
// selector of q4_qsa_ops.h picked, from the KV cache that may be split by position (kv_split.h).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kernels/kv_split.h"
#include "backends/cuda/kernels/ops.h"

namespace tona::cuda::kern {

struct QsaSparseAttnArgs {
    const float* q;        // [nb, n_head, HD]
    const __half* kv_k;    // [max_ctx, n_kv, HD]; with kv_k_cold: the cells below kv_hot
    const __half* kv_v;    // [max_ctx, n_kv, HD]
    const int32_t* cells;  // [nb, max_cells]
    const int32_t* n_cells;
    const StepParams* step;
    float* part_o;   // [nb, n_head, splits, HD] (nullptr for single-block prefill)
    float* part_ml;  // [nb, n_head, splits, 2]
    float* out;      // [nb, n_head, HD]
    int n_head;
    int n_kv;
    int head_dim;
    int max_cells;
    int blk;
    int top_k;
    int splits = qsa_splits();
    const __half* kv_k_cold = nullptr;  // cells from kv_hot on, in mapped pinned host memory (kv_split.h)
    const __half* kv_v_cold = nullptr;
    int64_t kv_hot = kKvAllHot;
};

template <int HD, int TileC>
__device__ __forceinline__ void stage_sparse_tile(const QsaSparseAttnArgs& a, const int32_t* cptr, int kvh, int base,
                                                  int cnt, __half (&s_k)[TileC][HD], __half (&s_v)[TileC][HD]) {
    constexpr int kVecs = HD / 8;
    for (int idx = threadIdx.x; idx < cnt * kVecs; idx += blockDim.x) {
        const int t = idx / kVecs;
        const int v = idx % kVecs;
        const int pos = cptr ? cptr[base + t] : (base + t);
        const int64_t cell_elems = static_cast<int64_t>(a.n_kv) * HD;
        const int64_t in_cell = static_cast<int64_t>(kvh) * HD + v * 8;
        *reinterpret_cast<uint4*>(&s_k[t][v * 8]) =
            *reinterpret_cast<const uint4*>(kv_cell_ptr(a.kv_k, a.kv_k_cold, a.kv_hot, pos, cell_elems) + in_cell);
        *reinterpret_cast<uint4*>(&s_v[t][v * 8]) =
            *reinterpret_cast<const uint4*>(kv_cell_ptr(a.kv_v, a.kv_v_cold, a.kv_hot, pos, cell_elems) + in_cell);
    }
}

// Sparse-cell split-K GQA decode (HD = 256, fixed split count for width bit-identity).
template <int HD, int TileC>
__global__ void k_qsa_sparse_split_256(QsaSparseAttnArgs a) {
    constexpr int kElems = HD / 32;
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int b = blockIdx.z;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * group + warp;

    const int pos = a.step->pos + b;
    const bool sparse = ((pos + 1) / a.blk) > (a.top_k / a.blk);
    const int total = sparse ? a.n_cells[b] : (pos + 1);
    const int per_split = (total + a.splits - 1) / a.splits;
    const int c0 = split * per_split;
    const int c1 = min(total, c0 + per_split);
    const int64_t slot = (static_cast<int64_t>(b) * a.n_head + qh) * a.splits + split;
    if (c0 >= c1) {
        if (lane == 0) {
            a.part_ml[slot * 2] = -INFINITY;
            a.part_ml[slot * 2 + 1] = 0.0f;
        }
        return;
    }

    const float qscale = rsqrtf(static_cast<float>(HD));
    float qr[kElems];
    float acc[kElems];
    const float* qptr = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * HD + lane * kElems;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
        qr[i] = qptr[i] * qscale;
        acc[i] = 0.0f;
    }
    __shared__ __half s_k[TileC][HD];
    __shared__ __half s_v[TileC][HD];
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    const int32_t* cptr = sparse ? (a.cells + static_cast<int64_t>(b) * a.max_cells) : nullptr;

    for (int base = c0; base < c1; base += TileC) {
        const int cnt = min(TileC, c1 - base);
        stage_sparse_tile<HD, TileC>(a, cptr, kvh, base, cnt, s_k, s_v);
        __syncthreads();
        for (int t = 0; t < cnt; ++t) {
            gqa_accum_row(reinterpret_cast<const __half2*>(&s_k[t][lane * 8]),
                          reinterpret_cast<const __half2*>(&s_v[t][lane * 8]), qr, m_max, l_sum, acc);
        }
        __syncthreads();
    }
    float* po = a.part_o + slot * HD + lane * kElems;
#pragma unroll
    for (int i = 0; i < kElems; ++i) po[i] = acc[i];
    if (lane == 0) {
        a.part_ml[slot * 2] = m_max;
        a.part_ml[slot * 2 + 1] = l_sum;
    }
}

// Sparse-cell prefill GQA (HD = 256): grid = (n_tok, n_kv), blockDim = group * 32. Attends <= 2051 cells per token.
template <int HD, int TileC>
__global__ void k_qsa_sparse_prefill_256(QsaSparseAttnArgs a) {
    const int b = blockIdx.x;
    const int kvh = blockIdx.y;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * group + warp;
    const float qscale = rsqrtf(static_cast<float>(HD));

    float qr[8];
    float acc[8];
    const float* qptr = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * HD + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qr[i] = qptr[i] * qscale;
        acc[i] = 0.0f;
    }
    const int pos = a.step->pos + b;
    const bool sparse = ((pos + 1) / a.blk) > (a.top_k / a.blk);
    const int total = sparse ? a.n_cells[b] : (pos + 1);
    const int32_t* cptr = sparse ? (a.cells + static_cast<int64_t>(b) * a.max_cells) : nullptr;
    __shared__ __half s_k[TileC][HD];
    __shared__ __half s_v[TileC][HD];
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int base = 0; base < total; base += TileC) {
        const int cnt = min(TileC, total - base);
        stage_sparse_tile<HD, TileC>(a, cptr, kvh, base, cnt, s_k, s_v);
        __syncthreads();
        for (int t = 0; t < cnt; ++t) {
            gqa_accum_row(reinterpret_cast<const __half2*>(&s_k[t][lane * 8]),
                          reinterpret_cast<const __half2*>(&s_v[t][lane * 8]), qr, m_max, l_sum, acc);
        }
        __syncthreads();
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = a.out + (static_cast<int64_t>(b) * a.n_head + qh) * HD + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) op[i] = acc[i] * inv;
}

// General fallback for non-256 head_dim (e.g. synthetic mini qwen4exp models).
static __global__ void k_qsa_sparse_gen(QsaSparseAttnArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    if (qh >= a.n_head || threadIdx.x != 0) return;
    const int hd = a.head_dim;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int pos = a.step->pos + b;
    const bool sparse = ((pos + 1) / a.blk) > (a.top_k / a.blk);
    const int total = sparse ? a.n_cells[b] : (pos + 1);
    const int32_t* cptr = sparse ? (a.cells + static_cast<int64_t>(b) * a.max_cells) : nullptr;
    const float qscale = rsqrtf(static_cast<float>(hd));
    const float* qp = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * hd;
    float* op = a.out + (static_cast<int64_t>(b) * a.n_head + qh) * hd;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int i = 0; i < hd; ++i) op[i] = 0.0f;
    for (int idx = 0; idx < total; ++idx) {
        const int c = cptr ? cptr[idx] : idx;
        const int64_t cell_elems = static_cast<int64_t>(a.n_kv) * hd;
        const __half* kc = kv_cell_ptr(a.kv_k, a.kv_k_cold, a.kv_hot, c, cell_elems) + kvh * hd;
        const __half* vc = kv_cell_ptr(a.kv_v, a.kv_v_cold, a.kv_hot, c, cell_elems) + kvh * hd;
        float dot = 0.0f;
        for (int i = 0; i < hd; ++i) dot += qp[i] * __half2float(kc[i]);
        dot *= qscale;
        float p = 0.0f;
        if (dot > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - dot);
            l_sum = l_sum * alpha + 1.0f;
            for (int i = 0; i < hd; ++i) op[i] *= alpha;
            m_max = dot;
            p = 1.0f;
        } else {
            p = expf(dot - m_max);
            l_sum += p;
        }
        for (int i = 0; i < hd; ++i) op[i] = fmaf(p, __half2float(vc[i]), op[i]);
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int i = 0; i < hd; ++i) op[i] *= inv;
}

}  // namespace tona::cuda::kern
