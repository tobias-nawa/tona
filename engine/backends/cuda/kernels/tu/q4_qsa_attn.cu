// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compiled-once TU for sparse-cell QSA GQA attention kernels (q4_qsa_attn.h).
#include <cmath>

#include "backends/cuda/kernels/q4_qsa_attn.h"

namespace tona::cuda::kern {

namespace {

template <int HD, int TileC>
__device__ __forceinline__ void stage_sparse_tile(const QsaSparseAttnArgs& a, const int32_t* cptr, int kvh, int base,
                                                  int cnt, __half (&s_k)[TileC][HD], __half (&s_v)[TileC][HD]) {
    constexpr int kVecs = HD / 8;
    const KvRef kv = kv_ref_of(a, a.n_kv, HD);
    for (int idx = threadIdx.x; idx < cnt * kVecs; idx += blockDim.x) {
        const int t = idx / kVecs;
        const int v = idx % kVecs;
        const int pos = cptr ? cptr[base + t] : (base + t);
        *reinterpret_cast<uint4*>(&s_k[t][v * 8]) = kv.load8(false, pos, kvh, v * 8);
        *reinterpret_cast<uint4*>(&s_v[t][v * 8]) = kv.load8(true, pos, kvh, v * 8);
    }
}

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

__global__ void k_qsa_sparse_gen(QsaSparseAttnArgs a) {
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
    const KvRef kv = kv_ref_of(a, a.n_kv, hd);
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int i = 0; i < hd; ++i) op[i] = 0.0f;
    for (int idx = 0; idx < total; ++idx) {
        const int c = cptr ? cptr[idx] : idx;
        float dot = 0.0f;
        for (int i = 0; i < hd; ++i) dot += qp[i] * kv.load1(false, c, kvh, i);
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
        for (int i = 0; i < hd; ++i) op[i] = fmaf(p, kv.load1(true, c, kvh, i), op[i]);
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int i = 0; i < hd; ++i) op[i] *= inv;
}

}  // namespace

void launch_qsa_sparse_split_256(const QsaSparseAttnArgs& a, int nb, cudaStream_t st) {
    k_qsa_sparse_split_256<256, 16><<<dim3(a.splits, a.n_kv, nb), (a.n_head / a.n_kv) * 32, 0, st>>>(a);
}

void launch_qsa_sparse_prefill_256(const QsaSparseAttnArgs& a, int nb, cudaStream_t st) {
    k_qsa_sparse_prefill_256<256, 16><<<dim3(nb, a.n_kv), (a.n_head / a.n_kv) * 32, 0, st>>>(a);
}

void launch_qsa_sparse_gen(const QsaSparseAttnArgs& a, int nb, cudaStream_t st) {
    k_qsa_sparse_gen<<<dim3(a.n_head, nb), 32, 0, st>>>(a);
}

}  // namespace tona::cuda::kern
