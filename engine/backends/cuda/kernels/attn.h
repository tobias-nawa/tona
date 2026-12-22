// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Split-K FlashDecoding GQA attention on F16 KV cache reading dynamic step->pos on GPU for CUDA Graph execution.
// Fixed split count guarantees bit-identical attention output for position p regardless of pass width nb = 1..8.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/kv_split.h"
#include "backends/cuda/kernels/ops.h"
#include "base/env.h"

namespace tona::cuda::kern {

// Split counts of the decode attention, the same for every pass width B = 1..8 so that the attention output of a
// position does not depend on the width. Each count is one value per process: TONA_CUDA_ATTN_SPLITS /
// TONA_CUDA_QSA_SPLITS pin it, otherwise the engine times the kernel at start (attn_calib.h) and sets it once before
// the scratch is sized; a read before that freezes the default, so a count never changes under a buffer sized for
// another. Defaults, measured on the RTX 4090 (128 SMs): dense 128 splits * n_kv(2) = 256 blocks, best or tied at 2K
// and 20K context for Bolt and Ornith (research/measurements/2026-12-01-cuda-attn-splits-4090.md); sparse-cell
// attention of the Coder 32: it reads at most about 2,000 cells per token, 3.5 % less per pass at 256 tokens and 2.1 %
// less at 20K than with 128.
constexpr int kAttnSplitsMax = 256;
constexpr int kAttnSplitsDefault = 128;
constexpr int kQsaSplitsDefault = 32;

// 0: not decided, > 0: calibrated, -1: the default was read before a calibration and stays
inline std::atomic<int>& dense_splits_state() {
    static std::atomic<int> v{0};
    return v;
}
inline std::atomic<int>& qsa_splits_state() {
    static std::atomic<int> v{0};
    return v;
}
// Sets a calibrated count once; false when a count was already read or set
inline bool set_calibrated_splits(std::atomic<int>& state, int n) {
    int expect = 0;
    return state.compare_exchange_strong(expect, n);
}
inline int pinned_splits(const char* name) {
    const int pinned = static_cast<int>(env::integer(name, 0));
    return pinned < 1 ? 0 : std::min(pinned, kAttnSplitsMax);
}
inline int attn_splits() {
    static const int pinned = pinned_splits("TONA_CUDA_ATTN_SPLITS");
    if (pinned > 0) return pinned;
    int v = dense_splits_state().load(std::memory_order_acquire);
    if (v == 0) {
        dense_splits_state().compare_exchange_strong(v, -1);
        v = dense_splits_state().load(std::memory_order_acquire);
    }
    return v > 0 ? v : kAttnSplitsDefault;
}
inline int qsa_splits() {
    static const int pinned = pinned_splits("TONA_CUDA_QSA_SPLITS");
    int v = pinned;
    if (v == 0) {
        int s = qsa_splits_state().load(std::memory_order_acquire);
        if (s == 0) {
            qsa_splits_state().compare_exchange_strong(s, -1);
            s = qsa_splits_state().load(std::memory_order_acquire);
        }
        v = s > 0 ? s : kQsaSplitsDefault;
    }
    return std::min(v, attn_splits());
}

struct AttnDecodeArgs {
    const float* q;      // [nb, n_head, head_dim]
    const __half* kv_k;  // [max_ctx, n_kv, head_dim]; with kv_k_cold: the cells below kv_hot
    const __half* kv_v;  // [max_ctx, n_kv, head_dim]
    const StepParams* step;
    float* part_o;   // [nb, n_head, splits, head_dim]
    float* part_ml;  // [nb, n_head, splits, 2]
    float* out;      // [nb, n_head, head_dim]
    int n_head;
    int n_kv;
    int head_dim;
    int nb;
    int splits = attn_splits();
    const __half* kv_k_cold = nullptr;  // cells from kv_hot on, in mapped pinned host memory (kv_split.h)
    const __half* kv_v_cold = nullptr;
    int64_t kv_hot = kKvAllHot;
};

template <int HD, int TileC>
__device__ __forceinline__ void stage_f16_tile(const AttnDecodeArgs& a, int kvh, int base, int cnt,
                                               __half (&s_k)[TileC][HD], __half (&s_v)[TileC][HD]) {
    constexpr int kVecs = HD / 8;  // 8 halfs = 16 bytes (uint4)
    for (int idx = threadIdx.x; idx < cnt * kVecs; idx += blockDim.x) {
        const int t = idx / kVecs;
        const int v = idx % kVecs;
        const int64_t cell_elems = static_cast<int64_t>(a.n_kv) * HD;
        const int64_t in_cell = static_cast<int64_t>(kvh) * HD + v * 8;
        *reinterpret_cast<uint4*>(&s_k[t][v * 8]) =
            *reinterpret_cast<const uint4*>(kv_cell_ptr(a.kv_k, a.kv_k_cold, a.kv_hot, base + t, cell_elems) + in_cell);
        *reinterpret_cast<uint4*>(&s_v[t][v * 8]) =
            *reinterpret_cast<const uint4*>(kv_cell_ptr(a.kv_v, a.kv_v_cold, a.kv_hot, base + t, cell_elems) + in_cell);
    }
}

__device__ __forceinline__ void gqa_accum_row(const __half2* kh, const __half2* vh, const float (&qr)[8], float& m_max,
                                              float& l_sum, float (&acc)[8]) {
    float dot = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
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
        for (int i = 0; i < 8; ++i) acc[i] *= alpha;
        m_max = dot;
        p = 1.0f;
    } else {
        p = expf(dot - m_max);
        l_sum += p;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 vf = __half22float2(vh[q]);
        acc[2 * q] = fmaf(p, vf.x, acc[2 * q]);
        acc[2 * q + 1] = fmaf(p, vf.y, acc[2 * q + 1]);
    }
}

// Position of one block inside the shared-KV split kernel: first query b0, live queries b_cnt, query head qh.
struct GqaMultiPos {
    int b0;
    int b_cnt;
    int qh;
    int split;
};

// A split past the last KV tile contributes nothing: neutral (m, l) so the combine kernel skips it.
template <int KB>
static __device__ __forceinline__ void gqa_multi_store_empty(const AttnDecodeArgs& a, const GqaMultiPos& p) {
    if ((threadIdx.x & 31) != 0) return;
#pragma unroll
    for (int j = 0; j < KB; ++j) {
        if (j >= p.b_cnt) break;
        const int64_t slot = (static_cast<int64_t>(p.b0 + j) * a.n_head + p.qh) * a.splits + p.split;
        a.part_ml[slot * 2] = -INFINITY;
        a.part_ml[slot * 2 + 1] = 0.0f;
    }
}

template <int HD, int KB>
static __device__ __forceinline__ void gqa_multi_store(const AttnDecodeArgs& a, const GqaMultiPos& p,
                                                       const float (&acc)[KB][HD / 32], const float (&m_max)[KB],
                                                       const float (&l_sum)[KB]) {
    constexpr int kElems = HD / 32;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int j = 0; j < KB; ++j) {
        if (j >= p.b_cnt) break;
        const int64_t slot = (static_cast<int64_t>(p.b0 + j) * a.n_head + p.qh) * a.splits + p.split;
        float* po = a.part_o + slot * HD + lane * kElems;
#pragma unroll
        for (int i = 0; i < kElems; ++i) po[i] = acc[j][i];
        if (lane == 0) {
            a.part_ml[slot * 2] = m_max[j];
            a.part_ml[slot * 2 + 1] = l_sum[j];
        }
    }
}

// Shared-KV cyclic split-K FlashDecoding for HD = 256 (KB = 1..4 queries share each TileC=16 KV tile read once from
// DRAM). Cyclic tile-to-split mapping (tile % splits == split) visits the exact same KV positions in identical
// order for every position p regardless of pass width nb = 1..8 -> 100 % bit-exact width determinism with up to 4x
// lower KV cache bandwidth during speculative MTP verification.
template <int HD, int TileC, int KB>
__global__ void k_gqa_split_256_multi(AttnDecodeArgs a) {
    constexpr int kElems = HD / 32;
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int b0 = blockIdx.z * KB;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * group + warp;
    const int b_cnt = min(KB, a.nb - b0);
    if (b_cnt <= 0) return;

    const int max_ctx_blk = a.step->pos + b0 + b_cnt;
    const int n_tiles = (max_ctx_blk + TileC - 1) / TileC;
    const GqaMultiPos pos{b0, b_cnt, qh, split};
    if (split >= n_tiles) {
        gqa_multi_store_empty<KB>(a, pos);
        return;
    }

    const float qscale = rsqrtf(static_cast<float>(HD));
    float qr[KB][kElems];
    float acc[KB][kElems];
    float m_max[KB];
    float l_sum[KB];
#pragma unroll
    for (int j = 0; j < KB; ++j) {
        m_max[j] = -INFINITY;
        l_sum[j] = 0.0f;
        if (j < b_cnt) {
            const float* qptr = a.q + (static_cast<int64_t>(b0 + j) * a.n_head + qh) * HD + lane * kElems;
#pragma unroll
            for (int i = 0; i < kElems; ++i) {
                qr[j][i] = qptr[i] * qscale;
                acc[j][i] = 0.0f;
            }
        }
    }

    __shared__ __half s_k[TileC][HD];
    __shared__ __half s_v[TileC][HD];
    for (int tile = split; tile < n_tiles; tile += a.splits) {
        const int base = tile * TileC;
        const int cnt = min(TileC, max_ctx_blk - base);
        stage_f16_tile<HD, TileC>(a, kvh, base, cnt, s_k, s_v);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < KB; ++j) {
            if (j >= b_cnt) break;
            const int ctx_j = a.step->pos + b0 + j + 1;
            const int cnt_j = min(cnt, ctx_j - base);
            for (int t = 0; t < cnt_j; ++t) {
                gqa_accum_row(reinterpret_cast<const __half2*>(&s_k[t][lane * 8]),
                              reinterpret_cast<const __half2*>(&s_v[t][lane * 8]), qr[j], m_max[j], l_sum[j], acc[j]);
            }
        }
        __syncthreads();
    }

    gqa_multi_store<HD, KB>(a, pos, acc, m_max, l_sum);
}

static __global__ void k_gqa_combine_256(AttnDecodeArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (qh >= a.n_head || d >= 256) return;
    const int64_t base = (static_cast<int64_t>(b) * a.n_head + qh) * a.splits;
    float m_max = -INFINITY;
    for (int s = 0; s < a.splits; ++s) m_max = fmaxf(m_max, a.part_ml[(base + s) * 2]);
    float l_sum = 0.0f;
    float out_v = 0.0f;
    for (int s = 0; s < a.splits; ++s) {
        const float ls = a.part_ml[(base + s) * 2 + 1];
        if (ls == 0.0f) continue;
        const float w = expf(a.part_ml[(base + s) * 2] - m_max);
        l_sum += ls * w;
        out_v += a.part_o[(base + s) * 256 + d] * w;
    }
    a.out[(static_cast<int64_t>(b) * a.n_head + qh) * 256 + d] = (l_sum > 0.0f) ? (out_v / l_sum) : 0.0f;
}

// General fallback for non-256 head_dim (e.g. synthetic tiny qwen35moe models).
static __global__ void k_gqa_gen(AttnDecodeArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    if (qh >= a.n_head || threadIdx.x != 0) return;
    const int hd = a.head_dim;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int ctx_b = a.step->pos + b + 1;
    const float qscale = rsqrtf(static_cast<float>(hd));
    const float* qp = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * hd;
    float* op = a.out + (static_cast<int64_t>(b) * a.n_head + qh) * hd;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int i = 0; i < hd; ++i) op[i] = 0.0f;
    for (int c = 0; c < ctx_b; ++c) {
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

inline void launch_gqa_decode(const AttnDecodeArgs& a, cudaStream_t st) {
    const int group = a.n_head / a.n_kv;
    if (a.head_dim == 256 && group <= 32) {
        const int thr = group * 32;
        if (a.nb == 1) {
            k_gqa_split_256_multi<256, 16, 1><<<dim3(a.splits, a.n_kv, 1), thr, 0, st>>>(a);
        } else if (a.nb == 2) {
            k_gqa_split_256_multi<256, 16, 2><<<dim3(a.splits, a.n_kv, 1), thr, 0, st>>>(a);
        } else if (a.nb == 3) {
            k_gqa_split_256_multi<256, 16, 3><<<dim3(a.splits, a.n_kv, 1), thr, 0, st>>>(a);
        } else {
            k_gqa_split_256_multi<256, 16, 4><<<dim3(a.splits, a.n_kv, (a.nb + 3) / 4), thr, 0, st>>>(a);
        }
        dim3 g2(a.n_head, a.nb);
        k_gqa_combine_256<<<g2, 256, 0, st>>>(a);
        return;
    }
    dim3 g(a.n_head, a.nb);
    k_gqa_gen<<<g, 32, 0, st>>>(a);
}

}  // namespace tona::cuda::kern
