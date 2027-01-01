// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Split-K FlashDecoding GQA attention types, shared device helpers, split calibration state, and host launch
// declarations (kernels/tu/attn.cu).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/kv_int8_dev.h"
#include "backends/cuda/kernels/ops.h"
#include "base/env.h"

namespace tona::cuda::kern {

// Split counts of the decode attention, the same for every pass width B = 1..8 so that the attention output of a
// position does not depend on the width. Each count is one value per process: TONA_CUDA_ATTN_SPLITS /
// TONA_CUDA_QSA_SPLITS pin it, otherwise the engine times the kernel at start (attn_calib.h) and sets it once before
// the scratch is sized; a read before that freezes the default, so a count never changes under a buffer sized for
// another.
constexpr int kAttnSplitsMax = 256;
constexpr int kAttnSplitsDefault = 128;
constexpr int kQsaSplitsDefault = 32;

// 0: not decided, > 0: calibrated, -1: the default was read before a calibration and stays
std::atomic<int>& dense_splits_state();
std::atomic<int>& qsa_splits_state();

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
    int kv_row8 = 0;  // bytes of an int8 row (kv_int8_dev.h); 0: F16 tensors kv_k and kv_v
};

template <int HD, int TileC>
__device__ __forceinline__ void stage_f16_tile(const AttnDecodeArgs& a, int kvh, int base, int cnt,
                                               __half (&s_k)[TileC][HD], __half (&s_v)[TileC][HD]) {
    constexpr int kVecs = HD / 8;  // 8 halfs = 16 bytes (uint4)
    const KvRef kv = kv_ref_of(a, a.n_kv, HD);
    for (int idx = threadIdx.x; idx < cnt * kVecs; idx += blockDim.x) {
        const int t = idx / kVecs;
        const int v = idx % kVecs;
        *reinterpret_cast<uint4*>(&s_k[t][v * 8]) = kv.load8(false, base + t, kvh, v * 8);
        *reinterpret_cast<uint4*>(&s_v[t][v * 8]) = kv.load8(true, base + t, kvh, v * 8);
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

void launch_gqa_decode(const AttnDecodeArgs& a, cudaStream_t st);
void launch_gqa_combine_256(const AttnDecodeArgs& a, int nb, cudaStream_t st);
void launch_gqa_gen(const AttnDecodeArgs& a, int nb, cudaStream_t st);

}  // namespace tona::cuda::kern
