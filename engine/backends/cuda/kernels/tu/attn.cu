// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compiled-once TU for split-K FlashDecoding GQA attention kernels (attn.h).
#include "backends/cuda/kernels/attn.h"

namespace tona::cuda::kern {

namespace {

// Position of one block inside the shared-KV split kernel: first query b0, live queries b_cnt, query head qh.
struct GqaMultiPos {
    int b0;
    int b_cnt;
    int qh;
    int split;
};

// A split past the last KV tile contributes nothing: neutral (m, l) so the combine kernel skips it.
template <int KB>
__device__ __forceinline__ void gqa_multi_store_empty(const AttnDecodeArgs& a, const GqaMultiPos& p) {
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
__device__ __forceinline__ void gqa_multi_store(const AttnDecodeArgs& a, const GqaMultiPos& p,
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

__global__ void k_gqa_combine_256(AttnDecodeArgs a) {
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
__global__ void k_gqa_gen(AttnDecodeArgs a) {
    const int qh = blockIdx.x;
    const int b = blockIdx.y;
    if (qh >= a.n_head || threadIdx.x != 0) return;
    const int hd = a.head_dim;
    const int kvh = qh / (a.n_head / a.n_kv);
    const int ctx_b = a.step->pos + b + 1;
    const float qscale = rsqrtf(static_cast<float>(hd));
    const float* qp = a.q + (static_cast<int64_t>(b) * a.n_head + qh) * hd;
    float* op = a.out + (static_cast<int64_t>(b) * a.n_head + qh) * hd;
    const KvRef kv = kv_ref_of(a, a.n_kv, hd);
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (int i = 0; i < hd; ++i) op[i] = 0.0f;
    for (int c = 0; c < ctx_b; ++c) {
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

std::atomic<int>& dense_splits_state() {
    static std::atomic<int> v{0};
    return v;
}

std::atomic<int>& qsa_splits_state() {
    static std::atomic<int> v{0};
    return v;
}

void launch_gqa_decode(const AttnDecodeArgs& a, cudaStream_t st) {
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

void launch_gqa_combine_256(const AttnDecodeArgs& a, int nb, cudaStream_t st) {
    k_gqa_combine_256<<<dim3(a.n_head, nb), 256, 0, st>>>(a);
}

void launch_gqa_gen(const AttnDecodeArgs& a, int nb, cudaStream_t st) {
    k_gqa_gen<<<dim3(a.n_head, nb), 32, 0, st>>>(a);
}

}  // namespace tona::cuda::kern
