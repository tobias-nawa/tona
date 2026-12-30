// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inner tile of the MinerU vision attention on WMMA (included by tower.hip only; there is no -fgpu-rdc). The matrix
// products are the WMMA GEMM of backends/hip/kernels/gemm, the passes between them are
// models/mineru/gpu/reader_kernels.h; here is the full attention of one image with an online softmax. Matrix
// instructions: AMD RDNA 4 ISA, "WMMA" (V_WMMA_F32_16X16X16_F16, wave32; the layout of the operands is the one of
// gemm_dev.h), and the GPUOpen article "Using the Matrix Cores of AMD RDNA 4 architecture GPUs".
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "backends/hip/kernels/lds_sync.h"
#include "backends/hip/kernels/wmma_f16.h"
#include "models/mineru/gpu/reader_kernels.h"

namespace tona::gpu::mineru {

using namespace tona::mineru::gpu;

using half8 = _Float16 __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));

constexpr int kAttnWaves = 4, kAttnThreads = 32 * kAttnWaves, kAttnKeys = 32;

template <int HD>
struct AttnGeo {
    static_assert(HD % 16 == 0 && HD <= 128, "head sizes with a tested tile: multiples of 16 up to 128");
    static constexpr int STEPS = HD / 16;
    static constexpr int LQ = HD + 8;         // row stride of K in the LDS, in halves
    static constexpr int VS = kAttnKeys + 8;  // row stride of V^T
    static constexpr int PS = kAttnKeys + 8;  // row stride of the probabilities
    static constexpr int LDS_BYTES = (kAttnKeys * LQ + HD * VS + kAttnWaves * 16 * PS) * 2;
};

// What one tile stages: the K and V rows [k0, k0 + valid) of one head
struct StageArgs {
    const _Float16* qkv;
    int E, head, k0, valid;
};

template <int HD>
__device__ __forceinline__ void attn_stage(const StageArgs& a, _Float16* Ks, _Float16* Vt) {
    using G = AttnGeo<HD>;
    constexpr int PER_ROW = HD / 8;
    for (int i = threadIdx.x; i < kAttnKeys * PER_ROW; i += kAttnThreads) {
        const int key = i / PER_ROW, g = i % PER_ROW;
        half8 kv = {}, vv = {};
        if (key < a.valid) {
            const _Float16* base = a.qkv + size_t(a.k0 + key) * 3 * a.E + size_t(a.head) * HD + g * 8;
            kv = *reinterpret_cast<const half8*>(base + a.E);
            vv = *reinterpret_cast<const half8*>(base + 2 * a.E);
        }
        *reinterpret_cast<half8*>(&Ks[key * G::LQ + g * 8]) = kv;
#pragma unroll
        for (int j = 0; j < 8; j++) Vt[(g * 8 + j) * G::VS + key] = vv[j];
    }
}

struct SoftmaxScores {
    float8 s0, s1;
    int valid;
};

// Online softmax of one tile for the 8 rows a lane holds: new row maximum over the 16 lanes of a half wave, the scores
// of the tile as F16 probabilities in the wave's rows of the LDS, the running output scaled to the new maximum
template <int HD>
__device__ __forceinline__ void softmax_tile(const SoftmaxScores& sc, float8 (&o)[AttnGeo<HD>::STEPS], float (&m)[8],
                                             float (&lp)[8], _Float16* Ps) {
    using G = AttnGeo<HD>;
    const int lane = threadIdx.x & 31, r16 = lane & 15, kh = (lane >> 4) * 8;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const float v0 = r16 < sc.valid ? sc.s0[e] : -INFINITY, v1 = 16 + r16 < sc.valid ? sc.s1[e] : -INFINITY;
        float mt = fmaxf(v0, v1);
        for (int d = 8; d > 0; d >>= 1) mt = fmaxf(mt, __shfl_xor(mt, d));
        const float mn = fmaxf(m[e], mt), alpha = m[e] > -INFINITY ? __expf(m[e] - mn) : 0.0f;
        const float p0 = r16 < sc.valid ? __expf(v0 - mn) : 0.0f, p1 = 16 + r16 < sc.valid ? __expf(v1 - mn) : 0.0f;
        lp[e] = lp[e] * alpha + p0 + p1;
        m[e] = mn;
#pragma unroll
        for (int dt = 0; dt < G::STEPS; dt++) o[dt][e] *= alpha;
        const int row = wmma_row(kh, e);
        Ps[row * G::PS + r16] = (_Float16)p0;
        Ps[row * G::PS + 16 + r16] = (_Float16)p1;
    }
}

struct RowsOut {
    _Float16* out;
    AttnBlock blk;
    int head, E;
};

// The output rows of this wave: the running sum over the 16 lanes of a half wave, the division, F16 stores
template <int HD>
__device__ __forceinline__ void write_rows(const RowsOut& r, const float8 (&o)[AttnGeo<HD>::STEPS],
                                           const float (&lp)[8]) {
    using G = AttnGeo<HD>;
    const int w = threadIdx.x / 32, lane = threadIdx.x & 31, r16 = lane & 15, kh = (lane >> 4) * 8;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        float l = lp[e];
        for (int d = 8; d > 0; d >>= 1) l += __shfl_xor(l, d);
        const float inv = 1.0f / l;
        const int row = 16 * w + wmma_row(kh, e);
        if (row >= r.blk.qn) continue;
        _Float16* dst = r.out + size_t(r.blk.q0 + row) * r.E + size_t(r.head) * HD;
#pragma unroll
        for (int dt = 0; dt < G::STEPS; dt++) dst[dt * 16 + r16] = (_Float16)(o[dt][e] * inv);
    }
}

// The query fragments of this wave for the 16 queries it owns (zero beyond the group)
template <int HD>
__device__ __forceinline__ void load_queries(const _Float16* qkv, const AttnBlock& blk, int head, int E,
                                             half8 (&qa)[AttnGeo<HD>::STEPS]) {
    const int w = threadIdx.x / 32, lane = threadIdx.x & 31, kh = (lane >> 4) * 8, qrow = 16 * w + (lane & 15);
    for (int k2 = 0; k2 < AttnGeo<HD>::STEPS; k2++) {
        qa[k2] = {};
        if (qrow < blk.qn) {
            qa[k2] =
                *reinterpret_cast<const half8*>(qkv + size_t(blk.q0 + qrow) * 3 * E + size_t(head) * HD + 16 * k2 + kh);
        }
    }
}

// Full attention of one image, one head per grid row, 64 queries per block (4 waves of 16 rows, one K/V tile of 32 keys
// in the LDS shared by the waves). S = Q K^T and O += P V on WMMA, online softmax in F32; the row sums are kept per
// lane and added once at the end (the rescale factor is the same for all lanes of a row).
template <int HD>
__global__ __launch_bounds__(kAttnThreads) void k_vit_attention(const _Float16* qkv, _Float16* out,
                                                                const AttnBlock* blocks, int heads) {
    using G = AttnGeo<HD>;
    __shared__ __attribute__((aligned(16))) _Float16 Ks[kAttnKeys * G::LQ], Vt[HD * G::VS];
    __shared__ __attribute__((aligned(16))) _Float16 Ps[kAttnWaves][16 * G::PS];
    const AttnBlock blk = blocks[blockIdx.x];
    const int head = blockIdx.y, E = heads * HD, w = threadIdx.x / 32, lane = threadIdx.x & 31, r16 = lane & 15,
              kh = (lane >> 4) * 8;
    half8 qa[G::STEPS];
    load_queries<HD>(qkv, blk, head, E, qa);
    float8 o[G::STEPS] = {};
    float m[8], lp[8];
    for (int e = 0; e < 8; e++) m[e] = -INFINITY, lp[e] = 0.0f;
    for (int k0 = blk.k_begin; k0 < blk.k_end; k0 += kAttnKeys) {
        const int valid = min(kAttnKeys, blk.k_end - k0);
        lds_sync();
        attn_stage<HD>({qkv, E, head, k0, valid}, Ks, Vt);
        lds_sync();
        float8 s0 = {}, s1 = {};
#pragma unroll
        for (int k2 = 0; k2 < G::STEPS; k2++) {
            const half8 b0 = *reinterpret_cast<const half8*>(&Ks[r16 * G::LQ + 16 * k2 + kh]);
            const half8 b1 = *reinterpret_cast<const half8*>(&Ks[(16 + r16) * G::LQ + 16 * k2 + kh]);
            s0 = wmma_f16_w32(qa[k2], b0, s0);
            s1 = wmma_f16_w32(qa[k2], b1, s1);
        }
        softmax_tile<HD>({s0, s1, valid}, o, m, lp, Ps[w]);
        lds_sync();
#pragma unroll
        for (int k2 = 0; k2 < kAttnKeys / 16; k2++) {
            const half8 a = *reinterpret_cast<const half8*>(&Ps[w][r16 * G::PS + 16 * k2 + kh]);
#pragma unroll
            for (int dt = 0; dt < G::STEPS; dt++) {
                const half8 bv = *reinterpret_cast<const half8*>(&Vt[(dt * 16 + r16) * G::VS + 16 * k2 + kh]);
                o[dt] = wmma_f16_w32(a, bv, o[dt]);
            }
        }
    }
    write_rows<HD>({out, blk, head, E}, o, lp);
}

}  // namespace tona::gpu::mineru
