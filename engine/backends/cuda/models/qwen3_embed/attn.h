// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Causal attention of the embedder: every token attends to the tokens before it in its own sequence. head_dim 128.
// One block handles a tile of query tokens of one sequence for one KV head, with all query heads of that KV group
// (GQA), so every K and V tile read from global memory serves up to kAttnRows rows. Flash attention on the FP16 tensor
// cores (FP32 accumulation, online softmax in FP32): Q, K, V and the probabilities are rounded to FP16 for the
// products, as the F16 K/V cache and flash attention of llama.cpp do. Decision: FP16 products, because the retrieval
// quality of the index is unchanged (research/measurements/2026-11-29-qwen3-embedding.md).
#pragma once

#include <algorithm>
#include <vector>

#include "backends/cuda/models/qwen3_embed/util.h"

namespace tona::qwen3_embed::cu {

constexpr int kAttnHeadDim = 128;
constexpr int kAttnRows = 64;  // (token, head) rows per block: 4 warps of 16
constexpr int kAttnKeys = 64;  // keys per step
constexpr int kAttnThreads = 128;
constexpr int kKPad = kAttnHeadDim + 8;  // halves per row of the K and V tiles: 272 bytes, no bank conflicts

// Query tokens [q0, q0 + tokens per tile) of the sequence that starts at row `start` and has `len` tokens
struct AttnTile {
    int start, len, q0;
};

// Tiles of all sequences, the ones with the most keys first so the late blocks are short
inline std::vector<AttnTile> build_attn_tiles(const std::vector<int>& lens, int group) {
    const int qt = kAttnRows / group;
    std::vector<AttnTile> tiles;
    int start = 0;
    for (const int len : lens) {
        for (int q0 = 0; q0 < len; q0 += qt) tiles.push_back({start, len, q0});
        start += len;
    }
    std::stable_sort(tiles.begin(), tiles.end(), [qt](const AttnTile& a, const AttnTile& b) {
        return std::min(a.q0 + qt, a.len) > std::min(b.q0 + qt, b.len);
    });
    return tiles;
}

// Arguments of k_attention. The result is FP32 in out, or, when oq is set, quantized to Q8_0 rows (oq, block-major
// scales od) exactly as quant_block of ops.h does it, so the o projection reads it without a separate pass. Query rows
// arrive as the raw FP32 product; their per head RMS norm (weights w) and NeoX RoPE (tables cos, sin) are done as the
// rows are loaded. K and V arrive as FP16 (K already normalized and rotated).
struct AttnArgs {
    const float* q;
    const __half *k, *v;
    const float *qw, *cos, *sin;
    float eps;
    const AttnTile* tiles;
    float* out;
    int8_t* oq;
    float* od;
    int n_head, n_kv;
    float scale;
    int ld;  // rows between two k blocks of the scales od
};

__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// B fragment (k16 x n8) of a row-major [k][n] tile in shared memory; lanes 0..15 give the addresses of the 16 k rows
__device__ __forceinline__ void ldmatrix_b_trans(uint32_t& b0, uint32_t& b1, const __half* row) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(s));
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// The 32 values of a query row (position pos) that this lane holds, after RMS norm and RoPE: y[kk * 4 + j] is dimension
// 16 kk + 2 t + j for j 0, 1 and 16 kk + 8 + 2 t + j - 2 for j 2, 3; the RoPE partner (+ 64) is kk + 4 of the same
// lane.
__device__ __forceinline__ void attn_q_row(float (&y)[32], const float* row, int pos, const AttnArgs& a, int t) {
    double ss = 0;
    for (int kk = 0; kk < 8; kk++) {
        const float2 u = *(const float2*)(row + kk * 16 + 2 * t), v = *(const float2*)(row + kk * 16 + 8 + 2 * t);
        y[kk * 4] = u.x, y[kk * 4 + 1] = u.y, y[kk * 4 + 2] = v.x, y[kk * 4 + 3] = v.y;
        ss += (double)u.x * u.x + (double)u.y * u.y + (double)v.x * v.x + (double)v.y * v.y;
    }
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
    const float scale = 1.0f / sqrtf((float)(ss / kAttnHeadDim) + a.eps);
    for (int kk = 0; kk < 8; kk++) {
        const float2 u = *(const float2*)(a.qw + kk * 16 + 2 * t), v = *(const float2*)(a.qw + kk * 16 + 8 + 2 * t);
        y[kk * 4] = y[kk * 4] * scale * u.x, y[kk * 4 + 1] = y[kk * 4 + 1] * scale * u.y;
        y[kk * 4 + 2] = y[kk * 4 + 2] * scale * v.x, y[kk * 4 + 3] = y[kk * 4 + 3] * scale * v.y;
    }
    for (int kk = 0; kk < 4; kk++) {
        for (int j = 0; j < 4; j++) {
            const int i = kk * 16 + (j < 2 ? 2 * t + j : 8 + 2 * t + j - 2);
            const float c = a.cos[(size_t)pos * (kAttnHeadDim / 2) + i],
                        s = a.sin[(size_t)pos * (kAttnHeadDim / 2) + i];
            const float x0 = y[kk * 4 + j], x1 = y[(kk + 4) * 4 + j];
            y[kk * 4 + j] = x0 * c - x1 * s;
            y[(kk + 4) * 4 + j] = x0 * s + x1 * c;
        }
    }
}

// The A fragments (16 rows x 128) of query rows g and g + 8 of the warp; a null row (past the end of the sequence) is 0
__device__ __forceinline__ void attn_q_frags(uint32_t (&qf)[8][4], const float* const (&qrow)[2], const int (&tq)[2],
                                             const AttnArgs& a, int t) {
    float y[2][32];
    for (int r = 0; r < 2; r++) {
        // every lane takes part in the shuffles of attn_q_row: a missing row reads row 0 and is zeroed afterwards
        attn_q_row(y[r], qrow[r] ? qrow[r] : a.q, qrow[r] ? tq[r] : 0, a, t);
        for (int i = 0; i < 32 && !qrow[r]; i++) y[r][i] = 0.0f;
    }
    for (int kk = 0; kk < 8; kk++) {
        qf[kk][0] = pack_half2(y[0][kk * 4], y[0][kk * 4 + 1]), qf[kk][1] = pack_half2(y[1][kk * 4], y[1][kk * 4 + 1]);
        qf[kk][2] = pack_half2(y[0][kk * 4 + 2], y[0][kk * 4 + 3]),
        qf[kk][3] = pack_half2(y[1][kk * 4 + 2], y[1][kk * 4 + 3]);
    }
}

// Copies the keys j0 .. j0 + 63 of the sequence (K and V of one KV head) into shared memory; rows past the end are 0
__device__ __forceinline__ void attn_load_kv(__half (*ks)[kKPad], __half (*vs)[kKPad], const AttnArgs& a,
                                             const AttnTile& T, int j0, int kvh) {
    const int kd = a.n_kv * kAttnHeadDim;
    for (int i = threadIdx.x; i < kAttnKeys * 16; i += kAttnThreads) {
        const int c = i >> 4, ch = i & 15, j = j0 + c;
        uint4 kk = make_uint4(0, 0, 0, 0), vv = kk;
        if (j < T.len) {
            kk = *(const uint4*)(a.k + (size_t)(T.start + j) * kd + kvh * kAttnHeadDim + ch * 8);
            vv = *(const uint4*)(a.v + (size_t)(T.start + j) * kd + kvh * kAttnHeadDim + ch * 8);
        }
        *(uint4*)&ks[c][ch * 8] = kk;
        *(uint4*)&vs[c][ch * 8] = vv;
    }
}

// Scores of the warp's 16 rows against the 64 keys of the tile, masked and scaled; s[nt][e]: e 0, 1 row g, e 2, 3 row g
// + 8
__device__ __forceinline__ void attn_scores(const __half (*ks)[kKPad], const uint32_t (&qf)[8][4], float (&s)[8][4],
                                            int g, int t) {
    for (int nt = 0; nt < 8; nt++) {
        for (int e = 0; e < 4; e++) s[nt][e] = 0.0f;
        for (int kk = 0; kk < 8; kk++) {
            const uint32_t b0 = *(const uint32_t*)&ks[nt * 8 + g][kk * 16 + 2 * t];
            const uint32_t b1 = *(const uint32_t*)&ks[nt * 8 + g][kk * 16 + 8 + 2 * t];
            mma_f16(s[nt], qf[kk], b0, b1);
        }
    }
}

// Online softmax of the two rows of this thread over the tile: P as FP16 A fragments in pa, the rescale factors of the
// rows
__device__ __forceinline__ void attn_softmax(float (&s)[8][4], const int (&tq)[2], int j0, int len, float scale,
                                             float (&m)[2], float (&l)[2], uint32_t (&pa)[8][2], float (&corr)[2],
                                             int t) {
    constexpr float kLog2e = 1.4426950408889634f;
    for (int r = 0; r < 2; r++) {
        float mx = -INFINITY;
        for (int nt = 0; nt < 8; nt++)
            for (int e = 0; e < 2; e++) {
                const int j = j0 + nt * 8 + 2 * t + e;
                float& v = s[nt][r * 2 + e];
                v = j <= tq[r] && j < len ? v * scale : -INFINITY;
                mx = fmaxf(mx, v);
            }
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
        const float mn = fmaxf(m[r], mx);
        corr[r] = mn == -INFINITY ? 1.0f : exp2f((m[r] - mn) * kLog2e);
        float sum = 0.0f;
        for (int nt = 0; nt < 8; nt++) {
            const float p0 = mn == -INFINITY ? 0.0f : exp2f((s[nt][r * 2] - mn) * kLog2e);
            const float p1 = mn == -INFINITY ? 0.0f : exp2f((s[nt][r * 2 + 1] - mn) * kLog2e);
            pa[nt][r] = pack_half2(p0, p1);
            const float2 rounded = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt][r]));
            sum += rounded.x + rounded.y;
        }
        l[r] = l[r] * corr[r] + sum;
        m[r] = mn;
    }
}

// o[dn][..] = o * corr + P . V for the 64 keys of the tile
__device__ __forceinline__ void attn_values(const __half (*vs)[kKPad], const uint32_t (&pa)[8][2],
                                            const float (&corr)[2], float (&o)[16][4], int lane) {
    for (int dn = 0; dn < 16; dn++) {
        o[dn][0] *= corr[0], o[dn][1] *= corr[0], o[dn][2] *= corr[1], o[dn][3] *= corr[1];
    }
    for (int kc = 0; kc < 4; kc++) {
        const uint32_t a[4] = {pa[2 * kc][0], pa[2 * kc][1], pa[2 * kc + 1][0], pa[2 * kc + 1][1]};
        for (int dn = 0; dn < 16; dn++) {
            uint32_t b0, b1;
            ldmatrix_b_trans(b0, b1, &vs[kc * 16 + (lane & 15)][dn * 8]);
            mma_f16(o[dn], a, b0, b1);
        }
    }
}

struct AttnOutRow {
    int half;
    float inv;
    size_t row_at;
    int token;
    bool valid;
    int head;
    int t;
};

// Q8_0 quantization of the 8 values a thread holds per 32-value block, written with the rows' scales (lane t = 0)
__device__ __forceinline__ void attn_store_q8(const AttnArgs& a, const float (&o)[16][4], const AttnOutRow& d) {
    for (int b = 0; b < 4; b++) {
        float amax = 0.0f;
        for (int dn = 4 * b; dn < 4 * b + 4; dn++)
            for (int e = 0; e < 2; e++) amax = fmaxf(amax, fabsf(o[dn][d.half * 2 + e] * d.inv));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        const float sc = amax / 127.0f, id = sc != 0.0f ? 1.0f / sc : 0.0f;
        if (!d.valid) continue;
        for (int dn = 4 * b; dn < 4 * b + 4; dn++) {
            const int8_t q0 = (int8_t)roundf(o[dn][d.half * 2] * d.inv * id),
                         q1 = (int8_t)roundf(o[dn][d.half * 2 + 1] * d.inv * id);
            *(uint16_t*)(a.oq + d.row_at + dn * 8 + 2 * d.t) = (uint16_t)((uint8_t)q0 | (uint16_t)(uint8_t)q1 << 8);
        }
        if (d.t == 0) a.od[(size_t)(d.head * 4 + b) * a.ld + d.token] = __half2float(__float2half_rn(sc));
    }
}

// out [t][n_head * 128]; grid (tiles, n_kv). Query head h reads KV head h / (n_head / n_kv); the group size divides 64.
__global__ void __launch_bounds__(kAttnThreads) k_attention(AttnArgs a) {
    __shared__ __align__(16) __half ks[kAttnKeys][kKPad];
    __shared__ __align__(16) __half vs[kAttnKeys][kKPad];
    const AttnTile T = a.tiles[blockIdx.x];
    const int kvh = blockIdx.y, group = a.n_head / a.n_kv, qt = kAttnRows / group, qd = a.n_head * kAttnHeadDim;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int nq = min(qt, T.len - T.q0), q_hi = min(T.q0 + qt, T.len);
    const int row[2] = {warp * 16 + g, warp * 16 + g + 8};  // rows of the block: ql * group + head within the group
    const float* qrow[2];                                   // raw rows (null past the end of the sequence)
    int tq[2], hd[2];
    for (int r = 0; r < 2; r++) {
        const int ql = row[r] / group;
        tq[r] = T.q0 + ql, hd[r] = kvh * group + row[r] % group;
        qrow[r] = ql < nq ? a.q + (size_t)(T.start + tq[r]) * qd + hd[r] * kAttnHeadDim : nullptr;
    }
    uint32_t qf[8][4];
    attn_q_frags(qf, qrow, tq, a, t);
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f}, o[16][4] = {};
    for (int j0 = 0; j0 < q_hi; j0 += kAttnKeys) {
        __syncthreads();
        attn_load_kv(ks, vs, a, T, j0, kvh);
        __syncthreads();
        float s[8][4];
        uint32_t pa[8][2];
        float corr[2];
        attn_scores(ks, qf, s, g, t);
        attn_softmax(s, tq, j0, T.len, a.scale, m, l, pa, corr, t);
        attn_values(vs, pa, corr, o, lane);
    }
    for (int r = 0; r < 2; r++) {
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
        l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
        const float inv = 1.0f / l[r];
        const bool valid = row[r] / group < nq;
        const size_t at = (size_t)(T.start + tq[r]) * qd + hd[r] * kAttnHeadDim;
        if (a.oq) {
            attn_store_q8(a, o, {r, inv, at, T.start + tq[r], valid, hd[r], t});
        } else if (valid) {
            for (int dn = 0; dn < 16; dn++)
                *(float2*)(a.out + at + dn * 8 + 2 * t) = make_float2(o[dn][r * 2] * inv, o[dn][r * 2 + 1] * inv);
        }
    }
}

inline void launch_attention(const AttnArgs& a, int n_tiles, cudaStream_t st) {
    k_attention<<<dim3(n_tiles, a.n_kv), kAttnThreads, 0, st>>>(a);
}

}  // namespace tona::qwen3_embed::cu
