// Causal attention of the embedder: every token attends to the tokens before it in its own sequence. head_dim 128.
// One block handles a tile of query tokens of one sequence for one KV head, with all query heads of that KV group
// (GQA), so every K and V tile read from global memory serves up to kAttnRows rows. FP32 on the CUDA cores, online softmax.
#pragma once

#include <algorithm>
#include <vector>

#include "models/qwen3_embed/cuda/util.cuh"

namespace tona::qwen3_embed::cu {

constexpr int kAttnHeadDim = 128;
constexpr int kAttnRows = 64;      // (token, head) rows per block
constexpr int kAttnKeys = 32;      // keys per step
constexpr int kAttnThreads = 256;  // 32 row pairs x 8 key lanes in the score step, 16 row quads x 16 column groups in the value step
constexpr int kQPad = kAttnHeadDim + 4;
// Floats of dynamic shared memory: Q tile, K tile, V tile, P transposed, rescale factor and sum per row
constexpr int kAttnSmemFloats = kAttnRows * kQPad + kAttnKeys * kQPad + kAttnKeys * kAttnHeadDim + kAttnKeys * kAttnRows + 2 * kAttnRows;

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

// Arguments of k_attention. The result is FP32 in out, or, when oq is set, quantized to Q8_0 rows (oq, block-major scales od) exactly as
// quant_block of ops.cuh does it, so the o projection reads it without a separate pass.
struct AttnArgs {
    const float *q, *k, *v;
    const AttnTile* tiles;
    float* out;
    int8_t* oq;
    float* od;
    int n_head, n_kv;
    float scale;
    int ld;  // rows between two k blocks of the scales od
};

// s[2][4] += Q rows (2) . K rows (4) over the 128 dimensions
__device__ __forceinline__ void attn_scores(const float* qs, const float* ks, int tr, int tc, float (&s)[2][4]) {
    for (int d = 0; d < kAttnHeadDim; d += 4) {
        const float4 qa = *(const float4*)&qs[(2 * tr) * kQPad + d], qb = *(const float4*)&qs[(2 * tr + 1) * kQPad + d];
        for (int i = 0; i < 4; i++) {
            const float4 kk = *(const float4*)&ks[(tc + 8 * i) * kQPad + d];
            s[0][i] = fmaf(qa.x, kk.x, fmaf(qa.y, kk.y, fmaf(qa.z, kk.z, fmaf(qa.w, kk.w, s[0][i]))));
            s[1][i] = fmaf(qb.x, kk.x, fmaf(qb.y, kk.y, fmaf(qb.z, kk.z, fmaf(qb.w, kk.w, s[1][i]))));
        }
    }
}

// Online softmax step of one row for this thread's 4 keys; writes P (transposed) and the rescale factor
__device__ __forceinline__ void attn_softmax_row(float (&sv)[4], int row, int tc, float& m, float& lp, float* pt, float* cs) {
    float mx = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
    for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const float mn = fmaxf(m, mx);
    const float corr = mn == -INFINITY ? 1.0f : expf(m - mn);
    float sum = 0.0f;
    for (int i = 0; i < 4; i++) {
        const float p = mn == -INFINITY ? 0.0f : expf(sv[i] - mn);
        pt[(tc + 8 * i) * kAttnRows + row] = p;
        sum += p;
    }
    lp = lp * corr + sum;
    m = mn;
    if (tc == 0) cs[row] = corr;
}

// acc[4 rows][8 columns] = acc * corr + P . V for the K/V tile in shared memory
__device__ __forceinline__ void attn_values(const float* vs, const float* pt, const float* cs, int rg, int dg, float (&acc)[4][8]) {
    for (int r = 0; r < 4; r++) {
        const float c = cs[4 * rg + r];
        for (int e = 0; e < 8; e++) acc[r][e] *= c;
    }
    for (int c = 0; c < kAttnKeys; c++) {
        const float4 p = *(const float4*)&pt[c * kAttnRows + 4 * rg];
        const float4 v0 = *(const float4*)&vs[c * kAttnHeadDim + 8 * dg], v1 = *(const float4*)&vs[c * kAttnHeadDim + 8 * dg + 4];
        const float pr[4] = {p.x, p.y, p.z, p.w}, vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        for (int r = 0; r < 4; r++)
            for (int e = 0; e < 8; e++) acc[r][e] = fmaf(pr[r], vv[e], acc[r][e]);
    }
}

__device__ __forceinline__ void attn_load_q(float* qs, const float* q, const AttnTile& T, int kvh, int group, int nq, int qd) {
    for (int i = threadIdx.x; i < kAttnRows * 32; i += kAttnThreads) {
        const int r = i >> 5, c4 = i & 31, ql = r / group, g = r % group;
        float4 val = make_float4(0, 0, 0, 0);
        if (ql < nq) val = *(const float4*)(q + (size_t)(T.start + T.q0 + ql) * qd + (kvh * group + g) * kAttnHeadDim + c4 * 4);
        *(float4*)&qs[r * kQPad + c4 * 4] = val;
    }
}

__device__ __forceinline__ void attn_load_kv(float* ks, float* vs, const float* k, const float* v, const AttnTile& T, int j0, int kvh, int kd) {
    for (int i = threadIdx.x; i < kAttnKeys * 32; i += kAttnThreads) {
        const int c = i >> 5, c4 = i & 31, j = j0 + c;
        float4 kk = make_float4(0, 0, 0, 0), vv = kk;
        if (j < T.len) {
            kk = *(const float4*)(k + (size_t)(T.start + j) * kd + kvh * kAttnHeadDim + c4 * 4);
            vv = *(const float4*)(v + (size_t)(T.start + j) * kd + kvh * kAttnHeadDim + c4 * 4);
        }
        *(float4*)&ks[c * kQPad + c4 * 4] = kk;
        *(float4*)&vs[c * kAttnHeadDim + c4 * 4] = vv;
    }
}

// Q8_0 quantization of the 8 values of this thread; the 32-value block is held by 4 neighbouring threads. All threads of
// the 4 take part in the shuffles, rows past the end of the sequence only skip the stores.
__device__ __forceinline__ void attn_store_q8(const AttnArgs& a, const float (&o)[8], size_t at, bool valid) {
    float amax = 0.0f;
    for (int e = 0; e < 8; e++) amax = fmaxf(amax, fabsf(o[e]));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const float sc = amax / 127.0f, id = sc != 0.0f ? 1.0f / sc : 0.0f;
    if (!valid) return;
    alignas(8) int8_t q[8];
    for (int e = 0; e < 8; e++) q[e] = (int8_t)roundf(o[e] * id);
    *(int2*)(a.oq + at) = *(const int2*)q;
    if ((threadIdx.x & 3) == 0) a.od[((at % ((size_t)a.n_head * kAttnHeadDim)) / 32) * a.ld + at / ((size_t)a.n_head * kAttnHeadDim)] = __half2float(__float2half_rn(sc));
}

// out [t][n_head * 128]; grid (tiles, n_kv). Query head h reads KV head h / (n_head / n_kv); the group size divides 64.
__global__ void __launch_bounds__(kAttnThreads) k_attention(AttnArgs a) {
    extern __shared__ __align__(16) float sm[];
    float* qs = sm;
    float* ks = qs + kAttnRows * kQPad;
    float* vs = ks + kAttnKeys * kQPad;
    float* pt = vs + kAttnKeys * kAttnHeadDim;
    float* cs = pt + kAttnKeys * kAttnRows;
    float* ls = cs + kAttnRows;
    const AttnTile T = a.tiles[blockIdx.x];
    const int kvh = blockIdx.y, group = a.n_head / a.n_kv, qt = kAttnRows / group;
    const int qd = a.n_head * kAttnHeadDim, kd = a.n_kv * kAttnHeadDim;
    const int tid = threadIdx.x, tr = tid >> 3, tc = tid & 7, rg = tid >> 4, dg = tid & 15;
    const int nq = min(qt, T.len - T.q0), q_hi = min(T.q0 + qt, T.len);
    attn_load_q(qs, a.q, T, kvh, group, nq, qd);
    float m[2] = {-INFINITY, -INFINITY}, lp[2] = {0.0f, 0.0f}, acc[4][8] = {};
    for (int j0 = 0; j0 < q_hi; j0 += kAttnKeys) {
        __syncthreads();
        attn_load_kv(ks, vs, a.k, a.v, T, j0, kvh, kd);
        __syncthreads();
        float s[2][4] = {};
        attn_scores(qs, ks, tr, tc, s);
        for (int rr = 0; rr < 2; rr++) {
            const int row = 2 * tr + rr, tq = T.q0 + row / group;
            float sv[4];
            for (int i = 0; i < 4; i++) {
                const int j = j0 + tc + 8 * i;
                sv[i] = j <= tq && j < T.len ? s[rr][i] * a.scale : -INFINITY;
            }
            attn_softmax_row(sv, row, tc, m[rr], lp[rr], pt, cs);
        }
        __syncthreads();
        attn_values(vs, pt, cs, rg, dg, acc);
    }
    for (int rr = 0; rr < 2; rr++) {
        for (int o = 1; o < 8; o <<= 1) lp[rr] += __shfl_xor_sync(0xFFFFFFFFu, lp[rr], o);
        if (tc == 0) ls[2 * tr + rr] = lp[rr];
    }
    __syncthreads();
    for (int r = 0; r < 4; r++) {
        const int row = 4 * rg + r, ql = row / group, g = row % group;
        const float inv = 1.0f / ls[row];
        float o[8];
        for (int e = 0; e < 8; e++) o[e] = acc[r][e] * inv;
        const size_t at = (size_t)(T.start + T.q0 + ql) * qd + (kvh * group + g) * kAttnHeadDim + 8 * dg;
        if (a.oq) {
            attn_store_q8(a, o, at, ql < nq);
        } else if (ql < nq) {
            *(float4*)(a.out + at) = make_float4(o[0], o[1], o[2], o[3]);
            *(float4*)(a.out + at + 4) = make_float4(o[4], o[5], o[6], o[7]);
        }
    }
}

inline void launch_attention(const AttnArgs& a, int n_tiles, cudaStream_t st) {
    constexpr int bytes = kAttnSmemFloats * (int)sizeof(float);
    static const cudaError_t once = cudaFuncSetAttribute(k_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    TONA_CK(once);
    k_attention<<<dim3(n_tiles, a.n_kv), kAttnThreads, bytes, st>>>(a);
}

}  // namespace tona::qwen3_embed::cu
