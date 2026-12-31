// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The router, the activation and the gather and combine of the experts, and the small F32 matrices of runtime/inkling.
#include <cmath>

#include "backends/hip/platform/hip_device.h"
#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/reduce_dev.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kThreads = 256;

// Larger of two (key, index) candidates; ties go to the lower index
__device__ inline bool better(float v, int i, float ov, int oi) { return v > ov || (v == ov && i < oi); }

// Best candidate over the per-wave winners
__device__ inline int best_of_waves(const float* red_v, const int* red_i, int nw) {
    float bv = red_v[0];
    int bi = red_i[0];
    for (int w = 1; w < nw; w++)
        if (better(red_v[w], red_i[w], bv, bi)) bv = red_v[w], bi = red_i[w];
    return bi;
}

__global__ void k_route(Route a) {
    __shared__ float key[256], score[256], red_v[8];
    __shared__ int red_i[8], sel[32];
    const int t = threadIdx.x, nw = blockDim.x / kWave;
    const float* logits = a.logits + (int64_t)blockIdx.x * a.n_expert;
    float s = 0, k = -INFINITY;
    if (t < a.n_expert) k = (s = sigmoid_f(logits[t])) + (a.bias ? a.bias[t] : 0.0f);
    key[t] = k;
    score[t] = s;
    __syncthreads();
    for (int r = 0; r < a.n_used; r++) {
        float v = key[t];
        int vi = t;
        for (int off = kWave / 2; off > 0; off /= 2) {
            const float pv = __shfl_xor(v, off, kWave);
            const int pi = __shfl_xor(vi, off, kWave);
            if (better(pv, pi, v, vi)) v = pv, vi = pi;
        }
        if (t % kWave == 0) red_v[t / kWave] = v, red_i[t / kWave] = vi;
        __syncthreads();
        if (t == 0) sel[r] = best_of_waves(red_v, red_i, nw);
        __syncthreads();
        if (t == sel[r]) key[t] = -INFINITY;
        __syncthreads();
    }
    if (t == 0) {
        float sum = 0;
        for (int r = 0; r < a.n_used; r++) sum += score[sel[r]];
        for (int r = 0; r < a.n_used; r++) {
            a.idx[(int64_t)blockIdx.x * a.n_used + r] = sel[r];
            a.w[(int64_t)blockIdx.x * a.n_used + r] = score[sel[r]] / (sum + a.eps) * a.scale;
            if (a.count) atomicAdd(&a.count[sel[r]], 1u);
        }
    }
}

__global__ void k_situ(const float* gu, float* act, int ff, int rows, float beta, float lb) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * ff) return;
    const int64_t r = i / ff, j = i % ff;
    const float g = gu[r * 2 * ff + j], u = gu[r * 2 * ff + ff + j];
    const float a = beta * tanhf(g / beta) * sigmoid_f(g);
    act[i] = a * (lb > 0.0f ? lb * tanhf(u / lb) : u);
}

struct Half4 {
    _Float16 x, y, z, w;
};

__device__ __forceinline__ _Float16 situ_val(float g, float u, float beta, float lb) {
    const float a = beta * tanhf(g / beta) * sigmoid_f(g);
    return (_Float16)(a * (lb > 0.0f ? lb * tanhf(u / lb) : u));
}

__global__ void k_situ_f16_v4(const float* gu, _Float16* act, int ff, int rows, float beta, float lb) {
    const int ff4 = ff >> 2;
    const int64_t j4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int r = (int)blockIdx.y;
    if (j4 >= ff4 || r >= rows) return;
    const float4* const row4 = reinterpret_cast<const float4*>(gu + (int64_t)r * 2 * ff);
    const float4 gv = row4[j4], uv = row4[ff4 + j4];
    reinterpret_cast<Half4*>(act + (int64_t)r * ff)[j4] = {
        situ_val(gv.x, uv.x, beta, lb), situ_val(gv.y, uv.y, beta, lb), situ_val(gv.z, uv.z, beta, lb),
        situ_val(gv.w, uv.w, beta, lb)};
}

__global__ void k_situ_f16(const float* gu, _Float16* act, int ff, int rows, float beta, float lb) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * ff) return;
    const int64_t r = i / ff, j = i % ff;
    const float g = gu[r * 2 * ff + j], u = gu[r * 2 * ff + ff + j];
    const float a = beta * tanhf(g / beta) * sigmoid_f(g);
    act[i] = (_Float16)(a * (lb > 0.0f ? lb * tanhf(u / lb) : u));
}

__global__ void k_gather_f16_v4(const float* x, const int32_t* tok, _Float16* out, int d) {
    const int d4 = d >> 2;
    const float4* const src = reinterpret_cast<const float4*>(x + (int64_t)tok[blockIdx.x] * d);
    Half4* const dst = reinterpret_cast<Half4*>(out + (int64_t)blockIdx.x * d);
    for (int i = (int)threadIdx.x; i < d4; i += blockDim.x) {
        const float4 v = src[i];
        dst[i] = {(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
    }
}

__global__ void k_gather_f16(const float* x, const int32_t* tok, _Float16* out, int d) {
    const float* src = x + (int64_t)tok[blockIdx.x] * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) out[(int64_t)blockIdx.x * d + i] = (_Float16)src[i];
}

__global__ void k_combine_rows_v4(float* acc, const float* y, const int32_t* pair, const float* w, int n_used, int d) {
    const int d4 = d >> 2;
    const int k4 = (int)(blockIdx.y * blockDim.x + threadIdx.x);
    if (k4 >= d4) return;
    const float4* const y4 = reinterpret_cast<const float4*>(y);
    float4 sum = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < n_used; i++) {
        const int p = pair[blockIdx.x * n_used + i];
        const float wt = w[p];
        const float4 v = y4[(int64_t)p * d4 + k4];
        sum.x += wt * v.x, sum.y += wt * v.y, sum.z += wt * v.z, sum.w += wt * v.w;
    }
    reinterpret_cast<float4*>(acc + (int64_t)blockIdx.x * d)[k4] = sum;
}

// Block (token, chunk of 256 channels): one channel per thread, so the n_used loads of a thread are in flight together
// (one block per token walked the channels in 9 dependent rounds: 22 us per visit)
__global__ void k_combine_rows(float* acc, const float* y, const int32_t* pair, const float* w, int n_used, int d) {
    const int k = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= d) return;
    float sum = 0;
    for (int i = 0; i < n_used; i++) {
        const int p = pair[blockIdx.x * n_used + i];
        sum += w[p] * y[(int64_t)p * d + k];
    }
    acc[(int64_t)blockIdx.x * d + k] = sum;
}

__device__ inline float weight_at(const void* w, uint32_t type, int64_t i) {
    if (type == 0) return static_cast<const float*>(w)[i];
    if (type == 1) return static_cast<float>(static_cast<const _Float16*>(w)[i]);
    return __uint_as_float((uint32_t)static_cast<const uint16_t*>(w)[i] << 16);  // BF16
}

// Small-batch (tokens <= 8): 8 rows per block (1 wave per row), reading each weight once for all tokens in registers
__global__ void __launch_bounds__(kThreads) k_small_gemm(SmallGemm a) {
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    const int r = blockIdx.x * (kThreads / kWave) + wave;
    if (r >= a.rows) return;
    float acc[8] = {};
    const int T = a.tokens;
    if (a.type == 30 && (a.in & 7) == 0) {
        const uint4* w4 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.w) + (int64_t)r * a.in);
        const int n8 = a.in / 8;
        for (int k8 = lane; k8 < n8; k8 += kWave) {
            const uint4 raw = w4[k8];
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
            float wv[8];
#pragma unroll
            for (int j = 0; j < 8; j++) wv[j] = __uint_as_float((uint32_t)h[j] << 16);
            const int k0 = k8 * 8;
            for (int t = 0; t < T; t++) {
                const float4* x4 = reinterpret_cast<const float4*>(a.x + (int64_t)t * a.ldx + k0);
                const float4 a0 = x4[0], a1 = x4[1];
                acc[t] += a0.x * wv[0] + a0.y * wv[1] + a0.z * wv[2] + a0.w * wv[3] + a1.x * wv[4] + a1.y * wv[5] +
                          a1.z * wv[6] + a1.w * wv[7];
            }
        }
    } else {
        for (int k = lane; k < a.in; k += kWave) {
            const float wv = weight_at(a.w, a.type, (int64_t)r * a.in + k);
            for (int t = 0; t < T; t++) acc[t] += a.x[(int64_t)t * a.ldx + k] * wv;
        }
    }
    for (int t = 0; t < T; t++) {
        float s = acc[t];
        for (int off = kWave / 2; off > 0; off /= 2) s += __shfl_xor(s, off, kWave);
        if (lane == 0) a.y[(int64_t)t * a.ldy + r] = s;
    }
}

// The same product for many tokens as a tiled GEMM: block (32 rows, 32 tokens), 16 x 16 threads of 2 x 2 outputs, k in
// tiles of 32 through the LDS. The kernel above reads every weight row once per 8 tokens from the cache with a wave of
// 32 lanes per output: at 128 tokens and 64 inputs (the controllers) that was 36,000 blocks of two loop rounds each,
// 50 ms of the 280 ms of a prefill chunk.
constexpr int kTile = 32;

// The k tile [k0, k0 + 32) of the 32 tokens and the 32 rows into the LDS (zeros beyond the matrix)
__device__ void load_gemm_tile(const SmallGemm& a, float (&xs)[kTile][kTile + 1], float (&ws)[kTile][kTile + 1],
                               int row0, int tok0, int k0) {
    for (int i = threadIdx.x; i < kTile * kTile; i += 256) {
        const int r = i / kTile, k = k0 + i % kTile;
        const bool x_ok = k < a.in && tok0 + r < a.tokens, w_ok = k < a.in && row0 + r < a.rows;
        xs[r][i % kTile] = x_ok ? a.x[(int64_t)(tok0 + r) * a.ldx + k] : 0.0f;
        ws[r][i % kTile] = w_ok ? weight_at(a.w, a.type, (int64_t)(row0 + r) * a.in + k) : 0.0f;
    }
}

__global__ void __launch_bounds__(256) k_small_gemm_tiled(SmallGemm a) {
    __shared__ float xs[kTile][kTile + 1], ws[kTile][kTile + 1];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    const int row0 = blockIdx.x * kTile, tok0 = blockIdx.y * kTile;
    float acc[4] = {};  // [token 0, 1][row 0, 1]
    // blockIdx.z of a split product: the slice [z * per, (z + 1) * per) of the inputs, in tiles of 32
    const int splits = gridDim.z, per = ((a.in + kTile - 1) / kTile + splits - 1) / splits * kTile;
    const int k_begin = blockIdx.z * per, k_end = min(a.in, k_begin + per);
    for (int k0 = k_begin; k0 < k_end; k0 += kTile) {
        load_gemm_tile(a, xs, ws, row0, tok0, k0);
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < kTile; k++) {
            acc[0] += xs[ty][k] * ws[tx][k], acc[1] += xs[ty][k] * ws[tx + 16][k];
            acc[2] += xs[ty + 16][k] * ws[tx][k], acc[3] += xs[ty + 16][k] * ws[tx + 16][k];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++) {
        const int t = tok0 + ty + 16 * (i / 2), r = row0 + tx + 16 * (i % 2);
        if (t >= a.tokens || r >= a.rows) continue;
        if (splits == 1)
            a.y[(int64_t)t * a.ldy + r] = acc[i];
        else
            a.scratch[((int64_t)blockIdx.z * a.tokens + t) * a.rows + r] = acc[i];
    }
}

// y[t][r] = sum over the splits of the partial products, in the order of the splits
__global__ void k_split_sum(SmallGemm a, int splits) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)a.tokens * a.rows) return;
    float sum = 0;
    for (int z = 0; z < splits; z++) sum += a.scratch[(int64_t)z * a.tokens * a.rows + i];
    a.y[(i / a.rows) * a.ldy + i % a.rows] = sum;
}

__global__ void __launch_bounds__(kThreads)
    k_moe_count_prefix(const int32_t* idx, int pairs, int n_expert, int32_t* off, int32_t* fill) {
    __shared__ int32_t cnt[256];
    const int tid = (int)threadIdx.x;
    if (tid < n_expert) cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < pairs; i += kThreads) atomicAdd(&cnt[idx[i]], 1);
    __syncthreads();
    if (tid == 0) {
        int32_t sum = 0;
        for (int e = 0; e < n_expert; e++) {
            off[e] = sum;
            fill[e] = 0;
            sum += cnt[e];
        }
        off[n_expert] = sum;
    }
}

__global__ void __launch_bounds__(kThreads) k_moe_scatter(MoeScatter a) {
    const int pairs = a.tokens * a.n_used;
    const int p = (int)blockIdx.x * kThreads + (int)threadIdx.x;
    if (p >= pairs) return;
    const int e = a.idx[p];
    const int at = a.off[e] + atomicAdd(&a.fill[e], 1);
    a.tok[at] = p / a.n_used;
    a.wt[at] = a.w[p];
    a.pair[p] = at;
}

int blocks(int64_t n) { return (int)((n + kThreads - 1) / kThreads); }

}  // namespace

void route(const Route& a, hipStream_t s) {
    const int threads = (a.n_expert + kWave - 1) / kWave * kWave;
    hipLaunchKernelGGL(k_route, dim3(a.tokens), dim3(threads), 0, s, a);
}
void moe_scatter(const MoeScatter& a, hipStream_t s) {
    const int pairs = a.tokens * a.n_used;
    hipLaunchKernelGGL(k_moe_count_prefix, dim3(1), dim3(kThreads), 0, s, a.idx, pairs, a.n_expert, a.off, a.fill);
    hipLaunchKernelGGL(k_moe_scatter, dim3(blocks(pairs)), dim3(kThreads), 0, s, a);
}
void situ(const Situ& a, hipStream_t s) {
    hipLaunchKernelGGL(k_situ, dim3(blocks((int64_t)a.rows * a.ff)), dim3(kThreads), 0, s, a.gu, a.act, a.ff, a.rows,
                       a.beta, a.lb);
}
void situ_f16(const Situ& a, _Float16* out, hipStream_t s) {
    if ((a.ff & 3) == 0) {
        hipLaunchKernelGGL(k_situ_f16_v4, dim3((unsigned)blocks(a.ff >> 2), (unsigned)a.rows), dim3(kThreads), 0, s,
                           a.gu, out, a.ff, a.rows, a.beta, a.lb);
        return;
    }
    hipLaunchKernelGGL(k_situ_f16, dim3(blocks((int64_t)a.rows * a.ff)), dim3(kThreads), 0, s, a.gu, out, a.ff, a.rows,
                       a.beta, a.lb);
}
void gather_f16(const float* x, const int32_t* tok, _Float16* out, int rows, int d, hipStream_t s) {
    if (rows <= 0) return;
    if ((d & 3) == 0) {
        hipLaunchKernelGGL(k_gather_f16_v4, dim3(rows), dim3(kThreads), 0, s, x, tok, out, d);
        return;
    }
    hipLaunchKernelGGL(k_gather_f16, dim3(rows), dim3(kThreads), 0, s, x, tok, out, d);
}
void combine_rows(const CombineRows& a, hipStream_t s) {
    if ((a.d & 3) == 0) {
        const int d4 = a.d >> 2;
        hipLaunchKernelGGL(k_combine_rows_v4, dim3((unsigned)a.tokens, (unsigned)((d4 + kThreads - 1) / kThreads)),
                           dim3(kThreads), 0, s, a.acc, a.y, a.pair, a.w, a.n_used, a.d);
        return;
    }
    hipLaunchKernelGGL(k_combine_rows, dim3(a.tokens, (a.d + kThreads - 1) / kThreads), dim3(kThreads), 0, s, a.acc,
                       a.y, a.pair, a.w, a.n_used, a.d);
}
void small_gemm(const SmallGemm& a, hipStream_t s) {
    if (a.tokens > 8) {
        // Few rows over a long input (the controllers' down matrix: 64 rows of 4608): 8 blocks would walk 144 tiles
        // each
        const int row_tiles = (a.rows + kTile - 1) / kTile, tok_tiles = (a.tokens + kTile - 1) / kTile;
        const int splits = a.scratch && row_tiles * tok_tiles < 2 * hip_mp_count() && a.in >= 1024 ? kSplitK : 1;
        hipLaunchKernelGGL(k_small_gemm_tiled, dim3(row_tiles, tok_tiles, splits), dim3(256), 0, s, a);
        if (splits > 1)
            hipLaunchKernelGGL(k_split_sum, dim3(blocks((int64_t)a.tokens * a.rows)), dim3(kThreads), 0, s, a, splits);
        return;
    }
    const int rows_per_blk = kThreads / kWave;
    hipLaunchKernelGGL(k_small_gemm, dim3((a.rows + rows_per_blk - 1) / rows_per_blk), dim3(kThreads), 0, s, a);
}

}  // namespace tona::gpu::inkling
