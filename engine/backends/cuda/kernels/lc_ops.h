// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// LiLiCorr scorer kernels (2-layer lattice transformer over 56 candidate nodes): register-tiled FP32 GEMM with F32 or
// NVFP4 weights, bidirectional attention with a shared bias, norms, cosine scores. Math follows cpu/lilicorr.cpp.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace tona::cuda::kern::lc {

struct Linear {
    const void* w = nullptr;
    const float* bias = nullptr;
    int64_t in = 0, out = 0;
    uint32_t type = 0;  // 0: F32, 40: NVFP4
    float scale = 1.0f;
};

struct LinearArgs {
    Linear L;
    const float* x;
    float* y;
    int nb;
    bool silu = false;
    bool add_res = false;
    float* part = nullptr;  // split-K partial sums [splits][nb][out]; nullptr: one block column runs the whole K
    int64_t part_cap = 0;   // floats in part
};

struct CombineArgs {
    float* x;
    const float *pass_states, *feat_out, *slot_emb, *rank_emb;
    int slots, top_k, hidden;
};

struct RmsNormArgs {
    const float *x, *w;
    float* y;
    int rows, cols;
    float eps;
};

struct AttnArgs {
    const float *qkv, *bias;
    float* ctx;
    int nodes, hidden, heads;
};

struct FactorInArgs {
    const float *x_hat, *a_hat;
    float* out;
    int nodes, hidden;
};

struct L2NormArgs {
    float* x;
    int rows, cols;
    float eps;
};

struct CosineArgs {
    const float *anchor_v, *out_v, *in_v;
    float *first_scores, *trans_scores;
    int slots, top_k, factor_dim;
    float logit_scale;
};

// NVFP4 E2M1 doubled codes (model/quant.cpp kFp4Doubled)
__device__ constexpr float kFp4Doubled[16] = {0.0f, 1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
                                              0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};

// UE4M3 scale byte halved (model/quant.cpp ue4m3_half)
__device__ __forceinline__ float ue4m3_half_lc(uint32_t x) {
    const int e = (x >> 3) & 0xF, m = x & 7;
    const float sub = (float)m * 0x1p-10f;
    const float nrm = (float)(8 + m) * __uint_as_float((uint32_t)(e - 11 + 127) << 23);
    return x == 0x7F ? 0.0f : (e == 0 ? sub : nrm);
}

__device__ __forceinline__ float warp_sum_lc(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ float silu_lc(float v) { return v / (1.0f + expf(-v)); }

// 64x32 tile of X into transposed As[32][68]
__device__ __forceinline__ void load_x_tile(const float* x, int nb, int64_t in, int64_t m0, int64_t k0,
                                            float (&As)[32][68]) {
    const int tid = threadIdx.y * 8 + threadIdx.x;
    if ((in & 3) == 0 && k0 + 32 <= in) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int idx = tid + q * 128, r = idx >> 3, c = (idx & 7) << 2;
            const float4 v =
                m0 + r < nb ? *reinterpret_cast<const float4*>(x + (m0 + r) * in + k0 + c) : make_float4(0, 0, 0, 0);
            As[c + 0][r] = v.x, As[c + 1][r] = v.y, As[c + 2][r] = v.z, As[c + 3][r] = v.w;
        }
        return;
    }
    for (int i = tid; i < 64 * 32; i += 128) {
        const int r = i >> 5, c = i & 31;
        As[c][r] = (m0 + r < nb && k0 + c < in) ? x[(m0 + r) * in + k0 + c] : 0.0f;
    }
}

// 32x32 F32 tile of W into transposed Bs[32][36]
__device__ __forceinline__ void load_w_f32(const Linear& L, int64_t n0, int64_t k0, int tid, float (&Bs)[32][36]) {
    const auto* wf = static_cast<const float*>(L.w);
    if ((L.in & 3) == 0 && k0 + 32 <= L.in) {
#pragma unroll
        for (int q = 0; q < 2; q++) {
            const int idx = tid + q * 128, r = idx >> 3, c = (idx & 7) << 2;
            const float4 v = n0 + r < L.out ? *reinterpret_cast<const float4*>(wf + (n0 + r) * L.in + k0 + c)
                                            : make_float4(0, 0, 0, 0);
            Bs[c + 0][r] = v.x, Bs[c + 1][r] = v.y, Bs[c + 2][r] = v.z, Bs[c + 3][r] = v.w;
        }
        return;
    }
    for (int i = tid; i < 32 * 32; i += 128) {
        const int r = i >> 5, c = i & 31;
        Bs[c][r] = (n0 + r < L.out && k0 + c < L.in) ? wf[(n0 + r) * L.in + k0 + c] : 0.0f;
    }
}

// 32x32 NVFP4 tile of W (36-byte blocks of 64 values: 4 UE4M3 scales, 4 x 8 bytes of nibble pairs)
__device__ __forceinline__ void load_w_nvfp4(const Linear& L, int64_t n0, int64_t k0, int tid, float (&Bs)[32][36]) {
    const int r = tid >> 2, g = tid & 3, sb_loc = g >> 1, h = g & 1;
    const int64_t row = n0 + r;
    const int c0 = sb_loc * 16 + h * 4;
    if (row >= L.out) {
        for (int j = 0; j < 4; j++) Bs[c0 + j][r] = 0.0f, Bs[c0 + j + 8][r] = 0.0f;
        return;
    }
    const int sb = (int)((k0 >> 4) & 2) + sb_loc;
    const int64_t row_bytes = (L.in / 64) * 36;
    const uint8_t* blk = static_cast<const uint8_t*>(L.w) + row * row_bytes + (k0 / 64) * 36;
    const float d = ue4m3_half_lc(blk[sb]);
    const uint8_t* qs = blk + 4 + sb * 8 + h * 4;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint8_t q = qs[j];
        Bs[c0 + j][r] = kFp4Doubled[q & 0x0F] * d;
        Bs[c0 + j + 8][r] = kFp4Doubled[q >> 4] * d;
    }
}

__device__ __forceinline__ void store_linear_tile(const LinearArgs& a, int64_t m0, int64_t n0,
                                                  const float (&acc)[4][4]) {
    const int mr = threadIdx.y * 4, nc = threadIdx.x * 4;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int64_t row = m0 + mr + i;
        if (row >= a.nb) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int64_t col = n0 + nc + j;
            if (col >= a.L.out) continue;
            float v = acc[i][j] * a.L.scale + (a.L.bias ? a.L.bias[col] : 0.0f);
            if (a.silu) v = silu_lc(v);
            if (a.add_res)
                a.y[row * a.L.out + col] += v;
            else
                a.y[row * a.L.out + col] = v;
        }
    }
}

// Dense layer of all nodes with scale, bias and optional SiLU or residual add. One 8x16 block computes 64 rows x 32
// outputs in steps of 32 inputs; all nodes (at most 64) share a single read of each weight matrix.
// blockIdx.z: split of kc inputs (a multiple of 32), partial sums to a.part when it is set
static __global__ void __launch_bounds__(128) k_lc_linear(LinearArgs a, int64_t kc) {
    __shared__ __align__(16) float As[32][68];
    __shared__ __align__(16) float Bs[32][36];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 8 + tx;
    const int64_t n0 = (int64_t)blockIdx.x * 32, m0 = (int64_t)blockIdx.y * 64;
    const int64_t k_begin = (int64_t)blockIdx.z * kc, k_end = k_begin + kc < a.L.in ? k_begin + kc : a.L.in;
    const int mr = ty * 4, nc = tx * 4;
    float acc[4][4] = {};
    for (int64_t k0 = k_begin; k0 < k_end; k0 += 32) {
        load_x_tile(a.x, a.nb, a.L.in, m0, k0, As);
        if (a.L.type == 0)
            load_w_f32(a.L, n0, k0, tid, Bs);
        else
            load_w_nvfp4(a.L, n0, k0, tid, Bs);
        __syncthreads();
        const int kend = (int)(a.L.in - k0 < 32 ? a.L.in - k0 : 32);
#pragma unroll 4
        for (int k = 0; k < kend; k++) {
            const float4 av = *reinterpret_cast<const float4*>(&As[k][mr]);
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][nc]);
            const float aa[4] = {av.x, av.y, av.z, av.w}, bb[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(aa[i], bb[j], acc[i][j]);
        }
        __syncthreads();
    }
    if (!a.part) {
        store_linear_tile(a, m0, n0, acc);
        return;
    }
    float* pz = a.part + (int64_t)blockIdx.z * a.nb * a.L.out;
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (m0 + mr + i < a.nb && n0 + nc + j < a.L.out) pz[(m0 + mr + i) * a.L.out + n0 + nc + j] = acc[i][j];
}

// Sum of the split-K partials in split order, then scale, bias and the activation or residual of store_linear_tile
static __global__ void k_lc_linear_sum(LinearArgs a, int splits) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x, n = (int64_t)a.nb * a.L.out;
    if (i >= n) return;
    float acc = 0.0f;
    for (int z = 0; z < splits; z++) acc += a.part[z * n + i];
    const int64_t col = i % a.L.out;
    float v = acc * a.L.scale + (a.L.bias ? a.L.bias[col] : 0.0f);
    if (a.silu) v = silu_lc(v);
    if (a.add_res)
        a.y[i] += v;
    else
        a.y[i] = v;
}

// x[s, r] += pass_states[s] + feat_out[s, r] + slot_emb[s] + rank_emb[r]
static __global__ void k_lc_combine(CombineArgs a) {
    const int64_t total = (int64_t)a.slots * a.top_k * a.hidden;
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    const int c = (int)(i % a.hidden), node = (int)(i / a.hidden);
    const int s = node / a.top_k, r = node % a.top_k;
    a.x[i] += a.pass_states[(int64_t)s * a.hidden + c] + a.feat_out[i] + a.slot_emb[(int64_t)s * a.hidden + c] +
              a.rank_emb[(int64_t)r * a.hidden + c];
}

static __global__ void k_lc_rmsnorm(RmsNormArgs a) {
    __shared__ float red[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* xr = a.x + (int64_t)row * a.cols;
    float ss = 0.0f;
    for (int i = tid; i < a.cols; i += 256) ss += xr[i] * xr[i];
    ss = warp_sum_lc(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) tot += red[i];
    const float sc = rsqrtf(tot / (float)a.cols + a.eps);
    for (int i = tid; i < a.cols; i += 256) a.y[(int64_t)row * a.cols + i] = xr[i] * sc * a.w[i];
}

// Bidirectional attention: one warp per (head, query node); dynamic smem holds 4 * nodes scores.
// attention_bias layout in the GGUF is [key_node, query_node, head].
static __global__ void __launch_bounds__(128) k_lc_attn(AttnArgs a) {
    extern __shared__ float sh_sc[];
    const int wv = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 4 + wv;
    if (idx >= a.heads * a.nodes) return;
    const int h = idx / a.nodes, qi = idx % a.nodes;
    const int hd = a.hidden / a.heads;
    const float scale = rsqrtf((float)hd);
    const float* q = a.qkv + (int64_t)qi * 3 * a.hidden + (int64_t)h * hd;
    const float* bh = a.bias + ((int64_t)h * a.nodes + qi) * a.nodes;
    float* sc = sh_sc + wv * a.nodes;
    float mx = -INFINITY;
    for (int ki = 0; ki < a.nodes; ki++) {
        const float* k = a.qkv + (int64_t)ki * 3 * a.hidden + a.hidden + (int64_t)h * hd;
        float dot = 0.0f;
        for (int d = lane; d < hd; d += 32) dot += q[d] * k[d];
        const float s = warp_sum_lc(dot) * scale + bh[ki];
        if (lane == 0) sc[ki] = s;
        mx = fmaxf(mx, s);
    }
    __syncwarp();
    float sum = 0.0f;
    for (int ki = lane; ki < a.nodes; ki += 32) {
        const float e = expf(sc[ki] - mx);
        sc[ki] = e;
        sum += e;
    }
    const float inv = 1.0f / warp_sum_lc(sum);
    __syncwarp();
    float* dst = a.ctx + (int64_t)qi * a.hidden + (int64_t)h * hd;
    for (int d = lane; d < hd; d += 32) {
        float acc = 0.0f;
        for (int ki = 0; ki < a.nodes; ki++)
            acc += sc[ki] * a.qkv[(int64_t)ki * 3 * a.hidden + 2 * a.hidden + (int64_t)h * hd + d];
        dst[d] = acc * inv;
    }
}

// [x_hat_n || a_hat || x_hat_n * a_hat] per node
static __global__ void k_lc_factor_in(FactorInArgs a) {
    const int64_t total = (int64_t)a.nodes * a.hidden;
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    const int64_t n = i / a.hidden, c = i % a.hidden;
    const float xv = a.x_hat[i], av = a.a_hat[c];
    float* dst = a.out + n * 3 * a.hidden;
    dst[c] = xv;
    dst[a.hidden + c] = av;
    dst[2 * a.hidden + c] = xv * av;
}

// x[r] /= max(||x[r]||_2, eps)
static __global__ void k_lc_l2norm(L2NormArgs a) {
    __shared__ float red[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    float* xr = a.x + (int64_t)row * a.cols;
    float ss = 0.0f;
    for (int i = tid; i < a.cols; i += 256) ss += xr[i] * xr[i];
    ss = warp_sum_lc(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) tot += red[i];
    const float inv = 1.0f / fmaxf(sqrtf(tot), a.eps);
    for (int i = tid; i < a.cols; i += 256) xr[i] *= inv;
}

// Scaled cosine scores, one warp per entry: first K entries to first_scores, the rest to trans_scores
static __global__ void __launch_bounds__(128) k_lc_cosine(CosineArgs a) {
    const int wv = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 4 + wv;
    const int K = a.top_k, total = K + (a.slots - 1) * K * K;
    if (idx >= total) return;
    const float *va, *vb;
    if (idx < K) {
        va = a.anchor_v;
        vb = a.in_v + (int64_t)idx * a.factor_dim;
    } else {
        const int t = idx - K, s = 1 + t / (K * K), i = (t / K) % K, j = t % K;
        va = a.out_v + (int64_t)((s - 1) * K + i) * a.factor_dim;
        vb = a.in_v + (int64_t)(s * K + j) * a.factor_dim;
    }
    float dot = 0.0f;
    for (int d = lane; d < a.factor_dim; d += 32) dot += va[d] * vb[d];
    const float sc = warp_sum_lc(dot) * a.logit_scale;
    if (lane == 0) (idx < K ? a.first_scores + idx : a.trans_scores + (idx - K))[0] = sc;
}

// Split K so the grid has about 256 blocks: one column of 32 outputs per block leaves a 1024-output layer at 32 blocks,
// latency bound at 120 us (research/measurements/2026-11-29-cuda-drafter-kernels-3090ti.md)
inline void launch_linear(const LinearArgs& a, cudaStream_t st) {
    const int64_t cols = (a.L.out + 31) / 32, rows = (a.nb + 63) / 64, steps = (a.L.in + 31) / 32;
    int64_t splits = a.part ? (256 + cols * rows - 1) / (cols * rows) : 1;
    splits = splits < steps / 4 ? splits : (steps / 4 > 1 ? steps / 4 : 1);
    while (splits > 1 && splits * a.nb * a.L.out > a.part_cap) splits--;
    const int64_t kc = (steps + splits - 1) / splits * 32;
    splits = (a.L.in + kc - 1) / kc;
    LinearArgs b = a;
    if (splits == 1) b.part = nullptr;
    k_lc_linear<<<dim3((unsigned)cols, (unsigned)rows, (unsigned)splits), dim3(8, 16), 0, st>>>(b, kc);
    if (splits > 1) k_lc_linear_sum<<<(unsigned)(((int64_t)a.nb * a.L.out + 255) / 256), 256, 0, st>>>(b, (int)splits);
}
inline void launch_combine(const CombineArgs& a, cudaStream_t st) {
    k_lc_combine<<<(unsigned)(((int64_t)a.slots * a.top_k * a.hidden + 255) / 256), 256, 0, st>>>(a);
}
inline void launch_rmsnorm(const RmsNormArgs& a, cudaStream_t st) { k_lc_rmsnorm<<<a.rows, 256, 0, st>>>(a); }
inline void launch_attn(const AttnArgs& a, cudaStream_t st) {
    k_lc_attn<<<(unsigned)((a.heads * a.nodes + 3) / 4), 128, (size_t)4 * a.nodes * sizeof(float), st>>>(a);
}
inline void launch_factor_in(const FactorInArgs& a, cudaStream_t st) {
    k_lc_factor_in<<<(unsigned)(((int64_t)a.nodes * a.hidden + 255) / 256), 256, 0, st>>>(a);
}
inline void launch_l2norm(const L2NormArgs& a, cudaStream_t st) { k_lc_l2norm<<<a.rows, 256, 0, st>>>(a); }
inline void launch_cosine(const CosineArgs& a, cudaStream_t st) {
    k_lc_cosine<<<(unsigned)((a.top_k + (a.slots - 1) * a.top_k * a.top_k + 3) / 4), 128, 0, st>>>(a);
}

}  // namespace tona::cuda::kern::lc
