// The router, the activation and the gather and combine of the experts, and the small F32 matrices of runtime/inkling.
#include <cmath>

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
        }
    }
}

__device__ __forceinline__ int route_wave_best(const float rk[4], int lane) {
    float bv = rk[0];
    int bi = lane;
#pragma unroll
    for (int j = 1; j < 4; j++)
        if (better(rk[j], j * kWave + lane, bv, bi)) bv = rk[j], bi = j * kWave + lane;
    for (int off = kWave / 2; off > 0; off /= 2) {
        const float pv = __shfl_xor(bv, off, kWave);
        const int pi = __shfl_xor(bi, off, kWave);
        if (better(pv, pi, bv, bi)) bv = pv, bi = pi;
    }
    return bi;
}

// Single-wave register top-k for n_expert <= 128 (zero block barriers, 4 experts/lane).
__device__ __forceinline__ void route_wave_128(const Route& a, int tok, int* sel_out) {
    const int lane = threadIdx.x % kWave;
    const float* logits = a.logits + (int64_t)tok * a.n_expert;
    float rk[4], rs[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int e = j * kWave + lane;
        const bool ok = e < a.n_expert;
        rs[j] = ok ? sigmoid_f(logits[e]) : 0.0f;
        rk[j] = ok ? (rs[j] + (a.bias ? a.bias[e] : 0.0f)) : -INFINITY;
    }
    float sum = 0.0f, chosen_s[32];
    int chosen_i[32];
    for (int r = 0; r < a.n_used; r++) {
        const int bi = route_wave_best(rk, lane);
        const int win_lane = bi & 31, win_j = bi >> 5;
        const float win_s = __shfl(rs[win_j], win_lane, kWave);
        if (lane == win_lane) rk[win_j] = -INFINITY;
        if (lane == 0) chosen_i[r] = bi, chosen_s[r] = win_s, sum += win_s;
    }
    if (lane == 0) {
        const float inv = a.scale / (sum + a.eps);
        for (int r = 0; r < a.n_used; r++) {
            a.idx[(int64_t)tok * a.n_used + r] = chosen_i[r];
            a.w[(int64_t)tok * a.n_used + r] = chosen_s[r] * inv;
            if (sel_out) sel_out[r] = chosen_i[r];
        }
    }
}

__global__ void __launch_bounds__(kWave) k_route_wave(Route a) { route_wave_128(a, blockIdx.x, nullptr); }

// Wave-parallel fused route + expert grouping (T = 2..8, n_expert <= 128): 1 wave per token selects top-n_used in
// registers (4 experts/lane, zero block barriers during top-k), then 128 threads pack ExpertGroup in LDS.
__global__ void __launch_bounds__(256) k_route_group(Route a, ExpertGroup* grp) {
    __shared__ int sel[8 * 32], s_uniq, s_off;
    const int tid = threadIdx.x, wave = tid / kWave;
    if (wave < a.tokens) route_wave_128(a, wave, sel + wave * a.n_used);
    if (tid == 0) s_uniq = 0, s_off = 0;
    __syncthreads();
    if (tid < a.n_expert) {
        uint32_t mask = 0;
        int slots[8];
        for (int tok = 0; tok < a.tokens; tok++)
            for (int i = 0; i < a.n_used; i++)
                if (sel[tok * a.n_used + i] == tid) mask |= (1u << tok), slots[tok] = tok * a.n_used + i;
        if (mask != 0) {
            const int cnt = __popc(mask);
            const int u = atomicAdd(&s_uniq, 1), off = atomicAdd(&s_off, cnt);
            grp->uniq_e[u] = tid, grp->uniq_mask[u] = mask, grp->uniq_off[u] = off, grp->uniq_cnt[u] = cnt;
            int k = 0;
            for (int tok = 0; tok < a.tokens; tok++)
                if (mask >> tok & 1) grp->packed_slot[off + k++] = slots[tok];
        }
    }
    __syncthreads();
    if (tid == 0) grp->n_uniq = s_uniq;
}

__global__ void k_situ(const float* gu, float* act, int ff, int rows, float beta, float lb) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * ff) return;
    const int64_t r = i / ff, j = i % ff;
    const float g = gu[r * 2 * ff + j], u = gu[r * 2 * ff + ff + j];
    const float a = beta * tanhf(g / beta) * sigmoid_f(g);
    act[i] = a * (lb > 0.0f ? lb * tanhf(u / lb) : u);
}

__global__ void k_situ_f16(const float* gu, _Float16* act, int ff, int rows, float beta, float lb) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * ff) return;
    const int64_t r = i / ff, j = i % ff;
    const float g = gu[r * 2 * ff + j], u = gu[r * 2 * ff + ff + j];
    const float a = beta * tanhf(g / beta) * sigmoid_f(g);
    act[i] = (_Float16)(a * (lb > 0.0f ? lb * tanhf(u / lb) : u));
}

__global__ void k_gather_f16(const float* x, const int32_t* tok, _Float16* out, int d) {
    const float* src = x + (int64_t)tok[blockIdx.x] * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) out[(int64_t)blockIdx.x * d + i] = (_Float16)src[i];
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
    return __uint_as_float((uint32_t)static_cast<const uint16_t*>(w)[i] << 16);  // BF16
}

constexpr int kSmallGemmThreads = 128;  // 4 waves/block: doubles CU occupancy on 128-row router matrices

template <int NT>
__device__ __forceinline__ void small_gemm_bf16(const SmallGemm& a, int r, int lane, float (&acc)[NT]) {
    const uint4* w4 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.w) + (int64_t)r * a.in);
    const int n8 = a.in / 8, T = a.tokens;
    for (int k8 = lane; k8 < n8; k8 += kWave) {
        const uint4 raw = w4[k8];
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
        float wv[8];
#pragma unroll
        for (int j = 0; j < 8; j++) wv[j] = __uint_as_float((uint32_t)h[j] << 16);
        const int k0 = k8 * 8;
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t >= T) break;
            const float4* x4 = reinterpret_cast<const float4*>(a.x + (int64_t)t * a.ldx + k0);
            const float4 a0 = x4[0], a1 = x4[1];
            acc[t] += a0.x * wv[0] + a0.y * wv[1] + a0.z * wv[2] + a0.w * wv[3] + a1.x * wv[4] + a1.y * wv[5] +
                      a1.z * wv[6] + a1.w * wv[7];
        }
    }
}

template <int NT>
__device__ __forceinline__ void small_gemm_f32(const SmallGemm& a, int r, int lane, float (&acc)[NT]) {
    const float4* w4 = reinterpret_cast<const float4*>(static_cast<const float*>(a.w) + (int64_t)r * a.in);
    const int n4 = a.in / 4, T = a.tokens;
    for (int k4 = lane; k4 < n4; k4 += kWave) {
        const float4 wv = w4[k4];
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t >= T) break;
            const float4 xv = reinterpret_cast<const float4*>(a.x + (int64_t)t * a.ldx)[k4];
            acc[t] += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
    }
}

template <int NT>
__device__ __forceinline__ void small_gemm_scalar(const SmallGemm& a, int r, int lane, float (&acc)[NT]) {
    const int T = a.tokens;
    for (int k = lane; k < a.in; k += kWave) {
        const float wv = weight_at(a.w, a.type, (int64_t)r * a.in + k);
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t >= T) break;
            acc[t] += a.x[(int64_t)t * a.ldx + k] * wv;
        }
    }
}

// Small-batch (tokens <= 8): 4 rows per block (1 wave per row), reading each weight once for all tokens in registers
template <int NT>
__global__ void __launch_bounds__(kSmallGemmThreads) k_small_gemm(SmallGemm a) {
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    const int r = blockIdx.x * (kSmallGemmThreads / kWave) + wave;
    if (r >= a.rows) return;
    float acc[NT] = {};
    if (a.type == 30 && (a.in & 7) == 0)
        small_gemm_bf16<NT>(a, r, lane, acc);
    else if (a.type == 0 && (a.in & 3) == 0)
        small_gemm_f32<NT>(a, r, lane, acc);
    else
        small_gemm_scalar<NT>(a, r, lane, acc);
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t >= a.tokens) break;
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

int blocks(int64_t n) { return (int)((n + kThreads - 1) / kThreads); }

}  // namespace

void route(const Route& a, hipStream_t s) {
    if (a.n_expert <= 128 && a.n_used <= 32) {
        hipLaunchKernelGGL(k_route_wave, dim3(a.tokens), dim3(kWave), 0, s, a);
        return;
    }
    const int threads = (a.n_expert + kWave - 1) / kWave * kWave;
    hipLaunchKernelGGL(k_route, dim3(a.tokens), dim3(threads), 0, s, a);
}
void route_group(const Route& a, ExpertGroup* grp, hipStream_t s) {
    if (a.tokens > 1 && a.tokens <= 8 && a.n_expert <= 128 && a.n_used <= 32) {
        const int threads = a.tokens <= 4 ? 128 : 256;
        hipLaunchKernelGGL(k_route_group, dim3(1), dim3(threads), 0, s, a, grp);
        return;
    }
    route(a, s);
    group_experts(a.idx, a.tokens, a.n_used, a.n_expert, grp, s);
}
void situ(const Situ& a, hipStream_t s) {
    hipLaunchKernelGGL(k_situ, dim3(blocks((int64_t)a.rows * a.ff)), dim3(kThreads), 0, s, a.gu, a.act, a.ff, a.rows,
                       a.beta, a.lb);
}
void situ_f16(const Situ& a, _Float16* out, hipStream_t s) {
    hipLaunchKernelGGL(k_situ_f16, dim3(blocks((int64_t)a.rows * a.ff)), dim3(kThreads), 0, s, a.gu, out, a.ff, a.rows,
                       a.beta, a.lb);
}
void gather_f16(const float* x, const int32_t* tok, _Float16* out, int rows, int d, hipStream_t s) {
    if (rows > 0) hipLaunchKernelGGL(k_gather_f16, dim3(rows), dim3(kThreads), 0, s, x, tok, out, d);
}
void combine_rows(const CombineRows& a, hipStream_t s) {
    hipLaunchKernelGGL(k_combine_rows, dim3(a.tokens, (a.d + kThreads - 1) / kThreads), dim3(kThreads), 0, s, a.acc,
                       a.y, a.pair, a.w, a.n_used, a.d);
}
void small_gemm(const SmallGemm& a, hipStream_t s) {
    if (a.tokens > 8) {
        // Few rows over a long input (the controllers' down matrix: 64 rows of 4608): 8 blocks would walk 144 tiles
        // each
        const int row_tiles = (a.rows + kTile - 1) / kTile, tok_tiles = (a.tokens + kTile - 1) / kTile;
        const int splits = a.scratch && row_tiles * tok_tiles < 32 && a.in >= 1024 ? kSplitK : 1;
        hipLaunchKernelGGL(k_small_gemm_tiled, dim3(row_tiles, tok_tiles, splits), dim3(256), 0, s, a);
        if (splits > 1)
            hipLaunchKernelGGL(k_split_sum, dim3(blocks((int64_t)a.tokens * a.rows)), dim3(kThreads), 0, s, a, splits);
        return;
    }
    const int rows_per_blk = kSmallGemmThreads / kWave;
    const dim3 g((a.rows + rows_per_blk - 1) / rows_per_blk), b(kSmallGemmThreads);
    if (a.tokens <= 1)
        hipLaunchKernelGGL(k_small_gemm<1>, g, b, 0, s, a);
    else if (a.tokens <= 2)
        hipLaunchKernelGGL(k_small_gemm<2>, g, b, 0, s, a);
    else if (a.tokens <= 4)
        hipLaunchKernelGGL(k_small_gemm<4>, g, b, 0, s, a);
    else
        hipLaunchKernelGGL(k_small_gemm<8>, g, b, 0, s, a);
}

}  // namespace tona::gpu::inkling
