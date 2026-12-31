// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The plain kernels of the reader's GPU path, one source for HIP and CUDA (included by the .hip and .cu files of the
// backends after their runtime header; same pattern as media/image/gpu/tower_kernels.h). Everything between two
// matrix products is here: norms, bias, rotary, activations, casts, the merger input. A backend writes only the F16
// matrix product, the inner tile of the attention and its drivers. Activations between the products are F16 (the
// matrix units' input), the residual stream and the accumulators F32.
#pragma once

#include <cstdint>

namespace tona::mineru::gpu {

#ifdef __CUDACC__
using Half = __half;
__device__ __forceinline__ Half to_half(float v) { return __float2half(v); }
__device__ __forceinline__ float shfl_xor(float v, int o) { return __shfl_xor_sync(0xffffffffu, v, o); }
#else
using Half = _Float16;
__device__ __forceinline__ Half to_half(float v) { return static_cast<Half>(v); }
__device__ __forceinline__ float shfl_xor(float v, int o) { return __shfl_xor(v, o); }
#endif

// Threads of the row kernels (one block per row)
constexpr int kRowThreads = 256;

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = warpSize / 2; o > 0; o >>= 1) v += shfl_xor(v, o);
    if (threadIdx.x % warpSize == 0) red[threadIdx.x / warpSize] = v;
    __syncthreads();
    float s = 0;
    for (int i = 0; i < int(blockDim.x) / warpSize; i++) s += red[i];
    __syncthreads();
    return s;
}

// One block per row of x [rows][d]: y = (x - mean) / sqrt(var + eps) * w + b, as F16 for the next matrix product
[[maybe_unused]] static __global__ void k_layer_norm_half(const float* x, const float* w, const float* b, Half* y,
                                                          int d, float eps) {
    __shared__ float red[32];
    const float* xr = x + size_t(blockIdx.x) * d;
    float s = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, red) / float(d);
    float v = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) v += (xr[i] - mean) * (xr[i] - mean);
    const float inv = 1.0f / sqrtf(block_sum(v, red) / float(d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        y[size_t(blockIdx.x) * d + i] = to_half((xr[i] - mean) * inv * w[i] + b[i]);
    }
}

struct QkvArgs {
    const float* y;      // [n][3 E] product of the normed rows with the stacked q, k, v kernels
    const float* bias;   // [3 E]
    const float* cos_t;  // [n][hd / 2], from vision_rotary_tables
    const float* sin_t;
    Half* out;  // [n][3 E]: q (rotated, scaled), k (rotated), v
    int heads, hd;
    float scale;  // 1 / sqrt(hd), applied to q
};

// Grid: one block per patch, kRowThreads threads. Bias, rotary in the rotate_half form (pair i with i + hd / 2, the
// oracle's fused multiply-adds) and the scale of q, in one pass.
[[maybe_unused]] static __global__ void k_qkv_post(QkvArgs a) {
    const int tok = blockIdx.x, E = a.heads * a.hd, pairs = a.hd / 2;
    const float* y = a.y + size_t(tok) * 3 * E;
    Half* out = a.out + size_t(tok) * 3 * E;
    for (int idx = threadIdx.x; idx < 2 * a.heads * pairs; idx += blockDim.x) {
        const int part = idx / (a.heads * pairs), rem = idx % (a.heads * pairs), h = rem / pairs, i = rem % pairs;
        const int at = part * E + h * a.hd + i;
        const float c = a.cos_t[size_t(tok) * pairs + i], s = a.sin_t[size_t(tok) * pairs + i];
        const float x0 = y[at] + a.bias[at], x1 = y[at + pairs] + a.bias[at + pairs];
        const float r0 = fmaf(x0, c, -(x1 * s)), r1 = fmaf(x1, c, x0 * s);
        const float k = part == 0 ? a.scale : 1.0f;
        out[at] = to_half(r0 * k);
        out[at + pairs] = to_half(r1 * k);
    }
    for (int i = threadIdx.x; i < E; i += blockDim.x) out[2 * E + i] = to_half(y[2 * E + i] + a.bias[2 * E + i]);
}

// Grid-stride element loops: any grid gives the same values
#define TONA_READER_GRID_STRIDE(i, count)                                           \
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; (i) < (count); \
         (i) += int64_t(gridDim.x) * blockDim.x)

// x += y + bias, column of element i is i % cols (the residual add after the attention and after the MLP)
[[maybe_unused]] static __global__ void k_bias_residual(float* x, const float* y, const float* bias, int64_t count,
                                                        int cols) {
    TONA_READER_GRID_STRIDE(i, count) x[i] += y[i] + bias[i % cols];
}

enum class Act : int { QuickGelu, GeluErf };

__device__ __forceinline__ float activate(Act a, float v) {
    if (a == Act::QuickGelu) return v / (1.0f + __expf(-1.702f * v));  // x * sigmoid(1.702 x)
    return 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));      // x * Phi(x)
}

// out = act(y + bias) as F16
[[maybe_unused]] static __global__ void k_bias_act_half(const float* y, const float* bias, Half* out, int64_t count,
                                                        int cols, Act act) {
    TONA_READER_GRID_STRIDE(i, count) out[i] = to_half(activate(act, y[i] + bias[i % cols]));
}

// out = y + bias (F32 rows for the language model)
[[maybe_unused]] static __global__ void k_bias_out(const float* y, const float* bias, float* out, int64_t count,
                                                   int cols) {
    TONA_READER_GRID_STRIDE(i, count) out[i] = y[i] + bias[i % cols];
}

// The segmented attention: the queries of every image are cut into groups of up to kAttnQueries; a group says which
// keys its queries see (the patches of its own image). The inner tile is the backend's.
struct AttnBlock {
    int q0;       // first query (row of the concatenated patches)
    int qn;       // queries in the group, 1 .. kAttnQueries
    int k_begin;  // keys [k_begin, k_end): the patches of the image
    int k_end;
};
constexpr int kAttnQueries = 64;
// The language model (Qwen2 with M-RoPE, grouped-query attention, SwiGLU)

// What a pass knows about each row it runs: the sequence, the position in it (the row sees positions 0 .. at), the row
// of the cache it is written to, and its three rotary positions
struct TextRow {
    int seq, at, cache_row;
    int pos_t, pos_h, pos_w;
};

// y = x / sqrt(mean(x^2) + eps) * w as F16. Grid: one block per output row; rows (may be null) names the row of x each
// output row reads, so the last row of every chunk can be taken without a copy.
[[maybe_unused]] static __global__ void k_rms_norm_half(const float* x, const int* rows, const float* w, Half* y, int d,
                                                        float eps) {
    __shared__ float red[32];
    const float* xr = x + size_t(rows ? rows[blockIdx.x] : blockIdx.x) * d;
    float s = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) s += xr[i] * xr[i];
    const float inv = 1.0f / sqrtf(block_sum(s, red) / float(d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) y[size_t(blockIdx.x) * d + i] = to_half(xr[i] * inv * w[i]);
}

struct TextQkvArgs {
    const float *q, *k, *v;  // products [rows][n_head * hd], [rows][kvd], [rows][kvd]
    const float *q_bias, *k_bias, *v_bias;
    const TextRow* info;
    const float* inv_freq;               // [hd / 2], base^(-2 i / hd)
    const int* page_table;               // [seq][pages_per_seq], cache rows are page * page_rows + offset
    Half* q_out;                         // [rows][n_head * hd] rotated
    Half *k_cache, *v_cache;             // [cache rows][kvd] of this layer
    int n_head, n_kv, hd, sec_t, sec_h;  // sec_t, sec_h: the pair index where the height and width sections start
};

// Grid: one block per row, kRowThreads threads. Bias, M-RoPE (pair i of a head takes the time, row or column position
// by its section, rotate_half form) and the cache write of k (rotated) and v.
[[maybe_unused]] static __global__ void k_text_qkv(TextQkvArgs a) {
    const TextRow r = a.info[blockIdx.x];
    const int half = a.hd / 2, kvd = a.n_kv * a.hd, qd = a.n_head * a.hd;
    const size_t row = blockIdx.x;
    for (int idx = threadIdx.x; idx < (a.n_head + a.n_kv) * half; idx += blockDim.x) {
        const int head = idx / half, i = idx % half;
        const bool is_q = head < a.n_head;
        const int comp = i < a.sec_t ? r.pos_t : (i < a.sec_h ? r.pos_h : r.pos_w);
        float s, c;
        sincosf(static_cast<float>(comp) * a.inv_freq[i], &s, &c);
        const int off = (is_q ? head : head - a.n_head) * a.hd;
        const float* src = is_q ? a.q + row * qd : a.k + row * kvd;
        const float* bias = is_q ? a.q_bias : a.k_bias;
        const float x0 = src[off + i] + bias[off + i], x1 = src[off + i + half] + bias[off + i + half];
        const float r0 = x0 * c - x1 * s, r1 = x1 * c + x0 * s;
        if (is_q) {
            a.q_out[row * qd + off + i] = to_half(r0);
            a.q_out[row * qd + off + i + half] = to_half(r1);
        } else {
            const size_t dst = size_t(r.cache_row) * kvd + off;
            a.k_cache[dst + i] = to_half(r0);
            a.k_cache[dst + i + half] = to_half(r1);
        }
    }
    for (int i = threadIdx.x; i < kvd; i += blockDim.x) {
        a.v_cache[size_t(r.cache_row) * kvd + i] = to_half(a.v[row * kvd + i] + a.v_bias[i]);
    }
}

struct TextAttnArgs {
    const Half* q;  // [rows][n_head * hd], rotated
    const Half *k_cache, *v_cache;
    const TextRow* info;
    const int* page_table;
    Half* out;  // [rows][n_head * hd]
    int n_head, n_kv, hd, pages_per_seq, page_rows;
    float scale;
};

__device__ __forceinline__ int cache_row_of(const TextAttnArgs& a, int seq, int pos) {
    return a.page_table[seq * a.pages_per_seq + pos / a.page_rows] * a.page_rows + pos % a.page_rows;
}

// Grid (rows, n_head), kRowThreads threads, dynamic shared memory 4 bytes per visible position (the largest at + 1).
// Causal attention of one row and one head over the sequence's cache: scores, softmax, weighted values, all F32.
[[maybe_unused]] static __global__ void k_text_attention(TextAttnArgs a) {
    extern __shared__ float sc[];
    __shared__ float red[32];
    __shared__ float qv[128];
    __shared__ float part[kRowThreads / 64][128];
    const TextRow r = a.info[blockIdx.x];
    const int head = blockIdx.y, kvh = head / (a.n_head / a.n_kv), kvd = a.n_kv * a.hd, visible = r.at + 1;
    for (int c = threadIdx.x; c < a.hd; c += blockDim.x) {
        qv[c] = static_cast<float>(a.q[size_t(blockIdx.x) * a.n_head * a.hd + size_t(head) * a.hd + c]);
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < visible; j += blockDim.x) {
        const Half* k = a.k_cache + size_t(cache_row_of(a, r.seq, j)) * kvd + size_t(kvh) * a.hd;
        float s = 0;
        for (int c = 0; c < a.hd; ++c) s += qv[c] * static_cast<float>(k[c]);
        sc[j] = s * a.scale;
        mx = fmaxf(mx, sc[j]);
    }
    for (int o = warpSize / 2; o > 0; o >>= 1) mx = fmaxf(mx, shfl_xor(mx, o));
    if (threadIdx.x % warpSize == 0) red[threadIdx.x / warpSize] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < int(blockDim.x) / warpSize; i++) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0;
    for (int j = threadIdx.x; j < visible; j += blockDim.x) sum += (sc[j] = __expf(sc[j] - mx));
    sum = block_sum(sum, red);
    // 4 groups of 64 threads: group g takes the positions j = g, g + 4, ...; thread t of a group owns dimension t
    const int g = threadIdx.x / a.hd, c = threadIdx.x % a.hd, groups = min(int(blockDim.x) / a.hd, kRowThreads / 64);
    float acc = 0;
    if (g < groups) {
        for (int j = g; j < visible; j += groups) {
            const Half* v = a.v_cache + size_t(cache_row_of(a, r.seq, j)) * kvd + size_t(kvh) * a.hd;
            acc += sc[j] * static_cast<float>(v[c]);
        }
        part[g][c] = acc;
    }
    __syncthreads();
    if (static_cast<int>(threadIdx.x) < a.hd) {
        float o = 0;
        for (int i = 0; i < groups; ++i) o += part[i][threadIdx.x];
        a.out[size_t(blockIdx.x) * a.n_head * a.hd + size_t(head) * a.hd + threadIdx.x] = to_half(o / sum);
    }
}

// out = silu(gate) * up as F16
[[maybe_unused]] static __global__ void k_silu_mul_half(const float* gate, const float* up, Half* out, int64_t count) {
    TONA_READER_GRID_STRIDE(i, count) out[i] = to_half(gate[i] / (1.0f + __expf(-gate[i])) * up[i]);
}

// x += y
[[maybe_unused]] static __global__ void k_add_residual(float* x, const float* y, int64_t count) {
    TONA_READER_GRID_STRIDE(i, count) x[i] += y[i];
}

}  // namespace tona::mineru::gpu
