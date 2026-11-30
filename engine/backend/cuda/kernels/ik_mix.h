// Inkling depth attention and loop controller (block 3). The depth attention mixes the RMS-normed block states of the
// residual stream with learned queries (one query per use: three in global layers before attention, one before the MoE
// and at the output); the controller of a core layer in passes 2 and 3 blends the current state with the message:
// out = cur - tanh(forget) cur + tanh(gain) message, the gates from down(rmsnorm([cur; message])). Sums are in double
// like the CPU reference, in a fixed order; a token never depends on the others of the call.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backend/cuda/kernels/ik_common.h"

namespace tona::cuda {

constexpr int kIkMaxStates = 9;

struct IkMixArgs {
    const float* states;   // [n_tok][n_states][d]: the newest block state first, the current input last
    const float* queries;  // [n_queries][d]
    float* out;            // [n_queries][n_tok][d]
    int d, n_states, n_queries, n_tok;
    float eps;
    int tok_off = 0;  // with ptrs: the first token of the call inside the state vectors
    // Fused RMS norm of every output (norm_eps > 0): weights per query, null for none
    float norm_eps = 0.0f;
    const float* norm_w[3] = {};
    // When ptrs[0] is set, the states are these device vectors [token][d] (same order) instead of `states`
    const float* ptrs[kIkMaxStates];
};

__device__ inline const float* ik_state(const IkMixArgs& a, int t, int s) {
    return a.ptrs[0] ? a.ptrs[s] + (int64_t)(t + a.tok_off) * a.d : a.states + ((int64_t)t * a.n_states + s) * a.d;
}

// One warp takes a state at a time: the norm scale and the raw score by float lane sums over a few values and a double
// warp sum (the double units are scarce)
__device__ inline void ik_depth_scores(const IkMixArgs& a, int t, int q, float* scale, float* w) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* qv = a.queries + (int64_t)q * a.d;
    for (int s = warp; s < a.n_states; s += 8) {
        const float* st = ik_state(a, t, s);
        float part = 0.0f;
        for (int i = lane; i < a.d; i += 32) part += st[i] * st[i];
        double ss = part;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        ss = __shfl_sync(0xffffffffu, ss, 0);
        const float sc = 1.0f / sqrtf((float)(ss / a.d) + a.eps);
        float dp = 0.0f;
        for (int i = lane; i < a.d; i += 32) dp += (st[i] * sc) * qv[i];
        double dot = dp;
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        if (lane == 0) scale[s] = sc, w[s] = (float)dot * (1.0f / sqrtf((float)a.d));
    }
}

__device__ inline void ik_softmax_states(float* w, int n) {
    float mx = w[0];
    for (int s = 1; s < n; ++s) mx = fmaxf(mx, w[s]);
    double sum = 0;
    for (int s = 0; s < n; ++s) sum += (w[s] = expf(w[s] - mx));
    for (int s = 0; s < n; ++s) w[s] = (float)(w[s] / sum);
}

// The norm exactly as k_ik_rmsnorm does it, on the values this block just wrote (same thread mapping, same sums)
__device__ inline void ik_norm_output(const IkMixArgs& a, float* o, const float* weight) {
    __shared__ double red[8];
    __syncthreads();
    float part = 0.0f;
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) part += o[i] * o[i];
    const double ss = ik_block_sum((double)part, red);
    const float rs = 1.0f / sqrtf((float)(ss / a.d) + a.norm_eps);
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) o[i] = o[i] * rs * (weight ? weight[i] : 1.0f);
}

// grid (n_queries, n_tok), 256 threads (8 warps): one block per query: scores, softmax over the states, then the
// weighted sum of the normed states, thread per channel, and the norm when asked
static __global__ void k_ik_depth_mix(IkMixArgs a) {
    __shared__ float scale[kIkMaxStates], w[kIkMaxStates];
    const int q = blockIdx.x, t = blockIdx.y;
    ik_depth_scores(a, t, q, scale, w);
    __syncthreads();
    if (threadIdx.x == 0) ik_softmax_states(w, a.n_states);
    __syncthreads();
    float* o = a.out + ((int64_t)q * a.n_tok + t) * a.d;  // [query][token][d]: one query's tokens are contiguous
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < a.n_states; ++s) acc = __fadd_rn(acc, __fmul_rn(w[s], ik_state(a, t, s)[i] * scale[s]));
        o[i] = acc;
    }
    if (a.norm_eps > 0.0f) ik_norm_output(a, o, a.norm_w[q]);
}

struct IkCtlArgs {
    const float *cur, *msg;             // [n_tok][d]
    const float *down, *gain, *forget;  // F32 weights: down [rank][2d], gain and forget [d][rank]
    float* scratch_gate;                // [n_tok][rank]
    float* out;                         // [n_tok][d]
    int d, rank, n_tok;
    float* scales = nullptr;  // [n_tok][2] norm scales of cur and message (the wide passes)
};

// Up to three controllers in one launch (the q, k and v inputs of a visit), grid z picks the item
constexpr int kIkMaxCtl = 3;
struct IkCtlBatch {
    IkCtlArgs item[kIkMaxCtl];
    int n;
};

// grid (rank, n_tok, n), 128 threads: one row of down per block against [rmsnorm(cur); rmsnorm(message)] (the norms
// are recomputed by every block, which is cheaper than another launch), the four warps in order
static __global__ void k_ik_ctl_gate(IkCtlBatch b) {
    __shared__ double red[4];
    const IkCtlArgs& a = b.item[blockIdx.z];
    const int t = blockIdx.y, row = blockIdx.x;
    const float* xs[2] = {a.cur + (int64_t)t * a.d, a.msg + (int64_t)t * a.d};
    const float* wr = a.down + (int64_t)row * 2 * a.d;
    float part = 0.0f;  // float over a thread's few values, double across the block
    for (int half = 0; half < 2; ++half) {
        float sq = 0.0f;
        for (int i = threadIdx.x; i < a.d; i += blockDim.x) sq += xs[half][i] * xs[half][i];
        const double ss = ik_block_sum((double)sq, red);
        const float sc = 1.0f / sqrtf((float)(ss / a.d) + 1e-6f);
        for (int i = threadIdx.x; i < a.d; i += blockDim.x) part += wr[half * a.d + i] * (xs[half][i] * sc);
    }
    double acc = part;
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) a.scratch_gate[(int64_t)t * a.rank + row] = (float)(red[0] + red[1] + red[2] + red[3]);
}

// grid (ceil(d / 8), n_tok, n), 256 threads: one warp per channel; gain and forget from the gate, then the blend
static __global__ void k_ik_ctl_apply(IkCtlBatch b) {
    const IkCtlArgs& a = b.item[blockIdx.z];
    const int t = blockIdx.y, i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= a.d) return;
    const float* g = a.scratch_gate + (int64_t)t * a.rank;
    float gp = 0.0f, fp = 0.0f;
    for (int j = lane; j < a.rank; j += 32) {
        gp += a.gain[(int64_t)i * a.rank + j] * g[j];
        fp += a.forget[(int64_t)i * a.rank + j] * g[j];
    }
    double gn = gp, fg = fp;
    for (int o = 16; o > 0; o >>= 1) {
        gn += __shfl_down_sync(0xffffffffu, gn, o);
        fg += __shfl_down_sync(0xffffffffu, fg, o);
    }
    if (lane != 0) return;
    const float c = a.cur[(int64_t)t * a.d + i], m = a.msg[(int64_t)t * a.d + i];
    a.out[(int64_t)t * a.d + i] = (c - tanhf((float)fg) * c) + tanhf((float)gn) * m;
}

inline void launch_ik_depth_mix(const IkMixArgs& a, cudaStream_t s) {
    k_ik_depth_mix<<<dim3(a.n_queries, a.n_tok), 256, 0, s>>>(a);
}

// Wide passes (more than 8 tokens): the weights are read once per tile of tokens instead of once per token
// grid (n_tok, 2, n), 128 threads: the norm scale of cur (half 0) and message (half 1) of a token
static __global__ void k_ik_ctl_scale(IkCtlBatch b) {
    __shared__ double red[4];
    const IkCtlArgs& a = b.item[blockIdx.z];
    const int t = blockIdx.x, half = blockIdx.y;
    const float* x = (half ? a.msg : a.cur) + (int64_t)t * a.d;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) sq += x[i] * x[i];
    const double ss = ik_block_sum((double)sq, red);
    if (threadIdx.x == 0) a.scales[t * 2 + half] = 1.0f / sqrtf((float)(ss / a.d) + 1e-6f);
}

constexpr int kCtlRows = 8, kCtlToks = 8;

// grid (rank / 8, ceil(n_tok / 8), n), one warp: 8 rows of down against 8 tokens
static __global__ void k_ik_ctl_gate_tile(IkCtlBatch b) {
    const IkCtlArgs& a = b.item[blockIdx.z];
    const int r0 = blockIdx.x * kCtlRows, t0 = blockIdx.y * kCtlToks, lane = threadIdx.x;
    float acc[kCtlRows][kCtlToks] = {};
    for (int half = 0; half < 2; ++half)
        for (int i = lane; i < a.d; i += 32) {
            float xv[kCtlToks];
            for (int tt = 0; tt < kCtlToks; ++tt) {
                const int t = min(t0 + tt, a.n_tok - 1);
                xv[tt] = (half ? a.msg : a.cur)[(int64_t)t * a.d + i] * a.scales[t * 2 + half];
            }
            for (int r = 0; r < kCtlRows; ++r) {
                const float w = a.down[(int64_t)(r0 + r) * 2 * a.d + half * a.d + i];
                for (int tt = 0; tt < kCtlToks; ++tt) acc[r][tt] = fmaf(w, xv[tt], acc[r][tt]);
            }
        }
    for (int r = 0; r < kCtlRows; ++r)
        for (int tt = 0; tt < kCtlToks; ++tt) {
            float v = acc[r][tt];  // float: the double units are scarce
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && t0 + tt < a.n_tok) a.scratch_gate[(int64_t)(t0 + tt) * a.rank + r0 + r] = v;
        }
}

constexpr int kCtlChannels = 16;

// grid (d / 16, ceil(n_tok / 8), n), one warp: 16 channels against 8 tokens (rank = 64: two gate values per lane)
static __global__ void k_ik_ctl_apply_tile(IkCtlBatch b) {
    const IkCtlArgs& a = b.item[blockIdx.z];
    const int c0 = blockIdx.x * kCtlChannels, t0 = blockIdx.y * kCtlToks, lane = threadIdx.x;
    float g[kCtlToks][2];
    for (int tt = 0; tt < kCtlToks; ++tt)
        for (int j = 0; j < 2; ++j)
            g[tt][j] = a.scratch_gate[(int64_t)min(t0 + tt, a.n_tok - 1) * a.rank + lane + 32 * j];
    for (int ci = 0; ci < kCtlChannels && c0 + ci < a.d; ++ci) {
        const int c = c0 + ci;
        float gw[2], fw[2];
        for (int j = 0; j < 2; ++j) gw[j] = a.gain[(int64_t)c * a.rank + lane + 32 * j];
        for (int j = 0; j < 2; ++j) fw[j] = a.forget[(int64_t)c * a.rank + lane + 32 * j];
        for (int tt = 0; tt < kCtlToks; ++tt) {
            float gn = gw[0] * g[tt][0] + gw[1] * g[tt][1], fg = fw[0] * g[tt][0] + fw[1] * g[tt][1];
            for (int o = 16; o > 0; o >>= 1) {
                gn += __shfl_xor_sync(0xffffffffu, gn, o);
                fg += __shfl_xor_sync(0xffffffffu, fg, o);
            }
            const int t = t0 + tt;
            if (lane == 0 && t < a.n_tok) {
                const float cv = a.cur[(int64_t)t * a.d + c], mv = a.msg[(int64_t)t * a.d + c];
                a.out[(int64_t)t * a.d + c] = (cv - tanhf(fg) * cv) + tanhf(gn) * mv;
            }
        }
    }
}

inline void launch_ik_controllers(const IkCtlBatch& b, cudaStream_t s) {
    const IkCtlArgs& a = b.item[0];
    if (a.n_tok > 8 && a.scales && a.rank % kCtlRows == 0 && a.rank == 64) {
        const int tiles = (a.n_tok + kCtlToks - 1) / kCtlToks;
        k_ik_ctl_scale<<<dim3(a.n_tok, 2, b.n), 128, 0, s>>>(b);
        k_ik_ctl_gate_tile<<<dim3(a.rank / kCtlRows, tiles, b.n), 32, 0, s>>>(b);
        k_ik_ctl_apply_tile<<<dim3((a.d + kCtlChannels - 1) / kCtlChannels, tiles, b.n), 32, 0, s>>>(b);
        return;
    }
    k_ik_ctl_gate<<<dim3(a.rank, a.n_tok, b.n), 128, 0, s>>>(b);
    k_ik_ctl_apply<<<dim3((a.d + 7) / 8, a.n_tok, b.n), 256, 0, s>>>(b);
}

inline void launch_ik_controller(const IkCtlArgs& a, cudaStream_t s) {
    IkCtlBatch b{};
    b.item[0] = a, b.n = 1;
    launch_ik_controllers(b, s);
}

}  // namespace tona::cuda
