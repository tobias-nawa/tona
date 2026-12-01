// Inkling depth attention and loop controller (block 3). The depth attention mixes the RMS-normed block states of the
// residual stream with learned queries (one query per use: three in global layers before attention, one before the MoE
// and at the output); the controller of a core layer in passes 2 and 3 blends the current state with the message:
// out = cur - tanh(forget) cur + tanh(gain) message, the gates from down(rmsnorm([cur; message])). Sums are in double
// like the CPU reference, in a fixed order; a token never depends on the others of the call.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backend/cuda/kernels/ik_common.h"
#include "backend/cuda/kernels/ik_rowgemm.h"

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
    float* xn = nullptr;  // wide passes: scratch [n_tok][2 d]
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

// Wide passes (more than 8 tokens): the gate and the gain and forget values are float GEMMs (kernels/ik_rowgemm.h, the
// weights are read once per 8 tokens instead of once per token); the three controllers of a visit run one after the
// other on the scratch buffers of the first
// grid (n_tok, 2), 128 threads: [rmsnorm(cur); rmsnorm(message)] of a token into xn [n_tok][2 d]
static __global__ void k_ik_ctl_norm_cat(IkCtlArgs a) {
    __shared__ double red[4];
    const int t = blockIdx.x, half = blockIdx.y;
    const float* x = (half ? a.msg : a.cur) + (int64_t)t * a.d;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) sq += x[i] * x[i];
    const double ss = ik_block_sum((double)sq, red);
    const float sc = 1.0f / sqrtf((float)(ss / a.d) + 1e-6f);
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) a.xn[(int64_t)t * 2 * a.d + half * a.d + i] = x[i] * sc;
}

// Gain, forget and the blend in one kernel (the vLLM #70466 idea): the same float sums in the same order as
// k_ik_rowgemm (fmaf chains over groups of 4, the groups in order), so the result equals the three kernels it replaces
// bit for bit and gain and forget never go to memory. grid (ceil(d / 64), ceil(n_tok / 16)), 128 threads: 64 channels
// and 16 tokens per block, 8 tokens per thread
static __global__ void k_ik_ctl_up_blend(IkCtlArgs a) {
    constexpr int kRows = 64, kToks = 2 * kIkRowTok;
    __shared__ __align__(16) float wg_s[kRows * kIkRowStride], wf_s[kRows * kIkRowStride];
    __shared__ __align__(16) float x_s[kToks * kIkRowK];
    const int r0 = blockIdx.x * kRows, t0 = blockIdx.y * kToks, r = threadIdx.x % kRows, tg = threadIdx.x / kRows;
    float ag[kIkRowTok] = {}, af[kIkRowTok] = {};
    for (int k0 = 0; k0 < a.rank; k0 += kIkRowK) {
        for (int i = threadIdx.x; i < kRows * (kIkRowK / 8); i += blockDim.x) {
            const int row = i / (kIkRowK / 8), c8 = (i % (kIkRowK / 8)) * 8;
            float *dg = &wg_s[row * kIkRowStride + c8], *df = &wf_s[row * kIkRowStride + c8];
            if (r0 + row < a.d) {
                ik_row_load<false>(a.gain, (int64_t)(r0 + row) * a.rank + k0 + c8, dg);
                ik_row_load<false>(a.forget, (int64_t)(r0 + row) * a.rank + k0 + c8, df);
            } else {
                *reinterpret_cast<float4*>(dg) = *reinterpret_cast<float4*>(dg + 4) = float4{0, 0, 0, 0};
                *reinterpret_cast<float4*>(df) = *reinterpret_cast<float4*>(df + 4) = float4{0, 0, 0, 0};
            }
        }
        for (int i = threadIdx.x; i < kToks * (kIkRowK / 4); i += blockDim.x) {
            const int t = i / (kIkRowK / 4), c4 = (i % (kIkRowK / 4)) * 4;
            float4 v{0, 0, 0, 0};
            if (t0 + t < a.n_tok)
                v = *reinterpret_cast<const float4*>(a.scratch_gate + (int64_t)(t0 + t) * a.rank + k0 + c4);
            *reinterpret_cast<float4*>(&x_s[t * kIkRowK + c4]) = v;
        }
        __syncthreads();
        for (int k = 0; k < kIkRowK; k += 4) {
            const float4 wg = *reinterpret_cast<const float4*>(&wg_s[r * kIkRowStride + k]);
            const float4 wf = *reinterpret_cast<const float4*>(&wf_s[r * kIkRowStride + k]);
#pragma unroll
            for (int t = 0; t < kIkRowTok; ++t) {
                const float4 xv = *reinterpret_cast<const float4*>(&x_s[(tg * kIkRowTok + t) * kIkRowK + k]);
                ag[t] = fmaf(wg.x, xv.x, fmaf(wg.y, xv.y, fmaf(wg.z, xv.z, fmaf(wg.w, xv.w, ag[t]))));
                af[t] = fmaf(wf.x, xv.x, fmaf(wf.y, xv.y, fmaf(wf.z, xv.z, fmaf(wf.w, xv.w, af[t]))));
            }
        }
        __syncthreads();
    }
    if (r0 + r >= a.d) return;
    for (int t = 0; t < kIkRowTok; ++t) {
        const int tok = t0 + tg * kIkRowTok + t;
        if (tok >= a.n_tok) continue;
        const int64_t i = (int64_t)tok * a.d + r0 + r;
        const float c = a.cur[i], m = a.msg[i];
        a.out[i] = (c - tanhf(af[t]) * c) + tanhf(ag[t]) * m;
    }
}

inline bool ik_ctl_wide(const IkCtlArgs& a) { return a.n_tok > 8 && a.xn && a.rank % kIkRowK == 0; }

inline void launch_ik_controller_wide(const IkCtlArgs& a, cudaStream_t s) {
    k_ik_ctl_norm_cat<<<dim3(a.n_tok, 2), 128, 0, s>>>(a);
    launch_ik_rowgemm<false>(a.down, a.xn, a.scratch_gate, {2 * a.d, a.rank, a.n_tok}, s);
    k_ik_ctl_up_blend<<<dim3((a.d + 63) / 64, (a.n_tok + 15) / 16), 128, 0, s>>>(a);
}

inline void launch_ik_controllers(const IkCtlBatch& b, cudaStream_t s) {
    const IkCtlArgs& a = b.item[0];
    if (ik_ctl_wide(a)) {
        for (int i = 0; i < b.n; ++i) launch_ik_controller_wide(b.item[i], s);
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
