// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling depth attention and loop controller (block 3). The depth attention mixes the RMS-normed block states of the
// residual stream with learned queries (one query per use: three in global layers before attention, one before the MoE
// and at the output); the controller of a core layer in passes 2 and 3 blends the current state with the message:
// out = cur - tanh(forget) cur + tanh(gain) message, the gates from down(rmsnorm([cur; message])). Sums are in double
// like the CPU reference, in a fixed order; a token never depends on the others of the call.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/ik_common.h"
#include "backends/cuda/kernels/ik_gemm_check.h"
#include "backends/cuda/kernels/ik_rowgemm.h"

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
    // Optional fused quantize of the normed output (when norm_eps > 0): [n_queries][n_tok][d]
    int8_t* qx_xq = nullptr;
    kern::Q8Meta* qx_meta = nullptr;
    __half* qx_xh = nullptr;
    // When ptrs[0] is set, the states are these device vectors [token][d] (same order) instead of `states`
    const float* ptrs[kIkMaxStates];
};

__device__ inline const float* ik_state(const IkMixArgs& a, int t, int s) {
    return a.ptrs[0] ? a.ptrs[s] + (int64_t)(t + a.tok_off) * a.d : a.states + ((int64_t)t * a.n_states + s) * a.d;
}

// Threads of a mix block: one warp per state (up to kIkMaxStates), so every state is scored at once. The extra warp
// beyond the 8 of the norm adds an exact 0.0 to the block sum of the norm (ik_norm_output).
constexpr int kIkMixThreads = 32 * kIkMaxStates;
constexpr int kIkMixNormThreads = 256;  // the thread mapping the norm sums were defined with
constexpr int kIkMixPer = 72;           // values per lane held in registers (d up to 32 x 72)

// The norm scale and the raw score of one state: float lane sums over the lane's values (all loaded at once, summed in
// the order of the strided loop) and a double warp sum (the double units are scarce)
__device__ inline void ik_depth_score_state(const IkMixArgs& a, const float* st, const float* qv, int s, float* scale,
                                            float* w) {
    const int lane = threadIdx.x & 31;
    float sv[kIkMixPer], qq[kIkMixPer];
#pragma unroll
    for (int u = 0; u < kIkMixPer; ++u) {
        const int i = lane + 32 * u;
        sv[u] = i < a.d ? st[i] : 0.0f, qq[u] = i < a.d ? qv[i] : 0.0f;
    }
    float part = 0.0f;
#pragma unroll
    for (int u = 0; u < kIkMixPer; ++u)
        if (lane + 32 * u < a.d) part += sv[u] * sv[u];
    double ss = part;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    const float sc = 1.0f / sqrtf((float)(ss / a.d) + a.eps);
    float dp = 0.0f;
#pragma unroll
    for (int u = 0; u < kIkMixPer; ++u)
        if (lane + 32 * u < a.d) dp += (sv[u] * sc) * qq[u];
    double dot = dp;
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
    if (lane == 0) scale[s] = sc, w[s] = (float)dot * (1.0f / sqrtf((float)a.d));
}

__device__ inline void ik_depth_scores(const IkMixArgs& a, int t, int q, float* scale, float* w) {
    const int warp = threadIdx.x >> 5;
    if (warp < a.n_states) ik_depth_score_state(a, ik_state(a, t, warp), a.queries + (int64_t)q * a.d, warp, scale, w);
}

__device__ inline void ik_softmax_states(float* w, int n) {
    float mx = w[0];
    for (int s = 1; s < n; ++s) mx = fmaxf(mx, w[s]);
    double sum = 0;
    for (int s = 0; s < n; ++s) sum += (w[s] = expf(w[s] - mx));
    for (int s = 0; s < n; ++s) w[s] = (float)(w[s] / sum);
}

// The norm exactly as k_ik_rmsnorm does it, on the values this block just wrote (same thread mapping, same sums)
__device__ inline void ik_norm_output(const IkMixArgs& a, float* o, const float* weight, int q, int t) {
    __shared__ double red[kIkMaxStates];
    __syncthreads();
    const float part = threadIdx.x < kIkMixNormThreads ? ik_sumsq<9>(o, a.d, threadIdx.x, kIkMixNormThreads) : 0.0f;
    const double ss = ik_block_sum((double)part, red);
    const float rs = 1.0f / sqrtf((float)(ss / a.d) + a.norm_eps);
    const int64_t base = ((int64_t)q * a.n_tok + t) * a.d;
    if (threadIdx.x >= kIkMixNormThreads) return;
    for (int i = threadIdx.x; i < a.d; i += kIkMixNormThreads) {
        const float v = o[i] * rs * (weight ? weight[i] : 1.0f);
        o[i] = v;
        if (a.qx_xh)
            a.qx_xh[base + i] = __float2half(v);
        else if (a.qx_xq)
            ik_quant_warp(v, a.qx_xq + base + (i & ~31), a.qx_meta + (base + i) / 32);
    }
}

__device__ inline void ik_depth_mix_block(const IkMixArgs& a, int q, int t) {
    __shared__ float scale[kIkMaxStates], w[kIkMaxStates];
    ik_depth_scores(a, t, q, scale, w);
    __syncthreads();
    if (threadIdx.x == 0) ik_softmax_states(w, a.n_states);
    __syncthreads();
    float* o = a.out + ((int64_t)q * a.n_tok + t) * a.d;  // [query][token][d]: one query's tokens are contiguous
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) {
        float sv[kIkMaxStates];  // every state's value of the channel loaded before the sum
#pragma unroll
        for (int s = 0; s < kIkMaxStates; ++s) sv[s] = s < a.n_states ? ik_state(a, t, s)[i] : 0.0f;
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < kIkMaxStates; ++s)
            if (s < a.n_states) acc = __fadd_rn(acc, __fmul_rn(w[s], sv[s] * scale[s]));
        o[i] = acc;
    }
    if (a.norm_eps > 0.0f) ik_norm_output(a, o, a.norm_w[q], q, t);
}

// grid (n_queries, n_tok), kIkMixThreads threads (a warp per state): one block per query: scores, softmax over the
// states, then the weighted sum of the normed states, thread per channel, and the norm when asked
static __global__ void __launch_bounds__(kIkMixThreads) k_ik_depth_mix(IkMixArgs a) {
    ik_depth_mix_block(a, blockIdx.x, blockIdx.y);
}

// Two independent mixes in one launch (the loop message and the attention inputs of a visit): the blocks of the first
// come first. Each block does what it does in k_ik_depth_mix.
struct IkMixPair {
    IkMixArgs first, second;
};
static __global__ void __launch_bounds__(kIkMixThreads) k_ik_depth_mix_pair(IkMixPair p) {
    if ((int)blockIdx.x < p.first.n_queries)
        ik_depth_mix_block(p.first, blockIdx.x, blockIdx.y);
    else
        ik_depth_mix_block(p.second, blockIdx.x - p.first.n_queries, blockIdx.y);
}

struct IkCtlArgs {
    const float *cur, *msg;             // [n_tok][d]
    const float *down, *gain, *forget;  // F32 weights: down [rank][2d], gain and forget [d][rank]
    float* scratch_gate;                // [n_tok][rank]
    float* out;                         // [n_tok][d]
    int d, rank, n_tok;
    float* xn = nullptr;    // wide passes: scratch [n_tok][2 d]
    float* part = nullptr;  // wide passes: partial sums of the row GEMM (IkRowShape::part)
    // Exact BF16 storage when set (half the bytes, bit-identical to F32)
    const __nv_bfloat16 *down_bf16 = nullptr, *gain_bf16 = nullptr, *forget_bf16 = nullptr;
};

inline bool ik_ctl_bf16(const IkCtlArgs& a) { return a.down_bf16 && a.gain_bf16 && a.forget_bf16; }

// Up to three controllers in one launch (the q, k and v inputs of a visit), grid z picks the item
constexpr int kIkMaxCtl = 3;
struct IkCtlBatch {
    IkCtlArgs item[kIkMaxCtl];
    int n;
};

template <bool Bf16>
__device__ inline void ik_ctl_prefetch(const IkCtlArgs& a, int row, int t) {
    const int64_t row_off = (int64_t)row * 2 * a.d;
    constexpr int kPfStep = Bf16 ? 64 : 32;
    for (int o = threadIdx.x * kPfStep; o < 2 * a.d; o += (int)blockDim.x * kPfStep) {
        if constexpr (Bf16)
            ik_prefetch_l2(a.down_bf16 + row_off + o);
        else
            ik_prefetch_l2(a.down + row_off + o);
    }
    if (t != 0) return;
    for (int o = threadIdx.x * kPfStep; o < a.d; o += (int)blockDim.x * kPfStep) {
        if constexpr (Bf16) {
            ik_prefetch_l2(a.gain_bf16 + (int64_t)row * a.d + o);
            ik_prefetch_l2(a.forget_bf16 + (int64_t)row * a.d + o);
        } else {
            ik_prefetch_l2(a.gain + (int64_t)row * a.d + o);
            ik_prefetch_l2(a.forget + (int64_t)row * a.d + o);
        }
    }
}

// grid (rank, n_tok, n), 128 threads: one row of down per block against [rmsnorm(cur); rmsnorm(message)] (the norms
// are recomputed by every block, which is cheaper than another launch), the four warps in order
template <bool Bf16>
static __global__ void k_ik_ctl_gate(IkCtlBatch b) {
    __shared__ double red[8];
    const IkCtlArgs& a = b.item[blockIdx.z];
    const int t = blockIdx.y, row = blockIdx.x;
    const float* xs[2] = {a.cur + (int64_t)t * a.d, a.msg + (int64_t)t * a.d};
    const int64_t row_off = (int64_t)row * 2 * a.d;
    // The row of down is read after two block sums: bring it into L2 first. Gain and forget (the next kernel reads
    // them) are split over the blocks of the item the same way: this block takes d values of each
    ik_ctl_prefetch<Bf16>(a, row, t);
    // float over a thread's few values, double across the block
    double ss0 = ik_sumsq<9>(xs[0], a.d, threadIdx.x, blockDim.x),
           ss1 = ik_sumsq<9>(xs[1], a.d, threadIdx.x, blockDim.x);
    ik_block_sum2(ss0, ss1, red);
    const double ss[2] = {ss0, ss1};
    float part = 0.0f;
    for (int half = 0; half < 2; ++half) {
        const float sc = 1.0f / sqrtf((float)(ss[half] / a.d) + 1e-6f);
        for (int i0 = threadIdx.x; i0 < a.d; i0 += (int)blockDim.x * 9) {
            float wv[9], xv[9];
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                const int i = i0 + u * (int)blockDim.x;
                if constexpr (Bf16)
                    wv[u] = i < a.d ? __bfloat162float(a.down_bf16[row_off + half * a.d + i]) : 0.0f;
                else
                    wv[u] = i < a.d ? a.down[row_off + half * a.d + i] : 0.0f;
                xv[u] = i < a.d ? xs[half][i] : 0.0f;
            }
#pragma unroll
            for (int u = 0; u < 9; ++u)
                if (i0 + u * (int)blockDim.x < a.d) part += wv[u] * (xv[u] * sc);
        }
    }
    double acc = part;
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) a.scratch_gate[(int64_t)t * a.rank + row] = (float)(red[0] + red[1] + red[2] + red[3]);
}

// grid (ceil(d / 8), n_tok, n), 256 threads: one warp per channel; gain and forget from the gate, then the blend
template <bool Bf16>
static __global__ void k_ik_ctl_apply(IkCtlBatch b) {
    const IkCtlArgs& a = b.item[blockIdx.z];
    const int t = blockIdx.y, i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= a.d) return;
    const float* g = a.scratch_gate + (int64_t)t * a.rank;
    float gp = 0.0f, fp = 0.0f;
    for (int j0 = lane; j0 < a.rank; j0 += 32 * 4) {  // 4 loads of each in flight
        float gw[4], fw[4], gv[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int j = j0 + u * 32;
            const int64_t idx = (int64_t)i * a.rank + j;
            if constexpr (Bf16) {
                gw[u] = j < a.rank ? __bfloat162float(a.gain_bf16[idx]) : 0.0f;
                fw[u] = j < a.rank ? __bfloat162float(a.forget_bf16[idx]) : 0.0f;
            } else {
                gw[u] = j < a.rank ? a.gain[idx] : 0.0f;
                fw[u] = j < a.rank ? a.forget[idx] : 0.0f;
            }
            gv[u] = j < a.rank ? g[j] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u)
            if (j0 + u * 32 < a.rank) gp += gw[u] * gv[u], fp += fw[u] * gv[u];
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
    k_ik_depth_mix<<<dim3(a.n_queries, a.n_tok), kIkMixThreads, 0, s>>>(a);
}

inline void launch_ik_depth_mix_pair(const IkMixArgs& first, const IkMixArgs& second, cudaStream_t s) {
    k_ik_depth_mix_pair<<<dim3(first.n_queries + second.n_queries, first.n_tok), kIkMixThreads, 0, s>>>(
        {first, second});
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

// Gain, forget and the blend in one kernel (the vLLM #70466 idea): float sums as fmaf chains over groups of 4 (the
// groups in order), and gain and forget never go to memory. grid (ceil(d / 64), ceil(n_tok / 16)), 128 threads: 64
// channels and 16 tokens per block, 8 tokens per thread
template <bool Bf16>
static __global__ void k_ik_ctl_up_blend(IkCtlArgs a) {
    constexpr int kRows = 64, kToks = 2 * kIkRowTok;
    __shared__ __align__(16) float wg_s[kRows * kIkRowStride], wf_s[kRows * kIkRowStride];
    __shared__ __align__(16) float x_s[kToks * kIkRowK];
    const int r0 = blockIdx.x * kRows, t0 = blockIdx.y * kToks, r = threadIdx.x % kRows, tg = threadIdx.x / kRows;
    float ag[kIkRowTok] = {}, af[kIkRowTok] = {};
    const void* wg_p = Bf16 ? static_cast<const void*>(a.gain_bf16) : static_cast<const void*>(a.gain);
    const void* wf_p = Bf16 ? static_cast<const void*>(a.forget_bf16) : static_cast<const void*>(a.forget);
    for (int k0 = 0; k0 < a.rank; k0 += kIkRowK) {
        for (int i = threadIdx.x; i < kRows * (kIkRowK / 8); i += blockDim.x) {
            const int row = i / (kIkRowK / 8), c8 = (i % (kIkRowK / 8)) * 8;
            float *dg = &wg_s[row * kIkRowStride + c8], *df = &wf_s[row * kIkRowStride + c8];
            if (r0 + row < a.d) {
                ik_row_load<Bf16>(wg_p, (int64_t)(r0 + row) * a.rank + k0 + c8, dg);
                ik_row_load<Bf16>(wf_p, (int64_t)(r0 + row) * a.rank + k0 + c8, df);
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

inline bool ik_ctl_wide(const IkCtlArgs& a) { return a.xn && ik_ctl_wide_shape_ok(a.d, a.rank); }

inline void launch_ik_controller_wide(const IkCtlArgs& a, cudaStream_t s) {
    k_ik_ctl_norm_cat<<<dim3(a.n_tok, 2), 128, 0, s>>>(a);
    const dim3 up_grid((a.d + 63) / 64, (a.n_tok + 15) / 16);
    if (ik_ctl_bf16(a)) {
        launch_ik_rowgemm<true>(a.down_bf16, a.xn, a.scratch_gate, {2 * a.d, a.rank, a.n_tok, a.part}, s);
        k_ik_ctl_up_blend<true><<<up_grid, 128, 0, s>>>(a);
    } else {
        launch_ik_rowgemm<false>(a.down, a.xn, a.scratch_gate, {2 * a.d, a.rank, a.n_tok, a.part}, s);
        k_ik_ctl_up_blend<false><<<up_grid, 128, 0, s>>>(a);
    }
}

inline void launch_ik_controller(const IkCtlArgs& a, cudaStream_t s);

inline void launch_ik_controllers(const IkCtlBatch& b, cudaStream_t s) {
    if (b.n <= 0) return;
    const IkCtlArgs& a = b.item[0];
    bool all_wide = true;
    for (int i = 0; i < b.n; ++i) all_wide = all_wide && ik_ctl_wide(b.item[i]);
    if (all_wide) {
        for (int i = 0; i < b.n; ++i) launch_ik_controller_wide(b.item[i], s);
        return;
    }
    bool all_bf16 = true, any_bf16 = false;
    for (int i = 0; i < b.n; ++i) {
        const bool is_bf16 = ik_ctl_bf16(b.item[i]);
        all_bf16 = all_bf16 && is_bf16;
        any_bf16 = any_bf16 || is_bf16;
    }
    if (any_bf16 && !all_bf16) {
        for (int i = 0; i < b.n; ++i) launch_ik_controller(b.item[i], s);
        return;
    }
    const dim3 gate_grid(a.rank, a.n_tok, b.n), apply_grid((a.d + 7) / 8, a.n_tok, b.n);
    if (all_bf16) {
        k_ik_ctl_gate<true><<<gate_grid, 128, 0, s>>>(b);
        k_ik_ctl_apply<true><<<apply_grid, 256, 0, s>>>(b);
    } else {
        k_ik_ctl_gate<false><<<gate_grid, 128, 0, s>>>(b);
        k_ik_ctl_apply<false><<<apply_grid, 256, 0, s>>>(b);
    }
}

inline void launch_ik_controller(const IkCtlArgs& a, cudaStream_t s) {
    IkCtlBatch b{};
    b.item[0] = a, b.n = 1;
    launch_ik_controllers(b, s);
}

}  // namespace tona::cuda
