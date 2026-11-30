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
    float* out;            // [n_tok][n_queries][d]
    int d, n_states, n_queries, n_tok;
    float eps;
};

// grid (n_queries, n_tok), 256 threads
static __global__ void k_ik_depth_mix(IkMixArgs a) {
    __shared__ double red[8];
    __shared__ float scale[kIkMaxStates], w[kIkMaxStates];
    const int q = blockIdx.x, t = blockIdx.y;
    const float* st = a.states + (int64_t)t * a.n_states * a.d;
    const float* qv = a.queries + (int64_t)q * a.d;
    for (int s = 0; s < a.n_states; ++s) {
        double ss = 0;
        for (int i = threadIdx.x; i < a.d; i += blockDim.x)
            ss += (double)st[(int64_t)s * a.d + i] * st[(int64_t)s * a.d + i];
        ss = ik_block_sum(ss, red);
        scale[s] = 1.0f / sqrtf((float)(ss / a.d) + a.eps);
    }
    for (int s = 0; s < a.n_states; ++s) {
        double dot = 0;
        for (int i = threadIdx.x; i < a.d; i += blockDim.x)
            dot += (double)(st[(int64_t)s * a.d + i] * scale[s]) * qv[i];
        dot = ik_block_sum(dot, red);
        if (threadIdx.x == 0) w[s] = (float)dot * (1.0f / sqrtf((float)a.d));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = w[0];
        for (int s = 1; s < a.n_states; ++s) mx = fmaxf(mx, w[s]);
        double sum = 0;
        for (int s = 0; s < a.n_states; ++s) sum += (w[s] = expf(w[s] - mx));
        for (int s = 0; s < a.n_states; ++s) w[s] = (float)(w[s] / sum);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < a.d; i += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < a.n_states; ++s) acc = __fadd_rn(acc, __fmul_rn(w[s], st[(int64_t)s * a.d + i] * scale[s]));
        a.out[((int64_t)t * a.n_queries + q) * a.d + i] = acc;
    }
}

struct IkCtlArgs {
    const float *cur, *msg;             // [n_tok][d]
    const float *down, *gain, *forget;  // F32 weights: down [rank][2d], gain and forget [d][rank]
    float *scratch_in, *scratch_gate;   // [n_tok][2d], [n_tok][rank]
    float* out;                         // [n_tok][d]
    int d, rank, n_tok;
};

// grid n_tok, 256 threads: [rmsnorm(cur); rmsnorm(message)]
static __global__ void k_ik_ctl_norm(IkCtlArgs a) {
    __shared__ double red[8];
    const int t = blockIdx.x;
    for (int half = 0; half < 2; ++half) {
        const float* x = (half ? a.msg : a.cur) + (int64_t)t * a.d;
        double ss = 0;
        for (int i = threadIdx.x; i < a.d; i += blockDim.x) ss += (double)x[i] * x[i];
        ss = ik_block_sum(ss, red);
        const float sc = 1.0f / sqrtf((float)(ss / a.d) + 1e-6f);
        for (int i = threadIdx.x; i < a.d; i += blockDim.x)
            a.scratch_in[(int64_t)t * 2 * a.d + half * a.d + i] = x[i] * sc;
    }
}

// grid (rank / 8, n_tok), 256 threads: one warp per output row of down
static __global__ void k_ik_ctl_gate(IkCtlArgs a) {
    const int t = blockIdx.y, row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const float* x = a.scratch_in + (int64_t)t * 2 * a.d;
    const float* wr = a.down + (int64_t)row * 2 * a.d;
    double acc = 0;
    for (int i = lane; i < 2 * a.d; i += 32) acc += (double)wr[i] * x[i];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) a.scratch_gate[(int64_t)t * a.rank + row] = (float)acc;
}

// grid (ceil(d / 256), n_tok), 256 threads: gain and forget from the gate, then the blend
static __global__ void k_ik_ctl_apply(IkCtlArgs a) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.d) return;
    const float* g = a.scratch_gate + (int64_t)t * a.rank;
    double gn = 0, fg = 0;
    for (int j = 0; j < a.rank; ++j) {
        gn += (double)a.gain[(int64_t)i * a.rank + j] * g[j];
        fg += (double)a.forget[(int64_t)i * a.rank + j] * g[j];
    }
    const float c = a.cur[(int64_t)t * a.d + i], m = a.msg[(int64_t)t * a.d + i];
    a.out[(int64_t)t * a.d + i] = (c - tanhf((float)fg) * c) + tanhf((float)gn) * m;
}

inline void launch_ik_depth_mix(const IkMixArgs& a, cudaStream_t s) {
    k_ik_depth_mix<<<dim3(a.n_queries, a.n_tok), 256, 0, s>>>(a);
}

inline void launch_ik_controller(const IkCtlArgs& a, cudaStream_t s) {
    k_ik_ctl_norm<<<a.n_tok, 256, 0, s>>>(a);
    k_ik_ctl_gate<<<dim3(a.rank / 8, a.n_tok), 256, 0, s>>>(a);
    k_ik_ctl_apply<<<dim3((a.d + 255) / 256, a.n_tok), 256, 0, s>>>(a);
}

}  // namespace tona::cuda
