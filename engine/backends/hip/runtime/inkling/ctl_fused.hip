// The loop controller of one token in two launches instead of five (norm, down, gain and forget, mix). The ops are
// 8 to 9 us each whatever their bytes (research/measurements: per-op profile of a decode pass), so the count is the
// cost. Kernel 1 (block = one row of the down matrix) norms both inputs itself, which costs each block a read of 2 d
// floats from the L2, and leaves the gate vector; kernel 2 (wave = one channel) takes the gain and forget rows against
// the gate vector and writes the mixed state in place. The reduction orders differ from the separate kernels, so the
// result is checked against the oracle (rule 3), not bit-identical.
#include <cmath>

#include "backends/hip/runtime/inkling/kernels.h"
#include "backends/hip/runtime/inkling/reduce_dev.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kThreads = 256;
constexpr int kGateFastThreads = 128;  // 4 waves/row when inv_cur/inv_msg are precomputed by depth_mix_batched
constexpr int kMaxRank = 256;

__device__ inline float4 load_bf16x4(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                       __uint_as_float(u.y & 0xffff0000u));
}

__device__ inline float2 load_bf16x2(const uint16_t* p) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

struct CtlGateView {
    const float *cur, *msg;
    const uint16_t* down;
    float* gate;
    int d, rank, T;
    int64_t cs, ms;
    float eps;
    const float *inv_cur, *inv_msg;
    int inv_cs, inv_ms;
};

struct CtlMixView {
    const float *cur, *msg, *gsrc;
    float* out;
    const uint16_t *gain, *forget;
    int d, rank, T;
    int64_t cs, ms;
};

template <int NT, int TH>
__device__ __forceinline__ void ctl_load_inv_rms(const CtlGateView& v, float fa[NT], float fb[NT]) {
    const int d4 = v.d / 4;
    if (v.inv_cur && v.inv_msg) {
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t >= v.T) break;
            fa[t] = v.inv_cur[t * v.inv_cs];
            fb[t] = v.inv_msg[t * v.inv_ms];
        }
        return;
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t >= v.T) break;
        const float4* cur4 = reinterpret_cast<const float4*>(v.cur + (int64_t)t * v.cs);
        const float4* msg4 = reinterpret_cast<const float4*>(v.msg + (int64_t)t * v.ms);
        float sa = 0, sb = 0;
        for (int i = threadIdx.x; i < d4; i += TH) {
            const float4 a4 = cur4[i], b4 = msg4[i];
            sa += a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
            sb += b4.x * b4.x + b4.y * b4.y + b4.z * b4.z + b4.w * b4.w;
        }
        fa[t] = 1.0f / sqrtf(block_sum(sa) / v.d + v.eps);
        fb[t] = 1.0f / sqrtf(block_sum(sb) / v.d + v.eps);
    }
}

template <int NT, int TH>
__device__ void ctl_gate_impl(CtlGateView v) {
    float fa[NT], fb[NT], dot[NT] = {};
    const int d4 = v.d / 4;
    ctl_load_inv_rms<NT, TH>(v, fa, fb);
    const uint16_t* w = v.down + (int64_t)blockIdx.x * 2 * v.d;
    for (int i = threadIdx.x; i < d4; i += TH) {
        const float4 wa = load_bf16x4(w + 4 * i), wb = load_bf16x4(w + v.d + 4 * i);
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t >= v.T) break;
            const float4 a4 = reinterpret_cast<const float4*>(v.cur + (int64_t)t * v.cs)[i];
            const float4 b4 = reinterpret_cast<const float4*>(v.msg + (int64_t)t * v.ms)[i];
            const float da = wa.x * a4.x + wa.y * a4.y + wa.z * a4.z + wa.w * a4.w;
            const float db = wb.x * b4.x + wb.y * b4.y + wb.z * b4.z + wb.w * b4.w;
            dot[t] += da * fa[t] + db * fb[t];
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t >= v.T) break;
        const float sum = block_sum(dot[t]);
        if (threadIdx.x == 0) v.gate[(int64_t)t * v.rank + blockIdx.x] = sum;
    }
}

template <int NT>
__device__ void ctl_mix_impl(CtlMixView v) {
    __shared__ float gate[NT * kMaxRank];
    for (int idx = threadIdx.x; idx < v.T * v.rank; idx += kThreads) gate[idx] = v.gsrc[idx];
    __syncthreads();
    const int lane = threadIdx.x % kWave, i = blockIdx.x * (kThreads / kWave) + threadIdx.x / kWave;
    if (i >= v.d) return;
    const uint16_t *wg = v.gain + (int64_t)i * v.rank, *wf = v.forget + (int64_t)i * v.rank;
    float g[NT] = {}, f[NT] = {};
    const int r2 = v.rank / 2;
    for (int k = lane; k < r2; k += kWave) {
        const float2 wgv = load_bf16x2(wg + 2 * k), wfv = load_bf16x2(wf + 2 * k);
#pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t >= v.T) break;
            const float g0 = gate[t * v.rank + 2 * k], g1 = gate[t * v.rank + 2 * k + 1];
            g[t] += wgv.x * g0 + wgv.y * g1;
            f[t] += wfv.x * g0 + wfv.y * g1;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
        if (t >= v.T) break;
        float gt = g[t], ft = f[t];
        for (int off = kWave / 2; off > 0; off /= 2) gt += __shfl_xor(gt, off, kWave), ft += __shfl_xor(ft, off, kWave);
        if (lane == 0) {
            const float c = v.cur[(int64_t)t * v.cs + i];
            v.out[(int64_t)t * v.d + i] = (c - tanhf(ft) * c) + tanhf(gt) * v.msg[(int64_t)t * v.ms + i];
        }
    }
}

// Block r: gate[t][r] = down[r] . [rmsnorm(cur[t]); rmsnorm(msg[t])] for all t < tokens (<= 8), reading down once
template <int NT, int TH>
__global__ void __launch_bounds__(TH) k_ctl_gate(CtlFused a) {
    ctl_gate_impl<NT, TH>({a.cur, a.msg, a.down, a.gate, a.d, a.rank, a.tokens, a.d, a.msg_stride ? a.msg_stride : a.d,
                           a.eps, a.inv_cur, a.inv_msg, a.inv_cur_stride, a.inv_msg_stride});
}

// Wave w of block b: channel i = b * 8 + w; reads gain/forget once for all t < tokens (<= 8)
template <int NT>
__global__ void __launch_bounds__(kThreads) k_ctl_mix(CtlFused a) {
    ctl_mix_impl<NT>(
        {a.cur, a.msg, a.gate, a.cur, a.gain, a.forget, a.d, a.rank, a.tokens, a.d, a.msg_stride ? a.msg_stride : a.d});
}

template <int NT, int TH>
__global__ void __launch_bounds__(TH) k_ctl_gate_batch(CtlBatch a) {
    const int j = blockIdx.y;
    ctl_gate_impl<NT, TH>({a.cur[j], a.msg[j], a.down[j], a.gate + (int64_t)j * a.tokens * a.rank, a.d, a.rank,
                           a.tokens, a.cur_stride ? a.cur_stride : a.d, a.msg_stride ? a.msg_stride : a.d, a.eps,
                           a.inv_cur[j], a.inv_msg[j], a.inv_cur_stride, a.inv_msg_stride});
}

template <int NT>
__global__ void __launch_bounds__(kThreads) k_ctl_mix_batch(CtlBatch a) {
    const int j = blockIdx.y;
    ctl_mix_impl<NT>({a.cur[j], a.msg[j], a.gate + (int64_t)j * a.tokens * a.rank, a.out[j], a.gain[j], a.forget[j],
                      a.d, a.rank, a.tokens, a.cur_stride ? a.cur_stride : a.d, a.msg_stride ? a.msg_stride : a.d});
}

template <typename Fn>
void dispatch_nt(int tokens, Fn&& fn) {
    if (tokens <= 1)
        fn.template operator()<1>();
    else if (tokens <= 2)
        fn.template operator()<2>();
    else if (tokens <= 4)
        fn.template operator()<4>();
    else
        fn.template operator()<8>();
}

}  // namespace

void ctl_fused(const CtlFused& a, hipStream_t s) {
    dispatch_nt(a.tokens, [&]<int NT>() {
        if (a.inv_cur && a.inv_msg)
            hipLaunchKernelGGL((k_ctl_gate<NT, kGateFastThreads>), dim3(a.rank), dim3(kGateFastThreads), 0, s, a);
        else
            hipLaunchKernelGGL((k_ctl_gate<NT, kThreads>), dim3(a.rank), dim3(kThreads), 0, s, a);
        hipLaunchKernelGGL(k_ctl_mix<NT>, dim3((a.d + 7) / 8), dim3(kThreads), 0, s, a);
    });
}

void ctl_fused_batch(const CtlBatch& a, hipStream_t s) {
    dispatch_nt(a.tokens, [&]<int NT>() {
        if (a.inv_cur[0] && a.inv_msg[0])
            hipLaunchKernelGGL((k_ctl_gate_batch<NT, kGateFastThreads>), dim3(a.rank, a.n_ctl), dim3(kGateFastThreads),
                               0, s, a);
        else
            hipLaunchKernelGGL((k_ctl_gate_batch<NT, kThreads>), dim3(a.rank, a.n_ctl), dim3(kThreads), 0, s, a);
        hipLaunchKernelGGL(k_ctl_mix_batch<NT>, dim3((a.d + 7) / 8, a.n_ctl), dim3(kThreads), 0, s, a);
    });
}

bool ctl_fused_supported(int rank) { return rank <= kMaxRank; }

}  // namespace tona::gpu::inkling
