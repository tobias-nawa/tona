// GPU kernels for the Inkling-2-Mini DSpark 3-layer drafter and Markov RNN head.
#include <cmath>

#include "backends/hip/runtime/inkling/dspark.h"
#include "backends/hip/runtime/inkling/reduce_dev.h"

namespace tona::gpu::inkling {

namespace {

constexpr int kThreads = 256;
constexpr int kHd = 128;
constexpr int kPickBlocks = 256;

__global__ void __launch_bounds__(kThreads) k_dspark_ctx_mix(DsparkCtxMixArgs a) {
    const int t = blockIdx.x, d = a.d, s = a.feat_stride;
    const float m0 = a.mix[0], m1 = a.mix[1], m2 = a.mix[2], m3 = a.mix[3];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += kThreads) {
        const float v = m0 * a.feats[((int64_t)0 * s + t) * d + i] + m1 * a.feats[((int64_t)1 * s + t) * d + i] +
                        m2 * a.feats[((int64_t)2 * s + t) * d + i] + m3 * a.feats[((int64_t)3 * s + t) * d + i];
        ss += v * v;
    }
    const float f = 1.0f / sqrtf(block_sum(ss) / d + a.eps);
    float* out = a.out + (int64_t)t * d;
    for (int i = threadIdx.x; i < d; i += kThreads) {
        const float v = m0 * a.feats[((int64_t)0 * s + t) * d + i] + m1 * a.feats[((int64_t)1 * s + t) * d + i] +
                        m2 * a.feats[((int64_t)2 * s + t) * d + i] + m3 * a.feats[((int64_t)3 * s + t) * d + i];
        out[i] = v * f * a.norm[i];
    }
}

// Block (head, token), 64 threads (1 thread per NeoX RoPE pair in head_dim = 128)
__global__ void __launch_bounds__(64) k_dspark_head_norm_rope(DsparkRopeKvArgs a) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int64_t pos = a.pos0 + t;
    float* x = a.x + ((int64_t)t * a.nh + h) * kHd;
    float x0 = x[i], x1 = x[i + 64];
    const float ss = block_sum(x0 * x0 + x1 * x1);
    const float f = 1.0f / sqrtf(ss / kHd + a.eps);
    x0 *= f * a.nw[i], x1 *= f * a.nw[i + 64];
    const double theta = (double)pos * pow((double)a.rope_base, -2.0 * (double)i / 128.0);
    const double c = cos(theta), s = sin(theta);
    const float r0 = (float)((double)x0 * c - (double)x1 * s);
    const float r1 = (float)((double)x0 * s + (double)x1 * c);
    x[i] = r0, x[i + 64] = r1;
    if (a.cache) {
        const int64_t cell = a.ring ? pos % a.ring : pos;
        _Float16* dst = a.cache + (cell * a.nh + h) * kHd;
        dst[i] = (_Float16)r0, dst[i + 64] = (_Float16)r1;
    }
}

__global__ void __launch_bounds__(kThreads)
    k_dspark_kv_write_f16(const float* src, _Float16* cache, int width, int64_t pos0, int64_t ring) {
    const int t = blockIdx.x;
    const int64_t pos = pos0 + t;
    const int64_t cell = ring ? pos % ring : pos;
    const float* in = src + (int64_t)t * width;
    _Float16* out = cache + cell * width;
    for (int i = threadIdx.x; i < width; i += kThreads) out[i] = (_Float16)in[i];
}

__global__ void __launch_bounds__(kThreads)
    k_dspark_build_inputs(const float* anchor_emb, const float* tok_norm, const float* mask_embd, float* out, int d,
                          float eps) {
    const int t = blockIdx.x;
    float* dst = out + (int64_t)t * d;
    if (t == 0) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < d; i += kThreads) ss += anchor_emb[i] * anchor_emb[i];
        const float f = 1.0f / sqrtf(block_sum(ss) / d + eps);
        for (int i = threadIdx.x; i < d; i += kThreads) dst[i] = anchor_emb[i] * f * tok_norm[i];
        return;
    }
    const float* src = mask_embd + (int64_t)(t - 1) * d;
    for (int i = threadIdx.x; i < d; i += kThreads) dst[i] = src[i];
}

struct Half4 {
    _Float16 x, y, z, w;
};

__device__ inline float4 load_h4(const _Float16* p) {
    const Half4 h = *reinterpret_cast<const Half4*>(p);
    return make_float4((float)h.x, (float)h.y, (float)h.z, (float)h.w);
}

struct DsparkAttnState {
    int kvh, wave, lane, ci, cg;
    int64_t first, n_ctx, row;
    float4 q4;
    float scale;
};

__device__ __forceinline__ void dspark_attn_scores(const DsparkAttnArgs& a, const DsparkAttnState& st, int64_t j0,
                                                   int cnt, float* lg) {
    for (int j = st.wave; j < cnt; j += kThreads / kWave) {
        const int64_t idx = j0 + j;
        float4 k4;
        if (idx < st.n_ctx) {
            const int64_t p = st.first + idx;
            const int64_t cell = a.ring ? p % a.ring : p;
            k4 = load_h4(a.K_ctx + cell * st.row + (int64_t)st.kvh * kHd + 4 * st.lane);
        } else {
            k4 = reinterpret_cast<const float4*>(a.k_blk + (idx - st.n_ctx) * st.row + (int64_t)st.kvh * kHd)[st.lane];
        }
        float s = (st.q4.x * k4.x + st.q4.y * k4.y + st.q4.z * k4.z + st.q4.w * k4.w) * st.scale;
        for (int off = kWave / 2; off > 0; off /= 2) s += __shfl_xor(s, off, kWave);
        if (st.lane == 0) lg[j] = s;
    }
}

__device__ __forceinline__ float dspark_attn_v(const DsparkAttnArgs& a, const DsparkAttnState& st, int64_t j0, int cnt,
                                               const float* lg) {
    float acc = 0.0f;
    for (int j = st.cg; j < cnt; j += 2) {
        const int64_t idx = j0 + j;
        float vv;
        if (idx < st.n_ctx) {
            const int64_t p = st.first + idx;
            const int64_t cell = a.ring ? p % a.ring : p;
            vv = (float)a.V_ctx[cell * st.row + (int64_t)st.kvh * kHd + st.ci];
        } else {
            vv = a.v_blk[(idx - st.n_ctx) * st.row + (int64_t)st.kvh * kHd + st.ci];
        }
        acc += lg[j] * vv;
    }
    return acc;
}

// Non-causal block attention: query (h, t) attends to context [first..pos-1] + block [0..nb-1]
__global__ void __launch_bounds__(kThreads) k_dspark_attend(DsparkAttnArgs a) {
    __shared__ float lg[256], part[2 * kHd];
    const int h = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const int64_t first = a.window ? max(a.pos - a.window + 1, (int64_t)0) : 0;
    const int64_t n_ctx = max((int64_t)0, a.pos - first);
    const int64_t total = n_ctx + a.nb;
    const DsparkAttnState st{
        h / (a.nh / a.nkv),
        tid / kWave,
        tid % kWave,
        tid % kHd,
        tid / kHd,
        first,
        n_ctx,
        (int64_t)a.nkv * kHd,
        reinterpret_cast<const float4*>(a.q + ((int64_t)tok * a.nh + h) * kHd)[tid % kWave],
        1.0f / sqrtf((float)kHd),
    };
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (int64_t j0 = 0; j0 < total; j0 += 256) {
        const int cnt = (int)min((int64_t)256, total - j0);
        dspark_attn_scores(a, st, j0, cnt, lg);
        __syncthreads();
        float tm = -INFINITY;
        for (int j = tid; j < cnt; j += kThreads) tm = fmaxf(tm, lg[j]);
        tm = block_max(tm);
        const float nm = fmaxf(m, tm);
        const float corr = m == -INFINITY ? 0.0f : expf(m - nm);
        float sum = 0.0f;
        for (int j = tid; j < cnt; j += kThreads) sum += (lg[j] = expf(lg[j] - nm));
        l = l * corr + block_sum(sum);
        acc = acc * corr + dspark_attn_v(a, st, j0, cnt, lg);
        m = nm;
        __syncthreads();
    }
    part[st.cg * kHd + st.ci] = acc;
    __syncthreads();
    if (st.cg == 0) a.out[((int64_t)tok * a.nh + h) * kHd + st.ci] = (part[st.ci] + part[kHd + st.ci]) / l;
}

__global__ void __launch_bounds__(kThreads) k_dspark_swiglu_inplace(float* gate, const float* up, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    gate[i] = g * sigmoid_f(g) * up[i];
}

__global__ void __launch_bounds__(kThreads) k_dspark_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void __launch_bounds__(kThreads) k_dspark_markov_in(DsparkMarkovInArgs a) {
    const int total = 2 * a.rank + 2 * a.d;
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= total) return;
    if (i < a.rank) {
        a.joint_in[i] = a.state[i];
    } else if (i < 2 * a.rank) {
        const int64_t tok = *a.prev_tok;
        a.joint_in[i] = __uint_as_float((uint32_t)a.w1[tok * a.rank + (i - a.rank)] << 16);
    } else if (i < 2 * a.rank + a.d) {
        a.joint_in[i] = a.h_out[i - 2 * a.rank];
    } else {
        a.joint_in[i] = a.f_rnn[i - 2 * a.rank - a.d];
    }
}

__global__ void __launch_bounds__(kThreads) k_dspark_gru(DsparkGruArgs a) {
    const int i = threadIdx.x;
    if (i >= a.rank) return;
    const float g = sigmoid_f(a.joint[i] + a.bias[i]);
    const float c = tanhf(a.joint[a.rank + i] + a.bias[a.rank + i]);
    const float m = tanhf(a.joint[2 * a.rank + i] + a.bias[2 * a.rank + i]);
    a.state[i] = g * a.state[i] + (1.0f - g) * c;
    a.markov[i] = m;
}

__device__ inline float dspark_logit(const DsparkPickArgs& a, int i) {
    float v = a.base_lg[i] + a.m_lg[i] + (a.bias ? a.bias[i] : 0.0f);
    if (a.softcap > 0.0f) v = a.softcap * tanhf(v / a.softcap);
    return v;
}

__global__ void __launch_bounds__(kThreads) k_dspark_pick_stage1(DsparkPickArgs a) {
    const int b = blockIdx.x, tid = threadIdx.x;
    const int stride = kPickBlocks * kThreads;
    float mx = -INFINITY;
    int bi = 0;
    for (int i = b * kThreads + tid; i < a.vocab; i += stride) {
        const float v = dspark_logit(a, i);
        if (v > mx) mx = v, bi = i;
    }
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    for (int off = kWave / 2; off > 0; off /= 2) {
        const float ov = __shfl_xor(mx, off, kWave);
        const int oi = __shfl_xor(bi, off, kWave);
        if (ov > mx || (ov == mx && oi < bi)) mx = ov, bi = oi;
    }
    if (tid % kWave == 0) sm_v[tid / kWave] = mx, sm_i[tid / kWave] = bi;
    __syncthreads();
    if (tid == 0) {
        float bv = sm_v[0];
        int bidx = sm_i[0];
        for (int w = 1; w < kThreads / kWave; w++)
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bidx)) bv = sm_v[w], bidx = sm_i[w];
        a.blk_max[b] = bv, a.blk_idx[b] = bidx;
    }
    __syncthreads();
    const float bmx = a.blk_max[b];
    float sum = 0.0f;
    for (int i = b * kThreads + tid; i < a.vocab; i += stride) sum += expf(dspark_logit(a, i) - bmx);
    sum = block_sum(sum);
    if (tid == 0) a.blk_sum[b] = sum;
}

__global__ void __launch_bounds__(kThreads) k_dspark_pick_stage2(DsparkPickArgs a) {
    const int tid = threadIdx.x;
    float mx = a.blk_max[tid];
    int bi = a.blk_idx[tid];
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    for (int off = kWave / 2; off > 0; off /= 2) {
        const float ov = __shfl_xor(mx, off, kWave);
        const int oi = __shfl_xor(bi, off, kWave);
        if (ov > mx || (ov == mx && oi < bi)) mx = ov, bi = oi;
    }
    if (tid % kWave == 0) sm_v[tid / kWave] = mx, sm_i[tid / kWave] = bi;
    __syncthreads();
    __shared__ float gmx;
    __shared__ int gidx;
    if (tid == 0) {
        float bv = sm_v[0];
        int bidx = sm_i[0];
        for (int w = 1; w < kThreads / kWave; w++)
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bidx)) bv = sm_v[w], bidx = sm_i[w];
        gmx = bv, gidx = bidx;
    }
    __syncthreads();
    const float sum = block_sum(a.blk_sum[tid] * expf(a.blk_max[tid] - gmx));
    if (tid == 0) *a.out_tok = gidx, *a.out_prob = sum > 0.0f ? 1.0f / sum : 0.0f;
}

int blocks(int64_t n) { return (int)((n + kThreads - 1) / kThreads); }

}  // namespace

void dspark_ctx_mix(const DsparkCtxMixArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_dspark_ctx_mix, dim3(a.n), dim3(kThreads), 0, st, a);
}
void dspark_head_norm_rope(const DsparkRopeKvArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_dspark_head_norm_rope, dim3(a.nh, a.n), dim3(64), 0, st, a);
}
void dspark_kv_write_f16(const DsparkKvWriteArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_dspark_kv_write_f16, dim3(a.n), dim3(kThreads), 0, st, a.src, a.cache, a.width, a.pos0,
                       a.ring);
}
void dspark_build_inputs(const DsparkInputArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_dspark_build_inputs, dim3(a.nb), dim3(kThreads), 0, st, a.anchor_emb, a.tok_norm, a.mask_embd,
                       a.out, a.d, a.eps);
}
void dspark_attend(const DsparkAttnArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_dspark_attend, dim3(a.nh, a.nb), dim3(kThreads), 0, st, a);
}
void dspark_swiglu_inplace(float* gate, const float* up, int64_t n, hipStream_t st) {
    hipLaunchKernelGGL(k_dspark_swiglu_inplace, dim3(blocks(n)), dim3(kThreads), 0, st, gate, up, n);
}
void dspark_add_inplace(float* x, const float* y, int64_t n, hipStream_t st) {
    hipLaunchKernelGGL(k_dspark_add, dim3(blocks(n)), dim3(kThreads), 0, st, x, y, n);
}
void dspark_markov_in(const DsparkMarkovInArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_dspark_markov_in, dim3(blocks(2 * a.rank + 2 * a.d)), dim3(kThreads), 0, st, a);
}
void dspark_gru_update(const DsparkGruArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_dspark_gru, dim3(1), dim3(kThreads), 0, st, a);
}
void dspark_pick_token(const DsparkPickArgs& a, hipStream_t st) {
    hipLaunchKernelGGL(k_dspark_pick_stage1, dim3(kPickBlocks), dim3(kThreads), 0, st, a);
    hipLaunchKernelGGL(k_dspark_pick_stage2, dim3(1), dim3(kThreads), 0, st, a);
}

}  // namespace tona::gpu::inkling
