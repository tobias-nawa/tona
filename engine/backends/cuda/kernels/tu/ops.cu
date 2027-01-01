// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compiled-once TU for shared elementwise, norm, conv1d, RoPE, KV-store, and routing kernels (ops.h).
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/prefill/prefill_tap.h"

namespace tona::cuda::kern {

namespace {

__global__ void k_embed(const uint8_t* __restrict__ table, uint32_t type, int64_t row_bytes, int d,
                        const StepParams* __restrict__ step, float* __restrict__ out) {
    const int b = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= step->nb || i >= d) return;
    const int32_t tok = step->tokens[b];
    const uint8_t* row = table + static_cast<int64_t>(tok) * row_bytes;
    out[static_cast<int64_t>(b) * d + i] = dequant_elem(type, row, i);
}

// General RMSNorm for any vector length d >= 1 (1 block of 256 threads per token).
__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int d,
                          float eps) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xb = x + static_cast<int64_t>(b) * d;
    float* yb = y + static_cast<int64_t>(b) * d;
    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        const float v = xb[i];
        ss += v * v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid / 32] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < blockDim.x / 32; ++k) tot += wsum[k];
        wsum[0] = rsqrtf(tot / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float inv = wsum[0];
    for (int i = tid; i < d; i += blockDim.x) yb[i] = xb[i] * inv * (w ? w[i] : 1.0f);
}

__global__ void k_add_residual(float* __restrict__ r, const float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] += y[i];
}

__global__ void k_dn_conv_silu(ConvSiluArgs a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.ch) return;
    const int km1 = a.k_size - 1;
    float s[7];
    for (int k = 0; k < km1; ++k) s[k] = a.conv_state[static_cast<int64_t>(k) * a.ch + c];
    const float* wc = a.cw + static_cast<int64_t>(c) * a.k_size;
    for (int b = 0; b < a.nb; ++b) {
        const float cur = a.qkv[static_cast<int64_t>(b) * a.ch + c];
        float acc = 0.0f;
        for (int k = 0; k < km1; ++k) acc += wc[k] * s[k];
        acc += wc[km1] * cur;
        a.conv_out[static_cast<int64_t>(b) * a.ch + c] = op_silu(acc);
        for (int k = 0; k + 1 < km1; ++k) s[k] = s[k + 1];
        if (km1 > 0) s[km1 - 1] = cur;
    }
    for (int k = 0; k < km1; ++k) a.conv_state[static_cast<int64_t>(k) * a.ch + c] = s[k];
}

__global__ void k_dn_split_l2norm(DnL2Args a) {
    const int b = blockIdx.y;
    const int ch = 2 * a.k_dim + a.v_dim;
    const float* src = a.conv_out + static_cast<int64_t>(b) * ch;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    if (blk < 2 * a.k_heads) {
        const bool is_k = blk >= a.k_heads;
        const int kh = is_k ? (blk - a.k_heads) : blk;
        const float* in = src + (is_k ? a.k_dim : 0) + static_cast<int64_t>(kh) * a.head_dim;
        float* out = (is_k ? a.k_out : a.q_out) + (static_cast<int64_t>(b) * a.k_heads + kh) * a.head_dim;
        float ss = 0.0f;
        for (int i = tid; i < a.head_dim; i += blockDim.x) ss += in[i] * in[i];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        __shared__ float wsum[4];
        if ((tid & 31) == 0) wsum[tid / 32] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int k = 0; k < blockDim.x / 32; ++k) tot += wsum[k];
            const float r = rsqrtf(tot / static_cast<float>(a.head_dim) + a.eps / static_cast<float>(a.head_dim));
            wsum[0] = r * rsqrtf(static_cast<float>(a.head_dim));
        }
        __syncthreads();
        for (int i = tid; i < a.head_dim; i += blockDim.x) out[i] = in[i] * wsum[0];
        return;
    }
    const int v_blk = blk - 2 * a.k_heads;
    const int idx = v_blk * blockDim.x + tid;
    if (idx < a.v_dim) a.v_out[static_cast<int64_t>(b) * a.v_dim + idx] = src[2 * a.k_dim + idx];
}

__device__ __forceinline__ void apply_head_norm_rope(const AttnPrepArgs& a, const float* in, const float* w, float* s_x,
                                                     int pos, const int32_t* axes) {
    const int tid = threadIdx.x;
    const int hd = a.head_dim;
    float ss = 0.0f;
    for (int i = tid; i < hd; i += blockDim.x) ss += in[i] * in[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid / 32] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < blockDim.x / 32; ++k) tot += wsum[k];
        wsum[0] = rsqrtf(tot / static_cast<float>(hd) + a.eps);
    }
    __syncthreads();
    const float inv = wsum[0];
    for (int i = tid; i < hd; i += blockDim.x) s_x[i] = in[i] * inv * (w ? w[i] : 1.0f);
    __syncthreads();
    const int half = a.rope_dims / 2;
    for (int i = tid; i < half; i += blockDim.x) {
        const double ang = static_cast<double>(mrope_pair_pos(i, axes, pos)) * a.inv_freq[i];
        const double c = cos(ang) * static_cast<double>(a.mscale);
        const double s = sin(ang) * static_cast<double>(a.mscale);
        const double x0 = static_cast<double>(s_x[i]);
        const double x1 = static_cast<double>(s_x[i + half]);
        s_x[i] = static_cast<float>(x0 * c - x1 * s);
        s_x[i + half] = static_cast<float>(x0 * s + x1 * c);
    }
    __syncthreads();
}

// De-interleave [q_h, gate_h], RMSNorm + partial NeoX/YaRN RoPE on Q. Grid: (n_head, nb), blockDim = 256.
__global__ void k_attn_prep_q(AttnPrepArgs a) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int hd = a.head_dim;
    const float* qsrc = a.qfull + (static_cast<int64_t>(b) * a.n_head + h) * (2 * hd);
    float* gdst = a.gate_out + (static_cast<int64_t>(b) * a.n_head + h) * hd;
    for (int i = tid; i < hd; i += blockDim.x) gdst[i] = qsrc[hd + i];
    __shared__ float s_x[256];
    apply_head_norm_rope(a, qsrc, a.q_norm, s_x, a.step->pos + b + a.step->rope_delta,
                         a.axes ? a.axes + 3 * b : nullptr);
    float* qdst = a.q_out + (static_cast<int64_t>(b) * a.n_head + h) * hd;
    for (int i = tid; i < hd; i += blockDim.x) qdst[i] = s_x[i];
}

// RMSNorm + partial NeoX/YaRN RoPE on K, then store K and V as F16 into KV cache at (step->pos + b).
// Grid: (n_kv, nb), blockDim = 256.
__global__ void k_attn_prep_kv(AttnPrepArgs a) {
    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int hd = a.head_dim;
    const int pos = a.step->pos + b;
    const float* ksrc = a.k_in + (static_cast<int64_t>(b) * a.n_kv + kvh) * hd;
    const float* vsrc = a.v_in + (static_cast<int64_t>(b) * a.n_kv + kvh) * hd;
    __shared__ float s_x[256];
    apply_head_norm_rope(a, ksrc, a.k_norm, s_x, pos + a.step->rope_delta, a.axes ? a.axes + 3 * b : nullptr);
    if (a.kv_row8 > 0) {  // int8 row: one thread per group of 32 values
        if (tid < hd / tona::kv8::kGroup) {
            const KvRowOut out{reinterpret_cast<uint8_t*>(a.kv_k), reinterpret_cast<uint8_t*>(a.kv_k_cold), a.kv_hot,
                               a.kv_row8};
            kv8_store_head(out.row(pos), s_x, vsrc, {a.n_kv, hd, kvh}, tid);
        }
        return;
    }
    const int64_t cell_elems = static_cast<int64_t>(a.n_kv) * hd;
    __half* kdst = kv_cell_ptr(a.kv_k, a.kv_k_cold, a.kv_hot, pos, cell_elems) + kvh * hd;
    __half* vdst = kv_cell_ptr(a.kv_v, a.kv_v_cold, a.kv_hot, pos, cell_elems) + kvh * hd;
    for (int i = tid; i < hd; i += blockDim.x) {
        kdst[i] = __float2half(s_x[i]);
        vdst[i] = __float2half(vsrc[i]);
    }
}

__global__ void k_attn_gate(float* __restrict__ o, const float* __restrict__ gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] *= op_sigmoid(gate[i]);
}

__global__ void k_silu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ o, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = op_silu(g[i]) * u[i];
}

__device__ __forceinline__ void warp_argmax(float& v, int& idx) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ int router_valid_id(int idx, int n_expert) {
    return (idx >= 0 && idx < n_expert) ? idx : -1;
}

__device__ __forceinline__ void router_erase_picked(float* vals, int bi, int n_expert, int lane) {
    if (bi >= 0 && bi < n_expert && (bi & 31) == lane) vals[bi >> 5] = -INFINITY;
}

__device__ __forceinline__ double router_top_exp(int lane, int n_used, double my_top, double mx) {
    return (lane < n_used && my_top > -INFINITY) ? exp(my_top - mx) : 0.0;
}

__device__ __forceinline__ float router_norm_weight(double ex, double wsum) {
    return (wsum > 0.0) ? static_cast<float>(ex / wsum) : 0.0f;
}

__device__ __forceinline__ int warp_pick_max(const float* vals, int n_local, int lane, float& bv) {
    bv = -INFINITY;
    int bi = 1 << 30;
    for (int j = 0; j < n_local; ++j) {
        const float pv = vals[j];
        if (pv == -INFINITY) continue;
        const int e = lane + j * 32;
        if (pv > bv || (pv == bv && e < bi)) {
            bv = pv;
            bi = e;
        }
    }
    warp_argmax(bv, bi);
    return bi;
}

// 1-warp (32-thread) register-resident NaN clean, exact top-k on raw logits (tie-break smaller index), and parallel
// double softmax over only the k winners. Zero shared memory, zero __syncthreads(); works for n_expert <= 512.
__global__ void k_router_topk(RouterArgs a) {
    if (threadIdx.x >= 32) return;
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const float* row = a.logits + static_cast<int64_t>(b) * a.n_expert;
    float vals[16];
    int n_local = 0;
    int has_nan = 0;
    for (int e = lane; e < a.n_expert; e += 32) {
        float v = row[e];
        if (!isfinite(v)) {
            v = 0.0f;
            has_nan = 1;
        }
        vals[n_local++] = v;
    }
    if (__any_sync(0xFFFFFFFFu, has_nan) && lane == 0 && a.nan_rows) atomicAdd(a.nan_rows, 1);

    int* out_id = a.exp_ids + static_cast<int64_t>(b) * a.n_used;
    float* out_w = a.exp_w + static_cast<int64_t>(b) * a.n_used;
    double my_top = -INFINITY;
    double mx = -INFINITY;
    for (int k = 0; k < a.n_used; ++k) {
        float bv = -INFINITY;
        const int bi = warp_pick_max(vals, n_local, lane, bv);
        router_erase_picked(vals, bi, a.n_expert, lane);
        if (lane == k) {
            out_id[k] = router_valid_id(bi, a.n_expert);
            my_top = static_cast<double>(bv);
        }
        if (k == 0) mx = static_cast<double>(bv);
    }
    const double ex = router_top_exp(lane, a.n_used, my_top, mx);
    double wsum = ex;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
    if (lane < a.n_used) out_w[lane] = router_norm_weight(ex, wsum);
}

}  // namespace

void launch_embed(const EmbedArgs& a, cudaStream_t st) {
    k_embed<<<dim3((a.d + 255) / 256, a.nb), 256, 0, st>>>(a.table, a.type, a.row_bytes, a.d, a.step, a.out);
}

void launch_rmsnorm(const RmsNormArgs& a, int nb, cudaStream_t st) {
    k_rmsnorm<<<nb, 256, 0, st>>>(a.x, a.w, a.y, a.d, a.eps);
}

void launch_add_residual(float* r, const float* y, int n, cudaStream_t st) {
    k_add_residual<<<(n + 255) / 256, 256, 0, st>>>(r, y, n);
}

void launch_dn_conv_silu(const ConvSiluArgs& a, cudaStream_t st) {
    k_dn_conv_silu<<<(a.ch + 255) / 256, 256, 0, st>>>(a);
}

void launch_dn_split_l2norm(const DnL2Args& a, int nb, cudaStream_t st) {
    const int split_blks = 2 * a.k_heads + (a.v_dim + 127) / 128;
    k_dn_split_l2norm<<<dim3(split_blks, nb), 128, 0, st>>>(a);
}

void launch_attn_prep_q(const AttnPrepArgs& a, int nb, cudaStream_t st) {
    k_attn_prep_q<<<dim3(a.n_head, nb), 256, 0, st>>>(a);
}

void launch_attn_prep_kv(const AttnPrepArgs& a, int nb, cudaStream_t st) {
    k_attn_prep_kv<<<dim3(a.n_kv, nb), 256, 0, st>>>(a);
}

void launch_attn_gate(float* o, const float* gate, int n, cudaStream_t st) {
    k_attn_gate<<<(n + 255) / 256, 256, 0, st>>>(o, gate, n);
}

void launch_silu_mul(const float* g, const float* u, float* o, int n, cudaStream_t st) {
    k_silu_mul<<<(n + 255) / 256, 256, 0, st>>>(g, u, o, n);
}

void launch_router_topk(const RouterArgs& a, int nb, cudaStream_t st) { k_router_topk<<<nb, 32, 0, st>>>(a); }

}  // namespace tona::cuda::kern

namespace tona::cuda {
namespace {
__global__ void k_tap_scale(float* __restrict__ x, float f, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= f;
}
}  // namespace

void tap_fault_queries(float* q, int n, cudaStream_t st) {
    const float f = backend::tap_attn_fault_scale();
    if (f == 1.0f || n <= 0) return;
    k_tap_scale<<<(n + 255) / 256, 256, 0, st>>>(q, f, n);
}
}  // namespace tona::cuda
