// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compiled-once TU for batched prefill elementwise, conv, DeltaNet, GQA, MoE, and MTP kernels (prefill_ops.h).
#include <cmath>

#include "backends/cuda/kernels/deltanet.h"
#include "backends/cuda/kernels/dequant_elem.h"
#include "backends/cuda/kernels/kv_int8_dev.h"
#include "backends/cuda/kernels/moe_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"

namespace tona::cuda::kern {

namespace {

__global__ void k_embed_batch(EmbedBatchArgs a) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= a.n || i >= a.d) return;
    const uint8_t* row = a.table + static_cast<int64_t>(a.toks[t]) * a.row_bytes;
    a.out[static_cast<int64_t>(t) * a.d + i] = dequant_elem(a.type, row, i);
}

// Fused RMSNorm -> F16 (plus optional F32 output when y_f32 != nullptr). Grid: (n), blockDim = 256.
__global__ void k_rmsnorm_to_f16(const float* __restrict__ x, const float* __restrict__ w, __half* __restrict__ y_f16,
                                 float* __restrict__ y_f32, int d, float eps) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xb = x + static_cast<int64_t>(b) * d;
    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) ss += xb[i] * xb[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid / 32] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += wsum[k];
        wsum[0] = rsqrtf(tot / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float inv = wsum[0];
    __half* dst16 = y_f16 + static_cast<int64_t>(b) * d;
    float* dst32 = y_f32 ? (y_f32 + static_cast<int64_t>(b) * d) : nullptr;
    for (int i = tid; i < d; i += blockDim.x) {
        const float v = xb[i] * inv * (w ? w[i] : 1.0f);
        dst16[i] = __float2half_rn(v);
        if (dst32) dst32[i] = v;
    }
}

__global__ void k_f32_to_f16(const float* __restrict__ x, __half* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}

__global__ void k_silu_mul_to_f16(const float* __restrict__ g, const float* __restrict__ u, __half* __restrict__ out,
                                  int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(op_silu(g[i]) * u[i]);
}

// Parallel causal depthwise conv1d + SiLU across (ch, t). Grid: (ceil(ch/256), ceil(nb/16)), blockDim = 256.
__global__ void k_dn_conv_silu_batch(ConvSiluArgs a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.ch) return;
    const int km1 = a.k_size - 1;
    const int t0 = blockIdx.y * 16;
    const int t1 = min(a.nb, t0 + 16);
    float wc[8];
    for (int k = 0; k < a.k_size; ++k) wc[k] = a.cw[static_cast<int64_t>(c) * a.k_size + k];
    float win[7];
    for (int k = 0; k < km1; ++k) {
        const int src_t = t0 - km1 + k;
        win[k] = (src_t < 0) ? a.conv_state[static_cast<int64_t>(km1 + src_t) * a.ch + c]
                             : a.qkv[static_cast<int64_t>(src_t) * a.ch + c];
    }
    for (int t = t0; t < t1; ++t) {
        const float cur = a.qkv[static_cast<int64_t>(t) * a.ch + c];
        float acc = 0.0f;
        for (int k = 0; k < km1; ++k) acc += wc[k] * win[k];
        acc += wc[km1] * cur;
        a.conv_out[static_cast<int64_t>(t) * a.ch + c] = op_silu(acc);
        for (int k = 0; k + 1 < km1; ++k) win[k] = win[k + 1];
        if (km1 > 0) win[km1 - 1] = cur;
    }
}

// Update conv_state [k_size - 1, ch] after k_dn_conv_silu_batch. Grid: ceil(ch/256), blockDim = 256.
__global__ void k_dn_conv_save_state(ConvSiluArgs a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.ch) return;
    const int km1 = a.k_size - 1;
    float s[7];
    for (int k = 0; k < km1; ++k) {
        const int src_t = a.nb - km1 + k;
        s[k] = (src_t < 0) ? a.conv_state[static_cast<int64_t>(km1 + src_t) * a.ch + c]
                           : a.qkv[static_cast<int64_t>(src_t) * a.ch + c];
    }
    for (int k = 0; k < km1; ++k) a.conv_state[static_cast<int64_t>(k) * a.ch + c] = s[k];
}

// 256-block BT=8 batched-smem DeltaNet prefill (S = 128): grid = (v_heads, 8 row_tiles), blockDim = 128.
// Each block owns 16 rows (4 float4/thread -> 2x occupancy vs 8 rows) and stages 8 tokens per barrier (8x fewer syncs).
__global__ void k_deltanet_prefill_128_fast(DeltaNetArgs a) {
    constexpr int S = 128;
    constexpr int kRowsPerBlk = 16;
    constexpr int BT = 8;
    const int vh = blockIdx.x;
    const int tile = blockIdx.y;
    if (vh >= a.v_heads) return;
    const int kh = vh % a.k_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = tile * kRowsPerBlk + warp * 4;
    const float qscale = rsqrtf(static_cast<float>(S));

    float4* st_head = reinterpret_cast<float4*>(a.state + static_cast<int64_t>(vh) * S * S);
    float4 rows[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) rows[r] = st_head[(row0 + r) * 32 + lane];

    __shared__ float s_q[BT][S];
    __shared__ float s_k[BT][S];
    __shared__ float s_v[BT][kRowsPerBlk];
    __shared__ float s_al[BT];
    __shared__ float s_bt[BT];

    for (int t0 = 0; t0 < a.nb; t0 += BT) {
        const int cnt = min(BT, a.nb - t0);
        for (int b = 0; b < cnt; ++b) {
            const int t = t0 + b;
            s_q[b][threadIdx.x] = a.q[(static_cast<int64_t>(t) * a.k_heads + kh) * S + threadIdx.x];
            s_k[b][threadIdx.x] = a.k[(static_cast<int64_t>(t) * a.k_heads + kh) * S + threadIdx.x];
        }
        if (threadIdx.x < cnt * kRowsPerBlk) {
            const int b = threadIdx.x / kRowsPerBlk;
            const int ri = threadIdx.x % kRowsPerBlk;
            s_v[b][ri] = a.v[(static_cast<int64_t>(t0 + b) * a.v_heads + vh) * S + tile * kRowsPerBlk + ri];
        }
        if (threadIdx.x < cnt) {
            const int t = t0 + threadIdx.x;
            s_al[threadIdx.x] = expf(dn_softplus(a.alpha[t * a.v_heads + vh] + a.dt_bias[vh]) * a.a_log[vh]);
            s_bt[threadIdx.x] = dn_sigmoid(a.beta[t * a.v_heads + vh]);
        }
        __syncthreads();
        for (int b = 0; b < cnt; ++b) {
            const float al = s_al[b];
            const float bt = s_bt[b];
            const float4 kv = reinterpret_cast<const float4*>(s_k[b])[lane];
            const float4 qv = reinterpret_cast<const float4*>(s_q[b])[lane];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                rows[r].x *= al;
                rows[r].y *= al;
                rows[r].z *= al;
                rows[r].w *= al;
                float sk = rows[r].x * kv.x + rows[r].y * kv.y + rows[r].z * kv.z + rows[r].w * kv.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sk += __shfl_xor_sync(0xFFFFFFFFu, sk, off);
                const float dlt = (s_v[b][warp * 4 + r] - sk) * bt;
                rows[r].x = fmaf(kv.x, dlt, rows[r].x);
                rows[r].y = fmaf(kv.y, dlt, rows[r].y);
                rows[r].z = fmaf(kv.z, dlt, rows[r].z);
                rows[r].w = fmaf(kv.w, dlt, rows[r].w);
                float ov = rows[r].x * qv.x + rows[r].y * qv.y + rows[r].z * qv.z + rows[r].w * qv.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) ov += __shfl_xor_sync(0xFFFFFFFFu, ov, off);
                if (lane == 0) a.out[(static_cast<int64_t>(t0 + b) * a.v_heads + vh) * S + row0 + r] = ov * qscale;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) st_head[(row0 + r) * 32 + lane] = rows[r];
}

// Per-head RMSNorm + SiLU/Sigmoid gate after DeltaNet prefill. Grid: (v_heads, T), blockDim = 128.
__global__ void k_dn_norm_gate_batch(DnNormGateArgs a) {
    const int vh = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    float* ob = a.out + (static_cast<int64_t>(t) * a.v_heads + vh) * a.head_dim;
    const float* zb = a.z + (static_cast<int64_t>(t) * a.v_heads + vh) * a.head_dim;
    float ss = 0.0f;
    for (int i = tid; i < a.head_dim; i += blockDim.x) ss += ob[i] * ob[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[4];
    if ((tid & 31) == 0) wsum[tid / 32] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < blockDim.x / 32; ++k) tot += wsum[k];
        wsum[0] = rsqrtf(tot / static_cast<float>(a.head_dim) + a.eps);
    }
    __syncthreads();
    const float inv = wsum[0];
    for (int i = tid; i < a.head_dim; i += blockDim.x) {
        const float g = a.use_sigmoid ? dn_sigmoid(zb[i]) : dn_silu(zb[i]);
        ob[i] = ob[i] * inv * (a.nw ? a.nw[i] : 1.0f) * g;
    }
}

// Tiled causal GQA FlashAttention (HD = 256): grid = (T, n_kv), blockDim = group * 32.
// All `group` Q heads share each F16 K/V tile staged in shared memory (no O(T^2) matrix materialized).
template <int TileC>
__global__ void k_gqa_prefill_256(AttnPrefillArgs a) {
    constexpr int HD = 256;
    const int t = blockIdx.x;
    const int kvh = blockIdx.y;
    const int group = a.n_head / a.n_kv;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int qh = kvh * group + warp;
    const float qscale = rsqrtf(static_cast<float>(HD));

    float qr[8];
    float acc[8];
    const float* qptr = a.q + (static_cast<int64_t>(t) * a.n_head + qh) * HD + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qr[i] = qptr[i] * qscale;
        acc[i] = 0.0f;
    }

    const int ctx_len = a.pos0 + t + 1;
    const KvRef kv = kv_ref_of(a, a.n_kv, HD);
    __shared__ __half s_k[TileC][HD];
    __shared__ __half s_v[TileC][HD];
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int base = 0; base < ctx_len; base += TileC) {
        const int cnt = min(TileC, ctx_len - base);
        for (int idx = threadIdx.x; idx < cnt * (HD / 8); idx += blockDim.x) {
            const int r = idx / (HD / 8);
            const int v = idx % (HD / 8);
            *reinterpret_cast<uint4*>(&s_k[r][v * 8]) = kv.load8(false, base + r, kvh, v * 8);
            *reinterpret_cast<uint4*>(&s_v[r][v * 8]) = kv.load8(true, base + r, kvh, v * 8);
        }
        __syncthreads();
        for (int r = 0; r < cnt; ++r) {
            const __half2* kh = reinterpret_cast<const __half2*>(&s_k[r][lane * 8]);
            float dot = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 kf = __half22float2(kh[p]);
                dot = fmaf(qr[2 * p], kf.x, fmaf(qr[2 * p + 1], kf.y, dot));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            const float new_m = fmaxf(m_max, dot);
            const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_m);
            const float p_w = expf(dot - new_m);
            l_sum = l_sum * alpha + p_w;
            m_max = new_m;
            const __half2* vh = reinterpret_cast<const __half2*>(&s_v[r][lane * 8]);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 vf = __half22float2(vh[p]);
                acc[2 * p] = fmaf(p_w, vf.x, acc[2 * p] * alpha);
                acc[2 * p + 1] = fmaf(p_w, vf.y, acc[2 * p + 1] * alpha);
            }
        }
        __syncthreads();
    }
    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = a.out + (static_cast<int64_t>(t) * a.n_head + qh) * HD + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) op[i] = acc[i] * inv;
}

// Gather F16 input rows for an expert's assigned tokens. Grid: (ceil(d/256), n_tok), blockDim = 256.
__global__ void k_moe_gather_f16(const __half* __restrict__ src, const int32_t* __restrict__ tok_idx,
                                 __half* __restrict__ dst, int d, int n_tok) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= n_tok || i >= d) return;
    dst[static_cast<int64_t>(r) * d + i] = src[static_cast<int64_t>(tok_idx[r]) * d + i];
}

// Scatter-add weighted expert down outputs into int64 fixed-point accumulator (100% order/placement-invariant).
__global__ void k_moe_scatter_add(MoeScatterArgs a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= a.n_tok || i >= a.d) return;
    const float prod = __fmul_rn(a.tok_w[r], a.exp_out[static_cast<int64_t>(r) * a.d + i]);
    a.acc[static_cast<int64_t>(a.tok_idx[r]) * a.d + i] += det_to_fix(prod);
}

// Race-free bit-exact atomic scatter-add into int64 fixed-point accumulator for concurrent multi-stream MoE prefill.
__global__ void k_moe_scatter_add_atomic(MoeScatterArgs a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= a.n_tok || i >= a.d) return;
    const float prod = __fmul_rn(a.tok_w[r], a.exp_out[static_cast<int64_t>(r) * a.d + i]);
    const int64_t fix = det_to_fix(prod);
    atomicAdd(reinterpret_cast<unsigned long long*>(&a.acc[static_cast<int64_t>(a.tok_idx[r]) * a.d + i]),
              static_cast<unsigned long long>(fix));
}

// Add gated shared expert output + fixed-point routed MoE accumulator into residual H[T, d]. Grid: (T), blockDim = 256.
__global__ void k_moe_prefill_finish(MoePrefillFinishArgs a) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xnb = a.xn_f32 + static_cast<int64_t>(t) * a.d;
    float dot = 0.0f;
    for (int i = tid; i < a.d; i += blockDim.x) dot = fmaf(a.sh_gate_inp[i], xnb[i], dot);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid / 32] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += wsum[k];
        wsum[0] = op_sigmoid(tot);
    }
    __syncthreads();
    const float sg = wsum[0];
    const int64_t base = static_cast<int64_t>(t) * a.d;
    for (int i = tid; i < a.d; i += blockDim.x) {
        a.r[base + i] += det_from_fix(a.moe_acc[base + i]) + sg * a.sh_down[base + i];
    }
}

__device__ __forceinline__ float pf_rmsnorm_inv(const float* x, int d, float eps) {
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) ss += x[i] * x[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[8];
    if ((tid & 31) == 0) wsum[tid / 32] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += wsum[k];
        wsum[0] = rsqrtf(tot / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float inv = wsum[0];
    __syncthreads();
    return inv;
}

// Batched MTP input prep: [enorm(embed(tok_t)) | hnorm(h_{t-1})] -> out_f16[t, 2*d]. Grid: (2, nt), blockDim = 256.
__global__ void k_mtp_in_batch(MtpInBatchArgs a) {
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= a.nt) return;
    __half* dst = a.out_f16 + static_cast<int64_t>(t) * 2 * a.d + (blockIdx.x == 0 ? 0 : a.d);
    if (blockIdx.x == 0) {
        float* buf = a.tmp_f32 + static_cast<int64_t>(t) * a.d;
        const uint8_t* row = a.emb_table + static_cast<int64_t>(a.toks[t]) * a.emb_row_bytes;
        for (int i = tid; i < a.d; i += blockDim.x) buf[i] = dequant_elem(a.emb_type, row, i);
        __syncthreads();
        const float inv = pf_rmsnorm_inv(buf, a.d, a.eps);
        for (int i = tid; i < a.d; i += blockDim.x) {
            dst[i] = __float2half_rn(buf[i] * inv * (a.enorm ? a.enorm[i] : 1.0f));
        }
        return;
    }
    const float* hb = (t == 0) ? a.h0 : (a.d_H + static_cast<int64_t>(t - 1) * a.d);
    if (!hb) {
        for (int i = tid; i < a.d; i += blockDim.x) dst[i] = __float2half_rn(0.0f);
        return;
    }
    const float inv = pf_rmsnorm_inv(hb, a.d, a.eps);
    for (int i = tid; i < a.d; i += blockDim.x) {
        dst[i] = __float2half_rn(hb[i] * inv * (a.hnorm ? a.hnorm[i] : 1.0f));
    }
}

}  // namespace

void launch_embed_batch(const EmbedBatchArgs& a, cudaStream_t st) {
    k_embed_batch<<<dim3((a.d + 255) / 256, a.n), 256, 0, st>>>(a);
}

void launch_rmsnorm_to_f16(const RmsNormF16Args& a, int n_tok, cudaStream_t st) {
    k_rmsnorm_to_f16<<<n_tok, 256, 0, st>>>(a.x, a.w, a.y_f16, a.y_f32, a.d, a.eps);
}

void launch_f32_to_f16(const float* x, __half* y, int n, cudaStream_t st) {
    k_f32_to_f16<<<(n + 255) / 256, 256, 0, st>>>(x, y, n);
}

void launch_silu_mul_to_f16(const float* g, const float* u, __half* out, int n, cudaStream_t st) {
    k_silu_mul_to_f16<<<(n + 255) / 256, 256, 0, st>>>(g, u, out, n);
}

void launch_dn_conv_silu_batch(const ConvSiluArgs& a, cudaStream_t st) {
    k_dn_conv_silu_batch<<<dim3((a.ch + 255) / 256, (a.nb + 15) / 16), 256, 0, st>>>(a);
}

void launch_dn_conv_save_state(const ConvSiluArgs& a, cudaStream_t st) {
    k_dn_conv_save_state<<<(a.ch + 255) / 256, 256, 0, st>>>(a);
}

void launch_deltanet_prefill_128_fast(const DeltaNetArgs& a, cudaStream_t st) {
    k_deltanet_prefill_128_fast<<<dim3(a.v_heads, 8), 128, 0, st>>>(a);
}

void launch_dn_norm_gate_batch(const DnNormGateArgs& a, int n_tok, cudaStream_t st) {
    k_dn_norm_gate_batch<<<dim3(a.v_heads, n_tok), 128, 0, st>>>(a);
}

void launch_gqa_prefill_256(const AttnPrefillArgs& a, cudaStream_t st) {
    k_gqa_prefill_256<16><<<dim3(a.n_tok, a.n_kv), (a.n_head / a.n_kv) * 32, 0, st>>>(a);
}

void launch_moe_gather_f16(const __half* src, const int32_t* tok_idx, __half* dst, int d, int n_tok, cudaStream_t st) {
    k_moe_gather_f16<<<dim3((d + 255) / 256, n_tok), 256, 0, st>>>(src, tok_idx, dst, d, n_tok);
}

void launch_moe_scatter_add(const MoeScatterArgs& a, cudaStream_t st) {
    k_moe_scatter_add<<<dim3((a.d + 255) / 256, a.n_tok), 256, 0, st>>>(a);
}

void launch_moe_scatter_add_atomic(const MoeScatterArgs& a, cudaStream_t st) {
    k_moe_scatter_add_atomic<<<dim3((a.d + 255) / 256, a.n_tok), 256, 0, st>>>(a);
}

void launch_moe_prefill_finish(const MoePrefillFinishArgs& a, int n_tok, cudaStream_t st) {
    k_moe_prefill_finish<<<n_tok, 256, 0, st>>>(a);
}

void launch_mtp_in_batch(const MtpInBatchArgs& a, cudaStream_t st) { k_mtp_in_batch<<<dim3(2, a.nt), 256, 0, st>>>(a); }

}  // namespace tona::cuda::kern
