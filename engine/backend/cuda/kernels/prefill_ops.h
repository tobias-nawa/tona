// Batched prefill CUDA kernels: full-bandwidth quantized->FP16 dequant, fused RMSNorm->FP16,
// 128-block register-resident DeltaNet prefill, tiled causal GQA FlashAttention, and MoE gather/scatter.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backend/cuda/kernels/deltanet.h"
#include "backend/cuda/kernels/dequant_elem.h"
#include "backend/cuda/kernels/dequant_q8.h"
#include "backend/cuda/kernels/moe_ops.h"
#include "backend/cuda/kernels/ops.h"

namespace tona::cuda::kern {

// Dequantize a quantized weight matrix [out_rows, k] to FP16 [out_rows, k] via warp-coalesced shared memory
// (128 threads = 4 warps, 8 KiB smem -> 128-byte coalesced uint4 global stores; 7.1-9.7x faster than strided half2
// stores with 0 bit diffs).
template <uint32_t T>
__global__ void k_dequant_q8_to_f16(const uint8_t* __restrict__ w, __half* __restrict__ out, int64_t row_bytes,
                                    int out_rows, int k) {
    __shared__ uint4 smem[4][128];
    const int subs = k / 32;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warp_base = (static_cast<int64_t>(blockIdx.x) * 4 + warp) * 32;
    const int64_t total = static_cast<int64_t>(out_rows) * subs;
    const int64_t idx = warp_base + lane;
    if (idx < total) {
        const int row = static_cast<int>(idx / subs);
        const int sub = static_cast<int>(idx % subs);
        Dec32 dec{};
        decode_sub_q8<T>(w + static_cast<int64_t>(row) * row_bytes, sub, dec);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float sc = (g < 2) ? dec.s_lo : dec.s_hi;
            const float bi = is_u8_weight<T>() ? ((g < 2) ? dec.b_lo : dec.b_hi) : 0.0f;
            const uint32_t u0 = static_cast<uint32_t>(dec.w[2 * g]);
            const uint32_t u1 = static_cast<uint32_t>(dec.w[2 * g + 1]);
            auto deq_b = [&](uint32_t u, int sh) -> float {
                const float q = is_u8_weight<T>() ? static_cast<float>((u >> sh) & 0xFFu)
                                                  : static_cast<float>(static_cast<int8_t>((u >> sh) & 0xFFu));
                return fmaf(sc, q, bi);
            };
            const __half2 h0 = __floats2half2_rn(deq_b(u0, 0), deq_b(u0, 8));
            const __half2 h1 = __floats2half2_rn(deq_b(u0, 16), deq_b(u0, 24));
            const __half2 h2 = __floats2half2_rn(deq_b(u1, 0), deq_b(u1, 8));
            const __half2 h3 = __floats2half2_rn(deq_b(u1, 16), deq_b(u1, 24));
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&h0);
            v.y = *reinterpret_cast<const uint32_t*>(&h1);
            v.z = *reinterpret_cast<const uint32_t*>(&h2);
            v.w = *reinterpret_cast<const uint32_t*>(&h3);
            smem[warp][lane * 4 + g] = v;
        }
    }
    __syncwarp();
    uint4* dst = reinterpret_cast<uint4*>(out) + warp_base * 4;
    const int64_t rem = (total - warp_base) * 4;
    const int n_vec = (rem > 128) ? 128 : static_cast<int>(rem);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int p = g * 32 + lane;
        if (p < n_vec) dst[p] = smem[warp][p];
    }
}

struct DeqF16Args {
    uint32_t type = 0;
    const uint8_t* w = nullptr;
    __half* out = nullptr;
    int64_t row_bytes = 0;
    int out_rows = 0;
    int k = 0;
};

static __global__ void k_dequant_elem_to_f16(DeqF16Args a) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(a.out_rows) * a.k;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / a.k);
    const int col = static_cast<int>(idx % a.k);
    a.out[idx] = __float2half_rn(dequant_elem(a.type, a.w + static_cast<int64_t>(row) * a.row_bytes, col));
}

inline void launch_dequant_to_f16(const DeqF16Args& a, cudaStream_t st) {
    if (a.type == 1) {
        cudaMemcpyAsync(a.out, a.w, static_cast<size_t>(a.out_rows) * a.k * sizeof(__half), cudaMemcpyDeviceToDevice,
                        st);
        return;
    }
    if ((a.k % 32) == 0) {
        const int64_t total = static_cast<int64_t>(a.out_rows) * (a.k / 32);
        const int blks = static_cast<int>((total + 127) / 128);
        switch (a.type) {
            case 8:
                k_dequant_q8_to_f16<8><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
                return;
            case 12:
                k_dequant_q8_to_f16<12><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
                return;
            case 13:
                k_dequant_q8_to_f16<13><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
                return;
            case 14:
                k_dequant_q8_to_f16<14><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
                return;
            case 16:
                k_dequant_q8_to_f16<16><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
                return;
            case 18:
                k_dequant_q8_to_f16<18><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
                return;
            case 20:
                k_dequant_q8_to_f16<20><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
                return;
            case 21:
                k_dequant_q8_to_f16<21><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
                return;
            case 22:
                k_dequant_q8_to_f16<22><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
                return;
            case 23:
                k_dequant_q8_to_f16<23><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
                return;
            case 40:
                k_dequant_q8_to_f16<40><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
                return;
            case 42:
                k_dequant_q8_to_f16<42><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
                return;
            default:
                break;
        }
    }
    const int64_t total = static_cast<int64_t>(a.out_rows) * a.k;
    k_dequant_elem_to_f16<<<static_cast<int>((total + 255) / 256), 256, 0, st>>>(a);
}

struct EmbedBatchArgs {
    const uint8_t* table;
    uint32_t type;
    int64_t row_bytes;
    int d;
    const int32_t* toks;
    int n;
    float* out;
};

static __global__ void k_embed_batch(EmbedBatchArgs a) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= a.n || i >= a.d) return;
    const uint8_t* row = a.table + static_cast<int64_t>(a.toks[t]) * a.row_bytes;
    a.out[static_cast<int64_t>(t) * a.d + i] = dequant_elem(a.type, row, i);
}

// Fused RMSNorm -> F16 (plus optional F32 output when y_f32 != nullptr). Grid: (n), blockDim = 256.
static __global__ void k_rmsnorm_to_f16(const float* __restrict__ x, const float* __restrict__ w,
                                        __half* __restrict__ y_f16, float* __restrict__ y_f32, int d, float eps) {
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

static __global__ void k_f32_to_f16(const float* __restrict__ x, __half* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}

static __global__ void k_f16_to_f32(const __half* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(x[i]);
}

static __global__ void k_silu_mul_to_f16(const float* __restrict__ g, const float* __restrict__ u,
                                         __half* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(op_silu(g[i]) * u[i]);
}

// 128-block register-resident DeltaNet prefill (S = 128): grid = (v_heads, 4 row_tiles), blockDim = 128.
// Each block owns 32 state rows in registers across all T tokens (loaded once, stored once); bit-identical to decode.
static __global__ void k_deltanet_prefill_128(DeltaNetArgs a) {
    constexpr int S = 128;
    constexpr int kRowsPerBlk = 32;
    const int vh = blockIdx.x;
    const int tile = blockIdx.y;
    if (vh >= a.v_heads) return;
    const int kh = vh % a.k_heads;
    const int warp = threadIdx.x / 32;  // 0..3
    const int lane = threadIdx.x & 31;
    const int row0 = tile * kRowsPerBlk + warp * 8;
    const float qscale = rsqrtf(static_cast<float>(S));

    float4* st_head = reinterpret_cast<float4*>(a.state + static_cast<int64_t>(vh) * S * S);
    float4 rows[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) rows[r] = st_head[(row0 + r) * 32 + lane];

    __shared__ float s_q[S];
    __shared__ float s_k[S];
    __shared__ float s_v[kRowsPerBlk];

    for (int t = 0; t < a.nb; ++t) {
        if (threadIdx.x < S) {
            s_q[threadIdx.x] = a.q[(static_cast<int64_t>(t) * a.k_heads + kh) * S + threadIdx.x];
            s_k[threadIdx.x] = a.k[(static_cast<int64_t>(t) * a.k_heads + kh) * S + threadIdx.x];
        }
        if (threadIdx.x < kRowsPerBlk) {
            s_v[threadIdx.x] = a.v[(static_cast<int64_t>(t) * a.v_heads + vh) * S + tile * kRowsPerBlk + threadIdx.x];
        }
        __syncthreads();
        const float al = expf(dn_softplus(a.alpha[t * a.v_heads + vh] + a.dt_bias[vh]) * a.a_log[vh]);
        const float bt = dn_sigmoid(a.beta[t * a.v_heads + vh]);
        const float4 kv = reinterpret_cast<const float4*>(s_k)[lane];
        const float4 qv = reinterpret_cast<const float4*>(s_q)[lane];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            rows[r].x *= al;
            rows[r].y *= al;
            rows[r].z *= al;
            rows[r].w *= al;
            float sk = rows[r].x * kv.x + rows[r].y * kv.y + rows[r].z * kv.z + rows[r].w * kv.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sk += __shfl_xor_sync(0xFFFFFFFFu, sk, off);
            const float dlt = (s_v[warp * 8 + r] - sk) * bt;
            rows[r].x = fmaf(kv.x, dlt, rows[r].x);
            rows[r].y = fmaf(kv.y, dlt, rows[r].y);
            rows[r].z = fmaf(kv.z, dlt, rows[r].z);
            rows[r].w = fmaf(kv.w, dlt, rows[r].w);
            float ov = rows[r].x * qv.x + rows[r].y * qv.y + rows[r].z * qv.z + rows[r].w * qv.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) ov += __shfl_xor_sync(0xFFFFFFFFu, ov, off);
            if (lane == 0) a.out[(static_cast<int64_t>(t) * a.v_heads + vh) * S + row0 + r] = ov * qscale;
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) st_head[(row0 + r) * 32 + lane] = rows[r];
}

struct DnNormGateArgs {
    float* out;
    const float* z;
    const float* nw;
    int v_heads;
    int head_dim;
    float eps;
    bool use_sigmoid = false;
};

// Per-head RMSNorm + SiLU/Sigmoid gate after k_deltanet_prefill_128. Grid: (v_heads, T), blockDim = 128.
static __global__ void k_dn_norm_gate_batch(DnNormGateArgs a) {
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

struct AttnPrefillArgs {
    const float* q;      // [T, n_head, HD]
    const __half* kv_k;  // [max_ctx, n_kv, HD]
    const __half* kv_v;  // [max_ctx, n_kv, HD]
    float* out;          // [T, n_head, HD]
    int n_head;
    int n_kv;
    int head_dim;
    int pos0;
    int n_tok;
};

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
    __shared__ __half s_k[TileC][HD];
    __shared__ __half s_v[TileC][HD];
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int base = 0; base < ctx_len; base += TileC) {
        const int cnt = min(TileC, ctx_len - base);
        for (int idx = threadIdx.x; idx < cnt * (HD / 8); idx += blockDim.x) {
            const int r = idx / (HD / 8);
            const int v = idx % (HD / 8);
            const int64_t off = (static_cast<int64_t>(base + r) * a.n_kv + kvh) * HD + v * 8;
            *reinterpret_cast<uint4*>(&s_k[r][v * 8]) = *reinterpret_cast<const uint4*>(a.kv_k + off);
            *reinterpret_cast<uint4*>(&s_v[r][v * 8]) = *reinterpret_cast<const uint4*>(a.kv_v + off);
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
static __global__ void k_moe_gather_f16(const __half* __restrict__ src, const int32_t* __restrict__ tok_idx,
                                        __half* __restrict__ dst, int d, int n_tok) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= n_tok || i >= d) return;
    dst[static_cast<int64_t>(r) * d + i] = src[static_cast<int64_t>(tok_idx[r]) * d + i];
}

// Scatter-add weighted expert down outputs into int64 fixed-point accumulator (100% order/placement-invariant).
// Grid: (ceil(d/256), n_tok), blockDim = 256.
static __global__ void k_moe_scatter_add(const float* __restrict__ exp_out, const int32_t* __restrict__ tok_idx,
                                         const float* __restrict__ tok_w, int64_t* __restrict__ acc, int d, int n_tok) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= n_tok || i >= d) return;
    const float prod = __fmul_rn(tok_w[r], exp_out[static_cast<int64_t>(r) * d + i]);
    acc[static_cast<int64_t>(tok_idx[r]) * d + i] += det_to_fix(prod);
}

// Add gated shared expert output + fixed-point routed MoE accumulator into residual H[T, d]. Grid: (T), blockDim = 256.
static __global__ void k_moe_prefill_finish(float* __restrict__ r, const int64_t* __restrict__ moe_acc,
                                            const float* __restrict__ sh_down, const float* __restrict__ sh_gate_inp,
                                            const float* __restrict__ xn_f32, int d) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xnb = xn_f32 + static_cast<int64_t>(t) * d;
    float dot = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) dot = fmaf(sh_gate_inp[i], xnb[i], dot);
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
    const int64_t base = static_cast<int64_t>(t) * d;
    for (int i = tid; i < d; i += blockDim.x) {
        r[base + i] += det_from_fix(moe_acc[base + i]) + sg * sh_down[base + i];
    }
}

struct MtpInBatchArgs {
    const uint8_t* emb_table;
    uint32_t emb_type;
    int64_t emb_row_bytes;
    const float* enorm;
    const float* hnorm;
    const float* d_H;
    const float* h0;
    const int32_t* toks;
    float* tmp_f32;   // [nt, d] staging for embedded token
    __half* out_f16;  // [nt, 2 * d]
    int d;
    int nt;
    float eps;
};

static __device__ __forceinline__ float pf_rmsnorm_inv(const float* x, int d, float eps) {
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
    return wsum[0];
}

// Batched MTP input prep: [enorm(embed(tok_t)) | hnorm(h_{t-1})] -> out_f16[t, 2*d]. Grid: (2, nt), blockDim = 256.
static __global__ void k_mtp_in_batch(MtpInBatchArgs a) {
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

}  // namespace tona::cuda::kern
