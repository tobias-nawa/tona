// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// High-bandwidth prefill kernels: warp-coalesced Q4_K/Q6_K -> FP16 dequant, parallel conv1d+SiLU,
// 256-block BT=8 batched-smem DeltaNet prefill, and bit-exact atomic int64 MoE scatter-add.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "backends/cuda/kernels/deltanet.h"
#include "backends/cuda/kernels/dequant_elem.h"
#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/moe_ops.h"
#include "backends/cuda/kernels/ops.h"

namespace tona::cuda::kern {

__device__ __forceinline__ uint4 pack_u8_to_f16_v4(uint32_t w0, uint32_t w1, float s, float b) {
    auto cvt = [&](uint32_t w) -> uint2 {
        const __half2 h0 = __floats2half2_rn(fmaf(s, static_cast<float>(w & 0xFFu), b),
                                             fmaf(s, static_cast<float>((w >> 8) & 0xFFu), b));
        const __half2 h1 = __floats2half2_rn(fmaf(s, static_cast<float>((w >> 16) & 0xFFu), b),
                                             fmaf(s, static_cast<float>((w >> 24) & 0xFFu), b));
        uint2 r;
        memcpy(&r.x, &h0, sizeof(r.x));
        memcpy(&r.y, &h1, sizeof(r.y));
        return r;
    };
    const uint2 lo = cvt(w0);
    const uint2 hi = cvt(w1);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

// Warp-coalesced Q4_K (type 12) -> FP16 dequant: 1 warp (32 threads) per 256-elem super-block, 16-byte uint4 stores.
static __global__ void k_dequant_q4k_to_f16(const uint8_t* __restrict__ w, __half* __restrict__ out, int64_t row_bytes,
                                            int out_rows, int k) {
    const int sbs = k >> 8;
    const int64_t sb_global = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (sb_global >= static_cast<int64_t>(out_rows) * sbs) return;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(sb_global / sbs);
    const int sb = static_cast<int>(sb_global % sbs);
    const uint8_t* blk = w + static_cast<int64_t>(row) * row_bytes + static_cast<int64_t>(sb) * 144;
    const int ib = lane >> 2;
    const int g = lane & 3;
    const int jj = ib >> 1;
    const int sh = (ib & 1) * 4;
    int sc = 0;
    int mn = 0;
    scale_min_k4(ib, blk + 4, sc, mn);
    const float s = __fmul_rn(fp16_bits_to_f32(ld_u16(blk)), static_cast<float>(sc));
    const float b = __fmul_rn(-fp16_bits_to_f32(ld_u16(blk + 2)), static_cast<float>(mn));
    const uint8_t* qp = blk + 16 + 32 * jj + 8 * g;
    const uint32_t w0 = (ld_u32_a2(qp) >> sh) & 0x0F0F0F0Fu;
    const uint32_t w1 = (ld_u32_a2(qp + 4) >> sh) & 0x0F0F0F0Fu;
    const int64_t dst_off = static_cast<int64_t>(row) * k + sb * 256 + lane * 8;
    *reinterpret_cast<uint4*>(out + dst_off) = pack_u8_to_f16_v4(w0, w1, s, b);
}

// Warp-coalesced Q6_K (type 14) -> FP16 dequant: 1 warp (32 threads) per 256-elem super-block, 16-byte uint4 stores.
static __global__ void k_dequant_q6k_to_f16(const uint8_t* __restrict__ w, __half* __restrict__ out, int64_t row_bytes,
                                            int out_rows, int k) {
    const int sbs = k >> 8;
    const int64_t sb_global = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (sb_global >= static_cast<int64_t>(out_rows) * sbs) return;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(sb_global / sbs);
    const int sb = static_cast<int>(sb_global % sbs);
    const uint8_t* blk = w + static_cast<int64_t>(row) * row_bytes + static_cast<int64_t>(sb) * 210;
    const int ib = lane >> 2;
    const int g = lane & 3;
    const int half = ib >> 2;
    const int part = ib & 3;
    const uint8_t* ql = blk + 64 * half + (part & 1) * 32 + 8 * g;
    const uint8_t* qh = blk + 128 + 32 * half + 8 * g;
    const int nsh = (part >= 2) ? 4 : 0;
    const int hsh = 2 * part;
    const uint32_t w0 = ((ld_u32_a2(ql) >> nsh) & 0x0F0F0F0Fu) | (((ld_u32_a2(qh) >> hsh) & 0x03030303u) << 4);
    const uint32_t w1 = ((ld_u32_a2(ql + 4) >> nsh) & 0x0F0F0F0Fu) | (((ld_u32_a2(qh + 4) >> hsh) & 0x03030303u) << 4);
    const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192) + 8 * half;
    const float d = fp16_bits_to_f32(ld_u16(blk + 208));
    const float s = __fmul_rn(d, static_cast<float>(sc_p[2 * part + (g >> 1)]));
    const float b = __fmul_rn(-32.0f, s);
    const int64_t dst_off = static_cast<int64_t>(row) * k + sb * 256 + lane * 8;
    *reinterpret_cast<uint4*>(out + dst_off) = pack_u8_to_f16_v4(w0, w1, s, b);
}

// Parallel causal depthwise conv1d + SiLU across (ch, t). Grid: (ceil(ch/256), ceil(nb/16)), blockDim = 256.
static __global__ void k_dn_conv_silu_batch(ConvSiluArgs a) {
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
static __global__ void k_dn_conv_save_state(ConvSiluArgs a) {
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
static __global__ void k_deltanet_prefill_128_fast(DeltaNetArgs a) {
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

// Race-free bit-exact atomic scatter-add into int64 fixed-point accumulator for concurrent multi-stream MoE prefill.
static __global__ void k_moe_scatter_add_atomic(const float* __restrict__ exp_out, const int32_t* __restrict__ tok_idx,
                                                const float* __restrict__ tok_w, int64_t* __restrict__ acc, int d,
                                                int n_tok) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= n_tok || i >= d) return;
    const float prod = __fmul_rn(tok_w[r], exp_out[static_cast<int64_t>(r) * d + i]);
    const int64_t fix = det_to_fix(prod);
    atomicAdd(reinterpret_cast<unsigned long long*>(&acc[static_cast<int64_t>(tok_idx[r]) * d + i]),
              static_cast<unsigned long long>(fix));
}

// Warp-coalesced generic dequant -> FP16 (128 threads = 4 warps, 8 KiB smem -> 128-byte uint4 stores; 7.1-9.7x faster
// than strided half2 stores across IQ2/IQ3/IQ4/Q2_0/Q8_0 on GB10 sm_121 with 0 bit diffs).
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
            const float bi = has_offset<T>() ? ((g < 2) ? dec.b_lo : dec.b_hi) : 0.0f;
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

}  // namespace tona::cuda::kern
