// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compiled-once TU for quantized-to-FP16 dequantization kernels used by prefill and dense_gemm (prefill_ops.h).
#include <cstring>

#include "backends/cuda/kernels/dequant_elem.h"
#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/dequant_q8_iq1.h"
#include "backends/cuda/kernels/prefill_ops.h"

namespace tona::cuda::kern {

namespace {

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
__global__ void k_dequant_q4k_to_f16(const uint8_t* __restrict__ w, __half* __restrict__ out, int64_t row_bytes,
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
__global__ void k_dequant_q6k_to_f16(const uint8_t* __restrict__ w, __half* __restrict__ out, int64_t row_bytes,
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

__global__ void k_dequant_elem_to_f16(DeqF16Args a) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(a.out_rows) * a.k;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / a.k);
    const int col = static_cast<int>(idx % a.k);
    a.out[idx] = __float2half_rn(dequant_elem(a.type, a.w + static_cast<int64_t>(row) * a.row_bytes, col));
}

template <uint32_t... Ts>
bool launch_dequant_q8_f16_any(const DeqF16Args& a, int blks, cudaStream_t st) {
    bool found = false;
    ((a.type == Ts
          ? (k_dequant_q8_to_f16<Ts><<<blks, 128, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k), found = true)
          : false),
     ...);
    return found;
}

bool launch_dequant_q8_f16(const DeqF16Args& a, cudaStream_t st) {
    const int64_t total = static_cast<int64_t>(a.out_rows) * (a.k / 32);
    const int blks = static_cast<int>((total + 127) / 128);
    return launch_dequant_q8_f16_any<8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42>(a, blks, st);
}

}  // namespace

void launch_dequant_to_f16(const DeqF16Args& a, cudaStream_t st) {
    if (a.type == 1) {
        cudaMemcpyAsync(a.out, a.w, static_cast<size_t>(a.out_rows) * a.k * sizeof(__half), cudaMemcpyDeviceToDevice,
                        st);
        return;
    }
    if ((a.k % 256) == 0 && (a.type == 12 || a.type == 14)) {
        const int64_t n_sbs = static_cast<int64_t>(a.out_rows) * (a.k >> 8);
        const int blks = static_cast<int>((n_sbs + 7) / 8);
        if (a.type == 12) {
            k_dequant_q4k_to_f16<<<blks, 256, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
        } else {
            k_dequant_q6k_to_f16<<<blks, 256, 0, st>>>(a.w, a.out, a.row_bytes, a.out_rows, a.k);
        }
        return;
    }
    if ((a.k % 32) == 0 && launch_dequant_q8_f16(a, st)) return;
    const int64_t total = static_cast<int64_t>(a.out_rows) * a.k;
    k_dequant_elem_to_f16<<<static_cast<int>((total + 255) / 256), 256, 0, st>>>(a);
}

}  // namespace tona::cuda::kern
