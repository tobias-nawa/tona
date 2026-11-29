// Fast CUDA int8/dp4a sub-block unpackers for Tona quant formats (including Q5_K type 13) and Q8_1 quantization.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backend/cuda/kernels/dequant_elem.h"

namespace tona::cuda::kern {

// Matches tona::cpu::Q8Meta layout bit-for-bit (8 bytes) so GPU metadata copies directly to CPU experts.
struct Q8Meta {
    float d;
    int16_t s0;
    int16_t s1;
};

struct Dec32 {
    int32_t w[8];
    float s_lo;
    float s_hi;
    float b_lo = 0.0f;
    float b_hi = 0.0f;
};

template <uint32_t T>
__host__ __device__ constexpr bool is_u8_weight() {
    return T == 12 || T == 13 || T == 14 || T == 42;
}

__device__ __forceinline__ int32_t dp4a_s8(int32_t a, int32_t b, int32_t c) { return __dp4a(a, b, c); }

__device__ __forceinline__ int32_t dp4a_u8s8(int32_t a_u8, int32_t b_s8, int32_t c) {
    int32_t out = c;
    asm volatile("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a_u8), "r"(b_s8), "r"(c));
    return out;
}

__device__ __forceinline__ int32_t apply_sign_mask(uint32_t g, uint32_t m) {
    return static_cast<int32_t>((g ^ m) + (m & 0x01010101u));
}

__device__ __forceinline__ uint32_t sign_mask4(uint32_t s) {
    const uint32_t m0 = (s & 1u) ? 0x000000FFu : 0u;
    const uint32_t m1 = (s & 2u) ? 0x0000FF00u : 0u;
    const uint32_t m2 = (s & 4u) ? 0x00FF0000u : 0u;
    const uint32_t m3 = (s & 8u) ? 0xFF000000u : 0u;
    return m0 | m1 | m2 | m3;
}

__device__ __forceinline__ int32_t lut16_s8(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t s0 =
        (q4 & 0x7u) | (((q4 >> 8) & 0x7u) << 4) | (((q4 >> 16) & 0x7u) << 8) | (((q4 >> 24) & 0x7u) << 12);
    const uint32_t lo = __byte_perm(t0, t1, s0);
    const uint32_t hi = __byte_perm(t2, t3, s0);
    const uint32_t hi_mask =
        sign_mask4(((q4 >> 3) & 1u) | (((q4 >> 11) & 1u) << 1) | (((q4 >> 19) & 1u) << 2) | (((q4 >> 27) & 1u) << 3));
    return static_cast<int32_t>((hi & hi_mask) | (lo & ~hi_mask));
}

template <uint32_t T>
__device__ __forceinline__ void decode_sub_q8(const uint8_t* row, int sub, Dec32& o);

template <>
__device__ __forceinline__ void decode_sub_q8<8>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + sub * 34;
#pragma unroll
    for (int k = 0; k < 8; ++k) o.w[k] = static_cast<int32_t>(ld_u32_a2(b + 2 + 4 * k));
    o.s_lo = o.s_hi = fp16_bits_to_f32(ld_u16(b));
}

template <>
__device__ __forceinline__ void decode_sub_q8<42>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + (sub >> 1) * 18;
    const uint8_t* q = b + 2 + (sub & 1) * 8;
    const uint32_t q0 = ld_u32_a2(q);
    const uint32_t q1 = ld_u32_a2(q + 4);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t v = ((k < 4 ? q0 : q1) >> (8 * (k & 3))) & 0xFFu;
        o.w[k] =
            static_cast<int32_t>((v & 3u) | (((v >> 2) & 3u) << 8) | (((v >> 4) & 3u) << 16) | (((v >> 6) & 3u) << 24));
    }
    o.s_lo = o.s_hi = fp16_bits_to_f32(ld_u16(b));
    o.b_lo = o.b_hi = -o.s_lo;
}

template <>
__device__ __forceinline__ void decode_sub_q8<12>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + (sub >> 3) * 144;
    const int ib = sub & 7;
    const int jj = ib >> 1;
    const int sh = (ib & 1) * 4;
    int sc = 0;
    int mn = 0;
    scale_min_k4(ib, b + 4, sc, mn);
    const uint4* qp = reinterpret_cast<const uint4*>(b + 16 + 32 * jj);
    const uint4 a = qp[0];
    const uint4 c = qp[1];
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) o.w[k] = static_cast<int32_t>((w[k] >> sh) & 0x0F0F0F0Fu);
    o.s_lo = o.s_hi = __fmul_rn(fp16_bits_to_f32(ld_u16(b)), static_cast<float>(sc));
    o.b_lo = o.b_hi = __fmul_rn(-fp16_bits_to_f32(ld_u16(b + 2)), static_cast<float>(mn));
}

template <>
__device__ __forceinline__ void decode_sub_q8<13>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + (sub >> 3) * 176;
    const int ib = sub & 7;
    const int jj = ib >> 1;
    const int sh = (ib & 1) * 4;
    int sc = 0;
    int mn = 0;
    scale_min_k4(ib, b + 4, sc, mn);
    const uint4* qp = reinterpret_cast<const uint4*>(b + 48 + 32 * jj);
    const uint4* hp = reinterpret_cast<const uint4*>(b + 16);
    const uint4 qa = qp[0];
    const uint4 qc = qp[1];
    const uint4 ha = hp[0];
    const uint4 hc = hp[1];
    const uint32_t ql[8] = {qa.x, qa.y, qa.z, qa.w, qc.x, qc.y, qc.z, qc.w};
    const uint32_t qh[8] = {ha.x, ha.y, ha.z, ha.w, hc.x, hc.y, hc.z, hc.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t ql4 = (ql[k] >> sh) & 0x0F0F0F0Fu;
        const uint32_t qh4 = ((qh[k] >> ib) & 0x01010101u) << 4;
        o.w[k] = static_cast<int32_t>(ql4 | qh4);
    }
    o.s_lo = o.s_hi = __fmul_rn(fp16_bits_to_f32(ld_u16(b)), static_cast<float>(sc));
    o.b_lo = o.b_hi = __fmul_rn(-fp16_bits_to_f32(ld_u16(b + 2)), static_cast<float>(mn));
}

template <>
__device__ __forceinline__ void decode_sub_q8<14>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + (sub >> 3) * 210;
    const int ib = sub & 7;
    const int half = ib >> 2;
    const int part = ib & 3;
    const uint8_t* ql = b + 64 * half + (part & 1) * 32;
    const uint8_t* qh = b + 128 + 32 * half;
    const int nsh = (part >= 2) ? 4 : 0;
    const int hsh = 2 * part;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t lv = (ld_u32_a2(ql + 4 * k) >> nsh) & 0x0F0F0F0Fu;
        const uint32_t hv = ((ld_u32_a2(qh + 4 * k) >> hsh) & 0x03030303u) << 4;
        o.w[k] = static_cast<int32_t>(lv | hv);
    }
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * half;
    const float d = fp16_bits_to_f32(ld_u16(b + 208));
    o.s_lo = __fmul_rn(d, static_cast<float>(sc[2 * part]));
    o.s_hi = __fmul_rn(d, static_cast<float>(sc[2 * part + 1]));
    o.b_lo = __fmul_rn(-32.0f, o.s_lo);
    o.b_hi = __fmul_rn(-32.0f, o.s_hi);
}

template <>
__device__ __forceinline__ void decode_sub_q8<20>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + sub * 18;
    const uint32_t* t = reinterpret_cast<const uint32_t*>(c_kvalues.v);
    const uint32_t t0 = t[0], t1 = t[1], t2 = t[2], t3 = t[3];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t q = ld_u32_a2(b + 2 + 4 * k);
        o.w[k] = lut16_s8(q & 0x0F0F0F0Fu, t0, t1, t2, t3);
        o.w[k + 4] = lut16_s8((q >> 4) & 0x0F0F0F0Fu, t0, t1, t2, t3);
    }
    o.s_lo = o.s_hi = fp16_bits_to_f32(ld_u16(b));
}

template <>
__device__ __forceinline__ void decode_sub_q8<23>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + (sub >> 3) * 136;
    const int ib = sub & 7;
    const uint16_t sh = ld_u16(b + 2);
    const int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
    const uint32_t* t = reinterpret_cast<const uint32_t*>(c_kvalues.v);
    const uint32_t t0 = t[0], t1 = t[1], t2 = t[2], t3 = t[3];
    const uint32_t* qs = reinterpret_cast<const uint32_t*>(b + 8 + 16 * ib);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t q = qs[k];
        o.w[k] = lut16_s8(q & 0x0F0F0F0Fu, t0, t1, t2, t3);
        o.w[k + 4] = lut16_s8((q >> 4) & 0x0F0F0F0Fu, t0, t1, t2, t3);
    }
    o.s_lo = o.s_hi = fp16_bits_to_f32(ld_u16(b)) * static_cast<float>(ls - 32);
}

template <>
__device__ __forceinline__ void decode_sub_q8<16>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + (sub >> 3) * 66;
    const int ib = sub & 7;
    const uint32_t q4 = ld_u32_a2(b + 2 + 8 * ib);
    const uint32_t aux = ld_u32_a2(b + 6 + 8 * ib);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t g = __ldg(&c_iq2xxs_grid.v[(q4 >> (8 * l)) & 0xFFu]);
        const uint64_t mk = __ldg(&c_kmask3.v[(aux >> (7 * l)) & 127u]);
        o.w[2 * l] = apply_sign_mask(static_cast<uint32_t>(g), static_cast<uint32_t>(mk));
        o.w[2 * l + 1] = apply_sign_mask(static_cast<uint32_t>(g >> 32), static_cast<uint32_t>(mk >> 32));
    }
    o.s_lo = o.s_hi = __fmul_rn(__fmul_rn(fp16_bits_to_f32(ld_u16(b)), 0.125f),
                                static_cast<float>(1 + 2 * static_cast<int>(aux >> 28)));
}

template <>
__device__ __forceinline__ void decode_sub_q8<22>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + (sub >> 3) * 82;
    const int ib = sub & 7;
    const uint32_t qs4 = ld_u32_a2(b + 2 + 4 * ib);
    const uint32_t sg4 = ld_u32_a2(b + 34 + 4 * ib);
    const int qh = b[66 + ib];
    const int sc = b[74 + ib];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int idx = static_cast<int>((qs4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300);
        const uint64_t g = __ldg(&c_iq2s_grid.v[idx]);
        const uint32_t sb = (sg4 >> (8 * l)) & 0xFFu;
        o.w[2 * l] = apply_sign_mask(static_cast<uint32_t>(g), sign_mask4(sb));
        o.w[2 * l + 1] = apply_sign_mask(static_cast<uint32_t>(g >> 32), sign_mask4(sb >> 4));
    }
    const float d = __fmul_rn(fp16_bits_to_f32(ld_u16(b)), 0.125f);
    o.s_lo = __fmul_rn(d, static_cast<float>(1 + 2 * (sc & 0xF)));
    o.s_hi = __fmul_rn(d, static_cast<float>(1 + 2 * (sc >> 4)));
}

template <>
__device__ __forceinline__ void decode_sub_q8<18>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + (sub >> 3) * 98;
    const int ib = sub & 7;
    const uint8_t* qs = b + 2 + 8 * ib;
    const uint32_t aux = ld_u32_a2(b + 66 + 4 * ib);
    const uint32_t q0 = ld_u32_a2(qs);
    const uint32_t q1 = ld_u32_a2(qs + 4);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qq = (l < 2) ? q0 : q1;
        const int sh = 16 * (l & 1);
        const uint32_t g1 = __ldg(&c_iq3xxs_grid.v[(qq >> sh) & 0xFFu]);
        const uint32_t g2 = __ldg(&c_iq3xxs_grid.v[(qq >> (sh + 8)) & 0xFFu]);
        const uint64_t mk = __ldg(&c_kmask3.v[(aux >> (7 * l)) & 127u]);
        o.w[2 * l] = apply_sign_mask(g1, static_cast<uint32_t>(mk));
        o.w[2 * l + 1] = apply_sign_mask(g2, static_cast<uint32_t>(mk >> 32));
    }
    o.s_lo = o.s_hi = fp16_bits_to_f32(ld_u16(b)) * 0.25f * static_cast<float>(1 + 2 * static_cast<int>(aux >> 28));
}

template <>
__device__ __forceinline__ void decode_sub_q8<21>(const uint8_t* row, int sub, Dec32& o) {
    const uint8_t* b = row + (sub >> 3) * 110;
    const int ib = sub & 7;
    const uint8_t* qs = b + 2 + 8 * ib;
    const int qh = b[66 + ib];
    const uint32_t sg4 = ld_u32_a2(b + 74 + 4 * ib);
    const int sc = (b[106 + ib / 2] >> (4 * (ib & 1))) & 0xF;
    const uint32_t q0 = ld_u32_a2(qs);
    const uint32_t q1 = ld_u32_a2(qs + 4);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qq = (l < 2) ? q0 : q1;
        const int sh = 16 * (l & 1);
        const int i1 = static_cast<int>((qq >> sh) & 0xFFu) | ((qh << (8 - 2 * l)) & 256);
        const int i2 = static_cast<int>((qq >> (sh + 8)) & 0xFFu) | ((qh << (7 - 2 * l)) & 256);
        const uint32_t sb = (sg4 >> (8 * l)) & 0xFFu;
        o.w[2 * l] = apply_sign_mask(__ldg(&c_iq3s_grid.v[i1]), sign_mask4(sb));
        o.w[2 * l + 1] = apply_sign_mask(__ldg(&c_iq3s_grid.v[i2]), sign_mask4(sb >> 4));
    }
    o.s_lo = o.s_hi = fp16_bits_to_f32(ld_u16(b)) * static_cast<float>(1 + 2 * sc);
}

template <uint32_t T>
__device__ __forceinline__ float apply_sub_q8(const Dec32& o, const int32_t* xi, const Q8Meta& m, float acc) {
    int32_t lo = 0;
    int32_t hi = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if constexpr (is_u8_weight<T>()) {
            lo = dp4a_u8s8(o.w[k], xi[k], lo);
            hi = dp4a_u8s8(o.w[k + 4], xi[k + 4], hi);
        } else {
            lo = dp4a_s8(o.w[k], xi[k], lo);
            hi = dp4a_s8(o.w[k + 4], xi[k + 4], hi);
        }
    }
    float r = fmaf(o.s_hi, static_cast<float>(hi), __fmul_rn(o.s_lo, static_cast<float>(lo)));
    if constexpr (is_u8_weight<T>()) {
        r = fmaf(o.b_hi, static_cast<float>(m.s1), fmaf(o.b_lo, static_cast<float>(m.s0), r));
    }
    return fmaf(m.d, r, acc);
}

static __global__ void k_quantize_x_q8(const float* __restrict__ x, int8_t* __restrict__ xq, Q8Meta* __restrict__ meta,
                                       int k, int n_vecs) {
    const int sub_global = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    const int subs_per_vec = k / 32;
    if (sub_global >= n_vecs * subs_per_vec) return;
    const int lane = threadIdx.x & 31;
    const float v = x[sub_global * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = __fdiv_rn(amax, 127.0f);
    const int32_t q = (d > 0.0f) ? max(-127, min(127, __float2int_rn(__fdiv_rn(v, d)))) : 0;
    xq[sub_global * 32 + lane] = static_cast<int8_t>(q);
    int32_t hsum = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, off);
    const int32_t s0 = __shfl_sync(0xFFFFFFFFu, hsum, 0);
    const int32_t s1 = __shfl_sync(0xFFFFFFFFu, hsum, 16);
    if (lane == 0) meta[sub_global] = {d, static_cast<int16_t>(s0), static_cast<int16_t>(s1)};
}

inline void launch_quantize_q8(const float* x, int8_t* xq, Q8Meta* meta, int k, int n_vecs, cudaStream_t st) {
    if (k < 32 || (k % 32) != 0) return;
    const int total_subs = n_vecs * (k / 32);
    const int warps_per_blk = 8;
    const int blocks = (total_subs + warps_per_blk - 1) / warps_per_blk;
    k_quantize_x_q8<<<blocks, warps_per_blk * 32, 0, st>>>(x, xq, meta, k, n_vecs);
}

struct RmsNormQ8Args {
    const float* x;
    const float* w;
    float* y;
    int8_t* xq;
    Q8Meta* meta;
    int d;
    float eps;
    float* add_dst = nullptr;
    const float* add_y = nullptr;
};

// Sum of squares of (x + optional add_y) over one row; writes the sum back to add_dst. With use_cache each warp keeps
// its values in `cached` (one global read of x).
static __device__ __forceinline__ float rmsnorm_q8_sumsq(const RmsNormQ8Args& a, int64_t row_off, bool use_cache,
                                                         float* cached) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xb = a.x + row_off;
    float* dst_b = a.add_dst ? (a.add_dst + row_off) : nullptr;
    const float* add_b = a.add_y ? (a.add_y + row_off) : nullptr;
    const int subs = a.d >> 5;
    float ss = 0.0f;
    if (use_cache) {
        int slot = 0;
        for (int sub = warp; sub < subs; sub += 8) {
            const int idx = sub * 32 + lane;
            float v = xb[idx];
            if (add_b) {
                v += add_b[idx];
                dst_b[idx] = v;
            }
            cached[slot++] = v;
            ss += v * v;
        }
    } else {
        for (int i = tid; i < a.d; i += 256) {
            float v = xb[i];
            if (add_b) {
                v += add_b[i];
                dst_b[i] = v;
            }
            ss += v * v;
        }
    }
    return ss;
}

// Block-wide reduction of the per-thread sums of squares into the RMS scale (8 warps).
static __device__ __forceinline__ float rmsnorm_q8_inv(float ss, int d, float eps) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[8];
    if (lane == 0) wsum[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += wsum[k];
        wsum[0] = rsqrtf(tot / static_cast<float>(d) + eps);
    }
    __syncthreads();
    return wsum[0];
}

// Q8_1 quantization of one 32-value sub-block held by a warp (value v of this lane).
static __device__ __forceinline__ void rmsnorm_q8_quant_sub(float v, int lane, int8_t* xq, Q8Meta* meta) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float sc = __fdiv_rn(amax, 127.0f);
    const int32_t q = (sc > 0.0f) ? max(-127, min(127, __float2int_rn(__fdiv_rn(v, sc)))) : 0;
    *xq = static_cast<int8_t>(q);
    int32_t hsum = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, off);
    const int32_t s0 = __shfl_sync(0xFFFFFFFFu, hsum, 0);
    const int32_t s1 = __shfl_sync(0xFFFFFFFFu, hsum, 16);
    if (lane == 0) *meta = {sc, static_cast<int16_t>(s0), static_cast<int16_t>(s1)};
}

// Fused (optional residual add +) RMSNorm + Q8_1 quantization (single global read of x when d <= 4096).
static __global__ void k_rmsnorm_q8(RmsNormQ8Args a) {
    const int b = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row_off = static_cast<int64_t>(b) * a.d;
    const int subs = a.d >> 5;
    float cached[16];
    const bool use_cache = (subs <= 128);
    const float ss = rmsnorm_q8_sumsq(a, row_off, use_cache, cached);
    const float inv = rmsnorm_q8_inv(ss, a.d, a.eps);
    const float* xb = a.x + row_off;
    float* yb = a.y + row_off;
    int8_t* xqb = a.xq + row_off;
    Q8Meta* mb = a.meta + static_cast<int64_t>(b) * subs;
    int slot = 0;
    for (int sub = warp; sub < subs; sub += 8) {
        const int idx = sub * 32 + lane;
        const float raw_x = use_cache ? cached[slot++] : xb[idx];
        const float v = raw_x * inv * (a.w ? a.w[idx] : 1.0f);
        yb[idx] = v;
        rmsnorm_q8_quant_sub(v, lane, xqb + idx, mb + sub);
    }
}

}  // namespace tona::cuda::kern
