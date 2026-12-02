// Fast CUDA int8/dp4a sub-block unpackers for Tona quant formats (including Q5_K type 13) and Q8_1 quantization.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_elem.h"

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

// Types whose value is s q + b with a per-half offset b: the unsigned 8-bit formats (Q4_K and kin, Q2_0) and IQ1_S,
// whose signed ternary grid carries a delta of +-0.125 scale
template <uint32_t T>
__host__ __device__ constexpr bool has_offset() {
    return is_u8_weight<T>() || T == 19;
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
    const uint32_t b = ((s & 0xFu) * 0x00204081u) & 0x01010101u;
    return b * 0xFFu;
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

// 8 nibbles through a 16-entry int8 table t0..t3 in 6 byte permutes (lut16_s8 takes about 25 instructions per 4):
// lo gets the low nibbles of the 4 bytes of q, hi the high nibbles. __byte_perm reads the low 3 bits of each selector
// nibble, so bit 3 only picks the upper table half in the final permute (llama.cpp get_int_from_table_16, PR 21074).
__device__ __forceinline__ void lut16x8_s8(uint32_t q, uint4 t, uint32_t& lo, uint32_t& hi) {
    const uint32_t pick = 0x32103210u | ((q & 0x88888888u) >> 1);
    const uint32_t a = __byte_perm(__byte_perm(t.x, t.y, q), __byte_perm(t.z, t.w, q), pick);
    const uint32_t b = __byte_perm(__byte_perm(t.x, t.y, q >> 16), __byte_perm(t.z, t.w, q >> 16), pick >> 16);
    lo = __byte_perm(a, b, 0x6420);
    hi = __byte_perm(a, b, 0x7531);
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
    const uint4 tt = make_uint4(t[0], t[1], t[2], t[3]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t q = ld_u32_a2(b + 2 + 4 * k);
        uint32_t lo, hi;
        lut16x8_s8(q, tt, lo, hi);
        o.w[k] = static_cast<int32_t>(lo);
        o.w[k + 4] = static_cast<int32_t>(hi);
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
    const uint4 tt = make_uint4(t[0], t[1], t[2], t[3]);
    const uint32_t* qs = reinterpret_cast<const uint32_t*>(b + 8 + 16 * ib);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t q = qs[k];
        uint32_t lo, hi;
        lut16x8_s8(q, tt, lo, hi);
        o.w[k] = static_cast<int32_t>(lo);
        o.w[k + 4] = static_cast<int32_t>(hi);
    }
    o.s_lo = o.s_hi = fp16_bits_to_f32(ld_u16(b)) * static_cast<float>(ls - 32);
}

// IQ2_XXS signs from ALU instead of c_kmask3: ksigns_iq2xs[i] is i with its parity in bit 7. The grid comes from
// global memory or, in kernels that stage it, from shared memory (stage_iq2xxs_grid): a divergent 8-byte gather costs
// one L1 wavefront per distinct line, in shared memory about one per bank conflict
// (research/measurements/2026-11-29-cuda-drafter-kernels-3090ti.md).
__device__ __forceinline__ void decode_iq2xxs(const uint8_t* row, int sub, Dec32& o, const uint64_t* grid) {
    const uint8_t* b = row + (sub >> 3) * 66;
    const int ib = sub & 7;
    const uint32_t q4 = ld_u32_a2(b + 2 + 8 * ib);
    const uint32_t aux = ld_u32_a2(b + 6 + 8 * ib);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t g = grid[(q4 >> (8 * l)) & 0xFFu];
        const uint32_t s7 = (aux >> (7 * l)) & 127u;
        const uint32_t s = s7 | ((__popc(s7) & 1u) << 7);
        o.w[2 * l] = apply_sign_mask(static_cast<uint32_t>(g), sign_mask4(s));
        o.w[2 * l + 1] = apply_sign_mask(static_cast<uint32_t>(g >> 32), sign_mask4(s >> 4));
    }
    o.s_lo = o.s_hi = __fmul_rn(__fmul_rn(fp16_bits_to_f32(ld_u16(b)), 0.125f),
                                static_cast<float>(1 + 2 * static_cast<int>(aux >> 28)));
}

template <>
__device__ __forceinline__ void decode_sub_q8<16>(const uint8_t* row, int sub, Dec32& o) {
    decode_iq2xxs(row, sub, o, c_iq2xxs_grid.v);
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

// NVFP4 (type 40): 64 weights = 4 sub-blocks of 16; one 32-weight sub maps to 2 sub-blocks (s_lo, s_hi).
template <>
__device__ __forceinline__ void decode_sub_q8<40>(const uint8_t* row, int sub, Dec32& o) {
    const uint4 kT = make_uint4(0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu);
    const uint8_t* b = row + (sub >> 1) * 36;
    const int s0 = (sub & 1) * 2;
    const uint8_t* q0p = b + 4 + s0 * 8;
    const uint8_t* q1p = q0p + 8;
    const uint32_t a0 = ld_u32_a2(q0p);
    const uint32_t a1 = ld_u32_a2(q0p + 4);
    const uint32_t c0 = ld_u32_a2(q1p);
    const uint32_t c1 = ld_u32_a2(q1p + 4);
    uint32_t w[8];
    lut16x8_s8(a0, kT, w[0], w[2]);
    lut16x8_s8(a1, kT, w[1], w[3]);
    lut16x8_s8(c0, kT, w[4], w[6]);
    lut16x8_s8(c1, kT, w[5], w[7]);
#pragma unroll
    for (int k = 0; k < 8; ++k) o.w[k] = static_cast<int32_t>(w[k]);
    o.s_lo = ue4m3_half_dev(b[s0]);
    o.s_hi = ue4m3_half_dev(b[s0 + 1]);
}

template <uint32_t T>
__device__ __forceinline__ float sub_dot_r(const Dec32& o, const int32_t* xi, const Q8Meta& m) {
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
    if constexpr (has_offset<T>()) {
        r = fmaf(o.b_hi, static_cast<float>(m.s1), fmaf(o.b_lo, static_cast<float>(m.s0), r));
    }
    return r;
}

template <uint32_t T>
__device__ __forceinline__ float apply_sub_q8(const Dec32& o, const int32_t* xi, const Q8Meta& m, float acc) {
    return fmaf(m.d, sub_dot_r<T>(o, xi, m), acc);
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

__device__ __forceinline__ void q8_quant_warp_sub(float v, int lane, int8_t* q_out, Q8Meta* m_out) {
    float amax = fabsf(v);
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, sh));
    const float d_q = __fdiv_rn(amax, 127.0f);
    const int32_t qi = (d_q > 0.0f) ? max(-127, min(127, __float2int_rn(__fdiv_rn(v, d_q)))) : 0;
    q_out[lane] = static_cast<int8_t>(qi);
    int32_t hsum = qi;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, off);
    const int32_t s0 = __shfl_sync(0xFFFFFFFFu, hsum, 0);
    const int32_t s1 = __shfl_sync(0xFFFFFFFFu, hsum, 16);
    if (lane == 0) *m_out = {d_q, static_cast<int16_t>(s0), static_cast<int16_t>(s1)};
}

struct RmsNormQ8Args {
    const float* x;
    const float* w;  // nullptr: unit weight
    float* y;
    int8_t* xq;
    Q8Meta* meta;
    int d;
    float eps;
    float* res_io = nullptr;       // when non-null: res_io[i] += add_y[i] in place before norm
    const float* add_y = nullptr;  // residual delta added to res_io
};

template <bool AddRes>
__device__ __forceinline__ float rmsnorm_load_elem(const RmsNormQ8Args& a, int64_t off_b, int idx) {
    if constexpr (AddRes) {
        const float v = a.res_io[off_b + idx] + a.add_y[off_b + idx];
        a.res_io[off_b + idx] = v;
        return v;
    }
    return a.x[off_b + idx];
}

constexpr int kRmsCacheSubs = 128;  // d <= 4096 stays in registers (one global read)

// Fused [optional residual add +] RMSNorm + Q8_1 quantization, NWarps warps per row (bit-identical per NWarps).
template <bool AddRes, int NWarps>
__global__ void k_rmsnorm_q8_t(RmsNormQ8Args a) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t off_b = static_cast<int64_t>(b) * a.d;
    const int subs = a.d >> 5;
    float cached[kRmsCacheSubs / NWarps];
    const bool use_cache = (subs <= kRmsCacheSubs);
    float ss = 0.0f;
    if (use_cache) {
        int slot = 0;
        for (int sub = warp; sub < subs; sub += NWarps) {
            const float v = rmsnorm_load_elem<AddRes>(a, off_b, sub * 32 + lane);
            cached[slot++] = v;
            ss = fmaf(v, v, ss);
        }
    } else {
        for (int i = tid; i < a.d; i += NWarps * 32) {
            const float v = rmsnorm_load_elem<AddRes>(a, off_b, i);
            ss = fmaf(v, v, ss);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float wsum[NWarps];
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < NWarps; ++k) tot += wsum[k];
        wsum[0] = rsqrtf(tot / static_cast<float>(a.d) + a.eps);
    }
    __syncthreads();
    const float inv = wsum[0];
    const float* src = AddRes ? (a.res_io + off_b) : (a.x + off_b);
    float* yb = a.y + off_b;
    int8_t* xqb = a.xq + off_b;
    Q8Meta* mb = a.meta + static_cast<int64_t>(b) * subs;
    int slot = 0;
    for (int sub = warp; sub < subs; sub += NWarps) {
        const int idx = sub * 32 + lane;
        const float raw_x = use_cache ? cached[slot++] : src[idx];
        const float v = raw_x * inv * (a.w ? a.w[idx] : 1.0f);
        yb[idx] = v;
        q8_quant_warp_sub(v, lane, xqb + sub * 32, mb + sub);
    }
}

inline void launch_rmsnorm_q8(const RmsNormQ8Args& a, int nb, cudaStream_t st) {
    const bool add = (a.res_io && a.add_y);
    if (a.d > 2048) {
        if (add)
            k_rmsnorm_q8_t<true, 16><<<nb, 512, 0, st>>>(a);
        else
            k_rmsnorm_q8_t<false, 16><<<nb, 512, 0, st>>>(a);
    } else if (add) {
        k_rmsnorm_q8_t<true, 8><<<nb, 256, 0, st>>>(a);
    } else {
        k_rmsnorm_q8_t<false, 8><<<nb, 256, 0, st>>>(a);
    }
}

}  // namespace tona::cuda::kern
