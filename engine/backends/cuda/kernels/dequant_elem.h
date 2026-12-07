// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Constant-memory quant lookup tables and bit-exact per-element F32 dequantizers for CUDA embedding lookup.
// Explicit __fmul_rn / __fsub_rn / __fadd_rn keep rounding identical to engine/model/quant.cpp (-ffp-contract=off).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "gguf/quant_tables.h"
#include "gguf/quant_tables_iq1s.h"
#include "gguf/quant_tables_iq2xs.h"

namespace tona::cuda::kern {

template <typename T, size_t N>
struct DevTbl {
    T v[N];
};

template <typename T, size_t N>
constexpr DevTbl<T, N> to_dev_tbl(const T (&src)[N]) {
    DevTbl<T, N> a{};
    for (size_t i = 0; i < N; ++i) a.v[i] = src[i];
    return a;
}

constexpr DevTbl<uint64_t, 128> make_kmask3() {
    DevTbl<uint64_t, 128> m{};
    for (int i = 0; i < 128; ++i) {
        uint64_t mk = 0;
        const uint8_t s = tona::tables::ksigns_iq2xs[i];
        for (int j = 0; j < 8; ++j) {
            if ((s >> j) & 1u) mk |= 0xffull << (8 * j);
        }
        m.v[i] = mk;
    }
    return m;
}

// Compile-time device constant LUTs (zero cudaMemcpyToSymbol, zero cross-TU symbol collisions).
__device__ constexpr DevTbl<uint64_t, 256> c_iq2xxs_grid = to_dev_tbl(tona::tables::iq2xxs_grid);
__device__ constexpr DevTbl<uint64_t, 512> c_iq2xs_grid = to_dev_tbl(tona::tables::iq2xs_grid);
__device__ constexpr DevTbl<uint64_t, 2048> c_iq1s_grid = to_dev_tbl(tona::tables::iq1s_grid);
__device__ constexpr DevTbl<uint64_t, 1024> c_iq2s_grid = to_dev_tbl(tona::tables::iq2s_grid);
__device__ constexpr DevTbl<uint32_t, 256> c_iq3xxs_grid = to_dev_tbl(tona::tables::iq3xxs_grid);
__device__ constexpr DevTbl<uint32_t, 512> c_iq3s_grid = to_dev_tbl(tona::tables::iq3s_grid);
__device__ constexpr DevTbl<uint8_t, 128> c_ksigns = to_dev_tbl(tona::tables::ksigns_iq2xs);
__device__ constexpr DevTbl<int8_t, 16> c_kvalues = to_dev_tbl(tona::tables::kvalues_iq4nl);
__device__ constexpr DevTbl<uint64_t, 128> c_kmask3 = make_kmask3();

__host__ __device__ constexpr uint32_t pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint4 iq4nl_lut() {
    using tona::tables::kvalues_iq4nl;
    constexpr uint32_t w0 = pack4_i8(kvalues_iq4nl[0], kvalues_iq4nl[1], kvalues_iq4nl[2], kvalues_iq4nl[3]);
    constexpr uint32_t w1 = pack4_i8(kvalues_iq4nl[4], kvalues_iq4nl[5], kvalues_iq4nl[6], kvalues_iq4nl[7]);
    constexpr uint32_t w2 = pack4_i8(kvalues_iq4nl[8], kvalues_iq4nl[9], kvalues_iq4nl[10], kvalues_iq4nl[11]);
    constexpr uint32_t w3 = pack4_i8(kvalues_iq4nl[12], kvalues_iq4nl[13], kvalues_iq4nl[14], kvalues_iq4nl[15]);
    return make_uint4(w0, w1, w2, w3);
}

static inline void upload_quant_tables() {}

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) { return __half2float(__ushort_as_half(bits)); }

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& sc, int& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float deq_elem_q4_k(const uint8_t* src, int i) {
    const uint8_t* b = src + (i / 256) * 144;
    const int off = i & 255;
    int sc = 0;
    int mn = 0;
    scale_min_k4(off / 32, b + 4, sc, mn);
    const float d1 = __fmul_rn(fp16_bits_to_f32(ld_u16(b)), static_cast<float>(sc));
    const float m1 = __fmul_rn(fp16_bits_to_f32(ld_u16(b + 2)), static_cast<float>(mn));
    const uint8_t qb = b[16 + (off / 64) * 32 + (off & 31)];
    const int q = ((off >> 5) & 1) ? (qb >> 4) : (qb & 0xF);
    return __fsub_rn(__fmul_rn(d1, static_cast<float>(q)), m1);
}

__device__ __forceinline__ float deq_elem_q5_k(const uint8_t* src, int i) {
    const uint8_t* b = src + (i / 256) * 176;
    const int off = i & 255;
    const int ib = off / 32;
    const int l = off & 31;
    int sc = 0;
    int mn = 0;
    scale_min_k4(ib, b + 4, sc, mn);
    const float d1 = __fmul_rn(fp16_bits_to_f32(ld_u16(b)), static_cast<float>(sc));
    const float m1 = __fmul_rn(fp16_bits_to_f32(ld_u16(b + 2)), static_cast<float>(mn));
    const uint8_t qb = b[48 + (off / 64) * 32 + l];
    const int lo = (ib & 1) ? (qb >> 4) : (qb & 0xF);
    const int hi = ((b[16 + l] >> ib) & 1) ? 16 : 0;
    return __fsub_rn(__fmul_rn(d1, static_cast<float>(lo + hi)), m1);
}

__device__ __forceinline__ float deq_elem_q6_k(const uint8_t* src, int i) {
    const uint8_t* b = src + (i / 256) * 210;
    const int off = i & 255;
    const int half = off / 128;
    const int rem = off & 127;
    const int qidx = rem / 32;
    const int l = rem & 31;
    const uint8_t* ql = b + half * 64;
    const uint8_t* qh = b + 128 + half * 32;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + half * 8;
    const int lo_byte = ql[l + ((qidx & 1) ? 32 : 0)];
    const int lo_nib = (qidx >= 2) ? (lo_byte >> 4) : (lo_byte & 0xF);
    const int q = (lo_nib | (((qh[l] >> (2 * qidx)) & 3) << 4)) - 32;
    const float d = fp16_bits_to_f32(ld_u16(b + 208));
    return __fmul_rn(__fmul_rn(d, static_cast<float>(sc[l / 16 + 2 * qidx])), static_cast<float>(q));
}

__device__ __forceinline__ float deq_elem_iq2_xxs(const uint8_t* src, int i) {
    const uint8_t* b = src + (i / 256) * 66;
    const int off = i & 255;
    const int ib32 = off / 32;
    const int l = (off & 31) / 8;
    const int j = off & 7;
    const uint32_t a0 = ld_u32_a2(b + 2 + 8 * ib32);
    const uint32_t a1 = ld_u32_a2(b + 6 + 8 * ib32);
    const float db =
        __fmul_rn(__fmul_rn(fp16_bits_to_f32(ld_u16(b)), __fadd_rn(0.5f, static_cast<float>(a1 >> 28))), 0.25f);
    const uint64_t g = c_iq2xxs_grid.v[(a0 >> (8 * l)) & 0xFFu];
    const uint8_t gv = static_cast<uint8_t>((g >> (8 * j)) & 0xFFu);
    const float sign = (c_ksigns.v[(a1 >> (7 * l)) & 127u] & (1u << j)) ? -1.0f : 1.0f;
    return __fmul_rn(__fmul_rn(db, static_cast<float>(gv)), sign);
}

__device__ __forceinline__ float deq_elem_iq2_xs(const uint8_t* src, int i) {
    const uint8_t* b = src + (i / 256) * 74;
    const int off = i & 255;
    const int ib32 = off / 32;
    const int l = (off & 31) / 8;
    const int j = off & 7;
    const int sc = (l < 2) ? (b[66 + ib32] & 0xF) : (b[66 + ib32] >> 4);
    const float db = __fmul_rn(__fmul_rn(fp16_bits_to_f32(ld_u16(b)), __fadd_rn(0.5f, static_cast<float>(sc))), 0.25f);
    const uint32_t q = ld_u16(b + 2 + 2 * (4 * ib32 + l));
    const uint8_t gv = static_cast<uint8_t>((c_iq2xs_grid.v[q & 511] >> (8 * j)) & 0xFFu);
    const float sign = (c_ksigns.v[q >> 9] & (1u << j)) ? -1.0f : 1.0f;
    return __fmul_rn(__fmul_rn(db, static_cast<float>(gv)), sign);
}

// IQ1_S: dl (grid + delta) with dl = d (2 scale + 1), delta = +-0.125 from qh bit 15 (ggml dequantize_row_iq1_s)
__device__ __forceinline__ float deq_elem_iq1_s(const uint8_t* src, int i) {
    const uint8_t* b = src + (i / 256) * 50;
    const int off = i & 255;
    const int ib = off / 32;
    const int l = (off & 31) / 8;
    const int j = off & 7;
    const uint32_t qh = ld_u16(b + 34 + 2 * ib);
    const float dl = __fmul_rn(fp16_bits_to_f32(ld_u16(b)), static_cast<float>(2 * ((qh >> 12) & 7) + 1));
    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    const uint32_t idx = b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
    const int8_t gv = static_cast<int8_t>((c_iq1s_grid.v[idx] >> (8 * j)) & 0xFFu);
    return __fmul_rn(dl, __fadd_rn(static_cast<float>(gv), delta));
}

__device__ __forceinline__ float deq_elem_iq1_m(const uint8_t* src, int i) {
    const uint8_t* b = src + (i / 256) * 56;
    const int off = i & 255;
    const int ib = off / 32;
    const int l = (off & 31) / 8;
    const int j = off & 7;
    const uint32_t s0 = ld_u16(b + 48), s1 = ld_u16(b + 50), s2 = ld_u16(b + 52), s3 = ld_u16(b + 54);
    const uint16_t d16 =
        static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
    const uint32_t sc = ld_u16(b + 48 + 2 * (ib >> 1)) >> (6 * (ib & 1) + (l < 2 ? 0 : 3));
    const float dl = __fmul_rn(fp16_bits_to_f32(d16), static_cast<float>(2 * static_cast<int>(sc & 7u) + 1));
    const uint32_t qh = ld_u16(b + 32 + 2 * ib);
    const uint32_t qhb = (l < 2) ? (qh & 0xFFu) : (qh >> 8);
    const uint32_t idx = b[4 * ib + l] | ((qhb << (8 - 4 * (l & 1))) & 0x700u);
    const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
    const int8_t gv = static_cast<int8_t>((c_iq1s_grid.v[idx] >> (8 * j)) & 0xFFu);
    return __fmul_rn(dl, __fadd_rn(static_cast<float>(gv), delta));
}

__device__ __forceinline__ float deq_elem_iq2_s(const uint8_t* src, int i) {
    const uint8_t* b = src + (i / 256) * 82;
    const int off = i & 255;
    const int ib32 = off / 32;
    const int l = (off & 31) / 8;
    const int j = off & 7;
    const int sc = (l < 2) ? (b[74 + ib32] & 0xF) : (b[74 + ib32] >> 4);
    const float dl = __fmul_rn(__fmul_rn(fp16_bits_to_f32(ld_u16(b)), __fadd_rn(0.5f, static_cast<float>(sc))), 0.25f);
    const int q_idx = b[2 + 4 * ib32 + l] | ((static_cast<int>(b[66 + ib32]) << (8 - 2 * l)) & 0x300);
    const uint8_t gv = static_cast<uint8_t>((c_iq2s_grid.v[q_idx] >> (8 * j)) & 0xFFu);
    const float sign = (b[34 + 4 * ib32 + l] & (1u << j)) ? -1.0f : 1.0f;
    return __fmul_rn(__fmul_rn(dl, static_cast<float>(gv)), sign);
}

__device__ __forceinline__ float deq_elem_iq3_xxs(const uint8_t* src, int i) {
    const uint8_t* b = src + (i / 256) * 98;
    const int off = i & 255;
    const int ib32 = off / 32;
    const int l = (off & 31) / 8;
    const int j = off & 7;
    const uint32_t aux = ld_u32_a2(b + 66 + 4 * ib32);
    const float db =
        __fmul_rn(__fmul_rn(fp16_bits_to_f32(ld_u16(b)), __fadd_rn(0.5f, static_cast<float>(aux >> 28))), 0.5f);
    const uint32_t g = c_iq3xxs_grid.v[b[2 + 8 * ib32 + 2 * l + (j >> 2)]];
    const uint8_t gv = static_cast<uint8_t>((g >> (8 * (j & 3))) & 0xFFu);
    const float sign = (c_ksigns.v[(aux >> (7 * l)) & 127u] & (1u << j)) ? -1.0f : 1.0f;
    return __fmul_rn(__fmul_rn(db, static_cast<float>(gv)), sign);
}

__device__ __forceinline__ float deq_elem_iq3_s(const uint8_t* src, int i) {
    const uint8_t* b = src + (i / 256) * 110;
    const int off = i & 255;
    const int ib32 = off / 32;
    const int l = (off & 31) / 8;
    const int j = off & 7;
    const int sc = (ib32 & 1) ? (b[106 + ib32 / 2] >> 4) : (b[106 + ib32 / 2] & 0xF);
    const float db = __fmul_rn(fp16_bits_to_f32(ld_u16(b)), static_cast<float>(1 + 2 * sc));
    const int shift = (j < 4) ? (8 - 2 * l) : (7 - 2 * l);
    const int qidx = b[2 + 8 * ib32 + 2 * l + (j >> 2)] | ((static_cast<int>(b[66 + ib32]) << shift) & 256);
    const uint8_t gv = static_cast<uint8_t>((c_iq3s_grid.v[qidx] >> (8 * (j & 3))) & 0xFFu);
    const float sign = (b[74 + 4 * ib32 + l] & (1u << j)) ? -1.0f : 1.0f;
    return __fmul_rn(__fmul_rn(db, static_cast<float>(gv)), sign);
}

__device__ __forceinline__ float deq_elem_iq4(uint32_t type, const uint8_t* src, int i) {
    if (type == 20) {
        const uint8_t* b = src + (i / 32) * 18;
        const int off = i & 31;
        const uint8_t qb = b[2 + (off & 15)];
        return __fmul_rn(fp16_bits_to_f32(ld_u16(b)),
                         static_cast<float>(c_kvalues.v[(off < 16) ? (qb & 0xF) : (qb >> 4)]));
    }
    const uint8_t* b = src + (i / 256) * 136;
    const int off = i & 255;
    const int ib = off / 32;
    const int sub = off & 31;
    const int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 0xF) | (((ld_u16(b + 2) >> (2 * ib)) & 3) << 4);
    const float dl = __fmul_rn(fp16_bits_to_f32(ld_u16(b)), static_cast<float>(ls - 32));
    const uint8_t qb = b[8 + ib * 16 + (sub & 15)];
    return __fmul_rn(dl, static_cast<float>(c_kvalues.v[(sub < 16) ? (qb & 0xF) : (qb >> 4)]));
}

__device__ __forceinline__ float deq_elem_std(uint32_t type, const uint8_t* src, int i) {
    switch (type) {
        case 0:
            return reinterpret_cast<const float*>(src)[i];
        case 1:
            return fp16_bits_to_f32(ld_u16(src + 2 * i));
        case 30:
            return bf16_bits_to_f32(ld_u16(src + 2 * i));
        case 8: {
            const uint8_t* b = src + (i / 32) * 34;
            return __fmul_rn(static_cast<float>(static_cast<int8_t>(b[2 + (i & 31)])), fp16_bits_to_f32(ld_u16(b)));
        }
        case 12:
            return deq_elem_q4_k(src, i);
        case 13:
            return deq_elem_q5_k(src, i);
        case 14:
            return deq_elem_q6_k(src, i);
        default:
            return 0.0f;
    }
}

// Device-side UE4M3 scale byte (half of UE4M3 value, bit-identical to model/quant.cpp and gpu/matvec_q8_nvfp4.h).
__device__ __forceinline__ float ue4m3_half_dev(uint8_t x) {
    const int e = (x >> 3) & 0xF;
    const int m = x & 7;
    const float sub = static_cast<float>(m) * 0x1p-10f;
    const float nrm = static_cast<float>(8 + m) * __uint_as_float(static_cast<uint32_t>(e + 116) << 23);
    return (x == 0x7Fu) ? 0.0f : ((e == 0) ? sub : nrm);
}

__device__ __forceinline__ float deq_elem_nvfp4(const uint8_t* src, int i) {
    static constexpr int8_t kFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const uint8_t* b = src + (i / 64) * 36;
    const int off = i & 63;
    const int sb = off >> 4;
    const int j = off & 15;
    const uint8_t q = b[4 + sb * 8 + (j & 7)];
    const int nib = (j < 8) ? (q & 0x0F) : (q >> 4);
    return __fmul_rn(static_cast<float>(kFp4[nib]), ue4m3_half_dev(b[sb]));
}

__device__ __forceinline__ float deq_elem_iq(uint32_t type, const uint8_t* src, int i) {
    switch (type) {
        case 16:
            return deq_elem_iq2_xxs(src, i);
        case 17:
            return deq_elem_iq2_xs(src, i);
        case 18:
            return deq_elem_iq3_xxs(src, i);
        case 19:
            return deq_elem_iq1_s(src, i);
        case 20:
        case 23:
            return deq_elem_iq4(type, src, i);
        case 21:
            return deq_elem_iq3_s(src, i);
        case 22:
            return deq_elem_iq2_s(src, i);
        case 29:
            return deq_elem_iq1_m(src, i);
        case 40:
            return deq_elem_nvfp4(src, i);
        case 42: {
            const uint8_t* b = src + (i / 64) * 18;
            const int j = i & 63;
            const int q = (b[2 + j / 4] >> ((j & 3) * 2)) & 3;
            return __fmul_rn(static_cast<float>(q - 1), fp16_bits_to_f32(ld_u16(b)));
        }
        default:
            return 0.0f;
    }
}

__device__ __forceinline__ float dequant_elem(uint32_t type, const uint8_t* src, int i) {
    if (type <= 14 || type == 30) return deq_elem_std(type, src, i);
    return deq_elem_iq(type, src, i);
}

__device__ __forceinline__ int32_t apply_sign_mask(uint32_t g, uint32_t m) {
    return static_cast<int32_t>((g ^ m) + (m & 0x01010101u));
}

__device__ __forceinline__ uint32_t sign_mask4(uint32_t s) {
    const uint32_t b = ((s & 0xFu) * 0x00204081u) & 0x01010101u;
    return b * 0xFFu;
}

__device__ __forceinline__ void apply_sign7_pair(uint32_t g0, uint32_t g1, uint32_t s7, int32_t& w0, int32_t& w1) {
    const uint32_t s = s7 | ((__popc(s7) & 1u) << 7);
    w0 = apply_sign_mask(g0, sign_mask4(s));
    w1 = apply_sign_mask(g1, sign_mask4(s >> 4));
}

template <bool Staged>
__device__ __forceinline__ uint32_t ld_iq32(const uint32_t* p, int idx) {
    if constexpr (Staged) return p[idx];
    return __ldg(&p[idx]);
}

template <bool Staged>
__device__ __forceinline__ uint64_t ld_iq64(const uint64_t* p, int idx) {
    if constexpr (Staged) return p[idx];
    return __ldg(&p[idx]);
}

}  // namespace tona::cuda::kern
