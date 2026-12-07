// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared CUDA quant lookup tables and bit-exact F32 dequantization kernels matching engine/model/quant.cpp.
// Explicit __fmul_rn / __fsub_rn prevent NVCC FMA contraction from diverging from -ffp-contract=off on CPU.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "model/quant_tables.h"

namespace tona::cuda_m0 {

#define M0_CHECK(x)                                                                               \
    do {                                                                                          \
        cudaError_t err_ = (x);                                                                   \
        if (err_ != cudaSuccess) {                                                                \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(err_)); \
            exit(2);                                                                              \
        }                                                                                         \
    } while (0)

__device__ __constant__ uint64_t c_iq2xxs_grid[256];
__device__ __constant__ uint64_t c_iq2s_grid[1024];
__device__ __constant__ uint32_t c_iq3xxs_grid[256];
__device__ __constant__ uint32_t c_iq3s_grid[512];
__device__ __constant__ uint8_t c_ksigns[128];
__device__ __constant__ int8_t c_kvalues[16];
__device__ __constant__ uint64_t c_kmask3[128];

inline void upload_quant_tables() {
    static bool done = false;
    if (done) return;
    using namespace tona::tables;
    M0_CHECK(cudaMemcpyToSymbol(c_iq2xxs_grid, iq2xxs_grid, sizeof(iq2xxs_grid)));
    M0_CHECK(cudaMemcpyToSymbol(c_iq2s_grid, iq2s_grid, sizeof(iq2s_grid)));
    M0_CHECK(cudaMemcpyToSymbol(c_iq3xxs_grid, iq3xxs_grid, sizeof(iq3xxs_grid)));
    M0_CHECK(cudaMemcpyToSymbol(c_iq3s_grid, iq3s_grid, sizeof(iq3s_grid)));
    M0_CHECK(cudaMemcpyToSymbol(c_ksigns, ksigns_iq2xs, sizeof(ksigns_iq2xs)));
    M0_CHECK(cudaMemcpyToSymbol(c_kvalues, kvalues_iq4nl, sizeof(kvalues_iq4nl)));
    uint64_t m3[128];
    for (int i = 0; i < 128; ++i) {
        uint64_t mk = 0;
        const uint8_t s = ksigns_iq2xs[i];
        for (int j = 0; j < 8; ++j) {
            if ((s >> j) & 1u) mk |= 0xffull << (8 * j);
        }
        m3[i] = mk;
    }
    M0_CHECK(cudaMemcpyToSymbol(c_kmask3, m3, sizeof(m3)));
    done = true;
}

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

__global__ void k_deq_f16(const uint8_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fp16_bits_to_f32(ld_u16(src + 2 * i));
}

__global__ void k_deq_bf16(const uint8_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_bits_to_f32(ld_u16(src + 2 * i));
}

__global__ void k_deq_q8_0(const uint8_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* b = src + (i / 32) * 34;
    const float d = fp16_bits_to_f32(ld_u16(b));
    const int8_t q = static_cast<int8_t>(b[2 + (i & 31)]);
    dst[i] = __fmul_rn(static_cast<float>(q), d);
}

__global__ void k_deq_q2_0(const uint8_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* b = src + (i / 64) * 18;
    const int j = i & 63;
    const float d = fp16_bits_to_f32(ld_u16(b));
    const int q = (b[2 + j / 4] >> ((j & 3) * 2)) & 3;
    dst[i] = __fmul_rn(static_cast<float>(q - 1), d);
}

__global__ void k_deq_q4_k(const uint8_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* b = src + (i / 256) * 144;
    const int off = i & 255;
    const int is = off / 32;
    const int grp = off / 64;
    const int l = off & 31;
    const int hi = (off >> 5) & 1;
    int sc = 0;
    int mn = 0;
    scale_min_k4(is, b + 4, sc, mn);
    const float d1 = __fmul_rn(fp16_bits_to_f32(ld_u16(b)), static_cast<float>(sc));
    const float m1 = __fmul_rn(fp16_bits_to_f32(ld_u16(b + 2)), static_cast<float>(mn));
    const uint8_t qb = b[16 + grp * 32 + l];
    const int q = hi ? (qb >> 4) : (qb & 0xF);
    dst[i] = __fsub_rn(__fmul_rn(d1, static_cast<float>(q)), m1);
}

__global__ void k_deq_q6_k(const uint8_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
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
    const int hi_bits = (qh[l] >> (2 * qidx)) & 3;
    const int q = (lo_nib | (hi_bits << 4)) - 32;
    const int is = l / 16;
    const float d = fp16_bits_to_f32(ld_u16(b + 208));
    dst[i] = __fmul_rn(__fmul_rn(d, static_cast<float>(sc[is + 2 * qidx])), static_cast<float>(q));
}

__global__ void k_deq_iq4_nl(const uint8_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* b = src + (i / 32) * 18;
    const int off = i & 31;
    const float d = fp16_bits_to_f32(ld_u16(b));
    const uint8_t qb = b[2 + (off & 15)];
    const int idx = (off < 16) ? (qb & 0xF) : (qb >> 4);
    dst[i] = __fmul_rn(d, static_cast<float>(c_kvalues[idx]));
}

__global__ void k_deq_iq4_xs(const uint8_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* b = src + (i / 256) * 136;
    const int off = i & 255;
    const int ib = off / 32;
    const int sub = off & 31;
    const uint16_t sh = ld_u16(b + 2);
    const int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = __fmul_rn(fp16_bits_to_f32(ld_u16(b)), static_cast<float>(ls - 32));
    const uint8_t qb = b[8 + ib * 16 + (sub & 15)];
    const int idx = (sub < 16) ? (qb & 0xF) : (qb >> 4);
    dst[i] = __fmul_rn(dl, static_cast<float>(c_kvalues[idx]));
}

__global__ void k_deq_iq2_xxs(const uint8_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* b = src + (i / 256) * 66;
    const int off = i & 255;
    const int ib32 = off / 32;
    const int l = (off & 31) / 8;
    const int j = off & 7;
    const uint32_t a0 = ld_u32_a2(b + 2 + 8 * ib32);
    const uint32_t a1 = ld_u32_a2(b + 6 + 8 * ib32);
    const float d = fp16_bits_to_f32(ld_u16(b));
    const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(a1 >> 28))), 0.25f);
    const uint64_t g = c_iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
    const uint8_t gv = static_cast<uint8_t>((g >> (8 * j)) & 0xFFu);
    const uint8_t sg = c_ksigns[(a1 >> (7 * l)) & 127u];
    const float sign = (sg & (1u << j)) ? -1.0f : 1.0f;
    dst[i] = __fmul_rn(__fmul_rn(db, static_cast<float>(gv)), sign);
}

__global__ void k_deq_iq2_s(const uint8_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* b = src + (i / 256) * 82;
    const int off = i & 255;
    const int ib32 = off / 32;
    const int l = (off & 31) / 8;
    const int j = off & 7;
    const float d = fp16_bits_to_f32(ld_u16(b));
    const int sc_byte = b[74 + ib32];
    const int sc = (l < 2) ? (sc_byte & 0xF) : (sc_byte >> 4);
    const float dl = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(sc))), 0.25f);
    const int q_idx = b[2 + 4 * ib32 + l] | ((static_cast<int>(b[66 + ib32]) << (8 - 2 * l)) & 0x300);
    const uint64_t g = c_iq2s_grid[q_idx];
    const uint8_t gv = static_cast<uint8_t>((g >> (8 * j)) & 0xFFu);
    const uint8_t sg = b[34 + 4 * ib32 + l];
    const float sign = (sg & (1u << j)) ? -1.0f : 1.0f;
    dst[i] = __fmul_rn(__fmul_rn(dl, static_cast<float>(gv)), sign);
}

__global__ void k_deq_iq3_xxs(const uint8_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* b = src + (i / 256) * 98;
    const int off = i & 255;
    const int ib32 = off / 32;
    const int l = (off & 31) / 8;
    const int j = off & 7;
    const uint32_t aux = ld_u32_a2(b + 66 + 4 * ib32);
    const float d = fp16_bits_to_f32(ld_u16(b));
    const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(aux >> 28))), 0.5f);
    const uint8_t qidx = b[2 + 8 * ib32 + 2 * l + (j >> 2)];
    const uint32_t g = c_iq3xxs_grid[qidx];
    const uint8_t gv = static_cast<uint8_t>((g >> (8 * (j & 3))) & 0xFFu);
    const uint8_t sg = c_ksigns[(aux >> (7 * l)) & 127u];
    const float sign = (sg & (1u << j)) ? -1.0f : 1.0f;
    dst[i] = __fmul_rn(__fmul_rn(db, static_cast<float>(gv)), sign);
}

__global__ void k_deq_iq3_s(const uint8_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* b = src + (i / 256) * 110;
    const int off = i & 255;
    const int ib32 = off / 32;
    const int l = (off & 31) / 8;
    const int j = off & 7;
    const float d = fp16_bits_to_f32(ld_u16(b));
    const uint8_t sc_byte = b[106 + ib32 / 2];
    const int sc = (ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0xF);
    const float db = __fmul_rn(d, static_cast<float>(1 + 2 * sc));
    const uint8_t qh = b[66 + ib32];
    const int shift = (j < 4) ? (8 - 2 * l) : (7 - 2 * l);
    const int qidx = b[2 + 8 * ib32 + 2 * l + (j >> 2)] | ((static_cast<int>(qh) << shift) & 256);
    const uint32_t g = c_iq3s_grid[qidx];
    const uint8_t gv = static_cast<uint8_t>((g >> (8 * (j & 3))) & 0xFFu);
    const uint8_t sg = b[74 + 4 * ib32 + l];
    const float sign = (sg & (1u << j)) ? -1.0f : 1.0f;
    dst[i] = __fmul_rn(__fmul_rn(db, static_cast<float>(gv)), sign);
}

inline void launch_dequant_f32(uint32_t type, const uint8_t* src, float* dst, int n) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    switch (type) {
        case 1:
            k_deq_f16<<<blocks, threads>>>(src, dst, n);
            break;
        case 30:
            k_deq_bf16<<<blocks, threads>>>(src, dst, n);
            break;
        case 8:
            k_deq_q8_0<<<blocks, threads>>>(src, dst, n);
            break;
        case 42:
            k_deq_q2_0<<<blocks, threads>>>(src, dst, n);
            break;
        case 12:
            k_deq_q4_k<<<blocks, threads>>>(src, dst, n);
            break;
        case 14:
            k_deq_q6_k<<<blocks, threads>>>(src, dst, n);
            break;
        case 20:
            k_deq_iq4_nl<<<blocks, threads>>>(src, dst, n);
            break;
        case 23:
            k_deq_iq4_xs<<<blocks, threads>>>(src, dst, n);
            break;
        case 16:
            k_deq_iq2_xxs<<<blocks, threads>>>(src, dst, n);
            break;
        case 22:
            k_deq_iq2_s<<<blocks, threads>>>(src, dst, n);
            break;
        case 18:
            k_deq_iq3_xxs<<<blocks, threads>>>(src, dst, n);
            break;
        case 21:
            k_deq_iq3_s<<<blocks, threads>>>(src, dst, n);
            break;
        default:
            fprintf(stderr, "unsupported type %u\n", type);
            exit(3);
    }
}

}  // namespace tona::cuda_m0
