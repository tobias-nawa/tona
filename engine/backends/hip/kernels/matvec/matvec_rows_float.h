// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Row functions of the float path: one wave computes the dot product of one row with x, the result is in all lanes.
// The single kernels and the chain use the same functions so that both compute bit-identically.
// Part of matvec_dev.h; do not include on its own.
#pragma once

#include "backends/hip/kernels/matvec/matvec_dot_sub.h"
#include "backends/hip/kernels/matvec/matvec_tables.h"

namespace tona::gpu {
namespace {

// Without staging: each lane reads its own sub-block byte by byte (few useful bytes per load instruction).
template <uint32_t T>
__device__ __forceinline__ float row_direct(const uint8_t* row, const float* xs, int in, int lane) {
    float s = 0;
    for (int sub = lane; sub < in / 32; sub += WAVE) s += dot_sub<T>(row, sub, xs + sub * 32);
    return wave_sum(s);
}

// Via LDS: the wave copies a piece of the row (whole blocks) contiguously with 16-byte accesses into its LDS buffer
// and unpacks there. The source is rounded down to 16 bytes; reads reach up to 15 bytes before and STAGE_PAD bytes
// behind the piece (weight buffers need kMatvecReadPad at their end).
constexpr int STAGE_BYTES = 1024;
constexpr int STAGE_PAD = 32;
template <uint32_t T>
__device__ __forceinline__ float row_staged(const uint8_t* row, const float* xs, int in, int lane, uint8_t* lds) {
    constexpr int bb = blk_bytes<T>(), be = blk_elems<T>();
    constexpr int per_chunk = STAGE_BYTES / bb;
    const int nblocks = in / be;
    float s = 0;
    for (int b0 = 0; b0 < nblocks; b0 += per_chunk) {
        const int nb = min(per_chunk, nblocks - b0);
        const uint8_t* src = row + (size_t)b0 * bb;
        const uintptr_t a = reinterpret_cast<uintptr_t>(src);
        const uint4* s16 = reinterpret_cast<const uint4*>(a & ~(uintptr_t)15);
        const int off = (int)(a & 15), n16 = (off + nb * bb + 15) / 16;
        uint4* d16 = reinterpret_cast<uint4*>(lds);
        for (int i = lane; i < n16; i += WAVE) d16[i] = s16[i];
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        const float* xb = xs + (size_t)b0 * be;
        for (int sub = lane; sub < nb * be / 32; sub += WAVE) s += dot_sub<T>(lds + off, sub, xb + sub * 32);
        __builtin_amdgcn_wave_barrier();  // overwrite the buffer only after all lanes have read it
    }
    return wave_sum(s);
}

#ifndef TONA_MATVEC_STAGED
#define TONA_MATVEC_STAGED \
    0  // measured 2026-10-23 (research/measurements/2026-10-22-matvec.md): not faster, compute-bound
#endif

// One LDS buffer per wave; the kernel declares it once (STAGE_DECL) and passes it down.
constexpr int STAGE_WAVE = STAGE_BYTES + 16 + STAGE_PAD;
#define STAGE_DECL                                                                         \
    __shared__ __attribute__((aligned(16))) uint8_t stage_all[ROWS_PER_BLOCK][STAGE_WAVE]; \
    uint8_t* const stage = stage_all[threadIdx.x / WAVE]

template <uint32_t T>
__device__ __forceinline__ float row_generic(const uint8_t* row, const float* xs, int in, int lane, uint8_t* stage) {
    if constexpr (TONA_MATVEC_STAGED && T != 0 && T != 1 && T != 30)
        return row_staged<T>(row, xs, in, lane, stage);
    else
        return row_direct<T>(row, xs, in, lane);
}

// Arguments for multi-token F32/BF16 row dot products (matches Q8RowArgs).
struct FloatRowArgs {
    const uint8_t* w;
    const float* x;
    int in, lane, nb;
    int64_t xb;
    uint32_t mask;
};

__device__ __forceinline__ float f32_accum(float acc, float4 w, float4 x) {
    acc = fmaf(w.x, x.x, acc);
    acc = fmaf(w.y, x.y, acc);
    acc = fmaf(w.z, x.z, acc);
    return fmaf(w.w, x.w, acc);
}

template <int G>
__device__ __forceinline__ float f32_chunk_token(const float4* x4, const float4 (&wv)[G], int c0, int n_chunks,
                                                 float acc) {
    float4 xv[G];
#pragma unroll
    for (int g = 0; g < G; g++)
        if (c0 + g * WAVE < n_chunks) xv[g] = x4[c0 + g * WAVE];
#pragma unroll
    for (int g = 0; g < G; g++)
        if (c0 + g * WAVE < n_chunks) acc = f32_accum(acc, wv[g], xv[g]);
    return acc;
}

// F32: coalesced float4 loads (512 contiguous bytes per wave), reading weights once for all active tokens in a pass.
// Fixed G = 4 and explicit fmaf across all pass widths guarantee bit-identical output from width 1 to 8 while hiding
// VRAM latency with four 16-byte weight loads in flight per lane.
template <int NB>
__device__ __forceinline__ void row_f32_multi(const FloatRowArgs& a, float (&s)[NB]) {
    constexpr int G = 4;
    const float4* row = reinterpret_cast<const float4*>(a.w);
    const int n_chunks = a.in / 4;
#pragma unroll
    for (int b = 0; b < NB; b++) s[b] = 0;
    for (int c0 = a.lane; c0 < n_chunks; c0 += G * WAVE) {
        float4 wv[G];
#pragma unroll
        for (int g = 0; g < G; g++)
            if (c0 + g * WAVE < n_chunks) wv[g] = row[c0 + g * WAVE];
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if (b >= a.nb || !(a.mask >> b & 1)) continue;
            s[b] = f32_chunk_token<G>(reinterpret_cast<const float4*>(a.x + b * a.xb), wv, c0, n_chunks, s[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < NB; b++)
        if (b < a.nb && (a.mask >> b & 1)) s[b] = wave_sum(s[b]);
}

__device__ __forceinline__ float row_f32(const uint8_t* w, const float* x, int in, int lane) {
    float s[1];
    row_f32_multi<1>({w, x, in, lane, 1, 0, 1u}, s);
    return s[0];
}

__device__ __forceinline__ float bf16_accum(float acc, uint4 v, float4 x0, float4 x1) {
    const float xc[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; k++) {
        acc = fmaf(__uint_as_float(u[k] << 16), xc[2 * k], acc);
        acc = fmaf(__uint_as_float(u[k] & 0xffff0000u), xc[2 * k + 1], acc);
    }
    return acc;
}

template <int G>
__device__ __forceinline__ float bf16_chunk_token(const float4* x4, const uint4 (&v)[G], int c0, int n_chunks,
                                                  float acc) {
    float4 x0[G], x1[G];
#pragma unroll
    for (int g = 0; g < G; g++) {
        if (c0 + g * WAVE < n_chunks) {
            const int c = c0 + g * WAVE;
            x0[g] = x4[2 * c], x1[g] = x4[2 * c + 1];
        }
    }
#pragma unroll
    for (int g = 0; g < G; g++)
        if (c0 + g * WAVE < n_chunks) acc = bf16_accum(acc, v[g], x0[g], x1[g]);
    return acc;
}

// BF16: each lane reads 16 bytes (8 values) at a time, a wave reads 512 contiguous bytes.
// Load G = 4 chunks per lane first (research/measurements/2026-10-25-hc-matvec.md: -2.1 % at width 1, -0.7 % at 4),
// reusing every weight load across active tokens in multi-token verify passes with explicit fmaf for bit-identity.
#ifndef ROWBF16_G
#define ROWBF16_G 4
#endif
template <int NB>
__device__ __forceinline__ void row_bf16_multi(const FloatRowArgs& a, float (&s)[NB]) {
    constexpr int G = ROWBF16_G;
    const uint4* row = reinterpret_cast<const uint4*>(a.w);
    const int n_chunks = a.in / 8;
#pragma unroll
    for (int b = 0; b < NB; b++) s[b] = 0;
    for (int c0 = a.lane; c0 < n_chunks; c0 += G * WAVE) {
        uint4 v[G];
#pragma unroll
        for (int g = 0; g < G; g++)
            if (c0 + g * WAVE < n_chunks) v[g] = row[c0 + g * WAVE];
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if (b >= a.nb || !(a.mask >> b & 1)) continue;
            s[b] = bf16_chunk_token<G>(reinterpret_cast<const float4*>(a.x + b * a.xb), v, c0, n_chunks, s[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < NB; b++)
        if (b < a.nb && (a.mask >> b & 1)) s[b] = wave_sum(s[b]);
}

__device__ __forceinline__ float row_bf16(const uint8_t* w, const float* x, int in, int lane) {
    float s[1];
    row_bf16_multi<1>({w, x, in, lane, 1, 0, 1u}, s);
    return s[0];
}

// Q6_K: 16 lanes per super-block; lane l handles positions 2l, 2l+1 in all four parts of both halves (16 values)
// with 16-bit reads. A wave computes two super-blocks at once.
__device__ __forceinline__ float row_q6k(const uint8_t* row, const float* xs, int in, int lane) {
    const int nb = in / 256;
    const int l = 2 * (lane % 16);
    float s = 0;
    for (int sb = lane / 16; sb < nb; sb += 2) {
        const uint8_t* b = row + sb * 210;
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(b);
        const float d = h2f(b + 208);
        const float* xb = xs + sb * 256;
#pragma unroll
        for (int n = 0; n < 2; n++) {
            const uint16_t ql0 = b16[(64 * n + l) / 2], ql1 = b16[(64 * n + 32 + l) / 2];
            const uint16_t qh = b16[(128 + 32 * n + l) / 2];
            const int8_t* scb = reinterpret_cast<const int8_t*>(b + 192 + 8 * n);
#pragma unroll
            for (int part = 0; part < 4; part++) {
                const int half = l / 16;
                const float sc = scb[2 * part + half];
                float acc = 0;
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    const int lo = part & 1 ? (ql1 >> (8 * k)) & 0xff : (ql0 >> (8 * k)) & 0xff;
                    const int nib = part >= 2 ? lo >> 4 : lo & 0xf;
                    const int hi = ((qh >> (8 * k)) >> (2 * part)) & 3;
                    acc += (float)((nib | (hi << 4)) - 32) * xb[128 * n + 32 * part + l + k];
                }
                s += d * sc * acc;
            }
        }
    }
    return wave_sum(s);
}

}  // namespace
}  // namespace tona::gpu
