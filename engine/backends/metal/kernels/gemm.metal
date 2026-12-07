// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Matrix products of the prefill: Y[t][r] = sum_k W[r][k] X[t][k] for T tokens over any decoded weight type, on the
// 8x8 matrix units (simdgroup_half8x8 inputs with simdgroup_float8x8 accumulation). Storing the 64x32 weight and token
// tiles in half cuts threadgroup memory from 18.4 KB to 9.5 KB (allowing 3 threadgroups per Apple GPU core instead of
// 1), halves shared-memory bandwidth, and eliminates the scalar transpose in gemm_load_x via simdgroup_load transpose.
// Every output element is reduced over K alone, in a fixed order, and never across tokens: a token's result does not
// depend on which other tokens share its tile, so where a prefill is cut does not matter (docs/use/prompt-cache.md).

constant constexpr uint GM = 64;      // weight rows per threadgroup
constant constexpr uint GT = 64;      // tokens per threadgroup
constant constexpr uint GTH = 128;    // threads per threadgroup: 4 simdgroups (4x4 tiles each)
constant constexpr uint GK = 32;      // K per step (keeps threadgroup memory at 10.5 KB -> 3 TGs/core)
constant constexpr uint GS = GK + 8;  // row stride in threadgroup memory (halfs): 16-byte aligned, bank-conflict free

// Keep F32 and Q8_0 in FP32 for deterministic/synthetic tests; Q80H stages Q8_0 in FP16 (gemm_Q80_f16, 3 TGs/core).
struct Q80H {};

template <typename T>
struct GemmElem {
    using type = half;
};
template <>
struct GemmElem<F32> {
    using type = float;
};
template <>
struct GemmElem<Q80> {
    using type = float;
};

// Threadgroup memory of a tile and the source and target row of each of its tokens (-1: no token)
template <typename E = half>
struct GemmTg {
    threadgroup E* ws;  // [row][k]
    threadgroup E* xs;  // [token][k]
    threadgroup int* xr;
    threadgroup int* yr;
};

struct GemmAt {
    uint r0, tid, sg, lane;
    bool contig;  // token j of the tile is row yr[0] + j for all valid j: direct stores
};

#include "gemm_load.metal"

template <typename E>
static inline void gemm_load_x(device const float* x, constant GemmParams& P, uint k0, uint tid, GemmTg<E> m) {
    const uint t = tid >> 1, h16 = tid & 1u;
    const int row = m.xr[t];
    threadgroup vec<E, 4>* dst = (threadgroup vec<E, 4>*)(m.xs + t * GS + (h16 << 4));
    if (row >= 0) {
        device const float4* src = (device const float4*)(x + ulong(row) * P.k + k0 + (h16 << 4));
        dst[0] = vec<E, 4>(src[0]), dst[1] = vec<E, 4>(src[1]), dst[2] = vec<E, 4>(src[2]), dst[3] = vec<E, 4>(src[3]);
    } else {
        dst[0] = vec<E, 4>(0), dst[1] = vec<E, 4>(0), dst[2] = vec<E, 4>(0), dst[3] = vec<E, 4>(0);
    }
}

// The 8x8 result block (rows r ... r + 7, tile tokens j ... j + 7) into y[row][r]; blocks on the edge or with scattered
// rows go through threadgroup memory
template <typename E>
static inline void gemm_store(simdgroup_float8x8 c, device float* y, constant GemmParams& P, uint2 at, GemmTg<E> m,
                              GemmAt a) {
    const uint r = at.x, j = at.y;
    if (a.contig && r + 8 <= P.rows && m.yr[j + 7] >= 0) {
        simdgroup_store(c, y + ulong(m.yr[j]) * P.rows + r, P.rows, ulong2(0, 0), true);
        return;
    }
    threadgroup float* stage = (threadgroup float*)m.ws + a.sg * 64;
    simdgroup_store(c, stage, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = a.lane; e < 64; e += 32) {
        const int row = m.yr[j + e % 8];
        if (r + e / 8 < P.rows && row >= 0) y[ulong(row) * P.rows + r + e / 8] = stage[e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// 4 simdgroups: simdgroup s takes rows (s / 2) * 32 ... + 32 and tokens (s % 2) * 32 ... + 32 of the tile
template <typename T>
static inline void gemm_body(device const uchar* w, device const float* x, device float* y, constant GemmParams& P,
                             GemmTg<typename GemmElem<T>::type> m, GemmAt a) {
    using E = typename GemmElem<T>::type;
    const uint mr = (a.sg / 2) * 32, mt = (a.sg % 2) * 32;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // xr, yr written
    const bool busy = m.xr[mt] >= 0;                  // tokens fill a tile from its start
    for (uint k0 = 0; k0 < P.k; k0 += GK) {
        gemm_load_w<T>(w, P, a.r0, k0, a.tid, m.ws);
        gemm_load_x(x, P, k0, a.tid, m);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; busy && kk < GK; kk += 8) {
            simdgroup_matrix<E, 8, 8> wa[4], xb[4];
            for (int i = 0; i < 4; ++i) simdgroup_load(wa[i], m.ws + (mr + i * 8) * GS + kk, GS);
            for (int j = 0; j < 4; ++j) simdgroup_load(xb[j], m.xs + (mt + j * 8) * GS + kk, GS, ulong2(0, 0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], wa[i], xb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4 && busy; ++i)
        for (int j = 0; j < 4; ++j)
            if (m.xr[mt + j * 8] >= 0) gemm_store(acc[i][j], y, P, uint2(a.r0 + mr + i * 8, mt + j * 8), m, a);
}

#include "gemm_moe.metal"

// Dense: tokens t0 ... t0 + 63 of x and y, with 2D-panel threadgroup swizzle (width 4) for L2/SLC locality.
template <typename T>
kernel void gemm(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                 device float* y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint2 ntg [[threadgroups_per_grid]],
                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint kSwz = 4u;
    const uint panel = tg.y / kSwz;
    const uint pw = min(kSwz, ntg.y - panel * kSwz);
    const uint lin = tg.x * pw + (tg.y % kSwz);
    const uint tx = lin / pw, ty = panel * kSwz + (lin % pw);
    using E = typename GemmElem<T>::type;
    threadgroup E ws[GM * GS], xs[GT * GS];
    threadgroup int xr[GT], yr[GT];
    if (tid < GT) xr[tid] = yr[tid] = ty * GT + tid < P.tokens ? int(ty * GT + tid) : -1;
    gemm_body<T>(w, x, y, P, GemmTg<E>{ws, xs, xr, yr}, GemmAt{tx * GM, tid, sg, lane, true});
}

// Routed experts grouped by expert (tg.z): the tile takes slots off[e] + tg.y * 64 ... of the slot list perm
template <typename T>
kernel void gemmx(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                  device float* y [[buffer(2)]], device const int* off [[buffer(3)]],
                  device const int* perm [[buffer(4)]], constant GemmParams& P [[buffer(5)]],
                  uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const int first = off[tg.z] + int(tg.y * GT), n = off[tg.z + 1] - first;
    if (n <= 0) return;  // the whole threadgroup: no expert has a tile here
    using E = typename GemmElem<T>::type;
    threadgroup E ws[GM * GS], xs[GT * GS];
    threadgroup int xr[GT], yr[GT];
    if (tid < GT) {
        const int s = int(tid) < n ? perm[first + int(tid)] : -1;
        xr[tid] = s >= 0 ? s / int(P.xdiv) : -1;
        yr[tid] = s;
    }
    gemm_body<T>(w + ulong(tg.z) * P.ebytes, x, y, P, GemmTg<E>{ws, xs, xr, yr},
                 GemmAt{tg.x * GM, tid, sg, lane, false});
}

// Compacted routed-expert GEMM over glist (split = 64): avoids launching empty TGs for sparse 384-expert MoE
template <typename T>
kernel void gemmxg(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], device const int* off [[buffer(3)]],
                   device const int* perm [[buffer(4)]], device const int* glist [[buffer(5)]],
                   constant GemmParams& P [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const int g = glist[tg.y];
    if (g < 0) return;
    const uint e = uint(g & 0xffff), chunk = uint(g >> 16);
    const int first = off[e] + int(chunk * GT), n = off[e + 1] - first;
    if (n <= 0) return;
    using E = typename GemmElem<T>::type;
    threadgroup E ws[GM * GS], xs[GT * GS];
    threadgroup int xr[GT], yr[GT];
    if (tid < GT) {
        const int s = int(tid) < n ? perm[first + int(tid)] : -1;
        xr[tid] = s >= 0 ? s / int(P.xdiv) : -1;
        yr[tid] = s;
    }
    gemm_body<T>(w + ulong(e) * P.ebytes, x, y, P, GemmTg<E>{ws, xs, xr, yr}, GemmAt{tg.x * GM, tid, sg, lane, false});
}

// Matrices of fewer than 16 rows (the gated reads' inject, 4 rows): a GEMM tile of 64 rows would idle 94 % of its
// work. Threadgroup per token, simdgroup per row; lane l sums the groups l, l + 32, ... and the lanes add in a fixed
// order, so a token's result does not depend on the other tokens.
template <typename T>
kernel void gemv_narrow(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                        device float* y [[buffer(2)]], constant GemmParams& P [[buffer(3)]],
                        uint t [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    if (sg >= P.rows) return;
    device const float4* xt = (device const float4*)(x + ulong(t) * P.k);
    float acc = 0.f;
    for (uint g = lane; g < P.k / 8; g += 32) {
        float v[8];
        RowAt<T>::dec(w, sg, P.row_bytes, g, v);
        acc += dot(float4(v[0], v[1], v[2], v[3]), xt[2 * g]) + dot(float4(v[4], v[5], v[6], v[7]), xt[2 * g + 1]);
    }
    acc = simd_sum(acc);
    if (lane == 0) y[ulong(t) * P.rows + sg] = acc;
}

// clang-format off
#define GEMM(T) \
    template [[host_name("gemm_" #T)]] kernel void gemm<T>(device const uchar*, device const float*, device float*, \
                                                           constant GemmParams&, uint2, uint2, uint, uint, uint); \
    template [[host_name("gemmx_" #T)]] kernel void gemmx<T>(device const uchar*, device const float*, device float*, \
        device const int*, device const int*, constant GemmParams&, uint3, uint, uint, uint); \
    template [[host_name("gemmxg_" #T)]] kernel void gemmxg<T>(device const uchar*, device const float*, device float*, \
        device const int*, device const int*, device const int*, constant GemmParams&, uint2, uint, uint, uint); \
    template [[host_name("gemv_narrow_" #T)]] kernel void gemv_narrow<T>(device const uchar*, device const float*, \
        device float*, constant GemmParams&, uint, uint, uint);
GEMM(F32)
GEMM(F16)
GEMM(BF16)
GEMM(Q80)
GEMM(Q4K)
GEMM(Q5K)
GEMM(Q6K)
GEMM(IQ4XS)
GEMM(IQ4NL)
GEMM(IQ2XXS)
GEMM(IQ2XS)
GEMM(IQ2S)
GEMM(IQ1S)
GEMM(IQ1M)
GEMM(IQ3XXS)
GEMM(IQ3XXSR)
// tile type: dense matrices only, no expert GEMM
template [[host_name("gemm_Q6KT")]] kernel void gemm<Q6KT>(device const uchar*, device const float*, device float*,
                                                          constant GemmParams&, uint2, uint2, uint, uint, uint);
template [[host_name("gemm_Q80_f16")]] kernel void gemm<Q80H>(device const uchar*, device const float*, device float*,
                                                              constant GemmParams&, uint2, uint2, uint, uint, uint);
template [[host_name("gemv_narrow_Q6KT")]] kernel void gemv_narrow<Q6KT>(device const uchar*, device const float*,
                                                                        device float*, constant GemmParams&, uint, uint,
                                                                        uint);
GEMM(IQ3S)
GEMM(Q20)
GEMM(NVFP4)
// clang-format on
