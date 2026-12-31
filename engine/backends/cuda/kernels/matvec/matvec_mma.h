// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Matvec for NB = 1..8 activation rows on int8 Tensor Cores (mma.sync m16n8k16 s8): a block computes TM 16-row
// weight tiles for all NB rows from one read of the weights, where k_matvec_q8 re-reads the activations per row and is
// bound by L1 traffic at NB = 8 (research/measurements/2026-11-29-cuda-drafter-kernels-3090ti.md). One tile per block
// spent as many bytes on the staged activations as on the weights; TM = 2 or 4 shares them
// (research/measurements/2026-11-29-cuda-w20c-3090ti.md).
// Bit-identical to k_matvec_q8<T, L, NB>: the integer half-sub dots are exact in both, and each of the L virtual lanes
// accumulates its subs in the same order with the same fmaf chain, followed by the same butterfly tree
// (reduce_lanes<L>).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/matvec/matvec_dense_fast.h"

namespace tona::cuda::kern::mma {

constexpr int kRows = 16;   // rows of a tile (the M of the mma)
constexpr int kCols = 8;    // activation rows (the N of the mma)
constexpr int kChunk = 16;  // subs (32 weights each) per pipeline stage of the staged kernel
constexpr int kStages = 3;  // cp.async ring depth (default)
constexpr int kPad = 16;    // bytes after each staged row: 16-byte bank shift per row, no conflicts

// D = A (16 x 16 s8, row) * B (16 x 8 s8, col), exact int32
__device__ __forceinline__ void mma_s8(uint32_t a0, uint32_t a1, uint32_t b0, int32_t (&d)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}

// Weight words of a lane for one sub: lo = word q (x bytes 4q..4q+3), hi = word 4 + q (x bytes 16 + 4q..), of tile
// rows g (index 0) and g + 8 (index 1), with the half scales of sub_dot_r
struct Frag {
    uint32_t lo[2], hi[2];
    float s_lo[2], s_hi[2];
};

// Both halves through the Tensor Cores, then the scalar chain of sub_dot_r / apply_sub_q8 on the lane's four cells
// (rows g, g, g + 8, g + 8; columns 2q, 2q + 1, 2q, 2q + 1); x: B words of column g, d: scales of columns 2q, 2q + 1
__device__ __forceinline__ void apply_x(const Frag& f, uint32_t xlo, uint32_t xhi, float d0, float d1,
                                        float (&acc)[4]) {
    int32_t dlo[4], dhi[4];
    mma_s8(f.lo[0], f.lo[1], xlo, dlo);
    mma_s8(f.hi[0], f.hi[1], xhi, dhi);
    const float dd[4] = {d0, d1, d0, d1};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h = i >> 1;
        const float r = fmaf(f.s_hi[h], static_cast<float>(dhi[i]), __fmul_rn(f.s_lo[h], static_cast<float>(dlo[i])));
        acc[i] = fmaf(dd[i], r, acc[i]);
    }
}

// Butterfly of reduce_lanes<L> (v[j] += v[j + off], off = L/2 .. 1), written out: a local array would live in
// local memory
template <int L, int kCells>
__device__ __forceinline__ float tree(const float* red, int cell) {
    auto v = [&](int j) { return red[j * kCells + cell]; };
    if constexpr (L == 8)
        return ((v(0) + v(4)) + (v(2) + v(6))) + ((v(1) + v(5)) + (v(3) + v(7)));
    else
        return (((v(0) + v(8)) + (v(4) + v(12))) + ((v(2) + v(10)) + (v(6) + v(14)))) +
               (((v(1) + v(9)) + (v(5) + v(13))) + ((v(3) + v(11)) + (v(7) + v(15))));
}

// Virtual lane v = s * WT + ws of every lane (WT warps per tile, ws the warp's index in its tile) into
// red[v][tile row][col], then one cell per thread through the tree. red holds L * TM * 128 floats; the caller has
// synchronized the block.
template <int L, int W, int TM>
__device__ __forceinline__ void epilogue(const MatvecArgs& a, int row0, const float (&acc)[L * TM / W][4], float* red) {
    constexpr int WT = W / TM, kCells = TM * kRows * kCols;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int tile = warp / WT, ws = warp % WT;
#pragma unroll
    for (int s = 0; s < L / WT; ++s) {
        float* rv = red + (s * WT + ws) * kCells + tile * kRows * kCols;
        rv[g * kCols + 2 * q] = acc[s][0];
        rv[g * kCols + 2 * q + 1] = acc[s][1];
        rv[(g + 8) * kCols + 2 * q] = acc[s][2];
        rv[(g + 8) * kCols + 2 * q + 1] = acc[s][3];
    }
    __syncthreads();
    for (int cell = threadIdx.x; cell < kCells; cell += W * 32) {
        const int row = row0 + (cell >> 3), b = cell & 7;
        if (b < a.nb && row < a.out_rows) a.y[static_cast<int64_t>(b) * a.out_rows + row] = tree<L, kCells>(red, cell);
    }
}

template <uint32_t T>
struct Staged;

// NVFP4: 64 weights in 36 bytes (4 UE4M3 scales, then 4 x 8 bytes; byte i of a 16-group holds weights i and i + 8).
// A lane decodes one word pair of one sub-block (lanes q < 2 the low one, q >= 2 the high one) and swaps the half its
// partner q ^ 2 needs; ue4m3: the block's 256-entry table of ue4m3_half_dev.
template <>
struct Staged<40> {
    static constexpr int kChunkBytes = kChunk / 2 * 36;
    static constexpr bool kScaleTable = true;
    static __device__ __forceinline__ void word(const uint8_t* row, int c, int q, int h, const float* ue4m3, Frag& f) {
        const uint4 kT = make_uint4(0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu);
        const uint8_t* b = row + (c >> 1) * 36;
        const int s0 = (c & 1) * 2, up = q >> 1;
        uint32_t l, hh;
        lut16x8_s8(*reinterpret_cast<const uint32_t*>(b + 4 + (s0 + up) * 8 + (q & 1) * 4), kT, l, hh);
        const uint32_t got = __shfl_xor_sync(0xFFFFFFFFu, up ? l : hh, 2);
        f.lo[h] = up ? got : l;
        f.hi[h] = up ? hh : got;
        const uint32_t sc = *reinterpret_cast<const uint16_t*>(b + s0);
        f.s_lo[h] = ue4m3[sc & 0xFFu];
        f.s_hi[h] = ue4m3[sc >> 8];
    }
};

// Q8_0: 32 weights in 34 bytes (F16 scale, 32 int8)
template <>
struct Staged<8> {
    static constexpr int kChunkBytes = kChunk * 34;
    static constexpr bool kScaleTable = false;
    static __device__ __forceinline__ void word(const uint8_t* row, int c, int q, int h, const float*, Frag& f) {
        const uint8_t* b = row + c * 34;
        f.lo[h] = ld_u32_a2(b + 2 + 4 * q);
        f.hi[h] = ld_u32_a2(b + 18 + 4 * q);
        f.s_lo[h] = f.s_hi[h] = fp16_bits_to_f32(ld_u16(b));
    }
};

// A ring slot: the weight rows of the TM tiles, the activations of the chunk in B-fragment order
// x[sub][half][column][16 bytes] (a warp reads 32 consecutive words), their scales d[sub][column]
template <uint32_t T, int TM>
inline constexpr int kWeightBytes = TM * kRows * (Staged<T>::kChunkBytes + kPad);
constexpr int kXBytes = kChunk * 2 * kCols * 16;
constexpr int kDBytes = kChunk * kCols * 4;
template <uint32_t T, int TM>
inline constexpr int kStageBytes = kWeightBytes<T, TM> + kXBytes + kDBytes;

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}

__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(gmem));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// Chunk `chunk` of the tile's rows and of the nb activation rows into a ring slot (rows past out_rows and columns
// past nb are never read into an output)
template <uint32_t T, int W, int TM>
__device__ __forceinline__ void load_stage(const MatvecArgs& a, int row0, int chunk, uint8_t* slot) {
    constexpr int kVec = Staged<T>::kChunkBytes / 16, kPitch = Staged<T>::kChunkBytes + kPad;
    for (int i = threadIdx.x; i < TM * kRows * kVec; i += W * 32) {
        const int r = i / kVec, v = i - r * kVec;
        if (row0 + r >= a.out_rows) continue;
        const uint8_t* src = a.w + static_cast<int64_t>(row0 + r) * a.row_bytes +
                             static_cast<int64_t>(chunk) * Staged<T>::kChunkBytes + v * 16;
        cp_async16(slot + r * kPitch + v * 16, src);
    }
    uint8_t* xs = slot + kWeightBytes<T, TM>;
    const int sub0 = chunk * kChunk, subs = a.k >> 5;
    for (int i = threadIdx.x; i < kChunk * 2 * kCols; i += W * 32) {
        const int b = i & 7, sh = i >> 3;  // sh = sub * 2 + half
        if (b < a.nb) cp_async16(xs + i * 16, a.xq + static_cast<int64_t>(b) * a.k + sub0 * 32 + sh * 16);
    }
    float* ds = reinterpret_cast<float*>(xs + kXBytes);
    for (int i = threadIdx.x; i < kChunk * kCols; i += W * 32) {
        const int b = i & 7, sb = i >> 3;
        if (b < a.nb) cp_async4(ds + i, &a.meta[static_cast<int64_t>(b) * subs + sub0 + sb].d);
    }
}

// TM dense tiles through a cp.async ring; L: virtual lanes of the k_matvec_q8 being matched (8 for k <= 512, else
// 16); W warps, W / TM per tile, warp ws of a tile owns the subs with sub % (W / TM) == ws
template <uint32_t T, int L, int W, int S, int TM>
__global__ void __launch_bounds__(W * 32) k_matvec_mma(MatvecArgs a) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int kPitch = Staged<T>::kChunkBytes + kPad, WT = W / TM;
    const int row0 = blockIdx.x * kRows * TM, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tile = warp / WT, ws = warp % WT;
    const int chunks = (a.k >> 5) / kChunk;
    __shared__ float ue4m3[Staged<T>::kScaleTable ? 256 : 1];
    if constexpr (Staged<T>::kScaleTable)
        for (int i = threadIdx.x; i < 256; i += W * 32) ue4m3[i] = ue4m3_half_dev(static_cast<uint8_t>(i));
    float acc[L / WT][4] = {};
#pragma unroll
    for (int s = 0; s < S - 1; ++s) {
        if (s < chunks) load_stage<T, W, TM>(a, row0, s, smem + s * kStageBytes<T, TM>);
        cp_async_commit();
    }
    for (int ch = 0; ch < chunks; ++ch) {
        cp_async_wait<S - 2>();
        __syncthreads();
        const int nx = ch + S - 1;
        if (nx < chunks) load_stage<T, W, TM>(a, row0, nx, smem + (nx % S) * kStageBytes<T, TM>);
        cp_async_commit();
        const uint8_t* stage = smem + (ch % S) * kStageBytes<T, TM>;
        const uint8_t* slot = stage + (tile * kRows + (lane >> 2)) * kPitch;
        // virtual lane of sub ch * kChunk + cc: (ws + WT * i) % L, accumulator slot ((WT * i) % L) / WT
#pragma unroll
        for (int i = 0; i < kChunk / WT; ++i) {
            const int cc = ws + WT * i;
            Frag f;
            Staged<T>::word(slot, cc, lane & 3, 0, ue4m3, f);
            Staged<T>::word(slot + 8 * kPitch, cc, lane & 3, 1, ue4m3, f);
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(stage + kWeightBytes<T, TM>) + cc * 64 + lane;
            const float2 d =
                reinterpret_cast<const float2*>(stage + kWeightBytes<T, TM> + kXBytes)[cc * 4 + (lane & 3)];
            apply_x(f, xw[0], xw[32], d.x, d.y, acc[((WT * i) % L) / WT]);
        }
    }
    cp_async_wait<0>();
    __syncthreads();
    epilogue<L, W, TM>(a, row0, acc, reinterpret_cast<float*>(smem));
}

template <uint32_t T>
inline bool staged_usable(const MatvecArgs& a) {
    return !a.exp_ids && a.nb >= 1 && a.nb <= kCols && a.k % (kChunk * 32) == 0 && a.row_bytes % 16 == 0 &&
           (reinterpret_cast<uintptr_t>(a.w) & 15u) == 0;
}

template <uint32_t T, int L, int W = L, int S = kStages, int TM = 1>
inline void launch_staged_l(const MatvecArgs& a, cudaStream_t st) {
    constexpr int kRed = L * TM * kRows * kCols * 4;
    constexpr int kSmem = S * kStageBytes<T, TM> > kRed ? S * kStageBytes<T, TM> : kRed;
    static_assert(kSmem <= 48 * 1024, "matvec_mma: stage ring above the default shared memory limit");
    static_assert(W % TM == 0 && kChunk % (W / TM) == 0 && L % (W / TM) == 0, "matvec_mma: warps do not tile the subs");
    k_matvec_mma<T, L, W, S, TM><<<(a.out_rows + kRows * TM - 1) / (kRows * TM), W * 32, kSmem, st>>>(a);
}

// Same lane split as dispatch_q8_lanes: L = 8 for k <= 512, else 16. NVFP4 from 8192 rows: 2 tiles, 8 warps, 3
// stages; below: 4 tiles, 16 warps, 2 stages (fastest medians of 7 interleaved rounds under the power cap,
// research/measurements/2026-11-29-cuda-w20c-3090ti.md).
template <uint32_t T>
inline void launch_staged(const MatvecArgs& a, cudaStream_t st) {
    if (a.k <= 512) {
        launch_staged_l<T, 8>(a, st);
    } else if constexpr (T == 40) {
        if (a.out_rows >= 8192)
            launch_staged_l<T, 16, 8, 3, 2>(a, st);
        else
            launch_staged_l<T, 16, 16, 2, 4>(a, st);
    } else {
        launch_staged_l<T, 16>(a, st);
    }
}

}  // namespace tona::cuda::kern::mma
