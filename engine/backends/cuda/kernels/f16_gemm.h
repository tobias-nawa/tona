// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// F16 tensor-core GEMM with F16 weights: y[n_tok][out_rows] = x[n_tok][k] * W[out_rows][k]^T in F32, the tile loop and
// the epilogue of kernels/ik_gemm.h, the weight tile arriving by cp.async like the activations. For the dense matrices
// of a wide pass the weights are decoded to F16 once per matrix (launch_dequant_to_f16), then every token tile reads
// them as they are: the in-kernel decoding of ik_gemm.h repeats the ALU work of the decode for every tile of tokens,
// which a matrix of thousands of tokens cannot afford (research/measurements/2026-12-01-cublaslt-replacement.md). The k
// loop is sequential, so the sum order of a row does not depend on the number of tokens.
#pragma once
#include "backends/cuda/kernels/ik_gemm.h"

namespace tona::cuda {

// The tile of one warp is MTW m16 x NTW n8 tiles (a larger warp tile does more multiplies per fragment loaded); WM x WN
// warps; NTW is even for the paired ldmatrix of the weights
template <int BM, int BN, int MTW, int NTW>
struct F16Shape {
    static constexpr int WM = BM / (16 * MTW), WN = BN / (8 * NTW), MT = MTW, NT = NTW, THREADS = 32 * WM * WN;
    static_assert(BM % (16 * MTW) == 0 && BN % (8 * NTW) == 0 && NTW % 2 == 0, "tile shape");
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int BM, int BN, int MTW, int NTW>
__device__ __forceinline__ void f16_mma(const __half* s_a, const __half* s_w, float (&acc)[MTW][NTW][4]) {
    constexpr int WM = F16Shape<BM, BN, MTW, NTW>::WM, MT = MTW, NT = NTW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wm = warp % WM, wn = warp / WM;
#pragma unroll
    for (int ks = 0; ks < kIkGemmBk; ks += 16) {
        uint32_t af[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            kern::tc_ldm_x4(
                af[mt], kern::tc_smem_u32(&s_a[ik_h_swz((wm * MT + mt) * 16 + (lane & 15), ks + ((lane >> 4) << 3))]));
#pragma unroll
        for (int nt = 0; nt < NT; nt += 2) {  // two n8 tiles per ldmatrix: matrices (k 0..7, k 8..15) of each
            uint32_t bf[4];
            const int row = (wn * NT + nt + (lane >> 4)) * 8 + (lane & 7), col = ks + (((lane >> 3) & 1) << 3);
            kern::tc_ldm_x4(bf, kern::tc_smem_u32(&s_w[ik_h_swz(row, col)]));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                kern::tc_mma_m16n8k16(acc[mt][nt], af[mt], reinterpret_cast<const uint32_t (&)[2]>(bf[0]));
                kern::tc_mma_m16n8k16(acc[mt][nt + 1], af[mt], reinterpret_cast<const uint32_t (&)[2]>(bf[2]));
            }
        }
    }
}

// F16 accumulation (GeForce tensor cores run it at twice the F32 rate): the four k16 steps of a 64-wide chunk add up in
// F16 and the chunk's sum goes into the F32 accumulator, so the F16 sum never holds more than 64 products (the fixed
// order keeps the rows deterministic)
__device__ __forceinline__ void f16_mma_acc16(uint32_t (&d)[2], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int BM, int BN, int MTW, int NTW>
__device__ __forceinline__ void f16_mma16(const __half* s_a, const __half* s_w, float (&acc)[MTW][NTW][4]) {
    constexpr int WM = F16Shape<BM, BN, MTW, NTW>::WM, MT = MTW, NT = NTW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wm = warp % WM, wn = warp / WM;
    uint32_t part[MT][NT][2] = {};
#pragma unroll
    for (int ks = 0; ks < kIkGemmBk; ks += 16) {
        uint32_t af[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            kern::tc_ldm_x4(
                af[mt], kern::tc_smem_u32(&s_a[ik_h_swz((wm * MT + mt) * 16 + (lane & 15), ks + ((lane >> 4) << 3))]));
#pragma unroll
        for (int nt = 0; nt < NT; nt += 2) {
            uint32_t bf[4];
            const int row = (wn * NT + nt + (lane >> 4)) * 8 + (lane & 7), col = ks + (((lane >> 3) & 1) << 3);
            kern::tc_ldm_x4(bf, kern::tc_smem_u32(&s_w[ik_h_swz(row, col)]));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                f16_mma_acc16(part[mt][nt], af[mt], reinterpret_cast<const uint32_t (&)[2]>(bf[0]));
                f16_mma_acc16(part[mt][nt + 1], af[mt], reinterpret_cast<const uint32_t (&)[2]>(bf[2]));
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int r = 0; r < 2; ++r) {  // row g, then row g + 8: two halves each
                const __half2 h = *reinterpret_cast<const __half2*>(&part[mt][nt][r]);
                acc[mt][nt][r * 2] += __low2float(h), acc[mt][nt][r * 2 + 1] += __high2float(h);
            }
}

// The F32 tile to y (same layout as ik_h_store for this warp arrangement)
template <int BM, int BN, int MTW, int NTW>
__device__ __forceinline__ void f16_store(const IkGemmArgs& a, const IkGemmTask& tk, int n0,
                                          const float (&acc)[MTW][NTW][4]) {
    constexpr int WM = F16Shape<BM, BN, MTW, NTW>::WM, MT = MTW, NT = NTW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = warp % WM, wn = warp / WM;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = (wm * MT + mt) * 16 + (lane >> 2) + r * 8;
            if (m >= tk.cnt) continue;
            const int64_t pair = a.pairs ? a.pairs[tk.offset + tk.m0 + m] : tk.offset + tk.m0 + m;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int col = n0 + (wn * NT + nt) * 8 + (lane & 3) * 2;
                float* dst = &a.y[pair * a.out_rows + col];
                if (col + 1 < a.out_rows && (a.out_rows & 1) == 0) {
                    *reinterpret_cast<float2*>(dst) = {acc[mt][nt][r * 2], acc[mt][nt][r * 2 + 1]};
                } else {  // an odd number of rows: a row starts at an odd float, so no 8-byte store
                    if (col < a.out_rows) dst[0] = acc[mt][nt][r * 2];
                    if (col + 1 < a.out_rows) dst[1] = acc[mt][nt][r * 2 + 1];
                }
            }
        }
}
#endif

// ST stages of activations and weights in flight (cp.async): a chunk is multiplied while the next ST - 1 are on their
// way
template <int BM, int BN, int ST>
struct F16GemmSmem {
    __half a[ST][BM * kIkGemmBk];
    __half w[ST][BN * kIkGemmBk];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// The rows of the tile that this thread copies: 16-byte pieces at fixed places, so the addresses are computed once and
// every chunk only adds the K offset (the integer division and the 64-bit products of a general row lookup cost as much
// as the copies they feed)
template <int ROWS, int THREADS>
struct F16Copy {
    static constexpr int N = ROWS * 8 / THREADS;
    const uint8_t* src[N];
    int dst[N];    // element offset in the swizzled tile
    int bytes[N];  // 16, or 0 for a row past the matrix (zero fill)
    int col[N];    // element column of the piece in a chunk, for the k tail
    // rows: first row of the tile in the source, row_elems: elements per source row, n_rows: rows the source has
    __device__ __forceinline__ void init(const __half* base, int64_t row_bytes, int row0, int n_rows) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int i = threadIdx.x + j * THREADS, r = i >> 3, c = (i & 7) * 8;
            const bool valid = row0 + r < n_rows;
            src[j] =
                reinterpret_cast<const uint8_t*>(base) + (valid ? (int64_t)(row0 + r) * row_bytes : 0) + (int64_t)c * 2;
            dst[j] = ik_h_swz(r, c), bytes[j] = valid ? 16 : 0, col[j] = c;
        }
    }
    // k: elements per source row; a piece past it (the last chunk of a k that is no multiple of 64) is zero filled
    __device__ __forceinline__ void issue(__half* tile, int k0, int k) const {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const uint32_t d = kern::tc_smem_u32(tile + dst[j]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src[j] + (int64_t)k0 * 2),
                         "r"(k0 + col[j] < k ? bytes[j] : 0));
        }
    }
};
#endif

// grid (ceil(dense_n / BM), ceil(out_rows / BN)), 32 * (BM / 32) * (BN / 32) threads
template <int BM, int BN, int ST, int MTW, int NTW, bool ACC16>
static __global__ void __launch_bounds__(F16Shape<BM, BN, MTW, NTW>::THREADS) k_f16_gemm(IkGemmArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // One dense matrix (a.dense_n tokens): the token tiles run side by side (blockIdx.x), so that the tiles of the
    // weights, which are the large operand, are read from memory once and the activations (a few MiB) stay in the L2
    // cache
    if ((int)blockIdx.x * BM >= a.dense_n) return;
    constexpr int MT = MTW, NT = NTW;
    extern __shared__ __align__(
        16) unsigned char f16_smem[];  // F16GemmSmem: more than the 48 KiB of static shared memory
    auto& s = *reinterpret_cast<F16GemmSmem<BM, BN, ST>*>(f16_smem);
    const int m0 = blockIdx.x * BM;
    const IkGemmTask tk{0, 0, m0, min(BM, a.dense_n - m0)};
    const int n0 = blockIdx.y * BN;
    float acc[MT][NT][4] = {};
    const int n_chunks = (a.k + kIkGemmBk - 1) / kIkGemmBk;  // a k tail is zero filled (k % 8 == 0)
    constexpr int THREADS = F16Shape<BM, BN, MTW, NTW>::THREADS;
    F16Copy<BM, THREADS> ca;
    F16Copy<BN, THREADS> cw;
    ca.init(a.xh, (int64_t)a.k * 2, m0, a.dense_n);
    cw.init(reinterpret_cast<const __half*>(a.w), a.row_bytes, n0, a.out_rows);
    for (int c = 0; c < ST - 1; ++c) {  // the first ST - 1 chunks (an empty group when the matrix is shorter)
        if (c < n_chunks) {
            ca.issue(s.a[c], c * kIkGemmBk, a.k);
            cw.issue(s.w[c], c * kIkGemmBk, a.k);
        }
        asm volatile("cp.async.commit_group;\n");
    }
    for (int i = 0; i < n_chunks; ++i) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2));  // chunk i has arrived
        __syncthreads();  // and every warp is done with chunk i - 1, whose buffer the next load takes
        const int nxt = i + ST - 1;
        if (nxt < n_chunks) {
            ca.issue(s.a[nxt % ST], nxt * kIkGemmBk, a.k);
            cw.issue(s.w[nxt % ST], nxt * kIkGemmBk, a.k);
        }
        asm volatile("cp.async.commit_group;\n");
        if constexpr (ACC16)
            f16_mma16<BM, BN, MTW, NTW>(s.a[i % ST], s.w[i % ST], acc);
        else
            f16_mma<BM, BN, MTW, NTW>(s.a[i % ST], s.w[i % ST], acc);
    }
    f16_store<BM, BN, MTW, NTW>(a, tk, n0, acc);
#else
    (void)a;
#endif
}

template <int BM, int BN, int ST = 2, int MTW = 2, int NTW = 4, bool ACC16 = false>
inline void f16_gemm_launch(const IkGemmArgs& a, cudaStream_t s) {
    constexpr size_t kBytes = sizeof(F16GemmSmem<BM, BN, ST>);
    static const bool once =
        (cudaFuncSetAttribute(k_f16_gemm<BM, BN, ST, MTW, NTW, ACC16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              (int)kBytes) == cudaSuccess);
    (void)once;
    k_f16_gemm<BM, BN, ST, MTW, NTW, ACC16><<<dim3((a.dense_n + BM - 1) / BM, (a.out_rows + BN - 1) / BN),
                                              F16Shape<BM, BN, MTW, NTW>::THREADS, kBytes, s>>>(a);
}

}  // namespace tona::cuda
