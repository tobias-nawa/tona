// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Grouped expert GEMMs of the batched MoE prefill, grown from the tiles of kernels/ik_gemm.h (same decode, same F16
// shared-memory tile, same mma): one launch per matrix kind and layer instead of one call per expert. What differs from
// k_ik_gemm is the row addressing and the epilogue: the activation rows are read through the token list of the router
// (no gather kernel), and the tile ends in the step that follows, so no F32 matrix goes through memory between them:
//   kSiluGateUp  gate and up of one expert in one tile (rows interleaved by 8, so a thread holds a gate and the
//   matching
//                up accumulator), silu(gate) * up rounded to F16: the input of the down matrix
//   kRelu2       one matrix (Nemotron-H experts), max(x, 0)^2 rounded to F16
//   kScatter     the down matrix: the router weight times the row, added to the token's fixed-point accumulator (int64
//                atomics: the sum does not depend on the order of the experts, so nor on residency)
// The k loop is sequential and one warp sums an output, so the sum of one output does not depend on the tile height,
// on the other experts of the pass or on where the weights are.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "backends/cuda/kernels/ik_gemm.h"
#include "backends/cuda/kernels/moe_ops.h"
#include "backends/cuda/kernels/ops.h"

namespace tona::cuda {

enum IkxEpi : int { kIkxSiluGateUp = 0, kIkxRelu2 = 1, kIkxScatter = 2, kIkxSilu = 3, kIkxMulAct = 4 };

struct IkxArgs {
    const uint8_t* w;     // expert `slot` at w + slot * exp_bytes (kIkxSiluGateUp: the gate matrix)
    const uint8_t* w2;    // kIkxSiluGateUp: the up matrix, same type, row bytes and expert stride as w
    const __half* x;      // [rows][k]
    const int32_t* xrow;  // row of x of entry i of the flat list; nullptr: row i
    const int32_t* tok;   // kIkxScatter: token of entry i
    const IkGemmTask* tasks;
    int64_t row_bytes, exp_bytes;
    int k, out_rows;      // k a multiple of 64; out_rows a multiple of 32 (kIkxSiluGateUp) or 64
    __half* act;          // kIkxSiluGateUp, kIkxRelu2: [entry][out_rows]
    int64_t* acc;         // kIkxScatter: [token][out_rows] fixed point
    const float* weight;  // kIkxScatter: router weight of entry i
};

// Output columns of one block: 32 for gate and up together (32 columns of each), else 64
__host__ __device__ constexpr int ikx_cols(int epi) { return epi == kIkxSiluGateUp ? 32 : 64; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// The 32 weights of tile row threadIdx.x / 2 and sub-block threadIdx.x % 2 of the K chunk at k0. For gate and up the
// rows of the tile alternate by 8: tile rows 0-7 are gate rows n0..n0+7, 8-15 up rows n0..n0+7, 16-23 gate rows n0+8...
template <uint32_t T, int EPI>
__device__ __forceinline__ kern::Dec32 ikx_fetch(const IkxArgs& a, const IkGemmTask& tk, int n0, int k0) {
    const int r = threadIdx.x >> 1, sb = threadIdx.x & 1;
    const uint8_t* base = a.w;
    int row = n0 + r;
    if constexpr (EPI == kIkxSiluGateUp) {
        const int blk = r >> 3;
        base = (blk & 1) ? a.w2 : a.w;
        row = n0 + ((blk >> 1) << 3) + (r & 7);
    }
    kern::Dec32 dec{};
    if (row < a.out_rows) {
        const uint8_t* rp = base + (int64_t)tk.slot * a.exp_bytes + (int64_t)row * a.row_bytes;
        // The next 256 values of the row to the L2 cache a few chunks early (see ik_h_fetch)
        if (sb == 0 && (k0 & 255) == 0 && k0 + 256 < a.k) {
            const int64_t bytes256 = a.row_bytes * 256 / a.k;
            const uint8_t* next = rp + (int64_t)(k0 / 256 + 1) * bytes256;
            for (int64_t o = 0; o < bytes256; o += 64) asm volatile("prefetch.global.L2 [%0];" ::"l"(next + o));
        }
        kern::decode_sub_q8<T>(rp, (k0 >> 5) + sb, dec);
    }
    return dec;
}

// The activation rows of the tile for K columns k0..k0+63, asynchronously; rows past the task are zero
template <int BM>
__device__ __forceinline__ void ikx_load_a(const IkxArgs& a, const IkGemmTask& tk, int k0, __half* s_a) {
    for (int i = threadIdx.x; i < BM * 8; i += blockDim.x) {
        const int m = i >> 3, c = (i & 7) * 8;
        const bool valid = m < tk.cnt;
        const int e = tk.offset + tk.m0 + m;
        const int row = valid ? (a.xrow ? a.xrow[e] : e) : 0;
        ik_h_cp16(&s_a[ik_h_swz(m, c)], a.x + (int64_t)row * a.k + k0 + c, valid);
    }
}

// One output pair of the epilogue: entry e (row of the flat list), column col of the output, values v0, v1 of the
// columns col and col + 1 (for gate and up the two values are already the silu product)
template <int EPI>
__device__ __forceinline__ void ikx_store2(const IkxArgs& a, int e, int col, float v0, float v1) {
    if constexpr (EPI == kIkxScatter) {
        const float w = __ldg(&a.weight[e]);
        auto* dst = reinterpret_cast<unsigned long long*>(a.acc + (int64_t)__ldg(&a.tok[e]) * a.out_rows + col);
        atomicAdd(dst, (unsigned long long)kern::det_to_fix(v0 * w));
        atomicAdd(dst + 1, (unsigned long long)kern::det_to_fix(v1 * w));
    } else if constexpr (EPI == kIkxMulAct) {
        auto* dst = reinterpret_cast<__half2*>(a.act + (int64_t)e * a.out_rows + col);
        const float2 g = __half22float2(*dst);
        *dst = __floats2half2_rn(g.x * v0, g.y * v1);
    } else {
        *reinterpret_cast<__half2*>(a.act + (int64_t)e * a.out_rows + col) = __floats2half2_rn(v0, v1);
    }
}

__device__ __forceinline__ float ikx_relu2(float v) { return v > 0.0f ? v * v : 0.0f; }

// The main loop of both tiles: the activations of chunk i + 1 are on their way (cp.async) and its weights are decoded
// into registers while chunk i is multiplied; they go to shared memory once every warp is done with chunk i
template <uint32_t T, int EPI, int BM, class Acc, class Mma>
__device__ __forceinline__ void ikx_mainloop(const IkxArgs& a, const IkGemmTask& tk, int n0, __half (*s_a)[BM * 64],
                                             __half* s_w, Acc& acc, Mma mma) {
    const int n_chunks = a.k / kIkGemmBk;
    ikx_load_a<BM>(a, tk, 0, s_a[0]);
    asm volatile("cp.async.commit_group;\n");
    ik_h_put<T>(ikx_fetch<T, EPI>(a, tk, n0, 0), s_w);
    asm volatile("cp.async.wait_all;\n");
    __syncthreads();
    for (int i = 0; i < n_chunks; ++i) {
        const int cur = i & 1, nxt = cur ^ 1;
        kern::Dec32 dec{};
        if (i + 1 < n_chunks) {
            ikx_load_a<BM>(a, tk, (i + 1) * kIkGemmBk, s_a[nxt]);
            asm volatile("cp.async.commit_group;\n");
            dec = ikx_fetch<T, EPI>(a, tk, n0, (i + 1) * kIkGemmBk);
        }
        mma(s_a[cur], s_w, acc);
        asm volatile("cp.async.wait_all;\n");
        __syncthreads();
        if (i + 1 < n_chunks) ik_h_put<T>(dec, s_w);
        __syncthreads();
    }
}

#endif  // __CUDA_ARCH__ >= 800

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// The epilogue of the tile: four warps two by two, BM / 32 row tiles of 16 and four column tiles of 8 each.
// acc[mt][nt][r * 2 + i]: row (wm * MT + mt) * 16 + lane / 4 + 8 r, tile column (wn * 4 + nt) * 8 + (lane % 4) * 2 + i
template <int EPI, int MT>
__device__ __forceinline__ void ikx_epilogue_tile(const IkxArgs& a, const IkGemmTask& tk, int n0,
                                                  const float (&acc)[MT][4][4]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = warp & 1, wn = warp >> 1;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = (wm * MT + mt) * 16 + (lane >> 2) + r * 8;
            if (m >= tk.cnt) continue;
            const int e = tk.offset + tk.m0 + m;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tc = (wn * 4 + nt) * 8 + (lane & 3) * 2;
                if constexpr (EPI == kIkxSiluGateUp) {
                    if (nt & 1) continue;  // the up tile of this gate tile
                    const float g0 = acc[mt][nt][r * 2], g1 = acc[mt][nt][r * 2 + 1];
                    const float u0 = acc[mt][nt + 1][r * 2], u1 = acc[mt][nt + 1][r * 2 + 1];
                    ikx_store2<EPI>(a, e, n0 + ((wn * 4 + nt) >> 1) * 8 + (lane & 3) * 2, kern::op_silu(g0) * u0,
                                    kern::op_silu(g1) * u1);
                } else if constexpr (EPI == kIkxRelu2) {
                    ikx_store2<EPI>(a, e, n0 + tc, ikx_relu2(acc[mt][nt][r * 2]), ikx_relu2(acc[mt][nt][r * 2 + 1]));
                } else if constexpr (EPI == kIkxSilu) {
                    ikx_store2<EPI>(a, e, n0 + tc, kern::op_silu(acc[mt][nt][r * 2]),
                                    kern::op_silu(acc[mt][nt][r * 2 + 1]));
                } else {
                    ikx_store2<EPI>(a, e, n0 + tc, acc[mt][nt][r * 2], acc[mt][nt][r * 2 + 1]);
                }
            }
        }
}
#endif

// grid (out_rows / ikx_cols, tasks), 128 threads, BM tokens (32 or 64) per tile. An output is summed by one warp, the K
// chunks in order and the mma steps of a chunk in order, whatever BM is, so the result of a token does not depend on
// how many entries its expert has in the pass, nor on the cut of a prompt.
template <uint32_t T, int EPI, int BM>
static __global__ void __launch_bounds__(128, ik_gemm_min_blocks<BM, 64>()) k_ikx_tile(IkxArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MT = BM / 32;
    __shared__ IkGemmSmem<BM, 64> s;
    const IkGemmTask tk = a.tasks[blockIdx.y];
    const int n0 = blockIdx.x * ikx_cols(EPI);
    float acc[MT][4][4] = {};
    ikx_mainloop<T, EPI, BM>(a, tk, n0, s.a, s.w, acc, [](const __half* sa, const __half* sw, float (&c)[MT][4][4]) {
        ik_h_mma<BM, 64>(sa, sw, c);
    });
    ikx_epilogue_tile<EPI, MT>(a, tk, n0, acc);
#else
    (void)a;
#endif
}

// Launches the instance of the type, if it is one of Ts
template <int EPI, uint32_t... Ts>
inline bool ikx_launch_any(uint32_t type, int bm, const IkxArgs& a, int n_tasks, cudaStream_t s) {
    const dim3 grid((a.out_rows + ikx_cols(EPI) - 1) / ikx_cols(EPI), n_tasks);
    bool found = false;
    ((type == Ts ? (bm == 32 ? k_ikx_tile<Ts, EPI, 32><<<grid, 128, 0, s>>>(a)
                             : k_ikx_tile<Ts, EPI, 64><<<grid, 128, 0, s>>>(a),
                    found = true)
                 : false),
     ...);
    return found;
}

}  // namespace tona::cuda
