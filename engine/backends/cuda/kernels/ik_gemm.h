// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// F16 tensor-core GEMM for the wide passes (prefill) of the Inkling forward: the weights decode with decode_sub_q8 (the
// decoder of the matvec kernels) and are scaled to F16 in shared memory, the activations are F16, the sums are F32
// (mma.m16n8k16). The activations are not rounded to int8 here, so a wide pass differs from the narrow ones in the
// rounding of the activations (the F16 rounding is finer than the int8 one).
//
// Tile: BM tokens x 64 rows, K in chunks of 64 (double buffered: cp.async for the activations, the weights of the next
// chunk are decoded while the current one is multiplied), 128 threads: BM = 64 two by two warps, BM = 128 four by one,
// BM = 32 (the experts) four warps on a quarter of the K chunk each.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

#include "backends/cuda/kernels/dequant_q8.h"
#include "backends/cuda/kernels/dequant_q8_iq1.h"
#include "backends/cuda/kernels/dequant_q8_staged.h"
#include "backends/cuda/kernels/flash_attn_tc.h"
#include "backends/cuda/kernels/ik_gemm_check.h"

namespace tona::cuda {

// One tile of work: `cnt` consecutive entries of the pair list from `offset + m0`, against weights of `slot`
struct IkGemmTask {
    int32_t slot, offset, m0, cnt;
};

// Groups (token, expert) pairs by expert in O(n_pairs / blockDim.x) using parallel histogram + scatter.
// Each pair writes an independent output row y[pair], so GEMM output is bit-exact regardless of intra-expert order.
template <int BM>
static __global__ void k_ik_group(const int* ids, int n_pairs, int n_expert, int32_t* pairs, IkGemmTask* tasks,
                                  int* n_tasks_out) {
    __shared__ int cnt[256], off[256];
    const int tid = threadIdx.x;
    cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n_pairs; i += blockDim.x) {
        const int e = ids[i];
        if (e >= 0 && e < n_expert) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int o = 0, nt = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = o;
            for (int m0 = 0; m0 < cnt[x]; m0 += BM) tasks[nt++] = {x, o, m0, min(BM, cnt[x] - m0)};
            o += cnt[x];
        }
        *n_tasks_out = nt;
    }
    __syncthreads();
    for (int i = tid; i < n_pairs; i += blockDim.x) {
        const int e = ids[i];
        if (e >= 0 && e < n_expert) pairs[atomicAdd(&off[e], 1)] = i;
    }
}

struct IkGemmArgs {
    const uint8_t* w;
    const __half* xh;  // [rows of x][k]
    const int32_t* pairs;
    const IkGemmTask* tasks;
    float* y;  // [pair][out_rows]
    int64_t row_bytes, exp_bytes;
    int k, out_rows, x_div;
    int n_tasks;
    const int* n_tasks_dev = nullptr;
    int dense_n = 0;  // > 0: one weight matrix, tokens 0..dense_n of x in tiles of BM rows; no task list (tasks unused)
    const uint8_t* const* exp_ptrs = nullptr;  // optional [n_expert] device pointer table (zero-copy offload)
    int slot_lo = 0, slot_hi = INT_MAX;        // only the tiles of the experts in [slot_lo, slot_hi) (host ring parts)
};

constexpr int kIkGemmBn = 64, kIkGemmBk = 64;

// The tile of this block: from the task list, or for a dense matrix (dense_n > 0) the rows blockIdx.y * bm on
__device__ __forceinline__ IkGemmTask ik_gemm_task(const IkGemmArgs& a, int bm) {
    if (a.dense_n > 0) {
        const int m0 = (int)blockIdx.y * bm;
        return {0, 0, m0, min(bm, a.dense_n - m0)};
    }
    return a.tasks[blockIdx.y];
}

// The tile belongs to an expert outside the part of the host ring this launch computes
__device__ __forceinline__ bool ik_task_outside(const IkGemmArgs& a, const IkGemmTask& tk) {
    return tk.slot < a.slot_lo || tk.slot >= a.slot_hi;
}

// Row of 64 halves (128 bytes), the 16-byte chunks of a row swizzled by the row so that ldmatrix reads are conflict
// free
__device__ __forceinline__ int ik_h_swz(int row, int col) { return (row << 6) | (col ^ ((row & 7) << 3)); }

// Warps along m and n, and the m16 and n8 tiles each warp owns
// BN rows of weights per block: 64 with 4 warps, 128 with 8 (the activation tile is read once for twice the rows)
template <int BM, int BN>
struct IkGemmShape {
    static constexpr int WARPS = BN / 16, WM = BM >= 128 ? 4 : 2, WN = WARPS / WM, MT = BM / (16 * WM),
                         NT = (BN / 8) / WN;
};

// The activations are double buffered (cp.async), the weights single buffered: they are decoded into registers while
// the chunk before is multiplied and stored after a barrier, which leaves room for more blocks per SM (the 32-row
// kernel below gained from five instead of four)
template <int BM, int BN>
struct IkGemmSmem {
    __half a[2][BM * kIkGemmBk];
    __half w[BN * kIkGemmBk];
};

template <uint32_t T>
constexpr size_t iq_gemm_grid_bytes() {
    if constexpr (T == 16 || T == 21) return 2048;
    if constexpr (T == 18) return 1024;
    return 0;
}

// Blocks per SM that the shared memory allows (about 100 KiB per SM, 1 KiB reserved per block)
template <int BM, int BN, uint32_t T = 0>
constexpr int ik_gemm_min_blocks() {
    return (int)((100 * 1024) / (sizeof(IkGemmSmem<BM, BN>) + iq_gemm_grid_bytes<T>() + 1024));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// 32 decoded weights of a row to F16 in shared memory: scale * q + offset in F32, rounded once
template <uint32_t T>
__device__ __forceinline__ void ik_h_store_offset(const kern::Dec32& dec, __half* s_w, int r, int sb) {
    for (int g = 0; g < 4; ++g) {
        const float sc = (g < 2) ? dec.s_lo : dec.s_hi, bi = (g < 2) ? dec.b_lo : dec.b_hi;
        const uint32_t u0 = (uint32_t)dec.w[2 * g], u1 = (uint32_t)dec.w[2 * g + 1];
        auto deq = [&](uint32_t u, int sh) -> float {
            const float q = kern::is_u8_weight<T>() ? (float)((u >> sh) & 0xFFu) : (float)(int8_t)((u >> sh) & 0xFFu);
            return fmaf(sc, q, bi);
        };
        uint4 v;
        v.x = kern::tc_pack_h2(deq(u0, 0), deq(u0, 8));
        v.y = kern::tc_pack_h2(deq(u0, 16), deq(u0, 24));
        v.z = kern::tc_pack_h2(deq(u1, 0), deq(u1, 8));
        v.w = kern::tc_pack_h2(deq(u1, 16), deq(u1, 24));
        *reinterpret_cast<uint4*>(&s_w[ik_h_swz(r, sb * 32 + g * 8)]) = v;
    }
}

// Types without an offset: no integer to float conversion. A byte u = q + 128 goes under the exponent of 1024 (the
// half 0x6400 | u is 1152 + q), minus 1152 is q exactly, times the scale rounded to F16: two half2 operations and one
// byte permute per two weights, one rounding of scale * q
template <uint32_t T>
__device__ __forceinline__ void ik_h_store_scaled(const kern::Dec32& dec, __half* s_w, int r, int sb) {
    static_assert(!kern::has_offset<T>(), "signed bytes without an offset only");
    const uint32_t flip = 0x80808080u;                            // q + 128 as an unsigned byte
    const __half2 base = __half2half2(__ushort_as_half(0x6480));  // 1152
    const __half2 s_lo = __half2half2(__float2half(dec.s_lo)), s_hi = __half2half2(__float2half(dec.s_hi));
    auto two = [&](uint32_t x, uint32_t sel, __half2 sc) -> uint32_t {
        const uint32_t bits = __byte_perm(x, 0x64646464u, sel);
        const __half2 q = __hsub2(*reinterpret_cast<const __half2*>(&bits), base);
        const __half2 v = __hmul2(q, sc);
        return *reinterpret_cast<const uint32_t*>(&v);
    };
    for (int g = 0; g < 4; ++g) {
        const __half2 sc = g < 2 ? s_lo : s_hi;
        const uint32_t x0 = (uint32_t)dec.w[2 * g] ^ flip, x1 = (uint32_t)dec.w[2 * g + 1] ^ flip;
        uint4 v;
        v.x = two(x0, 0x4140, sc), v.y = two(x0, 0x4342, sc), v.z = two(x1, 0x4140, sc), v.w = two(x1, 0x4342, sc);
        *reinterpret_cast<uint4*>(&s_w[ik_h_swz(r, sb * 32 + g * 8)]) = v;
    }
}

// Stages compact 1..2 KiB IQ grids (IQ2_XXS, IQ3_XXS, IQ3_S) into SMEM so k_ik_gemm_split keeps 5 blocks/SM.
template <uint32_t T>
__device__ __forceinline__ const void* stage_ik_gemm_grid() {
    if constexpr (T == 16 || T == 18 || T == 21)
        return kern::stage_iq_grid<T>();
    else
        return nullptr;
}

// The 32 weights of one row and one sub-block (one per thread) of the K chunk at k0, decoded to int8 and scales in
// registers
template <uint32_t T>
__device__ __forceinline__ kern::Dec32 ik_h_fetch(const IkGemmArgs& a, const IkGemmTask& tk, int n0, int k0,
                                                  const void* grid = nullptr) {
    const int r = threadIdx.x >> 1, sb = threadIdx.x & 1;
    kern::Dec32 dec{};
    if (n0 + r < a.out_rows) {
        const uint8_t* base = a.exp_ptrs ? a.exp_ptrs[tk.slot] : a.w + (int64_t)tk.slot * a.exp_bytes;
        const uint8_t* row = base + (int64_t)(n0 + r) * a.row_bytes;
        // The row is read in chunks of 64 values, a few hundred bytes apart per row: bring the next 256 values to the
        // L2 cache a few chunks early, the decode below waits for global loads otherwise (grouped tiles are short)
        if (sb == 0 && (k0 & 255) == 0 && k0 + 256 < a.k) {
            const uint8_t* next = row + (int64_t)(k0 / 256 + 1) * (a.row_bytes * 256 / a.k);
            const int64_t bytes256 = a.row_bytes * 256 / a.k;
            for (int64_t o = 0; o < bytes256; o += 64) asm volatile("prefetch.global.L2 [%0];" ::"l"(next + o));
        }
        if (grid)
            kern::decode_sub_g<T>(row, (k0 >> 5) + sb, dec, grid);
        else
            kern::decode_sub_q8<T>(row, (k0 >> 5) + sb, dec);
    }
    return dec;
}

// The decoded sub-block to F16 in shared memory
template <uint32_t T>
__device__ __forceinline__ void ik_h_put(const kern::Dec32& dec, __half* s_w) {
    const int r = threadIdx.x >> 1, sb = threadIdx.x & 1;
    if constexpr (kern::has_offset<T>())
        ik_h_store_offset<T>(dec, s_w, r, sb);
    else
        ik_h_store_scaled<T>(dec, s_w, r, sb);
}

template <uint32_t T>
__device__ __forceinline__ void ik_h_dequant(const IkGemmArgs& a, const IkGemmTask& tk, int n0, int k0, __half* s_w) {
    ik_h_put<T>(ik_h_fetch<T>(a, tk, n0, k0), s_w);
}

__device__ __forceinline__ void ik_h_cp16(void* dst, const void* src, bool valid) {
    const uint32_t d = kern::tc_smem_u32(dst);
    const int sz = valid ? 16 : 0;  // zero fill outside the task
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(sz));
}

// The activation rows of the tile for K columns k0..k0+63, asynchronously
template <int BM>
__device__ __forceinline__ void ik_h_load_a(const IkGemmArgs& a, const IkGemmTask& tk, int k0, __half* s_a) {
    for (int i = threadIdx.x; i < BM * 8; i += blockDim.x) {
        const int m = i >> 3, c = (i & 7) * 8;
        const int e = tk.offset + tk.m0 + m;
        const bool valid = m < tk.cnt;
        const int pair = valid ? (a.pairs ? a.pairs[e] : e) : 0;
        ik_h_cp16(&s_a[ik_h_swz(m, c)], a.xh + (int64_t)(pair / a.x_div) * a.k + k0 + c, valid);
    }
}

template <int BM, int BN>
__device__ __forceinline__ void ik_h_mma(const __half* s_a, const __half* s_w,
                                         float (&acc)[IkGemmShape<BM, BN>::MT][IkGemmShape<BM, BN>::NT][4]) {
    constexpr int WM = IkGemmShape<BM, BN>::WM, MT = IkGemmShape<BM, BN>::MT, NT = IkGemmShape<BM, BN>::NT;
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
        for (int nt = 0; nt < NT; ++nt) {
            uint32_t bf[2];
            kern::tc_ldm_x2(
                bf, kern::tc_smem_u32(&s_w[ik_h_swz((wn * NT + nt) * 8 + (lane & 7), ks + (((lane >> 3) & 1) << 3))]));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) kern::tc_mma_m16n8k16(acc[mt][nt], af[mt], bf);
        }
    }
}

// The F32 tile to y (the rows of the task, the columns of this block)
template <int BM, int BN>
__device__ __forceinline__ void ik_h_store(const IkGemmArgs& a, const IkGemmTask& tk, int n0,
                                           const float (&acc)[IkGemmShape<BM, BN>::MT][IkGemmShape<BM, BN>::NT][4]) {
    constexpr int WM = IkGemmShape<BM, BN>::WM, MT = IkGemmShape<BM, BN>::MT, NT = IkGemmShape<BM, BN>::NT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = warp % WM, wn = warp / WM;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = (wm * MT + mt) * 16 + (lane >> 2) + r * 8;
            if (m >= tk.cnt) continue;
            const int e = tk.offset + tk.m0 + m;
            const int64_t pair = a.pairs ? a.pairs[e] : e;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int col = n0 + (wn * NT + nt) * 8 + (lane & 3) * 2;
                if (col + 1 < a.out_rows)
                    *reinterpret_cast<float2*>(&a.y[pair * a.out_rows + col]) = {acc[mt][nt][r * 2],
                                                                                 acc[mt][nt][r * 2 + 1]};
            }
        }
}

#endif  // __CUDA_ARCH__ >= 800

static __global__ void k_ik_to_half(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

// grid (ceil(out_rows / BN), tasks), BN * 2 threads
template <uint32_t T, int BM, int BN>
static __global__ void __launch_bounds__(BN * 2, ik_gemm_min_blocks<BM, BN, T>()) k_ik_gemm(IkGemmArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const void* grid = stage_ik_gemm_grid<T>();
    if ((int)blockIdx.y >= (a.n_tasks_dev ? *a.n_tasks_dev : a.n_tasks)) return;
    constexpr int MT = IkGemmShape<BM, BN>::MT, NT = IkGemmShape<BM, BN>::NT;
    __shared__ IkGemmSmem<BM, BN> s;
    const IkGemmTask tk = ik_gemm_task(a, BM);
    if (ik_task_outside(a, tk)) return;
    const int n0 = blockIdx.x * BN;
    float acc[MT][NT][4] = {};
    // While the tile of K chunk i is multiplied, the activations of chunk i + 1 are on their way (cp.async) and its
    // weights are decoded into registers; they go to shared memory once every warp is done with chunk i
    const int n_chunks = a.k / kIkGemmBk;
    ik_h_load_a<BM>(a, tk, 0, s.a[0]);
    asm volatile("cp.async.commit_group;\n");
    ik_h_put<T>(ik_h_fetch<T>(a, tk, n0, 0, grid), s.w);
    asm volatile("cp.async.wait_all;\n");
    __syncthreads();
    for (int i = 0; i < n_chunks; ++i) {
        const int cur = i & 1, nxt = cur ^ 1;
        kern::Dec32 dec{};
        if (i + 1 < n_chunks) {
            ik_h_load_a<BM>(a, tk, (i + 1) * kIkGemmBk, s.a[nxt]);
            asm volatile("cp.async.commit_group;\n");
            dec = ik_h_fetch<T>(a, tk, n0, (i + 1) * kIkGemmBk, grid);
        }
        ik_h_mma<BM, BN>(s.a[cur], s.w, acc);
        asm volatile("cp.async.wait_all;\n");
        __syncthreads();
        if (i + 1 < n_chunks) ik_h_put<T>(dec, s.w);
        __syncthreads();
    }
    ik_h_store<BM, BN>(a, tk, n0, acc);
#else
    (void)a;
#endif
}

// BM = 32 for the experts: the four warps each multiply a quarter of the K chunk for the whole 32 x 64 tile (a warp
// tile of 16 x 32 would spend more shared-memory bandwidth on fragments than on multiplications) and add their partial
// sums at the end
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ik_hs_mma(const __half* s_a, const __half* s_w, float (&acc)[2][8][4]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, ks = warp * 16;
    uint32_t af[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        kern::tc_ldm_x4(af[mt], kern::tc_smem_u32(&s_a[ik_h_swz(mt * 16 + (lane & 15), ks + ((lane >> 4) << 3))]));
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        uint32_t bf[2];
        kern::tc_ldm_x2(bf, kern::tc_smem_u32(&s_w[ik_h_swz(nt * 8 + (lane & 7), ks + (((lane >> 3) & 1) << 3))]));
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) kern::tc_mma_m16n8k16(acc[mt][nt], af[mt], bf);
    }
}
#endif

// Shared memory of the split kernel: the weights are single buffered (decoded into registers while the chunk before is
// multiplied, stored after a barrier), so five blocks fit an SM where four fitted with double buffers
struct IkSplitSmem {
    __half a[2][32 * kIkGemmBk];
    __half w[kIkGemmBn * kIkGemmBk];
};

template <uint32_t T>
static __global__ void __launch_bounds__(128, 5) k_ik_gemm_split(IkGemmArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const void* grid = stage_ik_gemm_grid<T>();
    if ((int)blockIdx.y >= (a.n_tasks_dev ? *a.n_tasks_dev : a.n_tasks)) return;
    __shared__ IkSplitSmem s;
    const IkGemmTask tk = ik_gemm_task(a, 32);
    if (ik_task_outside(a, tk)) return;
    const int n0 = blockIdx.x * kIkGemmBn;
    float acc[2][8][4] = {};
    const int n_chunks = a.k / kIkGemmBk;
    ik_h_load_a<32>(a, tk, 0, s.a[0]);
    asm volatile("cp.async.commit_group;\n");
    ik_h_put<T>(ik_h_fetch<T>(a, tk, n0, 0, grid), s.w);
    asm volatile("cp.async.wait_all;\n");
    __syncthreads();
    for (int i = 0; i < n_chunks; ++i) {
        const int cur = i & 1, nxt = cur ^ 1;
        kern::Dec32 dec{};
        if (i + 1 < n_chunks) {
            ik_h_load_a<32>(a, tk, (i + 1) * kIkGemmBk, s.a[nxt]);
            asm volatile("cp.async.commit_group;\n");
            dec = ik_h_fetch<T>(a, tk, n0, (i + 1) * kIkGemmBk, grid);
        }
        ik_hs_mma(s.a[cur], s.w, acc);
        asm volatile("cp.async.wait_all;\n");
        __syncthreads();
        if (i + 1 < n_chunks) ik_h_put<T>(dec, s.w);
        __syncthreads();
    }
    // The sums of the four warps, one 16-row half of the tile at a time (the smem of the chunks holds 16 KiB of floats)
    float* red = reinterpret_cast<float*>(&s);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j)  // row (lane / 4) + 8 (j / 2), column nt * 8 + (lane % 4) * 2 + j % 2
                red[warp * 1024 + ((lane >> 2) + 8 * (j >> 1)) * 64 + nt * 8 + (lane & 3) * 2 + (j & 1)] =
                    acc[mt][nt][j];
        __syncthreads();
        for (int e = threadIdx.x; e < 1024; e += 128) {
            const int m = mt * 16 + e / 64, c = e % 64;
            if (m >= tk.cnt || n0 + c >= a.out_rows) continue;
            const int ei = tk.offset + tk.m0 + m;
            const int64_t pair = a.pairs ? a.pairs[ei] : ei;
            a.y[pair * a.out_rows + n0 + c] = red[e] + red[1024 + e] + red[2048 + e] + red[3072 + e];
        }
        __syncthreads();
    }
#else
    (void)a;
#endif
}

template <uint32_t T, int BM, int BN>
inline void ik_gemm_launch_t(const IkGemmArgs& a, int grid_tasks, cudaStream_t s) {
    // The weight tiles of one task run side by side (x), so that its activation tile is read from memory once
    const dim3 grid((a.out_rows + BN - 1) / BN, grid_tasks);
    if constexpr (BM == 32)
        k_ik_gemm_split<T><<<grid, 128, 0, s>>>(a);
    else
        k_ik_gemm<T, BM, BN><<<grid, BN * 2, 0, s>>>(a);
}

// Launches the instance of the type, if it is one of Ts
template <int BM, int BN, uint32_t... Ts>
inline bool ik_gemm_launch_any(uint32_t type, const IkGemmArgs& a, int grid_tasks, cudaStream_t s) {
    bool found = false;
    ((type == Ts ? (ik_gemm_launch_t<Ts, BM, BN>(a, grid_tasks, s), found = true) : false), ...);
    return found;
}

template <int BM, int BN = kIkGemmBn>
inline bool ik_gemm_launch(uint32_t type, const IkGemmArgs& a, int grid_tasks, cudaStream_t s) {
    return ik_gemm_launch_any<BM, BN, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42>(type, a, grid_tasks,
                                                                                                 s);
}

}  // namespace tona::cuda
