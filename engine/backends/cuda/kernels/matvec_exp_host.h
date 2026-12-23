// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Expert matvec for experts that live in host memory (zero-copy, mapped): the block first copies the contiguous rows it
// needs into shared memory with aligned 16-byte loads, then decodes from there. The decode reads each 256-value block
// of a row in small pieces (quants, high bits, signs, scales, the scale of the block) at different offsets; read
// straight from mapped memory every piece is its own request over the link and the same 32-byte sectors are fetched
// again by several pieces. One streaming copy reads every byte once. The arithmetic is the one of
// k_matvec_q8_exp_w32_rows, on the same bytes, so the results are bit-identical; the copy keeps the address modulo 16,
// so every decode load has the alignment it has in global memory. Picks in VRAM take the same code without the copy.
#pragma once
#include <atomic>
#include <cstdio>

#include "backends/cuda/kernels/matvec_dense_fast.h"
#include "backends/cuda/kernels/matvec_exp_fast.h"
#include "backends/cuda/kernels/matvec_wide.h"
#include "base/env.h"

namespace tona::cuda::kern {

// TONA_CUDA_HOST_ROWS=0 reads the host experts straight from mapped memory again
inline bool host_rows_enabled() {
    static const bool on = env::integer("TONA_CUDA_HOST_ROWS", 1) != 0;
    return on;
}

// The largest dynamic shared memory a block asks for without an opt-in attribute (the static 48 KiB limit)
constexpr size_t kHostRowsSmemMax = 48 * 1024 - 2048;  // 2 KiB for the staged grids and the compiler's own use

template <uint32_t T>
constexpr bool is_sb256_exp_w32() {
    return T == 13 || T == 16 || T == 17 || T == 18 || T == 19 || T == 21 || T == 22 || T == 23 || T == 29;
}

template <uint32_t T>
constexpr int exp_w32_rows() {
    if constexpr (T == 16 || T == 17 || T == 18 || T == 19 || T == 22 || T == 29) return 4;
    if constexpr (T == 21 || T == 13 || T == 23) return 2;
    return 1;
}

// Launches of the staged kernels so far (a test asserts that its host experts really took this path)
inline std::atomic<long>& host_rows_launches() {
    static std::atomic<long> n{0};
    return n;
}

// The shared memory a block needs for the rows of one expert (row_bytes in bytes): the rows,
// plus the head that the aligned start adds and a vector of slack
inline size_t exp_host_smem_bytes(int rows_per_block, int64_t row_bytes) {
    return static_cast<size_t>(rows_per_block * row_bytes) + 32;
}

// The block's rows [row_lo, row_lo + n) of one expert, copied to `sm` so that sm[skew] holds the first byte
__device__ __forceinline__ int stage_rows(const uint8_t* base, int row_lo, int n, int64_t row_bytes, uint8_t* sm) {
    const uint8_t* lo = base + static_cast<int64_t>(row_lo) * row_bytes;
    const int skew = static_cast<int>(reinterpret_cast<uintptr_t>(lo) & 15);
    const uint8_t* src =
        lo - skew;  // a 16-byte segment never crosses a page, so the aligned reads stay in mapped pages
    const int64_t total = skew + static_cast<int64_t>(n) * row_bytes;
    const int nvec = static_cast<int>((total + 15) / 16);
    for (int i = threadIdx.x; i < nvec; i += blockDim.x)
        reinterpret_cast<uint4*>(sm)[i] = __ldcs(reinterpret_cast<const uint4*>(src) + i);
    __syncthreads();
    return skew;
}

template <uint32_t T, int R>
__global__ void k_matvec_q8_exp_w32_rows_host(MatvecArgs a) {
    extern __shared__ __align__(16) uint8_t host_rows[];
    const int lane = threadIdx.x & 31, g = lane >> 3, j = lane & 7;
    const int row0 = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * R;
    const void* grid = stage_iq_grid<T>();
    const int work_idx = blockIdx.y;
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const int exp_id = a.exp_ids[work_idx];
    const uint8_t* base = exp_base(a, exp_id);
    const int blk_row0 = blockIdx.x * (blockDim.x / 32) * R;
    const uint8_t* rows = base;  // row i of the expert is rows + i * row_bytes
    int64_t row_shift = 0;       // the staged copy holds the rows from blk_row0 on
    if (base >= a.host_lo &&
        base < a.host_hi) {  // the same for the whole block: the barrier inside is reached by every thread
        const int n = min(static_cast<int>(blockDim.x / 32) * R, a.out_rows - blk_row0);
        const int skew = stage_rows(base, blk_row0, n, a.row_bytes, host_rows);
        rows = host_rows + skew;
        row_shift = blk_row0;
    }
    if (row0 >= a.out_rows) return;
    const int n_sb = a.k >> 8;
    const int8_t* xb = a.xq + static_cast<int64_t>(x_idx) * a.k;
    const Q8Meta* mb = a.meta + static_cast<int64_t>(x_idx) * (a.k >> 5);
    float acc[R] = {};
    for (int sb0 = 0; sb0 < n_sb; sb0 += 4) {
        const int sb = sb0 + g;
        float r[R] = {}, md = 0.0f;
        if (sb < n_sb) {
            const int sub = sb * 8 + j;
            Dec32 o[R];
#pragma unroll
            for (int i = 0; i < R; ++i)
                decode_sub_g<T>(rows + (static_cast<int64_t>(min(row0 + i, a.out_rows - 1)) - row_shift) * a.row_bytes,
                                sub, o[i], grid);
            int32_t xi[8];
            load_x_sub(xb, sub, xi);
            const Q8Meta m = mb[sub];
            md = m.d;
#pragma unroll
            for (int i = 0; i < R; ++i) r[i] = sub_dot_r<T>(o[i], xi, m);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float dk = __shfl_sync(0xFFFFFFFFu, md, j + 8 * k);
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const float rk = __shfl_sync(0xFFFFFFFFu, r[i], j + 8 * k);
                if (g == 0 && (sb0 + k) < n_sb) acc[i] = fmaf(dk, rk, acc[i]);
            }
        }
    }
    if (g == 0) store_exp_rows<R>(a, acc, row0, work_idx);
}

// The L = 8 lanes per row kernels (every type, k not a multiple of 256 included): 16 R rows per block, each group of 8
// lanes reads R rows; the order of the sums is that of k_matvec_q8_exp<T, 8> and k_matvec_q8_exp_l8_rows<T, R>
template <uint32_t T, int R>
__global__ void k_matvec_q8_exp_l8_rows_host(MatvecArgs a) {
    extern __shared__ __align__(16) uint8_t host_rows[];
    const int lane = threadIdx.x & 31, j = lane & 7;
    const int blk_row0 = blockIdx.x * (blockDim.x / 8) * R;  // 4 groups of 8 lanes per warp
    const int row0 = ((blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * 4 + (lane >> 3)) * R;
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const uint8_t* base = exp_base(a, exp_id);
    const uint8_t* rows = base;
    int64_t row_shift = 0;
    if (base >= a.host_lo && base < a.host_hi) {
        const int n = min(static_cast<int>(blockDim.x / 8) * R, a.out_rows - blk_row0);
        rows = host_rows + stage_rows(base, blk_row0, n, a.row_bytes, host_rows);
        row_shift = blk_row0;
    }
    if (row0 >= a.out_rows) return;
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const uint8_t* rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        rp[r] = rows + (static_cast<int64_t>(min(row0 + r, a.out_rows - 1)) - row_shift) * a.row_bytes;
    const int subs = a.k / 32;
    const int8_t* xb = a.xq + static_cast<int64_t>(x_idx) * a.k;
    const Q8Meta* mb = a.meta + static_cast<int64_t>(x_idx) * subs;
    float acc[R] = {};
    for (int sub = j; sub < subs; sub += 8) {
        Dec32 o[R];
#pragma unroll
        for (int r = 0; r < R; ++r) decode_sub_q8<T>(rp[r], sub, o[r]);
        int32_t xi[8];
        load_x_sub(xb, sub, xi);
        const Q8Meta m = mb[sub];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = apply_sub_q8<T>(o[r], xi, m, acc[r]);
    }
    const uint32_t mask = subwarp_lane_mask(8, lane);
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc[r] += __shfl_xor_sync(mask, acc[r], off);
        if (j == 0 && row0 + r < a.out_rows) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row0 + r] = acc[r];
    }
}

// One warp per row, 256-value super-blocks (the kernels of is_sb256_exp_w32)
template <uint32_t T>
inline bool dispatch_exp_host_w32(const MatvecArgs& a, int nw, cudaStream_t st) {
    constexpr int R = exp_w32_rows<T>();
    const int r = (R > 1 && (T == 16 || nw > 8) && wide_mv_enabled()) ? R : 1;
    const size_t smem = exp_host_smem_bytes(4 * r, a.row_bytes);
    if (smem > kHostRowsSmemMax) return false;
    const dim3 grid((a.out_rows + 4 * r - 1) / (4 * r), nw);
    if (r == 1)
        k_matvec_q8_exp_w32_rows_host<T, 1><<<grid, 128, smem, st>>>(a);
    else
        k_matvec_q8_exp_w32_rows_host<T, (R > 1 ? R : 1)><<<grid, 128, smem, st>>>(a);
    return true;
}

// Groups of 8 lanes per row, any type and k
template <uint32_t T>
inline bool dispatch_exp_host_l8(const MatvecArgs& a, int nw, cudaStream_t st) {
    constexpr int R = (T == 42) ? 4 : 1;
    const int threads = matvec_block_threads();
    const int r = (T == 42 && nw > 8 && wide_mv_enabled()) ? R : 1;
    const int rpb = threads / 8 * r;  // rows per block: groups of 8 lanes x r rows
    const size_t smem = exp_host_smem_bytes(rpb, a.row_bytes);
    if (smem > kHostRowsSmemMax) return false;
    const dim3 grid((a.out_rows + rpb - 1) / rpb, nw);
    if (r == 1)
        k_matvec_q8_exp_l8_rows_host<T, 1><<<grid, threads, smem, st>>>(a);
    else
        k_matvec_q8_exp_l8_rows_host<T, R><<<grid, threads, smem, st>>>(a);
    return true;
}

// Says once per expert type which path its host experts take, so that no run can be mistaken for the other
template <uint32_t T>
inline void say_host_rows_once(const char* path, const char* why) {
    static std::atomic_flag said;
    if (!said.test_and_set()) std::fprintf(stderr, "host rows: %s for expert type %u%s\n", path, T, why);
}

// Launches the staged kernel for a pass whose expert table has host experts, when the rows fit in shared memory;
// false: the caller launches the kernel it would launch without host experts (same kernel choice as dispatch_q8_exp)
template <uint32_t T>
inline bool dispatch_exp_host(const MatvecArgs& a, int nw, cudaStream_t st) {
    if (!a.exp_ptrs || !a.host_hi) return false;  // all experts in VRAM: nothing to stage
    if (!host_rows_enabled()) {
        say_host_rows_once<T>("direct", " (TONA_CUDA_HOST_ROWS=0)");
        return false;
    }
    bool launched = false;
    if constexpr (is_sb256_exp_w32<T>()) {
        if ((a.k & 255) == 0 && a.k >= 1024)
            launched = dispatch_exp_host_w32<T>(a, nw, st);
        else
            launched = dispatch_exp_host_l8<T>(a, nw, st);
    } else {
        launched = dispatch_exp_host_l8<T>(a, nw, st);
    }
    if (launched) {
        host_rows_launches().fetch_add(1, std::memory_order_relaxed);
        say_host_rows_once<T>("staged", "");
    } else {
        say_host_rows_once<T>("direct", " (a block's rows do not fit the shared memory)");
    }
    return launched;
}

}  // namespace tona::cuda::kern
