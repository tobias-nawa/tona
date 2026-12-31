// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compiled-once TU for wide/MMA/multi-row matvecs and F16/BF16 matvec + pair kernels (matvec.h).
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/matvec/matvec_wide.h"

namespace tona::cuda::kern {

namespace {

template <bool IsBf16, int L, int NB>
__global__ void k_matvec_f16(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= a.out_rows) return;
    const uint16_t* wrow = reinterpret_cast<const uint16_t*>(a.w + static_cast<int64_t>(row) * a.row_bytes);
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    for (int i = j; i < a.k; i += L) {
        const float wv = IsBf16 ? bf16_bits_to_f32(wrow[i]) : fp16_bits_to_f32(wrow[i]);
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] = fmaf(wv, a.xf[b * a.k + i], acc[b]);
    }
    reduce_lanes<L, NB>(acc);
    if (j == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) a.y[b * a.out_rows + row] = acc[b];
    }
}

template <bool IsBf16, int L>
__global__ void k_matvec_f16_exp(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const uint16_t* wrow =
        reinterpret_cast<const uint16_t*>(exp_base(a, exp_id) + static_cast<int64_t>(row) * a.row_bytes);
    const float* xb = a.xf + static_cast<int64_t>(x_idx) * a.k;
    float acc = 0.0f;
    for (int i = j; i < a.k; i += L) {
        const float wv = IsBf16 ? bf16_bits_to_f32(wrow[i]) : fp16_bits_to_f32(wrow[i]);
        acc = fmaf(wv, xb[i], acc);
    }
    const uint32_t mask = subwarp_lane_mask(L, lane);
#pragma unroll
    for (int off = L / 2; off > 0; off >>= 1) acc += __shfl_xor_sync(mask, acc, off);
    if (j == 0) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row] = acc;
}

template <bool IsBf16>
void dispatch_f16_exp(const MatvecArgs& a, int rows_blk, int threads, cudaStream_t st) {
    const int nw = (a.n_work > 0) ? a.n_work : (a.nb * a.n_used);
    if (nw <= 0) return;
    dim3 grid((a.out_rows + rows_blk - 1) / rows_blk, nw);
    k_matvec_f16_exp<IsBf16, 16><<<grid, threads, 0, st>>>(a);
}

template <bool IsBf16>
void dispatch_f16(const MatvecArgs& a, cudaStream_t st) {
    if (is_f16_v8_aligned(a)) {
        if (a.nb == 1 && a.out_rows >= 2048 && a.k <= 512 && (a.out_rows & 3) == 0) {
            dispatch_f16_v8_rows<IsBf16, 1>(a, st);
            return;
        }
        dispatch_f16_v8<IsBf16>(a, st);
        return;
    }
    const int threads = 256;
    const int rows_blk = (threads / 32) * 2;
    if (a.exp_ids) {
        dispatch_f16_exp<IsBf16>(a, rows_blk, threads, st);
        return;
    }
    const int blocks = (a.out_rows + rows_blk - 1) / rows_blk;
    switch (a.nb) {
        case 1:
            k_matvec_f16<IsBf16, 16, 1><<<blocks, threads, 0, st>>>(a);
            return;
        case 2:
            k_matvec_f16<IsBf16, 16, 2><<<blocks, threads, 0, st>>>(a);
            return;
        case 3:
            k_matvec_f16<IsBf16, 16, 3><<<blocks, threads, 0, st>>>(a);
            return;
        case 4:
            k_matvec_f16<IsBf16, 16, 4><<<blocks, threads, 0, st>>>(a);
            return;
        case 5:
            k_matvec_f16<IsBf16, 16, 5><<<blocks, threads, 0, st>>>(a);
            return;
        case 6:
            k_matvec_f16<IsBf16, 16, 6><<<blocks, threads, 0, st>>>(a);
            return;
        case 7:
            k_matvec_f16<IsBf16, 16, 7><<<blocks, threads, 0, st>>>(a);
            return;
        default:
            k_matvec_f16<IsBf16, 16, 8><<<blocks, threads, 0, st>>>(a);
            return;
    }
}

}  // namespace

bool launch_matvec_wide(uint32_t type, const MatvecArgs& a, cudaStream_t st) {
    return launch_matvec_wide_impl(type, a, st);
}

void launch_matvec_f16(bool is_bf16, const MatvecArgs& a, cudaStream_t st) {
    if (is_bf16)
        dispatch_f16<true>(a, st);
    else
        dispatch_f16<false>(a, st);
}

void launch_f16_matvec_pair(uint32_t ta, const MatvecArgs& a, uint32_t tb, const MatvecArgs& b, cudaStream_t st) {
    const bool small_nb = (a.nb == 1) || (a.nb <= 4 && (a.out_rows <= 256 || b.out_rows <= 256));
    if (ta == tb && (ta == 1 || ta == 30) && a.k == b.k && a.nb == b.nb && a.xf == b.xf && small_nb &&
        is_f16_v8_aligned(a) && is_f16_v8_aligned(b)) {
        const F16PairArgs p{a, b.w, b.y, b.out_rows, b.row_bytes};
        if (ta == 30) {
            dispatch_f16_v8_pair<true>(p, st);
        } else {
            dispatch_f16_v8_pair<false>(p, st);
        }
        return;
    }
    launch_matvec(ta, a, st);
    launch_matvec(tb, b, st);
}

}  // namespace tona::cuda::kern
