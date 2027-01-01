// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compiled-once TU for standard GGUF matvec types (F32, Q8_0, Q4_K, Q5_K, Q6_K) and top-level launch_matvec (matvec.h).
#include <stdexcept>
#include <string>

#include "backends/cuda/kernels/tu/matvec_impl.h"

namespace tona::cuda::kern {

namespace {

template <int L, int NB>
__global__ void k_matvec_f32(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= a.out_rows) return;
    const float* wrow = reinterpret_cast<const float*>(a.w + static_cast<int64_t>(row) * a.row_bytes);
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
    for (int i = j; i < a.k; i += L) {
        const float wv = wrow[i];
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] = fmaf(wv, a.xf[b * a.k + i], acc[b]);
    }
    reduce_lanes<L, NB>(acc);
    if (j == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) a.y[b * a.out_rows + row] = acc[b];
    }
}

template <int L>
__global__ void k_matvec_f32_exp(MatvecArgs a) {
    constexpr int kRowsPerWarp = 32 / L;
    const int lane = threadIdx.x & 31;
    const int j = lane & (L - 1);
    const int row = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * kRowsPerWarp + (lane / L);
    if (row >= a.out_rows) return;
    const int work_idx = blockIdx.y;
    const int exp_id = a.exp_ids[work_idx];
    const int x_idx = a.work_x_idx ? a.work_x_idx[work_idx] : (work_idx / a.x_div);
    const float* wrow = reinterpret_cast<const float*>(exp_base(a, exp_id) + static_cast<int64_t>(row) * a.row_bytes);
    const float* xb = a.xf + static_cast<int64_t>(x_idx) * a.k;
    float acc = 0.0f;
    for (int i = j; i < a.k; i += L) acc = fmaf(wrow[i], xb[i], acc);
    const uint32_t mask = subwarp_lane_mask(L, lane);
#pragma unroll
    for (int off = L / 2; off > 0; off >>= 1) acc += __shfl_xor_sync(mask, acc, off);
    if (j == 0) a.y[static_cast<int64_t>(work_idx) * a.out_rows + row] = acc;
}

template <int NB>
void dispatch_f32_nb(const MatvecArgs& a, cudaStream_t st) {
    const int threads = 256;
    if ((a.k & 3) == 0 && a.k >= 128) {
        constexpr int L = 32;
        const int rows_blk = threads / 32;
        k_matvec_f32_v4<L, NB><<<(a.out_rows + rows_blk - 1) / rows_blk, threads, 0, st>>>(a);
        return;
    }
    constexpr int L = 16;
    const int rows_blk = (threads / 32) * (32 / L);
    k_matvec_f32<L, NB><<<(a.out_rows + rows_blk - 1) / rows_blk, threads, 0, st>>>(a);
}

void dispatch_f32(const MatvecArgs& a, cudaStream_t st) {
    if (a.exp_ids) {
        const int nw = (a.n_work > 0) ? a.n_work : (a.nb * a.n_used);
        if (nw <= 0) return;
        const int threads = 256;
        const int rows_blk = (threads / 32) * 2;
        dim3 grid((a.out_rows + rows_blk - 1) / rows_blk, nw);
        k_matvec_f32_exp<16><<<grid, threads, 0, st>>>(a);
        return;
    }
    switch (a.nb) {
        case 1:
            dispatch_f32_nb<1>(a, st);
            return;
        case 2:
            dispatch_f32_nb<2>(a, st);
            return;
        case 3:
            dispatch_f32_nb<3>(a, st);
            return;
        case 4:
            dispatch_f32_nb<4>(a, st);
            return;
        case 5:
            dispatch_f32_nb<5>(a, st);
            return;
        case 6:
            dispatch_f32_nb<6>(a, st);
            return;
        case 7:
            dispatch_f32_nb<7>(a, st);
            return;
        default:
            dispatch_f32_nb<8>(a, st);
            return;
    }
}

}  // namespace

std::atomic<long>& host_rows_launches() {
    static std::atomic<long> n{0};
    return n;
}

bool launch_matvec_std(uint32_t type, const MatvecArgs& a, cudaStream_t st) {
    switch (type) {
        case 0:
            dispatch_f32(a, st);
            return true;
        case 1:
            launch_matvec_f16(false, a, st);
            return true;
        case 30:
            launch_matvec_f16(true, a, st);
            return true;
        case 8:
            dispatch_q8<8>(a, st);
            return true;
        case 12:
            dispatch_q8<12>(a, st);
            return true;
        case 13:
            dispatch_q8<13>(a, st);
            return true;
        case 14:
            dispatch_q8<14>(a, st);
            return true;
        default:
            return false;
    }
}

void launch_matvec(uint32_t type, const MatvecArgs& a, cudaStream_t st) {
    if (launch_matvec_wide(type, a, st) || launch_matvec_std(type, a, st) || launch_matvec_iq(type, a, st)) return;
    throw std::runtime_error("CUDA matvec: unsupported ggml type " + std::to_string(type));
}

}  // namespace tona::cuda::kern
