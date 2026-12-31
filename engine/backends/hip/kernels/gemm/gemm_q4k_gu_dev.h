// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Q4_K gate and up GEMM of the experts with the SwiGLU in the epilogue (RDNA4). The tile is TT tokens x 64 columns of
// both matrices: per 16 columns the weight tile holds 16 gate rows and then 16 up rows, so the two WMMA column tiles of
// a wave are the gate and the up value of the same (token, column) in the same lane. The loop is q4k_run of
// gemm_q4k_dev.h; every output sums its K in the same order, so the result equals the separate stages bit for bit.
#pragma once

#include "backends/hip/kernels/gemm/gemm_q_dev.h"
#include "backends/hip/kernels/silu_dev.h"
#include "backends/hip/kernels/vgpr_budget.h"

namespace tona::gpu {
namespace {

constexpr int GU_COLS = 64;  // columns per tile: 4 column waves of 16
constexpr int GU_THREADS = 256;
constexpr int GU_LD = 64;  // halves per LDS row (Q4K_LD)

// LDS of one workgroup: the X tile of TT tokens and the weight tile of BN rows
template <int TT>
constexpr size_t gu_lds_bytes() {
    return (static_cast<size_t>(TT) + BN) * GU_LD * sizeof(_Float16);
}

struct GuArgs {
    GemmQGuSeg s[GEMM_Q_MAX_SEGS];
    int32_t tile0[GEMM_Q_MAX_SEGS + 1];
    int32_t nseg;
};

#ifndef TONA_HIP_RDNA3

static_assert(GU_LD == Q4K_LD);

template <int TT>
__device__ __forceinline__ void gu_epilogue(const GemmQGuSeg& S, const TileOrigin o, const WaveFrag f, int wave,
                                            const float8 (&acc)[TT / 32][2]) {
    const int n = o.n0 + (wave & 3) * 16 + f.r;
    if (n >= S.n) return;
#pragma unroll
    for (int i = 0; i < TT / 32; i++)
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int t = o.t0 + f.wt + i * 16 + wmma_row(f.kh, e);
            if (t < S.t) S.act[(int64_t)t * S.ldact + n] = (_Float16)(silu_f(acc[i][0][e]) * acc[i][1][e]);
        }
}

template <int TT>
__device__ __forceinline__ void gu_run(const GuArgs& a) {
    constexpr int NI = TT / 32, XR = TT / 32;
    __shared__ __attribute__((aligned(16))) _Float16 sa[TT * Q4K_LD], sb[BN * Q4K_LD];
    const int b = blockIdx.x;
    int si = 0;
    while (si + 1 < a.nseg && b >= a.tile0[si + 1]) si++;
    const GemmQGuSeg& S = a.s[si];
    const int T = S.t, N = S.n, K = S.k;
    const TileOrigin o = tile_origin(b - a.tile0[si], (T + TT - 1) / TT, (N + GU_COLS - 1) / GU_COLS, TT, GU_COLS);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const bool active = T - o.t0 > TT / 2 || wave < 4;  // a partial last token tile of up to TT / 2 tokens: waves 0..3
    const WaveFrag f{(wave >> 2) * (TT / 2), (wave & 3) * 32, lane & 15, (lane >> 4) * 8};
    const int dr = tid >> 1, dh = tid & 1;
    // Weight row dr: column block dr / 32, matrix (dr / 16) % 2 (0 gate, 1 up), column dr % 16 of that block
    const int col = min(o.n0 + (dr >> 5) * 16 + (dr & 15), N - 1);
    const uint8_t* wrow = row_at<12>(((dr >> 4) & 1) ? S.wu : S.wg, col, S.row_bytes);
    const _Float16* xr[XR];
#pragma unroll
    for (int q = 0; q < XR; q++) xr[q] = S.x + (int64_t)min(o.t0 + 32 * q + (tid >> 3), T - 1) * S.ldx + (tid & 7) * 8;
    auto load_step = [&](int k, int4v(&xv)[XR], uint4& qs, uint4& hdr, bool need_hdr) {
        const uint8_t* blk = wrow + (k >> 8) * 144;
        if (need_hdr && dh == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        qs = *reinterpret_cast<const uint4*>(blk + 16 + ((k >> 6) & 3) * 32 + dh * 16);
#pragma unroll
        for (int q = 0; q < XR; q++) xv[q] = *reinterpret_cast<const int4v*>(xr[q] + k);
    };
    int4v xv[XR];
    uint4 qs{}, hdr{};
    load_step(0, xv, qs, hdr, true);
    q4k_store_sa<XR>(sa, tid, xv);
    q4k_stage_sb(sb, dr, dh, 0, hdr, qs);
    lds_sync();
    float8 acc[NI][2] = {};
    for (int k = 0; k < K; k += BK2) {
        const int kn = k + BK2;
        uint4 qs_n{}, hdr_n = hdr;
        int4v xv_n[XR];
        if (kn < K) load_step(kn, xv_n, qs_n, hdr_n, (kn & 255) == 0);
        q2_mma_k64<NI>(sa, sb, f, active, acc);
        lds_sync();
        if (kn < K) {
            hdr = hdr_n;
            q4k_store_sa<XR>(sa, tid, xv_n);
            q4k_stage_sb(sb, dr, dh, kn, hdr, qs_n);
            lds_sync();
        }
    }
    if (active) gu_epilogue<TT>(S, o, f, wave, acc);
}

#endif

// Registers: the cap (vgpr_budget.h) at which the workgroups that the LDS lets share a compute unit (two for both
// tiles) fit into the SIMDs
template <int TT>
__global__ __launch_bounds__(GU_THREADS)
    __attribute__((amdgpu_waves_per_eu(waves_per_simd(GU_THREADS, gu_lds_bytes<TT>())))) void k_gemm_q4k_gu(GuArgs a) {
#ifdef TONA_HIP_RDNA3
    (void)a;
#else
    gu_run<TT>(a);
#endif
}

}  // namespace
}  // namespace tona::gpu
