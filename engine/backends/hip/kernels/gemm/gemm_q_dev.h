// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GEMM with the weights in GGUF format: each block unpacks the 128 rows of its output tile into the LDS per K step,
// without an f16 copy in memory. For experts with few tokens per chunk. The kernels and the launch planning are
// here; gemm_q.hip and gemm_q_bolt.hip each name the formats they instantiate (a format of one architecture does
// not change the machine code of the units of the others).
#pragma once

#include <cstdlib>
#include <cstring>

#include "backends/hip/kernels/gemm/gemm_deq_dev.h"
#include "backends/hip/kernels/gemm/gemm_dev.h"
#include "base/env.h"

namespace tona::gpu {

namespace {

constexpr int QT = 64;  // tokens per tile
constexpr int GEMM_Q_MAX_SEGS = 64;

struct GemmQArgs {
    GemmQSeg s[GEMM_Q_MAX_SEGS];
    int32_t tile0[GEMM_Q_MAX_SEGS + 1];
    int32_t nseg;
};

// Sub-block to f16 in the LDS. Formats with an int8 unpacker (matvec_dev.h: tables from the LDS, IQ4 values through
// v_perm from registers) go through decode_q8, w = s * q + b per 16-value half; the float formats through deq_sub.
// With deq_sub alone (tables read from memory per value) IQ4_NL took three times as long as the grid formats.
template <uint32_t TY>
__device__ __forceinline__ void deq_lds(const uint8_t* row, int in, int sub, const Tabs& tb, _Float16* dst) {
    if constexpr (TY == 0 || TY == 1 || TY == 30) {
        float o[32];
        deq_sub<TY>(row, sub, o);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            half8 h;
#pragma unroll
            for (int j = 0; j < 8; j++) h[j] = (_Float16)o[8 * q + j];
            *reinterpret_cast<half8*>(dst + 8 * q) = h;
        }
    } else {
        Dec o;
        decode_row<TY>(row, in, sub, tb, o);
#pragma unroll
        for (int q = 0; q < 4; q++) {  // 8 values = 2 words
            const float sc = q < 2 ? o.s_lo : o.s_hi, bo = q < 2 ? o.b_lo : o.b_hi;
            half8 h;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const uint32_t wd = (uint32_t)o.w[2 * q + j / 4], by = (wd >> (8 * (j % 4))) & 0xff;
                const float v = q8_unsigned<TY>() ? (float)by : (float)(int8_t)by;
                h[j] = (_Float16)(sc * v + bo);
            }
            *reinterpret_cast<half8*>(dst + 8 * q) = h;
        }
    }
}

template <uint32_t TY>
__device__ __forceinline__ void load_iq_lds() {
    if constexpr (TY == 16) load_iq2xxs_lds();  // before the barrier in TABS_DECL
    if constexpr (TY == 17) load_iq2xs_lds();
    if constexpr (TY == 19 || TY == 29) load_iq1s_lds();
}

// Per K step (32 values) threads 0..127 unpack one row of the output tile, 128..255 load X (64 x 32).
// 8 waves as 2 (T) x 4 (N), 32 x 32 per wave = 2 x 2 WMMA tiles.
template <uint32_t TY>
__global__ __launch_bounds__(256) void k_gemm_q(GemmQArgs a) {
    load_iq_lds<TY>();
    TABS_DECL;
    __shared__ __attribute__((aligned(16))) _Float16 sa[QT * LDK], sb[BN * LDK];
    const int b = blockIdx.x;
    int si = 0;
    while (si + 1 < a.nseg && b >= a.tile0[si + 1]) si++;
    const GemmQSeg& S = a.s[si];
    const int T = S.t, N = S.n, K = S.k;
    const int nt = (T + QT - 1) / QT, nn = (N + BN - 1) / BN, loc = b - a.tile0[si];
    const int g = loc / (GT * nn), gt = min(GT, nt - g * GT), in = loc % (GT * nn);
    const int t0 = (g * GT + in % gt) * QT, n0 = (in / gt) * BN;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wt = (wave >> 2) * 32, wn = (wave & 3) * 32;
    const uint8_t* wrow = row_at<TY>(S.w, min(n0 + tid, N - 1), S.row_bytes);  // for tid < 128
    const int xi = tid - 128, xr = xi >> 1, xc = (xi & 1) * 16;
    const _Float16* xrow = S.x + (int64_t)min(t0 + xr, T - 1) * S.ldx + xc;  // for tid >= 128
    float8 acc[2][2] = {};
    const WaveFrag f{wt, wn, lane & 15, (lane >> 4) * 8};
    for (int k = 0; k < K; k += BK) {
        if (tid < 128) {
            deq_lds<TY>(wrow, K, k / 32, tabs, &sb[tid * LDK]);
        } else {
            *reinterpret_cast<int4v*>(&sa[xr * LDK + xc]) = *reinterpret_cast<const int4v*>(xrow + k);
            *reinterpret_cast<int4v*>(&sa[xr * LDK + xc + 8]) = *reinterpret_cast<const int4v*>(xrow + k + 8);
        }
        lds_sync();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) mma_kstep<2, 2, LDK>(sa, sb, f, kk, acc);
        lds_sync();
    }
    store_tile_q<2, 2>(&S, {t0, n0}, f, acc);
}

// Second generation: K step 64, all 256 threads unpack one sub-block each (row tid / 2, sub-block tid % 2) and load
// TT / 32 x 16 bytes of X each (TT x 64). In the first one only 128 threads unpacked while the others loaded 4 KB and
// waited. TT tokens per tile: 64, or 128 for experts with many tokens (every tile unpacks the 128 weight rows of its
// output columns again, so twice the tokens per tile halve the unpacking per token). The K sum of every output element
// runs in the same order of WMMA steps whatever TT is, so the results are bit-identical.
template <uint32_t TY, int TT>
__global__ __launch_bounds__(256) void k_gemm_q2(GemmQArgs a) {
    constexpr int NI = TT / 32, XR = TT / 32;
    load_iq_lds<TY>();
    TABS_DECL;
    __shared__ __attribute__((aligned(16))) _Float16 sa[TT * LDK2], sb[BN * LDK2];
    const int b = blockIdx.x;
    int si = 0;
    while (si + 1 < a.nseg && b >= a.tile0[si + 1]) si++;
    const GemmQSeg& S = a.s[si];
    const int T = S.t, N = S.n, K = S.k;
    const int nt = (T + TT - 1) / TT, nn = (N + BN - 1) / BN, loc = b - a.tile0[si];
    const int g = loc / (GT * nn), gt = min(GT, nt - g * GT), in = loc % (GT * nn);
    const int t0 = (g * GT + in % gt) * TT, n0 = (in / gt) * BN;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    // A partial last token tile of up to TT / 2 tokens (the experts see few tokens per pass: 42 % of the tile rows were
    // empty at 13K): the four waves of the upper token half have nothing to compute and skip the WMMAs. The order of
    // the K sum of every output element is unchanged, so the result is bit-identical.
    const bool half = T - t0 <= TT / 2;
    const WaveFrag f{(wave >> 2) * (TT / 2), (wave & 3) * 32, lane & 15, (lane >> 4) * 8};
    const int dr = tid >> 1, dh = tid & 1;
    const uint8_t* wrow = row_at<TY>(S.w, min(n0 + dr, N - 1), S.row_bytes);
    const _Float16* xr[XR];
#pragma unroll
    for (int q = 0; q < XR; q++) xr[q] = S.x + (int64_t)min(t0 + 32 * q + (tid >> 3), T - 1) * S.ldx + (tid & 7) * 8;
    float8 acc[NI][2] = {};
    for (int k = 0; k < K; k += BK2) {
        int4v xv[XR];
#pragma unroll
        for (int q = 0; q < XR; q++) xv[q] = *reinterpret_cast<const int4v*>(xr[q] + k);
        deq_lds<TY>(wrow, K, k / 32 + dh, tabs, &sb[dr * LDK2 + dh * 32]);
#pragma unroll
        for (int q = 0; q < XR; q++)
            *reinterpret_cast<int4v*>(&sa[(32 * q + (tid >> 3)) * LDK2 + (tid & 7) * 8]) = xv[q];
        lds_sync();
        if (!half || wave < 4) {
#pragma unroll
            for (int kk = 0; kk < BK2; kk += 16) mma_kstep<NI, 2, LDK2>(sa, sb, f, kk, acc);
        }
        lds_sync();
    }
    if (!half || wave < 4) store_tile_q<NI, 2>(&S, {t0, n0}, f, acc);
}

}  // namespace
}  // namespace tona::gpu

#include "backends/hip/kernels/gemm/gemm_iq_l1_dev.h"
#include "backends/hip/kernels/gemm/gemm_q4k_dev.h"

namespace tona::gpu {
namespace {

template <uint32_t TY>
constexpr bool q2_has_iq_tabs() {
    return TY == 16 || TY == 17 || TY == 18 || TY == 19 || TY == 21 || TY == 22 || TY == 29;
}

#ifndef TONA_HIP_RDNA3
// Per-format minimal LDS table loader: allocates and copies only the table(s) TY actually reads (0 B for non-IQ
// formats, 1-3 KB for IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S, 8 KB for IQ2_S) instead of TABS_DECL's unconditional 14 KB.
template <uint32_t TY>
__device__ __forceinline__ void copy_tab16(void* dst, const void* src, int bytes) {
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int i = (int)threadIdx.x; i < bytes / 16; i += 256) d4[i] = s4[i];
}

struct SwizDst {
    _Float16* row_sb;
    int dr, dh;
};

template <uint32_t TY, bool L1>
__device__ __forceinline__ void deq_lds_swiz_quant(const uint8_t* row, int in, int sub, const Tabs& tb, SwizDst dst) {
    const int sw = dst.dr & 7;
    Dec o;
    if constexpr (L1)
        decode_row_l1<TY>(row, in, sub, tb, o);
    else
        decode_row<TY>(row, in, sub, tb, o);
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const float sc = q < 2 ? o.s_lo : o.s_hi, bo = q < 2 ? o.b_lo : o.b_hi;
        half8 h;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t wd = (uint32_t)o.w[2 * q + j / 4], by = (wd >> (8 * (j % 4))) & 0xff;
            const float v = q8_unsigned<TY>() ? (float)by : (float)(int8_t)by;
            h[j] = (_Float16)(sc * v + bo);
        }
        *reinterpret_cast<half8*>(dst.row_sb + ((dst.dh * 4 + q) ^ sw) * 8) = h;
    }
}

template <uint32_t TY, bool L1 = false>
__device__ __forceinline__ void deq_lds_swiz(const uint8_t* row, int in, int sub, const Tabs& tb, SwizDst dst) {
    if constexpr (TY == 0 || TY == 1 || TY == 30) {
        const int sw = dst.dr & 7;
        float o[32];
        deq_sub<TY>(row, sub, o);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            half8 h;
#pragma unroll
            for (int j = 0; j < 8; j++) h[j] = (_Float16)o[8 * q + j];
            *reinterpret_cast<half8*>(dst.row_sb + ((dst.dh * 4 + q) ^ sw) * 8) = h;
        }
    } else {
        deq_lds_swiz_quant<TY, L1>(row, in, sub, tb, dst);
    }
}

template <int XR>
__device__ __forceinline__ void q2_load_x(const _Float16* const (&xr)[XR], int k, int4v (&xv)[XR]) {
#pragma unroll
    for (int q = 0; q < XR; q++) xv[q] = *reinterpret_cast<const int4v*>(xr[q] + k);
}

template <int NI>
__device__ __forceinline__ void q2_mma_k64(const _Float16* sa, const _Float16* sb, WaveFrag f, bool active,
                                           float8 (&acc)[NI][2]) {
    if (!active) return;
#pragma unroll
    for (int kk = 0; kk < BK2; kk += 16) mma_kstep_swiz<NI, 2>(sa, sb, f, kk, acc);
}

// Swizzled, minimal-LDS, register-pipelined k_gemm_q2 for RDNA4 (gfx12), bit-identical to k_gemm_q2<TY, TT>:
// - XOR-swizzled LD = 64 (no padding -> 24 KB at TT=64, 32 KB at TT=128 -> 2 WG/CU on all non-table formats and
//   all formats at TT=64, zero bank conflicts)
// - Minimal per-type LDS tables (saves 6-14 KB LDS and global table copies per workgroup)
// - Overlaps next K-step X global loads with the 4 WMMA K-steps
template <uint32_t TY, bool L1 = false>
__device__ __forceinline__ void load_swiz_tabs(Tabs& tabs) {
    if constexpr (L1 && q2_l1_capable<TY>()) {
        if constexpr (TY == 18) tabs.iq3xxs = d_iq3xxs_grid, tabs.m3 = d_kmask3;
        if constexpr (TY == 21) tabs.iq3s = d_iq3s_grid;
        return;
    }
    if constexpr (TY == 16) {
        load_iq2xxs_lds();
        __shared__ __attribute__((aligned(16))) uint64_t lds_m3[128];
        copy_tab16<TY>(lds_m3, d_kmask3, sizeof(lds_m3));
        tabs.m3 = lds_m3;
        lds_sync();
    } else if constexpr (TY == 17) {
        load_iq2xs_lds();
        __shared__ __attribute__((aligned(16))) uint64_t lds_m3[128];
        copy_tab16<TY>(lds_m3, d_kmask3, sizeof(lds_m3));
        tabs.m3 = lds_m3;
        lds_sync();
    } else if constexpr (TY == 19 || TY == 29) {
        load_iq1s_lds();
        lds_sync();
    } else if constexpr (TY == 18) {
        __shared__ __attribute__((aligned(16))) uint32_t lds_iq3xxs[256];
        __shared__ __attribute__((aligned(16))) uint64_t lds_m3[128];
        copy_tab16<TY>(lds_iq3xxs, d_iq3xxs_grid, sizeof(lds_iq3xxs));
        copy_tab16<TY>(lds_m3, d_kmask3, sizeof(lds_m3));
        tabs.iq3xxs = lds_iq3xxs, tabs.m3 = lds_m3;
        lds_sync();
    } else if constexpr (TY == 21) {
        __shared__ __attribute__((aligned(16))) uint32_t lds_iq3s[512];
        copy_tab16<TY>(lds_iq3s, d_iq3s_grid, sizeof(lds_iq3s));
        tabs.iq3s = lds_iq3s;
        lds_sync();
    } else if constexpr (TY == 22) {
        __shared__ __attribute__((aligned(16))) uint64_t lds_iq2s[1024];
        copy_tab16<TY>(lds_iq2s, d_iq2s_grid, sizeof(lds_iq2s));
        tabs.iq2s = lds_iq2s;
        lds_sync();
    }
}
#endif

// Always defined so the host stub matches every offload arch; launch_gemm_q only dispatches it on gfx12.
template <uint32_t TY, int TT, bool L1 = false>
__global__ __launch_bounds__(256, (TT == 64 || !q2_has_iq_tabs<TY>() || (L1 && q2_l1_capable<TY>()))
                                      ? 2
                                      : 1) void k_gemm_q2_swiz(GemmQArgs a) {
#ifdef TONA_HIP_RDNA3
    (void)a;
#else
    constexpr int NI = TT / 32, XR = TT / 32;
    Tabs tabs{};
    load_swiz_tabs<TY, L1>(tabs);
    __shared__ __attribute__((aligned(16))) _Float16 sa[TT * Q4K_LD], sb[BN * Q4K_LD];
    const int b = blockIdx.x;
    int si = 0;
    while (si + 1 < a.nseg && b >= a.tile0[si + 1]) si++;
    const GemmQSeg& S = a.s[si];
    const int T = S.t, N = S.n, K = S.k;
    const TileOrigin o = tile_origin(b - a.tile0[si], (T + TT - 1) / TT, (N + BN - 1) / BN, TT, BN);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const bool active = (T - o.t0 > TT / 2) || (wave < 4);
    const WaveFrag f{(wave >> 2) * (TT / 2), (wave & 3) * 32, lane & 15, (lane >> 4) * 8};
    const int dr = tid >> 1, dh = tid & 1;
    const uint8_t* wrow = row_at<TY>(S.w, min(o.n0 + dr, N - 1), S.row_bytes);
    const _Float16* xr[XR];
#pragma unroll
    for (int q = 0; q < XR; q++) xr[q] = S.x + (int64_t)min(o.t0 + 32 * q + (tid >> 3), T - 1) * S.ldx + (tid & 7) * 8;

    int4v xv[XR];
    q2_load_x<XR>(xr, 0, xv);
    q4k_store_sa<XR>(sa, tid, xv);
    deq_lds_swiz<TY, L1>(wrow, K, dh, tabs, {&sb[dr * Q4K_LD], dr, dh});
    lds_sync();

    float8 acc[NI][2] = {};
    for (int k = 0; k < K; k += BK2) {
        const int kn = k + BK2;
        int4v xv_n[XR];
        if (kn < K) q2_load_x<XR>(xr, kn, xv_n);
        q2_mma_k64<NI>(sa, sb, f, active, acc);
        lds_sync();
        if (kn < K) {
            q4k_store_sa<XR>(sa, tid, xv_n);
            deq_lds_swiz<TY, L1>(wrow, K, kn / 32 + dh, tabs, {&sb[dr * Q4K_LD], dr, dh});
            lds_sync();
        }
    }
    if (active) store_tile_q<NI, 2>(&S, o, f, acc);
#endif
}

bool gemm_q_is_gfx12() {
    static const bool is_gfx12 = [] {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
        return std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
    }();
    return is_gfx12;
}

using QLauncher = void (*)(const GemmQArgs&, int, bool, bool, hipStream_t);

template <uint32_t TY>
bool iq_l1_enabled() {
    static const int mask = (int)tona::env::integer("TONA_GEMMQ_IQ_L1", 9);
    if constexpr (TY == 18 || TY == 21) return (mask & 1) != 0;
    if constexpr (TY == 29) return (mask & 8) != 0;
    return false;
}

template <uint32_t TY>
void launch_gemm_q(const GemmQArgs& a, int tiles, bool k64, bool wide, hipStream_t stream) {
    static const bool legacy = tona::env::flag("TONA_GEMMQ_LEGACY");
    if (k64 && !legacy && gemm_q_is_gfx12()) {
        if constexpr (TY == 12) {
            if (wide)
                k_gemm_q4k<128><<<tiles, 256, 0, stream>>>(a);
            else
                k_gemm_q4k<64><<<tiles, 256, 0, stream>>>(a);
        } else if constexpr (q2_l1_capable<TY>()) {
            if (wide && iq_l1_enabled<TY>())
                k_gemm_q2_swiz<TY, 128, true><<<tiles, 256, 0, stream>>>(a);
            else if (wide)
                k_gemm_q2_swiz<TY, 128, false><<<tiles, 256, 0, stream>>>(a);
            else
                k_gemm_q2_swiz<TY, 64, false><<<tiles, 256, 0, stream>>>(a);
        } else {
            if (wide)
                k_gemm_q2_swiz<TY, 128><<<tiles, 256, 0, stream>>>(a);
            else
                k_gemm_q2_swiz<TY, 64><<<tiles, 256, 0, stream>>>(a);
        }
        return;
    }
    if (k64 && wide)
        k_gemm_q2<TY, 128><<<tiles, 256, 0, stream>>>(a);
    else if (k64)
        k_gemm_q2<TY, 64><<<tiles, 256, 0, stream>>>(a);
    else
        k_gemm_q<TY><<<tiles, 256, 0, stream>>>(a);
}

struct QFormat {
    uint32_t type;
    QLauncher launch;
};

// One launch worth of segments: up to GEMM_MAX_SEGS non-empty ones starting at segs[first]
struct QLaunch {
    GemmQArgs a{};
    int tiles = 0, next = 0;
    bool k64 = true, wide = false;
};

// Tokens per tile 128 from this mean of tokens per segment on (TONA_GEMMQ_T128_MIN, 0 turns the wide tile off):
// below it the second half of most tiles is empty and only the unpacking is spent twice as wide.
// 96: between T = 64 (wide tile 1 to 25 % slower) and T = 100 (8 to 13 % faster) of tona-hip-gemm-q-bench
// (research/measurements/2026-11-16-prefill-lever7.md); T = 160 is slower again (5 to 13 %), the mean is a weak
// predictor, the end-to-end gain (+0.45 to +0.62 %) is in the same file
int wide_min() {
    static const int v = (int)tona::env::integer("TONA_GEMMQ_T128_MIN", 96);
    return v;
}

QLaunch collect_q(const GemmQSeg* segs, int nseg, int first, bool allow_k64) {
    QLaunch l;
    l.k64 = allow_k64;
    int i = first;  // empty segments do not count: continue at i
    int64_t tokens = 0;
    for (; i < nseg && l.a.nseg < GEMM_Q_MAX_SEGS; i++) {
        const GemmQSeg& s = segs[i];
        if (s.t <= 0 || s.n <= 0) continue;
        if (s.k % BK || s.ldx % 8 || reinterpret_cast<uintptr_t>(s.x) % 16)
            throw std::runtime_error(std::format("gemm_q: K = {} or alignment does not fit", s.k));
        l.k64 = l.k64 && s.k % BK2 == 0;
        l.a.s[l.a.nseg++] = s;
        tokens += s.t;
    }
    l.wide = l.k64 && wide_min() > 0 && l.a.nseg > 0 && tokens >= (int64_t)wide_min() * l.a.nseg;
    const int tt = l.wide ? 2 * QT : QT;
    for (int k = 0; k < l.a.nseg; k++) {
        l.a.tile0[k] = l.tiles;
        l.tiles += ((l.a.s[k].t + tt - 1) / tt) * ((l.a.s[k].n + BN - 1) / BN);
    }
    l.a.tile0[l.a.nseg] = l.tiles;
    l.next = i;
    return l;
}

// All launches of one gemm_q call with the table of one unit; false if the table has no kernel for the type
inline bool run_gemm_q(const QFormat* table, size_t n, uint32_t type, const GemmQSeg* segs, int nseg,
                       hipStream_t stream) {
    static const bool v1 = tona::env::flag("TONA_GEMMQ_V1");  // first generation only
    const QFormat* fmt = nullptr;
    for (size_t i = 0; i < n; i++)
        if (table[i].type == type) fmt = &table[i];
    if (!fmt) {  // an unsupported type is an error only if something would run
        for (int i = 0; i < nseg; i++)
            if (segs[i].t > 0 && segs[i].n > 0) return false;
        return true;
    }
    for (int i0 = 0; i0 < nseg;) {
        const QLaunch l = collect_q(segs, nseg, i0, !v1);
        i0 = l.next;
        if (l.tiles == 0) continue;
        fmt->launch(l.a, l.tiles, l.k64, l.wide, stream);
        HIPCHECK(hipGetLastError());
    }
    return true;
}

}  // namespace
}  // namespace tona::gpu
