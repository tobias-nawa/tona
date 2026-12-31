// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Q4_K expert GEMM (q4k_run in gemm_q4k_dev.h, tile 128 tokens x 128 weight rows) with parts left out, at the
// shapes of Ornith's prefill. Measurement tool: variants give wrong results by design, only the time counts; ABL 0 must
// equal the kernel bit for bit. ABL bits: 1 fragments from registers instead of the LDS, 2 no weight unpack in the
// loop, 4 no X store to the LDS in the loop, 8 no global loads in the loop, 16 no tile store. Usage: gemm_ablate [reps]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "backends/hip/kernels/gemm/gemm_q_dev.h"

static void ck(hipError_t e, int line) {
    if (e != hipSuccess) {
        std::printf("hip error %s at line %d\n", hipGetErrorString(e), line);
        std::exit(1);
    }
}
#define CK(x) ck((x), __LINE__)

namespace tona::gpu {
namespace {

template <int ABL, int NI>
__device__ __forceinline__ void kstep_abl(const _Float16* sa, const _Float16* sb, const WaveFrag f, int kk,
                                          float8 (&acc)[NI][2], const half8 (&fixed)[NI + 2]) {
    if constexpr (ABL & 1) {
#pragma unroll
        for (int i = 0; i < NI; i++)
#pragma unroll
            for (int j = 0; j < 2; j++)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fixed[i], fixed[NI + j], acc[i][j]);
    } else {
        mma_kstep_swiz<NI, 2>(sa, sb, f, kk, acc);
    }
}

template <int ABL, int NI>
__device__ __forceinline__ void epilogue_abl(const GemmQSeg* S, const TileOrigin o, const WaveFrag f,
                                             float8 (&acc)[NI][2]) {
    if constexpr (ABL & 16) {
        // The store is left out; one value per lane keeps the accumulators alive.
        float sum = 0;
#pragma unroll
        for (int i = 0; i < NI; i++) sum += acc[i][0][0] + acc[i][1][0];
        if (sum == 1.2345f) S->y[0] = sum;
    } else {
        store_tile_q<NI, 2>(S, o, f, acc);
    }
}

// Per-thread constants of the loads and the staging
template <int XR>
struct Ctx {
    const uint8_t* wrow;
    const _Float16* xr[XR];
    _Float16 *sa, *sb;
    int tid, dr, dh;
};

template <int XR>
__device__ __forceinline__ void load_step_abl(const Ctx<XR>& c, int k, int4v (&xv)[XR], uint4& qs, uint4& hdr,
                                              bool need_hdr) {
    const uint8_t* blk = c.wrow + (k >> 8) * 144;
    if (need_hdr && c.dh == 0) hdr = *reinterpret_cast<const uint4*>(blk);
    qs = *reinterpret_cast<const uint4*>(blk + 16 + ((k >> 6) & 3) * 32 + c.dh * 16);
#pragma unroll
    for (int q = 0; q < XR; q++) xv[q] = *reinterpret_cast<const int4v*>(c.xr[q] + k);
}

template <int ABL, int XR>
__device__ __forceinline__ void stage_abl(const Ctx<XR>& c, int kn, uint4 hdr, uint4 qs_n, const int4v (&xv_n)[XR]) {
    if constexpr (!(ABL & 4)) q4k_store_sa<XR>(c.sa, c.tid, xv_n);
    if constexpr (!(ABL & 2)) q4k_stage_sb(c.sb, c.dr, c.dh, kn, hdr, qs_n);
}

template <int ABL, int NI>
__device__ __forceinline__ void mma_abl(const _Float16* sa, const _Float16* sb, const WaveFrag f, float8 (&acc)[NI][2],
                                        const half8 (&fixed)[NI + 2], bool active) {
    if (!active) return;
#pragma unroll
    for (int kk = 0; kk < BK2; kk += 16) kstep_abl<ABL, NI>(sa, sb, f, kk, acc, fixed);
}

template <int ABL, int TT>
__global__ __launch_bounds__(256, 2) void k_q4k_abl(GemmQArgs a) {
    constexpr int NI = TT / 32, XR = TT / 32;
    __shared__ __attribute__((aligned(16))) _Float16 sa[TT * Q4K_LD], sb[BN * Q4K_LD];
    const int b = blockIdx.x;
    int si = 0;
    while (si + 1 < a.nseg && b >= a.tile0[si + 1]) si++;
    const GemmQSeg& S = a.s[si];
    const int T = S.t, N = S.n, K = S.k;
    const int nt = (T + TT - 1) / TT, nn = (N + BN - 1) / BN;
    const TileOrigin o = tile_origin(b - a.tile0[si], nt, nn, TT, BN);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const bool active = !(T - o.t0 <= TT / 2) || wave < 4;
    const WaveFrag f{(wave >> 2) * (TT / 2), (wave & 3) * 32, lane & 15, (lane >> 4) * 8};
    Ctx<XR> c{row_at<12>(S.w, min(o.n0 + (tid >> 1), N - 1), S.row_bytes), {}, sa, sb, tid, tid >> 1, tid & 1};
#pragma unroll
    for (int q = 0; q < XR; q++)
        c.xr[q] = S.x + (int64_t)min(o.t0 + 32 * q + (tid >> 3), T - 1) * S.ldx + (tid & 7) * 8;
    int4v xv[XR];
    uint4 qs{}, hdr{};
    load_step_abl<XR>(c, 0, xv, qs, hdr, true);
    q4k_store_sa<XR>(sa, tid, xv);
    q4k_stage_sb(sb, c.dr, c.dh, 0, hdr, qs);
    lds_sync();
    half8 fixed[NI + 2];
#pragma unroll
    for (int i = 0; i < NI + 2; i++) fixed[i] = *reinterpret_cast<const half8*>(&sa[(f.r + 16 * i) * Q4K_LD + f.kh]);
    float8 acc[NI][2] = {};
    for (int k = 0; k < K; k += BK2) {
        const int kn = k + BK2;
        uint4 qs_n{}, hdr_n = hdr;
        int4v xv_n[XR];
        if (!(ABL & 8) && kn < K) load_step_abl<XR>(c, kn, xv_n, qs_n, hdr_n, (kn & 255) == 0);
        mma_abl<ABL, NI>(sa, sb, f, acc, fixed, active);
        lds_sync();
        if (kn < K) {
            hdr = hdr_n;
            stage_abl<ABL, XR>(c, kn, hdr, qs_n, xv_n);
            lds_sync();
        }
    }
    if (active) epilogue_abl<ABL, NI>(&S, o, f, acc);
}

template <int ABL>
void run(const GemmQArgs& a, int tiles) {
    k_q4k_abl<ABL, 128><<<tiles, 256>>>(a);
}

using Fn = void (*)(const GemmQArgs&, int);

}  // namespace
}  // namespace tona::gpu

namespace {

struct Case {
    const char* name;
    int rows, k;
};

using Variant = std::pair<const char*, tona::gpu::Fn>;

float median_ms(tona::gpu::Fn f, const tona::gpu::GemmQArgs& a, int tiles, int reps) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)), CK(hipEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r < reps; r++) {
        CK(hipEventRecord(e0));
        f(a, tiles);
        CK(hipEventRecord(e1)), CK(hipEventSynchronize(e1));
        float t;
        CK(hipEventElapsedTime(&t, e0, e1));
        ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

void run_case_ablate(const Case& c, int tokens, int experts, int reps, const std::vector<Variant>& variants) {
    using namespace tona::gpu;
    const int64_t rb = (int64_t)(c.k / 256) * 144;
    std::mt19937 rng(7);
    std::vector<uint8_t> hw((size_t)experts * c.rows * rb);
    for (auto& b : hw) b = (uint8_t)rng();
    std::vector<_Float16> hx((size_t)experts * tokens * c.k);
    for (auto& v : hx) v = (_Float16)(((int)(rng() & 255) - 128) / 256.0f);
    uint8_t* dw;
    _Float16* dx;
    float* dy;
    CK(hipMalloc(&dw, hw.size())), CK(hipMalloc(&dx, hx.size() * 2));
    CK(hipMalloc(&dy, (size_t)experts * tokens * c.rows * 4));
    CK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    GemmQArgs a{};
    a.nseg = experts;
    int tiles = 0;
    for (int e = 0; e < experts; e++) {
        a.s[e] = {dx + (size_t)e * tokens * c.k,
                  dw + (size_t)e * c.rows * rb,
                  dy + (size_t)e * tokens * c.rows,
                  tokens,
                  c.rows,
                  c.k,
                  c.k,
                  c.rows,
                  rb};
        a.tile0[e] = tiles;
        tiles += ((tokens + 127) / 128) * ((c.rows + BN - 1) / BN);
    }
    a.tile0[experts] = tiles;
    const double flop = 2.0 * experts * tokens * c.rows * c.k;
    std::printf("== %s, %d experts x %d tokens, %d tiles\n", c.name, experts, tokens, tiles);
    std::vector<float> ref((size_t)experts * tokens * c.rows), got(ref.size());
    k_gemm_q4k<128><<<tiles, 256>>>(a);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(ref.data(), dy, ref.size() * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < variants.size(); i++) {
        CK(hipMemset(dy, 0, ref.size() * 4));
        variants[i].second(a, tiles);
        CK(hipDeviceSynchronize());
        const char* bits = "n/a";
        if (i == 0) {
            CK(hipMemcpy(got.data(), dy, ref.size() * 4, hipMemcpyDeviceToHost));
            bits = std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0 ? "identical to k_gemm_q4k" : "DIFFER";
        }
        const double ms = median_ms(variants[i].second, a, tiles, reps);
        std::printf("%-56s %8.3f ms %6.2f TFLOPS  %s\n", variants[i].first, ms, flop / ms / 1e9, bits);
        std::fflush(stdout);
    }
    CK(hipFree(dw)), CK(hipFree(dx)), CK(hipFree(dy));
}

}  // namespace

int main(int argc, char** argv) {
    using namespace tona::gpu;
    const int reps = argc > 1 ? std::atoi(argv[1]) : 10;
    const Case cases[] = {{"gate/up Q4_K (512 x 2048)", 512, 2048}, {"down Q4_K (2048 x 512)", 2048, 512}};
    const std::vector<Variant> variants = {
        {"kernel as it is (copy, ABL 0)", run<0>},
        {"fragments from registers (no LDS reads)", run<1>},
        {"no weight unpack in the loop", run<2>},
        {"no X store to the LDS in the loop", run<4>},
        {"no global loads in the loop", run<8>},
        {"no unpack, no X store", run<6>},
        {"no unpack, no X store, no global loads", run<14>},
        {"only the WMMA loop (no reads, unpack, stores, loads)", run<15>},
        {"no tile store (epilogue)", run<16>},
        {"only the WMMA loop and no tile store", run<31>},
    };
    for (const auto& c : cases) run_case_ablate(c, 960, 64, reps, variants);
    return 0;
}
