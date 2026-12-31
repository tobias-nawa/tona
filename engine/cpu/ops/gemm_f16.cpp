// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "cpu/ops/gemm_f16.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

#include "cpu/ops/gemm_f16_kernels.h"
#include "cpu/ops/gemm_neon.h"
#include "cpu/team_pool.h"
#include "cpu/x86_features.h"
#include "gguf/quant.h"

namespace tona::cpu::ops {

namespace detail {

void gemm_scratch_failed() { throw std::bad_alloc(); }

namespace {
std::atomic<bool> g_force_scalar{false};
}

void gemm_force_scalar(bool on) { g_force_scalar.store(on, std::memory_order_relaxed); }
bool gemm_scalar_forced() { return g_force_scalar.load(std::memory_order_relaxed); }

}  // namespace detail

namespace {

constexpr int64_t kTileN = detail::kGemmTileN;

void unpack_f16_row(const uint16_t* src, float* dst, int64_t k) {
    for (int64_t i = 0; i < k; ++i) dst[i] = fp16_to_fp32(src[i]);
}

void dot_mr4_nr4(const float* a_base, const float* w_base, int64_t k, int64_t mr, float out_vals[4][4]) {
    for (int64_t mi = 0; mi < mr; ++mi) {
        const float* a = a_base + mi * k;
        for (int64_t r = 0; r < 4; ++r) {
            const float* wr = w_base + r * k;
            float acc = 0.0f;
            for (int64_t i = 0; i < k; ++i) acc += a[i] * wr[i];
            out_vals[mi][r] = acc;
        }
    }
}

#include "cpu/ops/gemm_f16_tile_body.h"

void scalar_f16_tile(const GemmF16Args& args, int64_t n0, int64_t nr) { run_f16_tile(args, n0, nr); }
void scalar_f32_tile(const GemmF32Args& args, int64_t n0, int64_t nr) { run_f32_tile(args, n0, nr); }

const detail::GemmTiles kScalarTiles{scalar_f16_tile, scalar_f32_tile};

// The AVX2 tiles where this build has them and the CPU and the OS can run them, chosen once.
const detail::GemmTiles& tiles() {
    static const detail::GemmTiles* const kChosen = [] {
        const detail::GemmTiles* avx2 = detail::gemm_tiles_avx2();
        return (avx2 != nullptr && detect_avx2().gemm()) ? avx2 : &kScalarTiles;
    }();
    return detail::gemm_scalar_forced() ? kScalarTiles : *kChosen;
}

}  // namespace

void gemm_f16(const GemmF16Args& args) {
    if (!args.a || !args.w || !args.out) throw std::invalid_argument("gemm_f16: null pointer");
    if (args.m == 0 || args.n == 0) return;
#if defined(__aarch64__) && defined(__ARM_NEON)
    detail::gemm_neon_f16(args);
    return;
#endif
    const int64_t n_tiles = (args.n + kTileN - 1) / kTileN;
    const int64_t work = args.m * args.k * args.n;
    const int nt = (args.n_threads > 1 && work >= 131072 && n_tiles > 1)
                       ? std::min<int>(args.n_threads, static_cast<int>(n_tiles))
                       : 1;
    const auto tile = tiles().f16;
    if (nt <= 1) {
        for (int64_t t = 0; t < n_tiles; ++t) {
            const int64_t n0 = t * kTileN;
            tile(args, n0, std::min(kTileN, args.n - n0));
        }
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(n_tiles, [&](int64_t t) {
            const int64_t n0 = t * kTileN;
            tile(args, n0, std::min(kTileN, args.n - n0));
        });
    });
}

void gemm_f32(const GemmF32Args& args) {
    if (!args.a || !args.w || !args.out) throw std::invalid_argument("gemm_f32: null pointer");
    if (args.m == 0 || args.n == 0) return;
#if defined(__aarch64__) && defined(__ARM_NEON)
    detail::gemm_neon_f32(args);
    return;
#endif
    const int64_t n_tiles = (args.n + kTileN - 1) / kTileN;
    const int64_t work = args.m * args.k * args.n;
    const int nt = (args.n_threads > 1 && work >= 131072 && n_tiles > 1)
                       ? std::min<int>(args.n_threads, static_cast<int>(n_tiles))
                       : 1;
    const auto tile = tiles().f32;
    if (nt <= 1) {
        for (int64_t t = 0; t < n_tiles; ++t) {
            const int64_t n0 = t * kTileN;
            tile(args, n0, std::min(kTileN, args.n - n0));
        }
        return;
    }
    tona::cpu::TeamPool::audio_instance().run(nt, [&](tona::cpu::Team& team) {
        team.blocks(n_tiles, [&](int64_t t) {
            const int64_t n0 = t * kTileN;
            tile(args, n0, std::min(kTileN, args.n - n0));
        });
    });
}

}  // namespace tona::cpu::ops