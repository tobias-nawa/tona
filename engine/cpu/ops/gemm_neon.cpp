// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "cpu/ops/gemm_neon.h"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

#include <algorithm>
#include <vector>

#include "cpu/team_pool.h"

namespace tona::cpu::ops::detail {

namespace {

// Register tile: 2 rows of A against 4 rows of W, 8 partial sums each = 16 of the 32 vector registers for the sums, 4
// for A and 2 for the W block in flight. Four W rows are what the x86 kernels take too.
constexpr int kMr = 2;
constexpr int kNr = 4;
// One block of A rows stays in the L2 cache while every tile of W passes over it. 512 KiB is a fraction of the 12 MB
// that an M1 shares among its performance cores, and well below the smaller L2 of the base chips.
constexpr int64_t kBlockBytes = 512 * 1024;

inline float hsum(float32x4_t lo, float32x4_t hi) {
    const float32x4_t s = vaddq_f32(lo, hi);                            // lane l + lane l + 4
    const float32x2_t t = vadd_f32(vget_low_f32(s), vget_high_f32(s));  // lane 0 + 2, lane 1 + 3
    return vget_lane_f32(t, 0) + vget_lane_f32(t, 1);
}

// MR rows of A against the 4 rows of W (k floats each, contiguous): out[r][c]
template <int MR>
void dot_tile(const float* a, const float* w, int64_t k, float out[kMr][kNr]) {
    float32x4_t lo[MR][kNr], hi[MR][kNr];
    for (int r = 0; r < MR; ++r)
        for (int c = 0; c < kNr; ++c) lo[r][c] = hi[r][c] = vdupq_n_f32(0.0f);
    int64_t i = 0;
    for (; i + 7 < k; i += 8) {
        float32x4_t al[MR], ah[MR];
        for (int r = 0; r < MR; ++r) {
            al[r] = vld1q_f32(a + r * k + i);
            ah[r] = vld1q_f32(a + r * k + i + 4);
        }
        for (int c = 0; c < kNr; ++c) {
            const float32x4_t wl = vld1q_f32(w + c * k + i);
            const float32x4_t wh = vld1q_f32(w + c * k + i + 4);
            for (int r = 0; r < MR; ++r) {
                lo[r][c] = vfmaq_f32(lo[r][c], al[r], wl);
                hi[r][c] = vfmaq_f32(hi[r][c], ah[r], wh);
            }
        }
    }
    for (int r = 0; r < MR; ++r)
        for (int c = 0; c < kNr; ++c) out[r][c] = hsum(lo[r][c], hi[r][c]);
    // compiled with -ffp-contract=off: a product and its sum round separately, in the order of k
    for (; i < k; ++i)
        for (int r = 0; r < MR; ++r)
            for (int c = 0; c < kNr; ++c) out[r][c] += a[r * k + i] * w[c * k + i];
}

struct Operands {
    const float* a;
    const float* w32;     // [n, k], or null
    const uint16_t* w16;  // [n, k], or null
    const float* bias;
    float* out;
    int64_t m, k, n;
    bool accumulate;
};

inline void convert_f16_row(const uint16_t* src, float* dst, int64_t k) {
    int64_t i = 0;
    for (; i + 3 < k; i += 4) vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i))));
    for (; i < k; ++i) {
        const float16x4_t h = vreinterpret_f16_u16(vdup_n_u16(src[i]));
        dst[i] = vgetq_lane_f32(vcvt_f32_f16(h), 0);
    }
}

// The W tile (rows n0 .. n0 + nr) as 4 contiguous F32 rows; rows past nr are zero and their outputs dropped
const float* w_tile_of(const Operands& op, int64_t n0, int64_t nr) {
    thread_local std::vector<float> tile;
    if (op.w32 && nr == kNr) return op.w32 + n0 * op.k;
    tile.assign(static_cast<size_t>(kNr * op.k), 0.0f);
    for (int64_t r = 0; r < nr; ++r) {
        if (op.w32)
            std::copy_n(op.w32 + (n0 + r) * op.k, static_cast<size_t>(op.k), tile.data() + r * op.k);
        else
            convert_f16_row(op.w16 + (n0 + r) * op.k, tile.data() + r * op.k, op.k);
    }
    return tile.data();
}

void run_task(const Operands& op, int64_t m0, int64_t m1, int64_t n0) {
    const int64_t nr = std::min<int64_t>(kNr, op.n - n0);
    const float* w = w_tile_of(op, n0, nr);
    for (int64_t r0 = m0; r0 < m1; r0 += kMr) {
        const int mr = static_cast<int>(std::min<int64_t>(kMr, m1 - r0));
        float v[kMr][kNr] = {};
        if (mr == kMr)
            dot_tile<kMr>(op.a + r0 * op.k, w, op.k, v);
        else
            dot_tile<1>(op.a + r0 * op.k, w, op.k, v);
        for (int r = 0; r < mr; ++r) {
            float* dst = op.out + (r0 + r) * op.n + n0;
            for (int64_t c = 0; c < nr; ++c) {
                if (op.accumulate)
                    dst[c] += v[r][c];
                else
                    dst[c] = op.bias ? v[r][c] + op.bias[n0 + c] : v[r][c];
            }
        }
    }
}

void run(const Operands& op, int n_threads) {
    const int64_t n_tiles = (op.n + kNr - 1) / kNr;
    const int64_t rows = std::max<int64_t>(kMr, kBlockBytes / (4 * std::max<int64_t>(op.k, 1)) / kMr * kMr);
    const int64_t m_blocks = (op.m + rows - 1) / rows;
    const int64_t tasks = n_tiles * m_blocks;
    // task t: block t / n_tiles of A against tile t % n_tiles of W, so neighbouring tasks share a block of A
    const auto task = [&](int64_t t) {
        const int64_t mb = t / n_tiles, nt = t % n_tiles;
        run_task(op, mb * rows, std::min(op.m, (mb + 1) * rows), nt * kNr);
    };
    const int64_t work = op.m * op.k * op.n;
    const int nt =
        (n_threads > 1 && work >= 131072 && tasks > 1) ? std::min<int>(n_threads, static_cast<int>(tasks)) : 1;
    if (nt <= 1) {
        for (int64_t t = 0; t < tasks; ++t) task(t);
        return;
    }
    TeamPool::audio_instance().run(nt, [&](Team& team) { team.blocks(tasks, task); });
}

}  // namespace

void gemm_neon_f16(const GemmF16Args& args) {
    run(Operands{args.a, nullptr, args.w, args.bias, args.out, args.m, args.k, args.n, args.accumulate},
        args.n_threads);
}

void gemm_neon_f32(const GemmF32Args& args) {
    run(Operands{args.a, args.w, nullptr, args.bias, args.out, args.m, args.k, args.n, args.accumulate},
        args.n_threads);
}

}  // namespace tona::cpu::ops::detail
#endif
