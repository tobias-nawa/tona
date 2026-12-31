// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Does one WMMA step give the same bits for the same operand row in every row of the tile? The packed attention tile
// (fattn_tile.h) puts the rows of two tokens side by side; on RDNA 3 it differs from one token per tile in the bits
// (test_gpu_fattn), on RDNA 4 it does not. Here A has the same random vector in two rows i and j and random vectors in
// the others, B is random; the sum runs over several K steps like the attention loop. The result rows i and j are
// compared bit for bit for every pair, and the whole product against float64 (so the operand layout is the one the
// shared wmma_f16_w32 expects). Prints the pairs that differ; the exit code only reports a wrong product.
// Needs the GPU, no model. Usage: test_gpu_wmma_rows [trials, default every ordered row pair twice]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "backends/hip/kernels/wmma_f16.h"
#include "backends/hip/tools/tona_hip_check.h"

using tona::tools::DeviceBuffer;

namespace {

constexpr int N = 16, STEPS = 8, K = 16 * STEPS;

// One wave: lane (l & 15, l >> 4) holds row (A) or column (B) l & 15 and the k values (l >> 4) * 8 .. + 7 of each
// 16-wide step; the accumulator element e is row (l >> 4) * 8 + e, column l & 15
__global__ void k_wmma_rows(const _Float16* a, const _Float16* b, float* c) {
    const int lane = threadIdx.x, r16 = lane & 15, kh = (lane >> 4) * 8;
    tona::gpu::wmma_float8 acc = {};
    for (int s = 0; s < STEPS; s++) {
        tona::gpu::wmma_half8 av, bv;
        for (int i = 0; i < 8; i++) av[i] = a[r16 * K + s * 16 + kh + i], bv[i] = b[(s * 16 + kh + i) * N + r16];
        acc = tona::gpu::wmma_f16_w32(av, bv, acc);
    }
    for (int e = 0; e < 8; e++) c[(kh + e) * N + r16] = acc[e];
}

// Relative error of the card's product against float64, over the magnitude of the sum of the products
double worst_error(const std::vector<_Float16>& a, const std::vector<_Float16>& b, const std::vector<float>& c) {
    double worst = 0;
    for (int r = 0; r < N; r++)
        for (int col = 0; col < N; col++) {
            double ref = 0, mag = 1e-30;
            for (int k = 0; k < K; k++) ref += (double)a[r * K + k] * (double)b[k * N + col], mag += std::fabs(ref);
            worst = std::max(worst, std::fabs(c[r * N + col] - ref) / mag);
        }
    return worst;
}

int bits_differ(const std::vector<float>& c, int i, int j) {
    int n = 0;
    for (int col = 0; col < N; col++) {
        uint32_t bi, bj;
        std::memcpy(&bi, &c[i * N + col], 4), std::memcpy(&bj, &c[j * N + col], 4);
        n += bi != bj;
    }
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    int trials = N * (N - 1) * 2;  // every ordered pair of rows twice
    if (argc > 1) {
        char* end = nullptr;
        errno = 0;
        const long parsed = std::strtol(argv[1], &end, 10);
        if (errno != 0 || end == argv[1] || *end != '\0' || parsed < 0 || parsed > INT_MAX) {
            std::fprintf(stderr, "test_gpu_wmma_rows: invalid trial count '%s'\n", argv[1]);
            return 2;
        }
        trials = static_cast<int>(parsed);
    }
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<_Float16> a(N * K), b(K * N);
    std::vector<float> c(N * N);
    DeviceBuffer da(a.size() * 2), db(b.size() * 2), dc(c.size() * 4);
    long diff[N][N] = {};
    double worst = 0;
    for (int t = 0; t < trials; t++) {
        for (auto& v : a) v = (_Float16)u(rng);
        for (auto& v : b) v = (_Float16)u(rng);
        const int i = t % N, j = (i + 1 + (t / N) % (N - 1)) % N;  // every ordered pair of different rows in turn
        std::memcpy(&a[j * K], &a[i * K], K * 2);                  // the same row vector in rows i and j
        CHECK(hipMemcpy(da.get(), a.data(), a.size() * 2, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(db.get(), b.data(), b.size() * 2, hipMemcpyHostToDevice));
        k_wmma_rows<<<1, 32>>>(da.get<_Float16>(), db.get<_Float16>(), dc.get<float>());
        CHECK(hipMemcpy(c.data(), dc.get(), c.size() * 4, hipMemcpyDeviceToHost));
        diff[std::min(i, j)][std::max(i, j)] += bits_differ(c, i, j);
        worst = std::max(worst, worst_error(a, b, c));
    }
    long same_half = 0, cross_half = 0, pairs_diff = 0;
    for (int i = 0; i < N; i++)
        for (int j = i + 1; j < N; j++) {
            (i / 8 == j / 8 ? same_half : cross_half) += diff[i][j];
            pairs_diff += diff[i][j] > 0;
        }
    std::printf("wmma rows: %d trials, worst error against float64 %.2e\n", trials, worst);
    std::printf(
        "wmma rows: result bits differ between equal rows: %ld (same half of the tile), %ld (across halves), "
        "%ld of 120 row pairs affected\n",
        same_half, cross_half, pairs_diff);
    const bool ok = worst < 1e-2;
    std::printf("%s\n", ok ? "wmma_rows: ok" : "wmma_rows: the product is wrong (operand layout)");
    return ok ? 0 : 1;
}
