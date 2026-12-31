// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Q8_0 matrix products of the reader's text model against a CPU product of the same blocks: the prompt tile and the
// decode tile, odd row counts and a width that is no multiple of the tile. Needs the GPU, no model file.
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/models/mineru/text_kernels.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda::reader;

struct Case {
    int T, N, K;
};

double run_case(const Case& c, bool narrow, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const int bpr = c.K / kQ8Block;
    std::vector<uint8_t> w(static_cast<size_t>(c.N) * bpr * kQ8Bytes);
    std::vector<float> wf(static_cast<size_t>(c.N) * c.K), xf(static_cast<size_t>(c.T) * c.K);
    std::vector<__half> xh(xf.size());
    for (int n = 0; n < c.N; ++n) {
        for (int b = 0; b < bpr; ++b) {
            uint8_t* blk = w.data() + (static_cast<size_t>(n) * bpr + b) * kQ8Bytes;
            const __half d = __float2half(0.02f + 0.01f * (rng() % 7));
            std::memcpy(blk, &d, 2);
            for (int i = 0; i < kQ8Block; ++i) {
                const int8_t q = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
                blk[2 + i] = static_cast<uint8_t>(q);
                wf[static_cast<size_t>(n) * c.K + b * kQ8Block + i] = __half2float(d) * float(q);
            }
        }
    }
    for (size_t i = 0; i < xf.size(); ++i) {
        xh[i] = __float2half(dist(rng));
        xf[i] = __half2float(xh[i]);
    }
    uint8_t* dw = nullptr;
    __half* dx = nullptr;
    float* dy = nullptr;
    EXPECT(cudaMalloc(&dw, w.size()) == cudaSuccess && cudaMalloc(&dx, xh.size() * 2) == cudaSuccess &&
           cudaMalloc(&dy, static_cast<size_t>(c.T) * c.N * 4) == cudaSuccess);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
    if (narrow) {
        k_gemm_q8_small<<<(c.N + 15) / 16, 32>>>(dx, dw, dy, c.T, c.N, c.K);
    } else {
        const dim3 grid((c.N + kQ8Tile - 1) / kQ8Tile, (c.T + kQ8Tile - 1) / kQ8Tile);
        k_gemm_q8<<<grid, kQ8Threads>>>(dx, dw, dy, c.T, c.N, c.K);
    }
    EXPECT(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> y(static_cast<size_t>(c.T) * c.N);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dw), cudaFree(dx), cudaFree(dy);
    double worst = 0.0;
    for (int t = 0; t < c.T; ++t) {
        for (int n = 0; n < c.N; ++n) {
            double ref = 0.0, mag = 0.0;
            for (int k = 0; k < c.K; ++k) {
                const double p = double(xf[static_cast<size_t>(t) * c.K + k]) * wf[static_cast<size_t>(n) * c.K + k];
                ref += p;
                mag += std::fabs(p);
            }
            worst = std::max(worst, std::fabs(y[static_cast<size_t>(t) * c.N + n] - ref) / (mag + 1e-9));
        }
    }
    return worst;
}

}  // namespace

int main() {
    return tona::test::run("cuda_reader_q8", [] {
        std::mt19937 rng(7);
        // error relative to the sum of the magnitudes: F16 rounding of the dequantized weight (2^-11) plus F32 sums
        const double bound = 2e-3;
        for (const Case& c : {Case{3, 70, 64}, Case{16, 896, 896}, Case{1, 17, 4864}})
            EXPECT(run_case(c, true, rng) < bound);
        for (const Case& c : {Case{5, 70, 64}, Case{130, 896, 896}, Case{64, 1000, 4864}})
            EXPECT(run_case(c, false, rng) < bound);
    });
}
