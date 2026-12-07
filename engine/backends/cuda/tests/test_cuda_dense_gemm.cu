// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// dense_gemm (the batched prefill's matrix product, F16 tensor cores with F32 accumulate) against a
// double dot product, for F16 and F32 matrices over odd shapes (rows or k no multiple of the tile, k no multiple of 8),
// and the property the prompt cache needs: a token's row is the same bits whatever number of tokens the call has. Needs
// the GPU, no model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/kernels/fp8_gemm.h"

namespace {

using namespace tona::cuda;
std::mt19937 rng(11);

template <class T>
DevBuf upload(const std::vector<T>& v) {
    DevBuf b(std::max<size_t>(v.size() * sizeof(T), 4));
    cuda_check(cudaMemcpy(b.raw(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return b;
}

struct Case {
    uint32_t type;  // 1: F16 matrix, 0: F32 matrix (decoded to the scratch first)
    int n_tok, rows, k;
};

std::vector<float> run(const Case& c, const std::vector<float>& w, const std::vector<__half>& xh, int n_tok) {
    const size_t wn = static_cast<size_t>(c.rows) * c.k;
    DevBuf dw = c.type == 1 ? [&] {
        std::vector<__half> h(wn);
        for (size_t i = 0; i < wn; ++i) h[i] = __float2half(w[i]);
        return upload(h);
    }()
                            : upload(w);
    DevBuf dx = upload(xh), dy(std::max<size_t>(static_cast<size_t>(n_tok) * c.rows * 4, 4)), scratch(wn * 2 + 16);
    cuda_check(cudaMemset(dy.raw(), 0xFF, dy.bytes()), "poison");
    dense_gemm({c.type, dw.as<uint8_t>(), static_cast<int64_t>(c.k) * (c.type == 1 ? 2 : 4), c.rows, c.k},
               dx.as<__half>(), dy.as<float>(), n_tok, nullptr, scratch.as<__half>());
    cuda_check(cudaDeviceSynchronize(), "dense_gemm");
    std::vector<float> y(static_cast<size_t>(n_tok) * c.rows);
    cuda_check(cudaMemcpy(y.data(), dy.raw(), y.size() * 4, cudaMemcpyDeviceToHost), "download");
    return y;
}

int check(const Case& c) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w(static_cast<size_t>(c.rows) * c.k);
    for (float& v : w) v = __half2float(__float2half(nd(rng)));  // exact in F16: the decode to F16 loses nothing
    std::vector<__half> xh(static_cast<size_t>(c.n_tok) * c.k);
    for (__half& v : xh) v = __float2half(nd(rng));
    const std::vector<float> y = run(c, w, xh, c.n_tok);
    double worst = 0;
    for (int t = 0; t < c.n_tok; ++t)
        for (int r = 0; r < c.rows; ++r) {
            double acc = 0, mag = 0;
            for (int i = 0; i < c.k; ++i) {
                const double p = static_cast<double>(w[static_cast<size_t>(r) * c.k + i]) *
                                 __half2float(xh[static_cast<size_t>(t) * c.k + i]);
                acc += p, mag += std::fabs(p);
            }
            worst = std::max(worst, std::fabs(y[static_cast<size_t>(t) * c.rows + r] - acc) / (mag + 1e-30));
        }
    // The first token alone (one tile of 32) must give the bits it has inside the call of n_tok tokens (cut invariance)
    int moved = 0;
    for (const int n2 : {1, 33, 100}) {
        if (n2 > c.n_tok) continue;
        const std::vector<__half> head(xh.begin(), xh.begin() + static_cast<size_t>(n2) * c.k);
        const std::vector<float> y2 = run(c, w, head, n2);
        moved += std::memcmp(y2.data(), y.data(), y2.size() * 4) != 0;
    }
    const bool ok = worst < 1e-5 && moved == 0;
    std::printf("type %u tokens %3d rows %3d k %3d: worst relative error %.2e, cut %s%s\n", c.type, c.n_tok, c.rows,
                c.k, worst, moved ? "CHANGES BITS" : "identical", ok ? "" : "  FAILED");
    return !ok;
}

int check_fp8(int n_tok, int rows, int k) {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    if (prop.major * 10 + prop.minor < 89) return 0;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> wh(static_cast<size_t>(rows) * k), xh(static_cast<size_t>(n_tok) * k);
    for (__half& v : wh) v = __float2half(nd(rng));
    for (__half& v : xh) v = __float2half(nd(rng));
    DevBuf dw = upload(wh), dx = upload(xh);
    DevBuf dx8(static_cast<size_t>(n_tok) * k), dw8(static_cast<size_t>(rows) * k);
    DevBuf dsx(static_cast<size_t>(n_tok) * 4), dsw(static_cast<size_t>(rows) * 4);
    DevBuf dy(static_cast<size_t>(n_tok) * rows * 4);
    launch_f16_to_fp8_rows(dx.as<__half>(), dx8.as<uint8_t>(), dsx.as<float>(), n_tok, k, nullptr);
    launch_f16_to_fp8_rows(dw.as<__half>(), dw8.as<uint8_t>(), dsw.as<float>(), rows, k, nullptr);
    launch_fp8_gemm(
        {dx8.as<uint8_t>(), dsx.as<float>(), dw8.as<uint8_t>(), dsw.as<float>(), dy.as<float>(), n_tok, rows, k},
        nullptr);
    cuda_check(cudaDeviceSynchronize(), "fp8_gemm");
    std::vector<float> y(static_cast<size_t>(n_tok) * rows);
    cuda_check(cudaMemcpy(y.data(), dy.raw(), y.size() * 4, cudaMemcpyDeviceToHost), "fp8 dl");
    // Repeat on poisoned output buffer to catch any cp.async pipeline race on the final K chunk (ST = 3).
    cuda_check(cudaMemset(dy.raw(), 0xFF, dy.bytes()), "fp8 poison");
    launch_fp8_gemm(
        {dx8.as<uint8_t>(), dsx.as<float>(), dw8.as<uint8_t>(), dsw.as<float>(), dy.as<float>(), n_tok, rows, k},
        nullptr);
    cuda_check(cudaDeviceSynchronize(), "fp8_gemm repeat");
    std::vector<float> y2(static_cast<size_t>(n_tok) * rows);
    cuda_check(cudaMemcpy(y2.data(), dy.raw(), y2.size() * 4, cudaMemcpyDeviceToHost), "fp8 dl2");
    const bool det = std::memcmp(y.data(), y2.data(), y.size() * 4) == 0;
    double worst = 0;
    for (int t = 0; t < n_tok; ++t)
        for (int r = 0; r < rows; ++r) {
            double acc = 0, mag = 0;
            for (int i = 0; i < k; ++i) {
                const double p = static_cast<double>(__half2float(wh[static_cast<size_t>(r) * k + i])) *
                                 __half2float(xh[static_cast<size_t>(t) * k + i]);
                acc += p, mag += std::fabs(p);
            }
            worst = std::max(worst, std::fabs(y[static_cast<size_t>(t) * rows + r] - acc) / (mag + 1e-30));
        }
    const bool ok = det && worst < 0.03;
    std::printf("fp8 tokens %3d rows %3d k %3d: worst rel %.2e, repeat %s%s\n", n_tok, rows, k, worst,
                det ? "identical" : "DIFFERS", ok ? "" : "  FAILED");
    return !ok;
}

int check_q8_cut() {
    constexpr int kN = 80, kR = 128, kK = 256;
    const int64_t rb = (kK / 32) * 34;  // GGML_TYPE_Q8_0: 2-byte f16 scale + 32 int8 per block
    std::vector<uint8_t> w(static_cast<size_t>(kR) * rb);
    std::uniform_int_distribution<int> id(-64, 64);
    for (int r = 0; r < kR; ++r) {
        for (int b = 0; b < kK / 32; ++b) {
            uint8_t* blk = w.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * 34;
            const __half d = __float2half(0.01f * (1 + ((r + b) % 7)));
            std::memcpy(blk, &d, 2);
            for (int j = 0; j < 32; ++j) blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(id(rng)));
        }
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<__half> xh(static_cast<size_t>(kN) * kK);
    for (__half& v : xh) v = __float2half(nd(rng));
    DevBuf dw = upload(w), dx = upload(xh), sc(static_cast<size_t>(kR) * kK * 2);
    auto eval = [&](int nt) {
        DevBuf dy(static_cast<size_t>(nt) * kR * 4);
        dense_gemm({8u, dw.as<uint8_t>(), rb, kR, kK}, dx.as<__half>(), dy.as<float>(), nt, nullptr, sc.as<__half>());
        cuda_check(cudaDeviceSynchronize(), "q8_cut");
        std::vector<float> y(static_cast<size_t>(nt) * kR);
        cuda_check(cudaMemcpy(y.data(), dy.raw(), y.size() * 4, cudaMemcpyDeviceToHost), "q8_cut dl");
        return y;
    };
    const std::vector<float> full = eval(kN);
    int moved = 0;
    for (const int n2 : {1, 23, 33, 64}) {
        const std::vector<float> part = eval(n2);
        moved += std::memcmp(part.data(), full.data(), part.size() * 4) != 0;
    }
    std::printf("type 8 tokens %3d rows %3d k %3d: cut %s%s\n", kN, kR, kK, moved ? "CHANGES BITS" : "identical",
                moved ? "  FAILED" : "");
    return moved ? 1 : 0;
}

}  // namespace

int main() {
    int fails = 0;
    for (const uint32_t type : {1u, 0u})
        for (const Case c : {Case{type, 1, 64, 64}, Case{type, 5, 33, 96}, Case{type, 32, 7, 200},
                             Case{type, 33, 130, 64}, Case{type, 64, 96, 1024}, Case{type, 65, 65, 192},
                             Case{type, 130, 257, 320}, Case{type, 300, 96, 1000}, Case{type, 19, 41, 100}})
            fails += check(c);
    fails += check_q8_cut();
    for (const Case c : {Case{1, 24, 512, 1024}, Case{1, 32, 64, 128}, Case{1, 96, 512, 1024}, Case{1, 130, 257, 256},
                         Case{1, 256, 512, 512}})
        fails += check_fp8(c.n_tok, c.rows, c.k);
    std::printf(fails ? "test_cuda_dense_gemm: %d FAILED\n" : "test_cuda_dense_gemm: ok\n", fails);
    return fails ? 1 : 0;
}
