// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling RMS norm and head (kernels/ik_head.h) against the CPU reference: ref::rms_norm with and without weight, and
// the LM head (Q5_K over the 200,058 real rows of the 201,024 padded ones, soft cap 30, padding -inf) against a double
// dot of the dequantized rows with the int8 form of the normed state. Needs the GPU, no model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/inkling/ik_head.h"
#include "backends/cuda/kernels/matvec.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"
#include "models/ref/ref_ops.h"

namespace {

using namespace tona::cuda;
std::mt19937 rng(41);
constexpr int kD = 2304, kVocab = 201024, kReal = 200058;

std::vector<float> random_vec(size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

template <class T>
DevBuf upload(const std::vector<T>& v) {
    DevBuf b(std::max<size_t>(v.size() * sizeof(T), 4));
    cuda_check(cudaMemcpy(b.raw(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return b;
}

template <class T>
std::vector<T> download(const DevBuf& b, size_t n) {
    std::vector<T> v(n);
    cuda_check(cudaMemcpy(v.data(), b.raw(), n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

int check_norm(bool weighted, int n_tok) {
    const auto x = random_vec((size_t)n_tok * kD, -3, 3), w = random_vec(kD, 0.5f, 1.5f);
    auto ref = x;
    for (int t = 0; t < n_tok; ++t) tona::ref::rms_norm(&ref[(size_t)t * kD], kD, 1e-6f, weighted ? w.data() : nullptr);
    DevBuf dx = upload(x), dw = upload(w), dout((size_t)n_tok * kD * 4);
    launch_ik_rmsnorm({dx.as<float>(), weighted ? dw.as<float>() : nullptr, dout.as<float>(), kD, n_tok, 1e-6f},
                      nullptr);
    cuda_check(cudaDeviceSynchronize(), "norm");
    const auto got = download<float>(dout, x.size());
    double worst = 0;
    for (size_t i = 0; i < x.size(); ++i) worst = std::max(worst, (double)std::fabs(got[i] - ref[i]));
    std::printf("rms norm%s, %d tokens: worst abs error %.2e, %s\n", weighted ? " with weight" : "", n_tok, worst,
                worst < 1e-6 ? "ok" : "FAILED");
    return worst < 1e-6 ? 0 : 1;
}

uint16_t f16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

// Q5_K rows with random bits and finite scales (d and dmin at bytes 0 and 2)
std::vector<uint8_t> random_q5k(int64_t rows, int k) {
    const int64_t rb = tona::type_row_bytes(13, k);
    std::vector<uint8_t> w((size_t)(rb * rows));
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> d(0.001f, 0.02f);
    for (auto& v : w) v = (uint8_t)byte(rng);
    for (size_t b = 0; b * 176 < w.size(); ++b)
        for (int off : {0, 2}) {
            const uint16_t h = f16_bits(d(rng));
            std::memcpy(&w[b * 176 + off], &h, 2);
        }
    return w;
}

int check_head() {
    const auto w = random_q5k(kReal, kD);
    const auto x = random_vec(kD, -2, 2);
    DevBuf dx = upload(x), dw = upload(w), dxq((size_t)kD), dmeta((size_t)kD / 32 * sizeof(kern::Q8Meta));
    DevBuf dlog((size_t)kVocab * 4);
    kern::launch_quantize_q8(dx.as<float>(), dxq.as<int8_t>(), dmeta.as<kern::Q8Meta>(), kD, 1, nullptr);
    kern::MatvecArgs a{};
    a.w = dw.as<uint8_t>(), a.xq = dxq.as<int8_t>(), a.meta = dmeta.as<kern::Q8Meta>(), a.y = dlog.as<float>();
    a.row_bytes = tona::type_row_bytes(13, kD), a.k = kD, a.out_rows = kReal, a.n_used = 1, a.nb = 1, a.x_div = 1;
    kern::launch_matvec(13, a, nullptr);
    k_ik_softcap<<<(kVocab + 255) / 256, 256>>>(dlog.as<float>(), nullptr, kVocab, kReal, 30.0f, 1);
    cuda_check(cudaDeviceSynchronize(), "head");
    const auto got = download<float>(dlog, (size_t)kVocab);
    const auto xq = download<int8_t>(dxq, (size_t)kD);
    const auto meta = download<kern::Q8Meta>(dmeta, (size_t)kD / 32);
    std::vector<float> xd((size_t)kD);
    for (int i = 0; i < kD; ++i) xd[(size_t)i] = meta[(size_t)(i / 32)].d * (float)xq[(size_t)i];
    double worst = 0;
    const int chunk = 4096;
    std::vector<float> rows_f((size_t)chunk * kD);
    for (int r0 = 0; r0 < kReal; r0 += chunk) {
        const int n = std::min(chunk, kReal - r0);
        tona::dequantize_rows(13, w.data(), r0, n, kD, rows_f.data());
        for (int r = 0; r < n; ++r) {
            double acc = 0, mag = 0;
            for (int i = 0; i < kD; ++i) {
                const double t = (double)rows_f[(size_t)r * kD + i] * xd[(size_t)i];
                acc += t, mag += std::fabs(t);
            }
            const float ref = 30.0f * std::tanh((float)acc / 30.0f);
            // the soft cap has slope at most 1: the error of the sum bounds the error of the logit
            worst = std::max(worst, (double)std::fabs(got[(size_t)(r0 + r)] - ref) / (mag + 1e-30));
        }
    }
    int pad_bad = 0;
    for (int i = kReal; i < kVocab; ++i) pad_bad += !(got[(size_t)i] == -INFINITY);
    const bool ok = worst < 1e-6 && pad_bad == 0;
    std::printf(
        "LM head Q5_K, %d real rows: worst error relative to the sum of |terms| %.2e, padding rows not -inf: %d, %s\n",
        kReal, worst, pad_bad, ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

int check_norm_fused_q8(int n_tok) {
    const auto x = random_vec((size_t)n_tok * kD, -3, 3), w = random_vec(kD, 0.5f, 1.5f);
    DevBuf dx = upload(x), dw = upload(w), dout((size_t)n_tok * kD * 4);
    DevBuf xq0((size_t)n_tok * kD), m0((size_t)n_tok * (kD / 32) * sizeof(kern::Q8Meta));
    DevBuf xq1((size_t)n_tok * kD), m1((size_t)n_tok * (kD / 32) * sizeof(kern::Q8Meta));
    launch_ik_rmsnorm({dx.as<float>(), dw.as<float>(), dout.as<float>(), kD, n_tok, 1e-6f}, nullptr);
    kern::launch_quantize_q8(dout.as<float>(), xq0.as<int8_t>(), m0.as<kern::Q8Meta>(), kD, n_tok, nullptr);
    launch_ik_rmsnorm({dx.as<float>(), dw.as<float>(), dout.as<float>(), kD, n_tok, 1e-6f, xq1.as<int8_t>(),
                       m1.as<kern::Q8Meta>(), nullptr},
                      nullptr);
    cuda_check(cudaDeviceSynchronize(), "norm fused q8");
    const auto q0 = download<int8_t>(xq0, (size_t)n_tok * kD), q1 = download<int8_t>(xq1, (size_t)n_tok * kD);
    const auto r0 = download<kern::Q8Meta>(m0, (size_t)n_tok * (kD / 32));
    const auto r1 = download<kern::Q8Meta>(m1, (size_t)n_tok * (kD / 32));
    const bool ok = q0 == q1 && std::memcmp(r0.data(), r1.data(), r0.size() * sizeof(kern::Q8Meta)) == 0;
    std::printf("rms norm fused Q8, %d tokens: %s\n", n_tok, ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    int fails = check_norm(false, 3) + check_norm(true, 3) + check_norm_fused_q8(4) + check_head();
    std::printf(fails ? "test_cuda_ik_head: %d FAILED\n" : "test_cuda_ik_head: ok\n", fails);
    return fails ? 1 : 0;
}
