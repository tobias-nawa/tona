// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Weight types of the Inkling file on the GPU against the CPU: the element dequantizer bit for bit against
// tona::dequantize_rows, and the dense and the expert-indexed matvec against a double dot product of the dequantized
// rows with the activation as the GPU quantizes it (int8 per 32 values). Covers every type of the IQ3_S file (Q8_0,
// Q4_K, Q5_K, Q6_K, Q2_0, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS) on random blocks with
// finite scales. Needs the GPU, no model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/dequant_elem.h"
#include "backends/cuda/kernels/matvec.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"

namespace {

using namespace tona::cuda;
std::mt19937 rng(21);

struct TypeInfo {
    uint32_t type;
    const char* name;
    int block_bytes;                // bytes per block of the format
    std::vector<int> half_offsets;  // fp16 scale fields in a block, set to small finite values
};

const TypeInfo kTypes[] = {
    {8, "Q8_0", 34, {0}},     {12, "Q4_K", 144, {0, 2}}, {13, "Q5_K", 176, {0, 2}}, {14, "Q6_K", 210, {208}},
    {16, "IQ2_XXS", 66, {0}}, {17, "IQ2_XS", 74, {0}},   {18, "IQ3_XXS", 98, {0}},  {19, "IQ1_S", 50, {0}},
    {20, "IQ4_NL", 18, {0}},  {21, "IQ3_S", 110, {0}},   {22, "IQ2_S", 82, {0}},    {23, "IQ4_XS", 136, {0}},
    {29, "IQ1_M", 56, {}},    {42, "Q2_0", 18, {0}},
};

uint16_t f16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

std::vector<uint8_t> random_rows(const TypeInfo& ti, int64_t rows, int k) {
    const int64_t rb = tona::type_row_bytes(ti.type, k);
    std::vector<uint8_t> w((size_t)(rb * rows));
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> d(0.001f, 0.02f);
    for (auto& v : w) v = (uint8_t)byte(rng);
    for (size_t b = 0; b * ti.block_bytes < w.size(); ++b) {
        for (int off : ti.half_offsets) {
            const uint16_t h = f16_bits(d(rng));
            std::memcpy(&w[b * ti.block_bytes + off], &h, 2);
        }
        if (ti.type == 29) {
            const uint16_t h = f16_bits(d(rng));
            for (int s = 0; s < 4; ++s) {
                uint16_t sc = 0;
                std::memcpy(&sc, &w[b * 56 + 48 + 2 * s], 2);
                sc = (uint16_t)((sc & 0x0FFFu) | (((h >> (4 * s)) & 0xFu) << 12));
                std::memcpy(&w[b * 56 + 48 + 2 * s], &sc, 2);
            }
        }
    }
    return w;
}

__global__ void k_elems(uint32_t type, const uint8_t* w, int64_t row_bytes, int rows, int k, float* out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)rows * k) return;
    out[i] = kern::dequant_elem(type, w + (i / k) * row_bytes, (int)(i % k));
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

int check_elements(const TypeInfo& ti, const std::vector<uint8_t>& w, int rows, int k, const std::vector<float>& cpu) {
    DevBuf dw = upload(w), out((size_t)rows * k * 4);
    const int64_t rb = tona::type_row_bytes(ti.type, k);
    const int64_t n = (int64_t)rows * k;
    k_elems<<<(unsigned)((n + 255) / 256), 256>>>(ti.type, dw.as<uint8_t>(), rb, rows, k, out.as<float>());
    cuda_check(cudaDeviceSynchronize(), "elements");
    const auto gpu = download<float>(out, (size_t)n);
    int64_t bad = 0;
    for (int64_t i = 0; i < n; ++i) bad += std::memcmp(&gpu[(size_t)i], &cpu[(size_t)i], 4) != 0;
    if (bad) std::printf("  %s: %lld of %lld elements differ\n", ti.name, (long long)bad, (long long)n);
    return bad ? 1 : 0;
}

struct XVec {
    std::vector<float> xf, deq;  // the activation and its int8 form as the kernel sees it, times its scale
};

// Quantizes x on the GPU and rebuilds what the matvec multiplies with
XVec quantize_x(int k, DevBuf& dxq, DevBuf& dmeta) {
    XVec x;
    x.xf.resize((size_t)k);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x.xf) v = nd(rng);
    DevBuf dx = upload(x.xf);
    dxq.alloc((size_t)k);
    dmeta.alloc((size_t)k / 32 * sizeof(kern::Q8Meta));
    kern::launch_quantize_q8(dx.as<float>(), dxq.as<int8_t>(), dmeta.as<kern::Q8Meta>(), k, 1, nullptr);
    cuda_check(cudaDeviceSynchronize(), "quantize");
    const auto xq = download<int8_t>(dxq, (size_t)k);
    const auto meta = download<kern::Q8Meta>(dmeta, (size_t)k / 32);
    x.deq.resize((size_t)k);
    for (int i = 0; i < k; ++i) x.deq[(size_t)i] = meta[(size_t)(i / 32)].d * (float)xq[(size_t)i];
    return x;
}

// The CPU result of row r of matrix m: double dot of the dequantized row with x; also the sum of |terms|
std::pair<double, double> cpu_dot(const std::vector<float>& rows_f, int r, int k, const std::vector<float>& x) {
    double acc = 0, mag = 0;
    for (int i = 0; i < k; ++i) {
        const double t = (double)rows_f[(size_t)r * k + i] * x[(size_t)i];
        acc += t;
        mag += std::fabs(t);
    }
    return {acc, mag};
}

int check_matvec(const TypeInfo& ti, const std::vector<uint8_t>& w, int rows, int k, const std::vector<float>& cpu_f,
                 int n_exp) {
    DevBuf dxq, dmeta;
    const XVec x = quantize_x(k, dxq, dmeta);
    DevBuf dw = upload(w), dy((size_t)n_exp * rows * 4);
    const int64_t rb = tona::type_row_bytes(ti.type, k);
    const std::vector<int> ids = {2 % n_exp, 0, n_exp - 1};
    DevBuf dids = upload(ids);
    kern::MatvecArgs a{};
    a.w = dw.as<uint8_t>(), a.xq = dxq.as<int8_t>(), a.meta = dmeta.as<kern::Q8Meta>(), a.y = dy.as<float>();
    a.row_bytes = rb, a.exp_bytes = rb * (rows / n_exp), a.k = k, a.out_rows = rows / n_exp, a.nb = 1, a.x_div = 3;
    a.exp_ids = dids.as<int>(), a.n_used = 3, a.n_work = 3;
    kern::launch_matvec(ti.type, a, nullptr);
    cuda_check(cudaDeviceSynchronize(), "matvec");
    const auto y = download<float>(dy, (size_t)3 * a.out_rows);
    double worst = 0;
    for (int e = 0; e < 3; ++e)
        for (int r = 0; r < a.out_rows; ++r) {
            const auto [acc, mag] = cpu_dot(cpu_f, ids[(size_t)e] * a.out_rows + r, k, x.deq);
            worst = std::max(worst, std::fabs(y[(size_t)e * a.out_rows + r] - acc) / (mag + 1e-30));
        }
    std::printf("%s: experts matvec, worst error relative to the sum of |terms| %.2e, %s\n", ti.name, worst,
                worst < 2e-5 ? "ok" : "FAILED");
    return worst < 2e-5 ? 0 : 1;
}

}  // namespace

int main() {
    int fails = 0;
    const int rows = 96, k = 1024, n_exp = 4;  // 4 "experts" of 24 rows
    for (const TypeInfo& ti : kTypes) {
        const auto w = random_rows(ti, rows, k);
        std::vector<float> cpu((size_t)rows * k);
        tona::dequantize_rows(ti.type, w.data(), 0, rows, k, cpu.data());
        fails += check_elements(ti, w, rows, k, cpu);
        fails += check_matvec(ti, w, rows, k, cpu, n_exp);
    }
    std::printf(fails ? "test_cuda_ik_quant: %d FAILED\n" : "test_cuda_ik_quant: ok\n", fails);
    return fails ? 1 : 0;
}
