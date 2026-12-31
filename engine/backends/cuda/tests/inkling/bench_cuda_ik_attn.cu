// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Time of the narrow attention kernel of Inkling (kernels/ik_attn.h, one token, all positions of a global layer) for
// the int8 and int4 cache rows, against the time the bytes of the rows need at the card's own read rate: the question
// is whether the kernel is bound by memory or by instructions. Prints per call (one global visit): ms, GB/s of cache
// rows, and the floor. Needs the GPU, no model file. Usage: bench_cuda_ik_attn [positions ...] (default 16384 82391).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/inkling/ik_attn.h"
#include "models/kv_int8.h"

namespace {

using namespace tona::cuda;
constexpr int kNh = 24, kNkv = 8, kHd = 128, kRel = 16, kExtent = 1024, kReps = 40;

template <class T>
DevBuf upload(const std::vector<T>& v) {
    DevBuf b(std::max<size_t>(v.size() * sizeof(T), 4));
    cuda_check(cudaMemcpy(b.raw(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return b;
}

std::vector<float> random_vec(std::mt19937& rng, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

// Best of kReps launches of the kernel pair, ms
double time_call(const IkAttnArgs& a) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    double best = 1e30;
    for (int rep = 0; rep < kReps + 3; ++rep) {
        cudaEventRecord(e0);
        launch_ik_attention(a, nullptr);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        if (rep >= 3) best = std::min(best, (double)ms);
    }
    cudaEventDestroy(e0), cudaEventDestroy(e1);
    return best;
}

// 1,024 distinct rows repeated over the positions: the values do not change the time of the kernel, the generation of
// 82,000 random rows on the host would take longer than the measurement
void bench(const tona::kv8::RowFormat& fmt, const char* name, int positions, std::mt19937& rng, double floor_gbs) {
    const size_t rb = (size_t)tona::kv8::row_bytes(kNkv, kHd, fmt), distinct = 1024;
    std::vector<uint8_t> base(distinct * rb);
    for (size_t p = 0; p < distinct; ++p) {
        const auto k = random_vec(rng, (size_t)kNkv * kHd, -1, 1), v = random_vec(rng, (size_t)kNkv * kHd, -1, 1);
        tona::kv8::write_row(k.data(), v.data(), kNkv, kHd, base.data() + p * rb, fmt);
    }
    DevBuf rows((size_t)positions * rb);
    for (size_t p = 0; p < (size_t)positions; ++p)
        cuda_check(
            cudaMemcpy(rows.as<uint8_t>() + p * rb, base.data() + (p % distinct) * rb, rb, cudaMemcpyHostToDevice),
            "rows");
    const auto q = random_vec(rng, (size_t)kNh * kHd, -1, 1), r = random_vec(rng, (size_t)kNh * kRel, -1, 1);
    const auto sink = random_vec(rng, kNh, 0, 2), bias = random_vec(rng, (size_t)kExtent * kRel, -1, 1);
    DevBuf dq = upload(q), dr = upload(r), dsink = upload(sink), db = upload(bias);
    const size_t np = (size_t)kNh * kIkSplits;
    DevBuf po(np * kHd * 4), pm(np * 4), ps(np * 4), out((size_t)kNh * kHd * 4);
    IkAttnArgs a{dq.as<float>(),
                 dr.as<float>(),
                 dsink.as<float>(),
                 nullptr,
                 nullptr,
                 db.as<float>(),
                 po.as<float>(),
                 pm.as<float>(),
                 ps.as<float>(),
                 out.as<float>(),
                 kNh,
                 kNkv,
                 kHd,
                 kRel,
                 kExtent,
                 1,
                 0,
                 0,
                 (int64_t)positions - 1};
    a.kv8 = rows.as<uint8_t>(), a.kv8_fmt = fmt;
    const double ms = time_call(a), bytes = (double)positions * (double)rb;
    // A fingerprint of the output (hash of the float bits): a kernel change that keeps the numbers keeps it
    std::vector<float> res((size_t)kNh * kHd);
    cuda_check(cudaMemcpy(res.data(), out.raw(), res.size() * 4, cudaMemcpyDeviceToHost), "out");
    uint32_t fp = 0;
    for (float x : res) fp = fp * 31u ^ *reinterpret_cast<const uint32_t*>(&x);
    std::printf(
        "%s %6d positions: %.3f ms per global visit, %.0f GB/s of rows, floor at %.0f GB/s %.3f ms, x8 visits %.2f "
        "ms\n",
        name, positions, ms, bytes / (ms * 1e-3) / 1e9, floor_gbs, bytes / (floor_gbs * 1e9) * 1e3, ms * 8, fp);
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> sizes = {16384, 82391};
    if (argc > 1) {
        sizes.clear();
        for (int i = 1; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
    }
    // The device read rate measured on the 5060 Ti (426 GB/s) is the floor; pass another with TONA_BENCH_GBS
    const char* g = std::getenv("TONA_BENCH_GBS");
    const double gbs = g ? std::atof(g) : 426.0;
    std::mt19937 rng(7);
    for (int n : sizes) {
        bench(tona::kv8::kInt8, "int8", n, rng, gbs);
        bench(tona::kv8::kInt4, "int4", n, rng, gbs);
    }
    return 0;
}
