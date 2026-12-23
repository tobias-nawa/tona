// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The int8 KV cache of Ministral 3 (models/kv_int8.h) at the real shapes (32 Q heads, 8 KV heads, head dim 128):
//   1. The rows of the write kernels are byte-identical to the host rounding when the rotation is the identity (n_rot
//      0), for one token and for a pass of 5.
//   2. The decode attention (the GQA-4 kernel) over int8 rows agrees with the same kernel over an F16 cache that holds
//      the dequantized values, within 2e-3 of the largest magnitude of the F16 result.
//   3. The F16 view of the int8 rows (the prefill reads it) has exactly the dequantized values.
// Needs the GPU, no model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/models/ministral3/kernels.h"
#include "models/kv_int8.h"

namespace {

using namespace tona::cuda;
namespace m3 = tona::cuda::ministral3;
constexpr int kNh = 32, kNkv = 8, kHd = 128;
int fails = 0;
tona::kv8::RowFormat g_fmt = tona::kv8::kInt8;  // the row format under test (main loops over all)

std::vector<float> random_vec(size_t n, float scale) {
    static std::mt19937 rng(13);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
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
    cuda_check(cudaDeviceSynchronize(), "sync");
    std::vector<T> v(n);
    cuda_check(cudaMemcpy(v.data(), b.raw(), n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

struct Written {
    std::vector<uint8_t> rows;
    std::vector<float> k, v;
};

// n tokens of random K and V from position 0 through the rope kernel (identity rotation) and the int8 write kernel
Written write_rows(int n) {
    Written w;
    w.k = random_vec((size_t)n * kNkv * kHd, 2.0f), w.v = random_vec((size_t)n * kNkv * kHd, 1.0f);
    auto q = random_vec((size_t)n * kNh * kHd, 1.0f);
    std::vector<double> inv(128, 0.0);
    const int64_t rb = tona::kv8::row_bytes(kNkv, kHd, g_fmt);
    DevBuf dq = upload(q), dk = upload(w.k), dv = upload(w.v), dinv = upload(inv), d8((size_t)n * rb);
    m3::RopeKvArgs ra{dq.as<float>(),
                      dk.as<float>(),
                      dv.as<float>(),
                      nullptr,
                      nullptr,
                      dinv.as<double>(),
                      nullptr,
                      kNh,
                      kNkv,
                      kHd,
                      0,
                      n,
                      0,
                      0,
                      0.0f};
    ra.kv8 = d8.as<uint8_t>();
    ra.kv8_fmt = g_fmt;
    m3::launch_rope_kv(ra, nullptr);
    m3::launch_kv8_write(ra, nullptr);
    w.rows = download<uint8_t>(d8, (size_t)n * rb);
    return w;
}

void check_rows(int n) {
    const Written w = write_rows(n);
    const int64_t rb = tona::kv8::row_bytes(kNkv, kHd, g_fmt);
    int bad = 0;
    for (int t = 0; t < n; ++t) {
        std::vector<uint8_t> want(rb);
        tona::kv8::write_row(&w.k[(size_t)t * kNkv * kHd], &w.v[(size_t)t * kNkv * kHd], kNkv, kHd, want.data(), g_fmt);
        bad += std::memcmp(w.rows.data() + t * rb, want.data(), rb) != 0;
    }
    std::printf("rows, identity rotation, %d tokens: %d differ, %s\n", n, bad, bad ? "FAILED" : "ok");
    fails += bad != 0;
}

void check_attention(int64_t ctx) {
    const Written w = write_rows((int)ctx);
    const int64_t rb = tona::kv8::row_bytes(kNkv, kHd, g_fmt);
    std::vector<__half> k16((size_t)ctx * kNkv * kHd), v16(k16.size());
    for (int64_t p = 0; p < ctx; ++p)
        for (int h = 0; h < kNkv; ++h)
            for (int d = 0; d < kHd; ++d) {
                const uint8_t* row = w.rows.data() + p * rb;
                k16[((size_t)p * kNkv + h) * kHd + d] =
                    __float2half(tona::kv8::read_value(row, {kNkv, kHd, g_fmt}, h, false, d));
                v16[((size_t)p * kNkv + h) * kHd + d] =
                    __float2half(tona::kv8::read_value(row, {kNkv, kHd, g_fmt}, h, true, d));
            }
    DevBuf d8 = upload(w.rows), dk = upload(k16), dv = upload(v16);
    const auto q = random_vec((size_t)kNh * kHd, 1.0f);
    constexpr int kSplits = 8;
    auto run = [&](bool int8) {
        DevBuf dq = upload(q), out((size_t)kNh * kHd * 4), po((size_t)kNh * kSplits * kHd * 4),
               pm((size_t)kNh * kSplits * 4), ps((size_t)kNh * kSplits * 4);
        m3::AttnDecArgs a{dq.as<float>(),
                          int8 ? nullptr : dk.as<__half>(),
                          int8 ? nullptr : dv.as<__half>(),
                          po.as<float>(),
                          pm.as<float>(),
                          ps.as<float>(),
                          out.as<float>(),
                          nullptr,
                          kNh,
                          kNkv,
                          kHd,
                          1,
                          kSplits,
                          ctx - 1};
        if (int8) a.kv8 = d8.as<uint8_t>(), a.kv8_fmt = g_fmt;
        m3::launch_attn_decode(a, nullptr);
        return download<float>(out, (size_t)kNh * kHd);
    };
    const auto got = run(true), want = run(false);
    float mx = 0, diff = 0;
    for (size_t i = 0; i < want.size(); ++i)
        mx = std::max(mx, std::fabs(want[i])), diff = std::max(diff, std::fabs(got[i] - want[i]));
    const bool ok = diff <= 2e-3f * std::max(mx, 1e-3f);
    std::printf("decode over %lld positions: max|ref| %.4g max diff %.3g %s\n", (long long)ctx, mx, diff,
                ok ? "ok" : "FAILED");
    fails += !ok;

    DevBuf sk(ctx * kNkv * kHd * 2), sv(ctx * kNkv * kHd * 2);
    m3::launch_kv8_to_f16({d8.as<uint8_t>(), ctx, kNkv, kHd, g_fmt}, sk.as<__half>(), sv.as<__half>(), nullptr);
    const auto gk = download<__half>(sk, k16.size()), gv = download<__half>(sv, v16.size());
    const int view_bad = std::memcmp(gk.data(), k16.data(), k16.size() * 2) != 0 ||
                         std::memcmp(gv.data(), v16.data(), v16.size() * 2) != 0;
    std::printf("F16 view of %lld positions: %s\n", (long long)ctx, view_bad ? "FAILED" : "ok");
    fails += view_bad;
}

}  // namespace

void run_format(const char* name, tona::kv8::RowFormat f) {
    g_fmt = f;
    std::printf("format %s\n", name);
    check_rows(1);
    check_rows(5);
    check_rows(200);
    check_attention(700);
    check_attention(33);
}

// Ministral has no kernels for this row format, so the launcher must refuse it instead of taking other ones
void check_refused(tona::kv8::RowFormat f) {
    g_fmt = f;
    bool refused = false;
    try {
        write_rows(1);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    std::printf("format without kernels refused: %s\n", refused ? "ok" : "FAILED");
    fails += !refused;
}

int main() {
    run_format("int8", tona::kv8::kInt8);
    run_format("k8v4", tona::kv8::kK8V4);
    check_refused(tona::kv8::kInt4);
    if (fails != 0) {
        std::fprintf(stderr, "cuda_ministral3_kv8: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("cuda_ministral3_kv8: ok\n");
    return 0;
}
