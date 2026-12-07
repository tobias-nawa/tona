// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Inkling attention kernels (kernels/ik_attn.h) against the CPU reference at the model's shapes (24 Q heads, 8 KV
// heads, head dim 128, rank-16 bias over 1024 distances): the clips of Q, K, V, R, and the attention with sink over a
// window (ring cache, local layers) and over all positions (global layers, with tau). K and V are F16 in the cache, the
// reference gets the same rounded values. A token alone and the same token in a call of 8 must agree bit for bit.
// Needs the GPU, no model file.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/ik_attn.h"
#include "backends/cuda/kernels/ik_attn_tc.h"
#include "models/inkling/ref/ref_inkling_ops.h"

namespace {

using namespace tona::cuda;
std::mt19937 rng(5);
constexpr int kNh = 24, kNkv = 8, kHd = 128, kRel = 16, kExtent = 1024;

std::vector<float> random_vec(size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

float round_f16(float x) { return __half2float(__float2half(x)); }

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

double worst_abs(const std::vector<float>& a, const std::vector<float>& b) {
    double w = 0;
    for (size_t i = 0; i < a.size(); ++i) w = std::max(w, (double)std::fabs(a[i] - b[i]));
    return w;
}

int check_clip(int n_tok, bool tau_on, bool fast = false) {
    auto q = random_vec((size_t)n_tok * kNh * kHd, -3, 3), k = random_vec((size_t)n_tok * kNkv * kHd, -3, 3);
    auto v = random_vec((size_t)n_tok * kNkv * kHd, -3, 3), r = random_vec((size_t)n_tok * kNh * kRel, -2, 2);
    const auto qs = random_vec((size_t)kNh * kHd, 0.5f, 1.5f), rs = random_vec((size_t)kNh * kRel, 0.5f, 1.5f);
    const auto tau = random_vec(n_tok, 1.0f, 1.5f);
    auto q0 = q, k0 = k, v0 = v, r0 = r;
    for (int t = 0; t < n_tok; ++t) {
        for (int h = 0; h < kNh; ++h) {
            tona::ref::clip_row(&q0[((size_t)t * kNh + h) * kHd], kHd, &qs[(size_t)h * kHd], 22.63f);
            tona::ref::clip_row(&r0[((size_t)t * kNh + h) * kRel], kRel, &rs[(size_t)h * kRel], 8.0f);
        }
        for (int h = 0; h < kNkv; ++h) {
            tona::ref::clip_row(&k0[((size_t)t * kNkv + h) * kHd], kHd, nullptr, 22.63f);
            tona::ref::rms_norm(&v0[((size_t)t * kNkv + h) * kHd], kHd, 1e-6f);
        }
        if (tau_on)
            for (auto* vec : {&q0, &r0}) {
                const size_t per = vec == &q0 ? (size_t)kNh * kHd : (size_t)kNh * kRel;
                for (size_t i = 0; i < per; ++i) (*vec)[(size_t)t * per + i] *= tau[t];
            }
    }
    DevBuf dq = upload(q), dk = upload(k), dv = upload(v), dr = upload(r), dqs = upload(qs), drs = upload(rs),
           dtau = upload(tau);
    IkClipArgs a{dq.as<float>(),
                 dk.as<float>(),
                 dv.as<float>(),
                 dr.as<float>(),
                 dqs.as<float>(),
                 drs.as<float>(),
                 tau_on ? dtau.as<float>() : nullptr,
                 n_tok,
                 kNh,
                 kNkv,
                 kHd,
                 kRel,
                 22.63f,
                 8.0f,
                 1e-6f};
    a.fast = fast;
    launch_ik_clip_qkvr(a, nullptr);
    cuda_check(cudaDeviceSynchronize(), "sync");
    const double e =
        std::max({worst_abs(download<float>(dq, q.size()), q0), worst_abs(download<float>(dk, k.size()), k0),
                  worst_abs(download<float>(dv, v.size()), v0), worst_abs(download<float>(dr, r.size()), r0)});
    std::printf("clip Q/K/V/R, %d tokens%s%s: worst abs error %.2e, %s\n", n_tok, tau_on ? ", tau" : "",
                fast ? ", float sums" : "", e, e < 1e-5 ? "ok" : "FAILED");
    return e < 1e-5 ? 0 : 1;
}

int check_gate_mul(int64_t n) {
    auto o = random_vec((size_t)n, -3, 3);
    const auto g = random_vec((size_t)n, -8, 8);
    auto ref = o;
    for (int64_t i = 0; i < n; ++i) ref[(size_t)i] *= tona::ref::sigmoid(g[(size_t)i]);
    DevBuf d_o = upload(o), d_g = upload(g);
    k_ik_gate_mul<<<(unsigned)((n + 255) / 256), 256>>>(d_o.as<float>(), d_g.as<float>(), n);
    cuda_check(cudaDeviceSynchronize(), "sync");
    const auto got = download<float>(d_o, (size_t)n);
    double worst = 0;
    for (int64_t i = 0; i < n; ++i)
        worst = std::max(worst, (double)std::fabs(got[(size_t)i] - ref[(size_t)i]) / (std::fabs(o[(size_t)i]) + 1e-6));
    std::printf("gate multiply, %lld values: worst relative error %.2e, %s\n", (long long)n, worst,
                worst < 4e-7 ? "ok" : "FAILED");
    return worst < 4e-7 ? 0 : 1;
}

}  // namespace

// The attention cases continue in the same translation unit (file length limit)
#include "test_cuda_ik_attn_cases.h"

int main() {
    int fails = check_clip(1, false) + check_clip(8, true) + check_clip(40, true, true) + check_gate_mul(24 * 128 * 3) +
                check_gate_mul(1000003);
    fails += check_attention({"local, ring", 1500, 1024, true, 1});
    fails += check_attention({"local, ring, call of 8", 1500, 1024, true, 8});
    fails += check_attention({"local, short context", 300, 1024, true, 3});
    fails += check_attention({"global", 3000, 0, false, 1});
    fails += check_attention({"global, call of 8", 3000, 0, false, 8});
    fails += check_attention({"global, long context", 200000, 0, false, 2});
    fails += check_attention_tc({"local, ring", 1500, 1024, true, 200}, false);
    fails += check_attention_tc({"local, ring", 1500, 1024, true, 77}, true);
    fails += check_attention_tc({"local, short context", 300, 1024, true, 100}, false);
    fails += check_attention_tc({"global", 3000, 0, false, 130}, true);
    fails += check_attention_tc({"global, one token", 3000, 0, false, 1}, false);
    std::printf(fails ? "test_cuda_ik_attn: %d FAILED\n" : "test_cuda_ik_attn: ok\n", fails);
    return fails ? 1 : 0;
}
