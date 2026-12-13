// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// GPU verification of Kolibri 1.1 prefill Stage-1 pool filtering (#944): checks that k_kolibri_pool_select populates
// pool_mask on is_pool_source layers above pblks * pblk (matching tona::ref::select_pool bit-for-bit across partial
// and exact block boundaries) and filters Stage-2 key selection on both the pool-source layer and a subsequent shared
// sparse layer. Needs the GPU, no model.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "backends/hip/models/kolibri1/nvfp4_dev.h"
#include "backends/hip/models/kolibri1/prefill.h"
#include "backends/hip/runtime/mega_types.h"
#include "backends/hip/tools/tona_hip_check.h"
#include "models/kolibri1/kolibri1.h"
#include "models/kolibri1/ref/ref_kolibri1_select.h"
#include "models/ref/ref_ops.h"

using tona::tools::DeviceBuffer;
namespace gpu = tona::gpu;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        fails++;
    }
}

std::vector<float> rand_vec(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

void norm_heads_cpu(std::vector<float>& x, int hd, float eps) {
    const std::vector<float> ones(hd, 1.0f);
    for (size_t off = 0; off < x.size(); off += (size_t)hd) tona::ref::rms_norm(&x[off], hd, eps, ones.data());
}

std::vector<float> extract_q_route(const std::vector<float>& q_normed, int b, int nh, int n_route, int hd) {
    std::vector<float> qr((size_t)n_route * hd);
    for (int h = 0; h < n_route; h++) {
        const size_t src = ((size_t)b * nh + h) * hd;
        std::copy_n(q_normed.begin() + (std::ptrdiff_t)src, hd, qr.begin() + (std::ptrdiff_t)h * hd);
    }
    tona::ref::nvfp4_round(qr.data(), (int64_t)qr.size());
    return qr;
}

int count_mismatches(const uint8_t* got, const std::vector<uint8_t>& want, int n) {
    int diff = 0;
    for (int i = 0; i < n; i++) diff += (got[i] != want[i]);
    return diff;
}

struct PoolBuffers {
    DeviceBuffer q, k, v, qn, kn, kv, blk, raw, sel, pool, sc, o16;
};

PoolBuffers alloc_pool_buffers(int n, int nh, int nkv, int hd, int max_blk, int pblk) {
    const size_t kv_stride = (size_t)2 * nkv * gpu::kolibri::kNvfp4HeadBytes;
    const size_t raw_cap = static_cast<size_t>(pblk) + static_cast<size_t>(gpu::MEGA_BMAX);
    return {DeviceBuffer((size_t)n * nh * hd * sizeof(float)),
            DeviceBuffer((size_t)n * nkv * hd * sizeof(float)),
            DeviceBuffer((size_t)n * nkv * hd * sizeof(float)),
            DeviceBuffer((size_t)hd * sizeof(float)),
            DeviceBuffer((size_t)hd * sizeof(float)),
            DeviceBuffer((size_t)n * kv_stride),
            DeviceBuffer((size_t)max_blk * gpu::kolibri::kNvfp4HeadBytes),
            DeviceBuffer(raw_cap * hd * sizeof(float)),
            DeviceBuffer((size_t)n * n),
            DeviceBuffer((size_t)n * max_blk),
            DeviceBuffer((size_t)n * n * sizeof(float)),
            DeviceBuffer((size_t)n * nh * hd * sizeof(_Float16))};
}

struct PoolVerifyCtx {
    const tona::Kolibri1Hparams& hp;
    const std::vector<float>& q0_ref;
    const std::vector<float>& q1_ref;
    const std::vector<float>& k0_h0;
    const std::vector<uint8_t>& pool0;
    const std::vector<uint8_t>& sel0;
    const std::vector<uint8_t>& sel1;
    int n, max_blk;
};

void verify_pool_and_sel(const PoolVerifyCtx& c) {
    constexpr int nh = 48, hd = 128, n_route = 12, pblk = 16;
    int pool_bad = 0, sel0_bad = 0, sel1_bad = 0;
    for (int b : {180, 191, 192, 207, 208, 239, 255}) {
        const int nk = b + 1;
        const std::vector<float> qr0 = extract_q_route(c.q0_ref, b, nh, n_route, hd);
        const std::vector<float> qr1 = extract_q_route(c.q1_ref, b, nh, n_route, hd);
        const std::vector<uint8_t> ref_pool_keys = tona::ref::select_pool(c.hp, qr0.data(), c.k0_h0, nk);
        for (int j = 0; j < nk; j++) pool_bad += (c.pool0[(size_t)b * c.max_blk + j / pblk] != ref_pool_keys[j]);
        const std::vector<uint8_t> ref_sel0 = tona::ref::select_keys(c.hp, qr0.data(), c.k0_h0, nk, ref_pool_keys);
        const std::vector<uint8_t> ref_sel1 = tona::ref::select_keys(c.hp, qr1.data(), c.k0_h0, nk, ref_pool_keys);
        sel0_bad += count_mismatches(&c.sel0[(size_t)b * c.n], ref_sel0, nk);
        sel1_bad += count_mismatches(&c.sel1[(size_t)b * c.n], ref_sel1, nk);
    }
    check(pool_bad == 0, "Stage-1 pool_mask matches ref::select_pool across boundary");
    check(sel0_bad == 0, "Stage-2 sel_mask on pool-source layer matches ref::select_keys");
    check(sel1_bad == 0, "Stage-2 sel_mask on shared sparse layer uses persisted pool_mask");
}

void run_pool_filtering_test() {
    constexpr int nh = 48, nkv = 4, hd = 128;
    constexpr int topk = 32, pblk = 16, pblks = 12;  // pool_lim = 192 > topk + 8 + 128 = 168
    constexpr int n = 256, max_blk = n / pblk + 1;
    constexpr float eps = 1e-6f;

    tona::Kolibri1Hparams hp{};
    hp.head_dim = hd, hp.n_head = nh, hp.n_head_kv = nkv;
    hp.index_topk = topk, hp.pool_block = pblk, hp.pool_blocks = pblks;

    const std::vector<float> q0 = rand_vec((size_t)n * nh * hd, 101);
    const std::vector<float> q1 = rand_vec((size_t)n * nh * hd, 202);
    const std::vector<float> k0 = rand_vec((size_t)n * nkv * hd, 303);
    const std::vector<float> v0 = rand_vec((size_t)n * nkv * hd, 404);
    const std::vector<float> ones(hd, 1.0f);

    std::vector<float> q0_ref = q0, q1_ref = q1, k0_ref = k0;
    norm_heads_cpu(q0_ref, hd, eps);
    norm_heads_cpu(q1_ref, hd, eps);
    norm_heads_cpu(k0_ref, hd, eps);
    std::vector<float> k0_h0((size_t)n * hd);
    for (int j = 0; j < n; j++) std::copy_n(&k0_ref[(size_t)j * nkv * hd], hd, &k0_h0[(size_t)j * hd]);

    PoolBuffers d = alloc_pool_buffers(n, nh, nkv, hd, max_blk, pblk);
    CHECK(hipMemcpy(d.q.get(), q0.data(), q0.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.k.get(), k0.data(), k0.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.v.get(), v0.data(), v0.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.qn.get(), ones.data(), ones.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.kn.get(), ones.data(), ones.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemset(d.pool.get(), 0x55, (size_t)n * max_blk));
    CHECK(hipMemset(d.sel.get(), 0, (size_t)n * n));

    gpu::KolibriSparsePfArgs args{d.q.get<float>(),
                                  d.k.get<float>(),
                                  d.v.get<float>(),
                                  d.qn.get<float>(),
                                  d.kn.get<float>(),
                                  d.kv.get<uint8_t>(),
                                  d.blk.get<uint8_t>(),
                                  d.raw.get<float>(),
                                  d.sel.get<uint8_t>(),
                                  d.pool.get<uint8_t>(),
                                  d.sc.get<float>(),
                                  d.o16.get<_Float16>(),
                                  0,
                                  n,
                                  nh,
                                  nkv,
                                  1,
                                  1,
                                  topk,
                                  pblk,
                                  pblks,
                                  max_blk,
                                  n,
                                  eps};
    gpu::launch_kolibri_sparse_prefill(args, nullptr);
    CHECK(hipDeviceSynchronize());

    std::vector<uint8_t> got_pool0((size_t)n * max_blk), got_sel0((size_t)n * n);
    CHECK(hipMemcpy(got_pool0.data(), d.pool.get(), got_pool0.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(got_sel0.data(), d.sel.get(), got_sel0.size(), hipMemcpyDeviceToHost));

    // Layer 1: non-pool-source shared sparse layer with fresh queries q1, reusing KV and persistent pool_mask.
    CHECK(hipMemcpy(d.q.get(), q1.data(), q1.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMemset(d.sel.get(), 0, (size_t)n * n));
    args.owns_kv = 0, args.is_pool = 0;
    gpu::launch_kolibri_sparse_prefill(args, nullptr);
    CHECK(hipDeviceSynchronize());

    std::vector<uint8_t> got_pool1((size_t)n * max_blk), got_sel1((size_t)n * n);
    CHECK(hipMemcpy(got_pool1.data(), d.pool.get(), got_pool1.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(got_sel1.data(), d.sel.get(), got_sel1.size(), hipMemcpyDeviceToHost));
    check(got_pool0 == got_pool1, "non-pool-source layer preserves persistent pool_mask");

    verify_pool_and_sel({hp, q0_ref, q1_ref, k0_h0, got_pool0, got_sel0, got_sel1, n, max_blk});
}

}  // namespace

int main() {
    run_pool_filtering_test();
    std::printf("test_gpu_kolibri_pool: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
