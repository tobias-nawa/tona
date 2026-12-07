// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// k_qsa_prep with M-RoPE (gpu/prefill_qsa.hip): a triple (p, p, p) per token and a delta of 0 are bit-identical to the
// plain RoPE; a delta shifts q and K like the position it adds; a triple (t, h, w) rotates pair i by the axis i % 3
// (the interleaved sections 11, 11, 10). Needs the GPU, no model.
#include <hip/hip_runtime.h>

#include <array>
#include <climits>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "backends/hip/kernels/prefill_kernels.h"
#include "backends/hip/tools/tona_hip_check.h"
#include "testing/test_support.h"

using tona::tools::DeviceBuffer;

namespace {

constexpr int NH = 2, NKV = 1, HD = 256, N = 6;
constexpr int64_t ROW = int64_t{NKV} * 2 * HD + int64_t{NKV} * 16 * sizeof(float);  // int8 K and V, then the scales

struct Out {
    std::vector<float> qn, tk;
    std::vector<uint8_t> kv;
};

struct Inputs {
    std::vector<float> qfull, tk, tv, qw, kw;
    Inputs() {
        std::mt19937 rng(7);
        std::normal_distribution<float> nd;
        auto fill = [&](std::vector<float>& v, size_t n) {
            v.resize(n);
            for (float& x : v) x = nd(rng);
        };
        fill(qfull, (size_t)N * 2 * NH * HD), fill(tk, (size_t)N * NKV * HD), fill(tv, (size_t)N * NKV * HD);
        fill(qw, HD), fill(kw, HD);
    }
};

template <class T>
std::unique_ptr<DeviceBuffer> upload(const std::vector<T>& v) {
    auto b = std::make_unique<DeviceBuffer>(v.size() * sizeof(T));
    CHECK(hipMemcpy(b->get(), v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return b;
}

template <class T>
std::vector<T> download(const DeviceBuffer& b, size_t n) {
    std::vector<T> v(n);
    CHECK(hipMemcpy(v.data(), b.get(), n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
}

// One launch over N tokens at cache index pos0; axes: N triples or empty
Out run(const Inputs& in, int64_t pos0, int64_t rdelta, const std::vector<int32_t>& axes) {
    const auto qfull = upload(in.qfull), tk = upload(in.tk), tv = upload(in.tv), qw = upload(in.qw), kw = upload(in.kw);
    const size_t qn_n = (size_t)N * NH * HD, kv_n = (size_t)(pos0 + N) * ROW;
    DeviceBuffer qn(qn_n * sizeof(float)), g(qn_n * sizeof(float)), kv(kv_n);
    CHECK(hipMemset(kv.get(), 0, kv_n));
    DeviceBuffer ax(axes.empty() ? 4 : axes.size() * sizeof(int32_t));
    if (!axes.empty()) CHECK(hipMemcpy(ax.get(), axes.data(), axes.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    tona::gpu::QsaPrepArgs a{};
    a.qfull = qfull->get<float>(), a.qn = qn.get<float>(), a.g = g.get<float>(), a.q_norm = qw->get<float>();
    a.tk = tk->get<float>(), a.k_norm = kw->get<float>(), a.tv = tv->get<float>(), a.kv = kv.get<uint8_t>(),
    a.row = ROW;
    a.n = N, a.pos0 = pos0, a.nh = NH, a.nkv = NKV, a.hd = HD, a.blk = INT_MAX, a.eps = 1e-6f, a.base = 1e7f;
    tona::gpu::launch_qsa_prep(a, nullptr, {rdelta, axes.empty() ? nullptr : ax.get<int32_t>()});
    CHECK(hipDeviceSynchronize());
    return {download<float>(qn, qn_n), download<float>(*tk, (size_t)N * NKV * HD), download<uint8_t>(kv, kv_n)};
}

std::vector<int32_t> triples(const std::vector<std::array<int, 3>>& t) {
    std::vector<int32_t> v;
    for (const auto& x : t) v.insert(v.end(), x.begin(), x.end());
    return v;
}

bool same(const void* a, const void* b, size_t bytes) { return std::memcmp(a, b, bytes) == 0; }

void check_identity(const Inputs& in) {
    const Out base = run(in, 5, 0, {});
    std::vector<std::array<int, 3>> t;
    t.reserve(N);
    for (int i = 0; i < N; i++) t.push_back({5 + i, 5 + i, 5 + i});
    const Out m = run(in, 5, 0, triples(t));
    EXPECT(same(base.qn.data(), m.qn.data(), base.qn.size() * 4) &&
           same(base.tk.data(), m.tk.data(), base.tk.size() * 4));
    EXPECT(base.kv == m.kv);
}

void check_delta(const Inputs& in) {
    const Out shifted = run(in, 5, 7, {}), moved = run(in, 12, 0, {});  // same RoPE position, other cache index
    EXPECT(same(shifted.qn.data(), moved.qn.data(), moved.qn.size() * 4));
    EXPECT(same(shifted.tk.data(), moved.tk.data(), moved.tk.size() * 4));
    EXPECT(same(&shifted.kv[5 * ROW], &moved.kv[12 * ROW], N * ROW));
}

// Only the pairs of one axis (and the unrotated tail on axis 0) may differ between the mixed and the single-axis run
void compare_axis(const Out& m, const Out& r, int axis) {
    for (int tok = 0; tok < N; tok++)
        for (int h = 0; h < NH; h++)
            for (int d = 0; d < HD; d++) {
                const int pair = d % 32;  // dims i and i + 32 are the pair i; the rest is not rotated
                const bool rotated = d < 64;
                if (rotated ? pair % 3 != axis : axis != 0) continue;
                const size_t at = ((size_t)tok * NH + h) * HD + d;
                EXPECT(same(&m.qn[at], &r.qn[at], 4));
                if (h == 0) EXPECT(same(&m.tk[(size_t)tok * HD + d], &r.tk[(size_t)tok * HD + d], 4));
            }
}

void check_axes(const Inputs& in) {
    const std::vector<std::array<int, 3>> t = {{3, 3, 3}, {3, 3, 4}, {3, 4, 3}, {3, 4, 5}, {9, 12, 40}, {20, 7, 100}};
    const Out m = run(in, 5, 0, triples(t));
    for (int axis = 0; axis < 3; axis++) {
        std::vector<std::array<int, 3>> e;
        e.reserve(t.size());
        for (const auto& x : t) e.push_back({x[axis], x[axis], x[axis]});
        compare_axis(m, run(in, 5, 0, triples(e)), axis);
    }
}

// The indexer layers (Coder): pool blocks of BLK positions and the indexer query, with the same launch
constexpr int BLK = 4, IH = 2, IDIM = 128, NB = N / BLK;  // N = 6 tokens complete one block (positions 0 to 3)

struct IdxOut {
    std::vector<float> pool, iq;
};

// pos0 = 0 or a multiple of BLK, all raw keys in this chunk (the ring is not read). pool_axes: one triple per token or
// empty (first member index + rdelta)
IdxOut run_idx(const Inputs& in, int64_t pos0, int64_t rdelta, bool mrope, const std::vector<int32_t>& axes,
               const std::vector<int32_t>& pool_axes) {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd;
    std::vector<float> rk((size_t)N * IDIM), iq((size_t)N * IH * IDIM), kn(IDIM), qw(IDIM);
    for (auto* v : {&rk, &iq, &kn, &qw})
        for (float& x : *v) x = nd(rng);
    const auto qfull = upload(in.qfull), tk = upload(in.tk), tv = upload(in.tv), qwd = upload(in.qw),
               kw = upload(in.kw);
    const auto rkd = upload(rk), iqd = upload(iq), knd = upload(kn), qwi = upload(qw);
    const size_t qn_n = (size_t)N * NH * HD, kv_n = (size_t)(pos0 + N) * ROW,
                 pool_n = (size_t)(pos0 / BLK + NB + 1) * IDIM;
    DeviceBuffer qn(qn_n * sizeof(float)), g(qn_n * sizeof(float)), kv(kv_n), pool(pool_n * sizeof(float));
    CHECK(hipMemset(kv.get(), 0, kv_n));
    CHECK(hipMemset(pool.get(), 0, pool_n * sizeof(float)));
    DeviceBuffer ax(axes.empty() ? 4 : axes.size() * sizeof(int32_t)),
        pax(pool_axes.empty() ? 4 : pool_axes.size() * 4);
    if (!axes.empty()) CHECK(hipMemcpy(ax.get(), axes.data(), axes.size() * 4, hipMemcpyHostToDevice));
    if (!pool_axes.empty()) CHECK(hipMemcpy(pax.get(), pool_axes.data(), pool_axes.size() * 4, hipMemcpyHostToDevice));
    tona::gpu::QsaPrepArgs a{};
    a.qfull = qfull->get<float>(), a.qn = qn.get<float>(), a.g = g.get<float>(), a.q_norm = qwd->get<float>();
    a.tk = tk->get<float>(), a.k_norm = kw->get<float>(), a.tv = tv->get<float>(), a.kv = kv.get<uint8_t>(),
    a.row = ROW;
    a.rk = rkd->get<float>(), a.ring = nullptr, a.pool = pool.get<float>(), a.idx_k_norm = knd->get<float>();
    a.iq = iqd->get<float>(), a.idx_q_norm = qwi->get<float>();
    a.n = N, a.pos0 = pos0, a.nh = NH, a.nkv = NKV, a.hd = HD, a.idim = IDIM, a.ih = IH, a.blk = BLK, a.eps = 1e-6f;
    a.base = 1e7f;
    tona::gpu::QsaMrope m;
    if (mrope)
        m = {rdelta, axes.empty() ? nullptr : ax.get<int32_t>(), pool_axes.empty() ? nullptr : pax.get<int32_t>()};
    tona::gpu::launch_qsa_prep(a, nullptr, m);
    CHECK(hipDeviceSynchronize());
    return {download<float>(pool, pool_n), download<float>(*iqd, (size_t)N * IH * IDIM)};
}

void check_indexer(const Inputs& in) {
    const IdxOut base = run_idx(in, 0, 0, false, {}, {});
    // 1. Identity triples (the pool one: the first member's) are the plain RoPE
    std::vector<std::array<int, 3>> t, pt;
    for (int i = 0; i < N; i++) t.push_back({i, i, i}), pt.push_back({i + 1 >= BLK ? i + 1 - BLK : 0, 0, 0});
    for (auto& x : pt) x = {x[0], x[0], x[0]};
    const IdxOut id = run_idx(in, 0, 0, true, triples(t), triples(pt));
    EXPECT(same(base.pool.data(), id.pool.data(), base.pool.size() * 4));
    EXPECT(same(base.iq.data(), id.iq.data(), base.iq.size() * 4));
    // 2. A delta moves the indexer query and the pooled key like the cache index it adds (BLK-aligned)
    const IdxOut sh = run_idx(in, 0, 8, true, {}, {}), mv = run_idx(in, 8, 0, false, {}, {});
    EXPECT(same(sh.iq.data(), mv.iq.data(), sh.iq.size() * 4));
    EXPECT(same(sh.pool.data(), mv.pool.data() + (size_t)2 * IDIM, (size_t)NB * IDIM * 4));
    // 3. The pooled key follows the axes of its first member: only the pairs of that axis change with it
    const IdxOut mixed = run_idx(in, 0, 0, true, triples(t), triples({{}, {}, {}, {5, 9, 20}, {}, {}}));
    for (int axis = 0; axis < 3; axis++) {
        std::array<int, 3> e = {5, 9, 20};
        e = {e[axis], e[axis], e[axis]};
        const IdxOut one = run_idx(in, 0, 0, true, triples(t), triples({{}, {}, {}, e, {}, {}}));
        for (int d = 0; d < IDIM; d++) {
            const bool rotated = d < 64;
            if (rotated ? d % 32 % 3 != axis : axis != 0) continue;
            EXPECT(same(&mixed.pool[(size_t)d], &one.pool[(size_t)d], 4));
        }
    }
}

}  // namespace

int main() {
    return tona::test::run("gpu_qsa_mrope", [] {
        const Inputs in;
        check_identity(in);
        check_delta(in);
        check_axes(in);
        check_indexer(in);
    });
}
