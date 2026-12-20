// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <vector>

#include "cpu/ops/gemm_f16.h"
#include "cpu/team_pool.h"
#include "models/mineru/fast_ops.h"

namespace tona::mineru::fast {

namespace {

constexpr int64_t kQueryBlock = 64;

// One head's keys as [n, hd] and values transposed to [hd, n], so that both products are row-by-row dot products
struct HeadKv {
    std::vector<float> k, vt;
};

HeadKv gather_head(const float* k, const float* v, const ref::AttnShape& s, int head) {
    const int64_t d = static_cast<int64_t>(s.heads) * s.head_dim, hd = s.head_dim;
    HeadKv kv;
    kv.k.resize(static_cast<size_t>(s.n * hd));
    kv.vt.resize(kv.k.size());
    for (int64_t j = 0; j < s.n; ++j) {
        const float* kj = k + j * d + head * hd;
        const float* vj = v + j * d + head * hd;
        std::copy_n(kj, hd, kv.k.begin() + j * hd);
        for (int64_t c = 0; c < hd; ++c) kv.vt[static_cast<size_t>(c * s.n + j)] = vj[c];
    }
    return kv;
}

void softmax_rows(float* scores, int64_t rows, int64_t n, float scale) {
    for (int64_t r = 0; r < rows; ++r) {
        float* row = scores + r * n;
        float mx = -INFINITY;
        for (int64_t j = 0; j < n; ++j) mx = std::max(mx, row[j]);
        float sum = 0.0f;
        for (int64_t j = 0; j < n; ++j) sum += (row[j] = std::exp((row[j] - mx) * scale));
        const float inv = 1.0f / sum;
        for (int64_t j = 0; j < n; ++j) row[j] *= inv;
    }
}

struct BlockTask {
    const float* q;
    const HeadKv* kv;
    const ref::AttnShape* shape;
    int head;
    int64_t row0;
    float* out;
};

void run_block(const BlockTask& t) {
    const ref::AttnShape& s = *t.shape;
    const int64_t d = static_cast<int64_t>(s.heads) * s.head_dim, hd = s.head_dim;
    const int64_t rows = std::min(kQueryBlock, s.n - t.row0);
    thread_local std::vector<float> qb, scores, ob;
    qb.resize(static_cast<size_t>(rows * hd));
    scores.resize(static_cast<size_t>(rows * s.n));
    ob.resize(qb.size());
    for (int64_t r = 0; r < rows; ++r) {
        std::copy_n(t.q + (t.row0 + r) * d + t.head * hd, hd, qb.begin() + r * hd);
    }
    cpu::ops::GemmF32Args g;
    g.a = qb.data();
    g.w = t.kv->k.data();
    g.out = scores.data();
    g.m = rows;
    g.k = hd;
    g.n = s.n;
    cpu::ops::gemm_f32(g);
    softmax_rows(scores.data(), rows, s.n, 1.0f / std::sqrt(static_cast<float>(hd)));
    g.a = scores.data();
    g.w = t.kv->vt.data();
    g.out = ob.data();
    g.k = s.n;
    g.n = hd;
    cpu::ops::gemm_f32(g);
    for (int64_t r = 0; r < rows; ++r) {
        std::copy_n(ob.begin() + r * hd, hd, t.out + (t.row0 + r) * d + t.head * hd);
    }
}

}  // namespace

void attention(const float* q, const float* k, const float* v, const ref::AttnShape& shape, float* out) {
    const int64_t blocks = (shape.n + kQueryBlock - 1) / kQueryBlock;
    for (int head = 0; head < shape.heads; ++head) {
        const HeadKv kv = gather_head(k, v, shape, head);
        cpu::parallel_for(
            blocks, [&](int64_t b) { run_block({q, &kv, &shape, head, b * kQueryBlock, out}); }, shape.threads);
    }
}

}  // namespace tona::mineru::fast
