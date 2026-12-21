// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <vector>

#include "cpu/ops/exp_f32.h"
#include "cpu/ops/gemm_blocked.h"
#include "cpu/team_pool.h"
#include "models/mineru/fast_ops.h"

namespace tona::mineru::fast {

namespace {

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

// exp((x - max) * scale) of one row in place
void exponentiate_row(float* row, int64_t n, float scale) {
    float mx = -INFINITY;
    for (int64_t j = 0; j < n; ++j) mx = std::max(mx, row[j]);
    for (int64_t j = 0; j < n; ++j) row[j] = (row[j] - mx) * scale;
    cpu::ops::exp_inplace(row, n);
}

// Sums of up to 8 rows, each added in index order (its bits depend on it); the rows are interleaved so that the
// additions of different rows overlap instead of waiting for each other
void sum_rows(const float* rows, int64_t cnt, int64_t n, float* sum) {
    constexpr int64_t kSide = 8;
    if (cnt == kSide) {
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t r = 0; r < kSide; ++r) sum[r] += rows[r * n + j];
        }
        return;
    }
    for (int64_t r = 0; r < cnt; ++r) {
        for (int64_t j = 0; j < n; ++j) sum[r] += rows[r * n + j];
    }
}

// Softmax of up to 8 rows of scores in place
void softmax_rows(float* scores, int64_t rows, int64_t n, float scale) {
    float sum[8] = {};
    for (int64_t r = 0; r < rows; ++r) exponentiate_row(scores + r * n, n, scale);
    sum_rows(scores, rows, n, sum);
    for (int64_t r = 0; r < rows; ++r) {
        float* row = scores + r * n;
        const float inv = 1.0f / sum[r];
        for (int64_t j = 0; j < n; ++j) row[j] *= inv;
    }
}

// Buffers reused by every chunk of a call
struct Workspace {
    std::vector<float> qb, scores, ob;
};

struct Chunk {
    Workspace* ws;
    const float* q;
    const HeadKv* kv;
    const ref::AttnShape* shape;
    int head;
    int64_t row0, rows;
    float* out;
};

// Scores, softmax and weighted values of `rows` queries of one head. The GEMMs spread over the threads themselves.
void run_chunk(const Chunk& c) {
    const ref::AttnShape& s = *c.shape;
    const int64_t d = static_cast<int64_t>(s.heads) * s.head_dim, hd = s.head_dim;
    std::vector<float>&qb = c.ws->qb, &scores = c.ws->scores, &ob = c.ws->ob;
    qb.resize(static_cast<size_t>(c.rows * hd));
    scores.resize(static_cast<size_t>(c.rows * s.n));
    ob.resize(qb.size());
    for (int64_t r = 0; r < c.rows; ++r) {
        std::copy_n(c.q + (c.row0 + r) * d + c.head * hd, hd, qb.begin() + r * hd);
    }
    cpu::ops::GemmF32Args g;
    g.a = qb.data();
    g.w = c.kv->k.data();
    g.out = scores.data();
    g.m = c.rows;
    g.k = hd;
    g.n = s.n;
    g.n_threads = s.threads;
    cpu::ops::gemm_f32_blocked(g);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    constexpr int64_t kSide = 8;
    cpu::parallel_for((c.rows + kSide - 1) / kSide,
                      [&](int64_t b) {
                          softmax_rows(scores.data() + b * kSide * s.n, std::min(kSide, c.rows - b * kSide), s.n,
                                       scale);
                      },
                      s.threads);
    g.a = scores.data();
    g.w = c.kv->vt.data();
    g.out = ob.data();
    g.k = s.n;
    g.n = hd;
    cpu::ops::gemm_f32_blocked(g);
    for (int64_t r = 0; r < c.rows; ++r) {
        std::copy_n(ob.begin() + r * hd, hd, c.out + (c.row0 + r) * d + c.head * hd);
    }
}

}  // namespace

void attention(const float* q, const float* k, const float* v, const ref::AttnShape& shape, float* out) {
    // Rows per chunk: the score block stays near 8 MiB, enough rows for the GEMMs to give every thread work
    // A multiple of 64 so that the 4-row groups of the GEMM kernels start where they always did (their tails round by
    // position in the group)
    const int64_t chunk = std::clamp<int64_t>((int64_t{8} << 20) / (shape.n * 4) / 64 * 64, 64, 1024);
    Workspace ws;
    for (int head = 0; head < shape.heads; ++head) {
        const HeadKv kv = gather_head(k, v, shape, head);
        for (int64_t r0 = 0; r0 < shape.n; r0 += chunk) {
            run_chunk({&ws, q, &kv, &shape, head, r0, std::min(chunk, shape.n - r0), out});
        }
    }
}

}  // namespace tona::mineru::fast
