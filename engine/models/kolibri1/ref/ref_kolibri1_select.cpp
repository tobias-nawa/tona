// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/kolibri1/ref/ref_kolibri1_select.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "models/ref/ref_ops.h"

namespace tona::ref {

namespace {
constexpr int64_t N_ROUTE = 12;  // the query heads of key head 0 (index_num_heads)
}

float indexer_score(const float* q_route, int64_t n_route, const float* key, int64_t head_dim) {
    float total = 0.0f;
    for (int64_t h = 0; h < n_route; h++) {
        double dot = 0;
        for (int64_t i = 0; i < head_dim; i++) dot += (double)q_route[h * head_dim + i] * key[i];
        total += std::max((float)dot, 0.0f);
    }
    return total * (1.0f / ((float)n_route * std::sqrt((float)head_dim)));
}

std::vector<uint8_t> top_k_mask(const std::vector<float>& scores, int64_t k) {
    std::vector<int64_t> idx(scores.size());
    std::iota(idx.begin(), idx.end(), 0);
    k = std::min<int64_t>(k, (int64_t)idx.size());
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int64_t a, int64_t b) { return scores[a] > scores[b] || (scores[a] == scores[b] && a < b); });
    std::vector<uint8_t> keep(scores.size(), 0);
    for (int64_t i = 0; i < k; i++)
        if (scores[idx[i]] > -std::numeric_limits<float>::infinity()) keep[idx[i]] = 1;
    return keep;
}

std::vector<uint8_t> select_pool(const Kolibri1Hparams& h, const float* q_route, const std::vector<float>& k0,
                                 int64_t n) {
    const int64_t hd = h.head_dim, bs = h.pool_block;
    const uint64_t pool_keys = static_cast<uint64_t>(h.pool_blocks) * static_cast<uint64_t>(h.pool_block);
    if (n <= 0 || static_cast<uint64_t>(n) <= pool_keys)
        return std::vector<uint8_t>(static_cast<size_t>(std::max<int64_t>(n, 0)), 1);
    const int64_t n_full = n / bs, n_blk = n_full + 1;  // the partial last block, if any, is the extra entry
    std::vector<float> score(n_blk, 0.0f);
    for (int64_t b = 0; b < n_full; b++) {
        std::vector<float> mean(hd, 0.0f);
        for (int64_t j = 0; j < bs; j++)
            for (int64_t i = 0; i < hd; i++) mean[i] += k0[(b * bs + j) * hd + i];
        for (float& v : mean) v /= (float)bs;
        nvfp4_round(mean.data(), hd);
        score[b] = indexer_score(q_route, N_ROUTE, mean.data(), hd);
    }
    // A partial block competes with score 0; with no partial block the extra entry never wins
    if (n % bs == 0) score[n_full] = -std::numeric_limits<float>::infinity();
    const std::vector<uint8_t> chosen = top_k_mask(score, h.pool_blocks);
    std::vector<uint8_t> pool(n, 0);
    for (int64_t j = 0; j < n; j++) pool[j] = chosen[j / bs];
    return pool;
}

std::vector<uint8_t> select_keys(const Kolibri1Hparams& h, const float* q_route, const std::vector<float>& k0,
                                 int64_t n, const std::vector<uint8_t>& pool) {
    const int64_t hd = h.head_dim, sink = Kolibri1Hparams::N_SINK, recent = Kolibri1Hparams::N_RECENT;
    if (n <= static_cast<int64_t>(h.index_topk) + sink + recent)
        return std::vector<uint8_t>(static_cast<size_t>(std::max<int64_t>(n, 0)), 1);
    std::vector<float> score(n, -std::numeric_limits<float>::infinity());
    std::vector<float> key(hd);
    for (int64_t j = sink; j < n - recent; j++) {
        if (!pool[j]) continue;
        std::copy_n(&k0[j * hd], hd, key.begin());
        nvfp4_round(key.data(), hd);
        score[j] = indexer_score(q_route, N_ROUTE, key.data(), hd);
    }
    std::vector<uint8_t> sel = top_k_mask(score, h.index_topk);
    for (int64_t j = 0; j < sink; j++) sel[j] = 1;
    for (int64_t j = n - recent; j < n; j++) sel[j] = 1;
    return sel;
}

}  // namespace tona::ref
