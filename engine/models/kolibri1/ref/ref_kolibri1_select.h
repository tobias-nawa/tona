// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Key selection of the indexed layers of Kolibri 1.1, written straight from the rules of research/77-kolibri-port.md
// section 2.2 (Transformers Kolibri1_1Indexer is the reference): a pool of candidate keys, then the best keys of the
// pool plus the sinks and the recent keys. One query at a time, the plain way: no cache of block summaries.
#pragma once

#include <cstdint>
#include <vector>

#include "models/kolibri1/kolibri1.h"

namespace tona::ref {

// Scores of the 12 routing heads (queries 0..n_route-1, NVFP4-rounded, [n_route][head_dim]) against keys (NVFP4-rounded
// rows of head_dim): sum over heads of ReLU(q . k), times 1 / (n_route * sqrt(head_dim))
float indexer_score(const float* q_route, int64_t n_route, const float* key, int64_t head_dim);

// The k best entries of scores (ties to the lower index), -inf never; true where kept
std::vector<uint8_t> top_k_mask(const std::vector<float>& scores, int64_t k);

// Keys [0, n) of the head 0 rows `k0` ([n][head_dim], raw, not rounded). Returns the pool: all keys while n is at most
// pool_blocks * pool_block, else the keys of the best pool_blocks blocks of pool_block keys (block summary = NVFP4 of
// the mean of the raw keys; the open last block competes with score 0)
std::vector<uint8_t> select_pool(const Kolibri1Hparams& h, const float* q_route, const std::vector<float>& k0,
                                 int64_t n);

// The keys the query attends to: all if n is at most index_topk + N_SINK + N_RECENT, else the best index_topk of the
// pool outside the sinks and the recent keys, plus those
std::vector<uint8_t> select_keys(const Kolibri1Hparams& h, const float* q_route, const std::vector<float>& k0,
                                 int64_t n, const std::vector<uint8_t>& pool);

}  // namespace tona::ref
