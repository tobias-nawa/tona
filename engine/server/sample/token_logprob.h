// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Log-probability of a drawn token and of its best alternatives, from the raw logits of the row that produced it (the
// model's own distribution at temperature 1, before penalties, logit_bias, top_k, top_p and any schema mask). Computed
// only for a request that asks for `logprobs` (OpenAI chat completions); a request without it never reaches this file.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "base/nan_guard.h"

namespace tona::server {

struct TokenLogprob {
    int32_t token = 0;
    double logprob = 0;
    std::vector<std::pair<int32_t, double>> top;  // best first, ties by the lower id
};

// What a stream keeps between passes: of the token it holds back as `last`, and of the tokens its latest pass settled
struct LogprobTrail {
    TokenLogprob last;
    std::vector<TokenLogprob> pass;
};

// `top_n` alternatives (0: none). NaN counts as the smallest value, as in the samplers (nan_guard.h).
inline TokenLogprob token_logprob(const float* row, size_t V, int32_t token, int top_n) {
    TokenLogprob out;
    out.token = token;
    float mx = -INFINITY;
    for (size_t i = 0; i < V; i++) mx = std::max(mx, tona::nan::clean_one(row[i]));
    double sum = 0;
    for (size_t i = 0; i < V; i++) sum += std::exp(static_cast<double>(tona::nan::clean_one(row[i])) - mx);
    const double lse = static_cast<double>(mx) + std::log(sum);
    if (token >= 0 && static_cast<size_t>(token) < V)
        out.logprob = static_cast<double>(tona::nan::clean_one(row[token])) - lse;
    if (top_n <= 0) return out;
    std::vector<std::pair<float, int32_t>> best;  // sorted, at most top_n entries
    for (size_t i = 0; i < V; i++) {
        const float v = tona::nan::clean_one(row[i]);
        if (best.size() == static_cast<size_t>(top_n) && v <= best.back().first) continue;
        auto at = best.begin();
        while (at != best.end() && at->first >= v) ++at;  // after equal values: the lower id stays first
        best.insert(at, {v, static_cast<int32_t>(i)});
        if (best.size() > static_cast<size_t>(top_n)) best.pop_back();
    }
    for (const auto& [v, id] : best) out.top.emplace_back(id, static_cast<double>(v) - lse);
    return out;
}

}  // namespace tona::server
