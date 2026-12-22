// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/mineru/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "base/logit_penalty.h"

namespace tona::mineru {

Sampler::Sampler(const Sampling& s, const std::vector<int32_t>& prompt)
    : s_(s), ban_(s.no_repeat_ngram_size), seq_(prompt), prompt_len_(prompt.size()), rng_(s.seed) {
    for (int32_t t : prompt) ban_.push(t);
}

void Sampler::penalize(std::vector<float>& logits) const {
    if (s_.repetition_penalty != 1.0f) {
        // RepetitionPenaltyLogitsProcessor: every token of the input, the prompt included, counts once
        std::vector<char> seen(logits.size(), 0);
        for (int32_t t : seq_) {
            if (t < 0 || static_cast<size_t>(t) >= logits.size() || seen[t]) continue;
            seen[t] = 1;
            logits[t] = tona::logit::repetition_penalized(logits[t], s_.repetition_penalty);
        }
    }
    if (s_.presence_penalty != 0.0f || s_.frequency_penalty != 0.0f) {
        const size_t gen = seq_.size() - prompt_len_;
        const size_t window = s_.penalty_last_n > 0 ? std::min<size_t>(gen, s_.penalty_last_n) : gen;
        std::unordered_map<int32_t, int> count;
        for (size_t i = seq_.size() - window; i < seq_.size(); ++i) ++count[seq_[i]];
        for (const auto& [t, c] : count) {
            if (t >= 0 && static_cast<size_t>(t) < logits.size()) {
                logits[t] = tona::logit::count_penalized(logits[t], c, s_.presence_penalty, s_.frequency_penalty);
            }
        }
    }
}

int32_t Sampler::draw(const std::vector<float>& logits) {
    std::vector<int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    const size_t keep = s_.top_k > 0 ? std::min<size_t>(s_.top_k, order.size()) : order.size();
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    order.resize(keep);
    std::vector<double> p(keep);
    const double top = logits[order[0]];
    double sum = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        p[i] = std::isfinite(logits[order[i]]) ? std::exp((logits[order[i]] - top) / s_.temperature) : 0.0;
        sum += p[i];
    }
    double cum = 0.0;
    size_t cut = keep;
    for (size_t i = 0; i < keep; ++i) {
        cum += p[i] / sum;
        if (cum >= s_.top_p) {
            cut = i + 1;
            break;
        }
    }
    double total = 0.0;
    for (size_t i = 0; i < cut; ++i) total += p[i];
    double r = std::uniform_real_distribution<double>(0.0, total)(rng_);
    for (size_t i = 0; i < cut; ++i) {
        r -= p[i];
        if (r <= 0.0) return order[i];
    }
    return order[cut - 1];
}

int32_t Sampler::next(std::vector<float>& logits) {
    penalize(logits);
    for (int32_t t : ban_.banned()) {
        if (t >= 0 && static_cast<size_t>(t) < logits.size()) logits[t] = -std::numeric_limits<float>::infinity();
    }
    int32_t tok;
    if (s_.temperature <= 0.0f) {
        tok = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    } else {
        tok = draw(logits);
    }
    seq_.push_back(tok);
    ban_.push(tok);
    return tok;
}

}  // namespace tona::mineru
