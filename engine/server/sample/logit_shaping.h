// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Edits of the logits of one row before the distribution is made: logit_bias, then the repetition penalty (prompt and
// answer), then the frequency and presence penalties (answer only), in the order of vLLM's sampler (v1 Sampler.forward:
// logit processors, penalties, temperature, min_p, top_k, top_p) and the OpenAI API definitions. A request that sets
// none of them (Sampling::shaped() false) never reaches this code, so the plain path keeps its tokens and its cost.
//
// The penalties depend on the tokens before the row, so with speculative decoding the history of row a holds the
// tokens drafted up to a: the verify loops add them (TentativeTokens) and take them back when the pass is over, which
// makes the output distribution with drafts the one without them (the drafter's q only has to be the distribution the
// draft was drawn from; see sampling.h).
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "base/logit_penalty.h"
#include "server/sampling.h"

namespace tona::server {

class TokenHistory {
public:
    // The prompt counts for the repetition penalty only
    void start(const Sampling& s, size_t vocab, const std::vector<int32_t>& prompt) {
        out_.clear(), prompt_ids_.clear(), in_prompt_.clear();
        if (s.repetition_penalty == 1) return;
        in_prompt_.assign(vocab, 0);
        for (const int32_t t : prompt)
            if (t >= 0 && static_cast<size_t>(t) < vocab && !in_prompt_[t]) in_prompt_[t] = 1, prompt_ids_.push_back(t);
    }

    void add(int32_t t) { out_[t]++; }
    void remove(int32_t t) {
        const auto it = out_.find(t);
        if (it != out_.end() && --it->second <= 0) out_.erase(it);
    }

    // The row with the edits applied (a copy in scratch_), valid until the next call
    const float* shape(const Sampling& s, const float* row, size_t V) {
        scratch_.assign(row, row + V);
        if (s.logit_bias)
            for (const auto& [id, b] : *s.logit_bias)
                if (id >= 0 && static_cast<size_t>(id) < V) scratch_[id] += b;
        if (s.repetition_penalty != 1) {
            for (const int32_t t : prompt_ids_) repeat(t, s.repetition_penalty);
            for (const auto& [t, c] : out_)
                if (static_cast<size_t>(t) >= in_prompt_.size() || !in_prompt_[t]) repeat(t, s.repetition_penalty);
        }
        if (s.presence_penalty != 0 || s.frequency_penalty != 0)
            for (const auto& [t, c] : out_)
                if (t >= 0 && static_cast<size_t>(t) < V)
                    scratch_[t] = tona::logit::count_penalized(scratch_[t], c, s.presence_penalty, s.frequency_penalty);
        return scratch_.data();
    }

private:
    void repeat(int32_t t, float p) {
        if (t >= 0 && static_cast<size_t>(t) < scratch_.size())
            scratch_[t] = tona::logit::repetition_penalized(scratch_[t], p);
    }
    std::unordered_map<int32_t, int> out_;  // answer tokens so far: count
    std::vector<int32_t> prompt_ids_;       // distinct prompt tokens (repetition penalty only)
    std::vector<uint8_t> in_prompt_;
    std::vector<float> scratch_;
};

// Tokens of a draft block that count while the rows of the block are judged, taken back when the verify loop is done.
// No-op for a request without edits.
class TentativeTokens {
public:
    TentativeTokens(TokenHistory& h, bool on) : h_(h), on_(on) {}
    ~TentativeTokens() {
        for (const int32_t t : added_) h_.remove(t);
    }
    TentativeTokens(const TentativeTokens&) = delete;
    TentativeTokens& operator=(const TentativeTokens&) = delete;
    void add(int32_t t) {
        if (!on_) return;
        h_.add(t);
        added_.push_back(t);
    }

private:
    TokenHistory& h_;
    std::vector<int32_t> added_;
    bool on_;
};

}  // namespace tona::server
