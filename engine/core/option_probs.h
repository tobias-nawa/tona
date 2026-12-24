// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The probabilities of given option tokens after one forward pass (#1642, #1643): a prompt that ends where the answer
// starts, a list of option tokens ("A", "B", ...), and the model's probability for each of them at that position. One
// pass, one token per judgment, no text to parse. It uses the backend's own prefill and forward, so every backend gives
// it without a new kernel. A shared prompt prefix is prefilled once and restored from the backend's save point.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/backend.h"

namespace tona::backend {

struct OptionScore {
    std::vector<double> p;  // per option token, renormalized over the options (sums to 1)
    double mass = 0;        // probability the model gave to all options together, before renormalizing (0 to 1)
    int32_t top = -1;       // the most likely token over the whole vocabulary: an answer outside the options shows here
};

// Softmax over the full row, read at the option tokens. A token outside the row throws.
inline OptionScore option_softmax(const float* logits, size_t vocab, const std::vector<int32_t>& options) {
    OptionScore out;
    out.p.assign(options.size(), 0.0);
    const float* top = std::max_element(logits, logits + vocab);
    out.top = static_cast<int32_t>(top - logits);
    double sum = 0;
    for (size_t i = 0; i < vocab; i++) sum += std::exp(static_cast<double>(logits[i]) - *top);
    double chosen = 0;
    for (size_t k = 0; k < options.size(); k++) {
        if (options[k] < 0 || static_cast<size_t>(options[k]) >= vocab)
            throw std::out_of_range("option_softmax: option token outside the vocabulary");
        out.p[k] = std::exp(static_cast<double>(logits[options[k]]) - *top) / sum;
        chosen += out.p[k];
    }
    out.mass = chosen;
    if (chosen > 0)
        for (double& v : out.p) v /= chosen;
    return out;
}

class OptionScorer {
public:
    // `vocab`: width of one logit row. The backend must be at position 0.
    OptionScorer(Backend& be, size_t vocab, std::vector<int32_t> options);

    // The tokens every judgment starts with, run once. Without a save point in the backend (has_state() false after
    // save_state(), or a backend that cannot save), each score() runs the prefix again.
    void set_prefix(std::vector<int32_t> prefix);

    // Prefix, then `rest` (at least one token), judged at the last position. Leaves the backend at the prefix.
    OptionScore score(const std::vector<int32_t>& rest);

    // Tokens run by the last score(): how much of the prompt was reused is prefix_len() minus this when saved
    size_t last_tokens() const { return last_tokens_; }
    bool reuses_prefix() const { return saved_; }

private:
    void rebuild_prefix();

    Backend& be_;
    size_t vocab_;
    std::vector<int32_t> options_, prefix_;
    bool saved_ = false;
    size_t last_tokens_ = 0;
};

}  // namespace tona::backend
