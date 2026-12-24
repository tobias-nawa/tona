// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/option_probs.h"

namespace tona::backend {

OptionScorer::OptionScorer(Backend& be, size_t vocab, std::vector<int32_t> options)
    : be_(be), vocab_(vocab), options_(std::move(options)) {
    if (options_.empty()) throw std::invalid_argument("OptionScorer: no option tokens");
}

void OptionScorer::rebuild_prefix() {
    be_.reset();
    saved_ = false;
    if (prefix_.empty()) return;
    be_.prefill(prefix_.data(), static_cast<int>(prefix_.size()));
    // A backend without a save point throws on load_state(); has_state() tells before the first judgment
    be_.save_state();
    saved_ = be_.has_state();
}

void OptionScorer::set_prefix(std::vector<int32_t> prefix) {
    prefix_ = std::move(prefix);
    rebuild_prefix();
}

OptionScore OptionScorer::score(const std::vector<int32_t>& rest) {
    if (rest.empty()) throw std::invalid_argument("OptionScorer::score: nothing after the prefix");
    if (saved_) {
        be_.load_state();
    } else {
        be_.reset();
        if (!prefix_.empty()) be_.prefill(prefix_.data(), static_cast<int>(prefix_.size()));
    }
    last_tokens_ = rest.size();
    // All but the last token through the prefill, the last one through a pass: its row is the answer position
    if (rest.size() > 1) be_.prefill(rest.data(), static_cast<int>(rest.size()) - 1);
    const float* logits = be_.forward(&rest.back(), 1);
    OptionScore out = option_softmax(logits, vocab_, options_);
    be_.commit(1);
    return out;
}

}  // namespace tona::backend
