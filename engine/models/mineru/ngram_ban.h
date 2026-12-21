// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// no_repeat_ngram_size as transformers' NoRepeatNGramLogitsProcessor applies it in generate(): the sequence is the
// whole input of the decoder, the prompt included (the image tokens too), plus the tokens generated so far. A token
// is banned when the last n-1 tokens followed by it would repeat an n-gram that already occurs in that sequence. The
// index grows by one entry per token, so a step costs a hash lookup and not a scan of the sequence.
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace tona::mineru {

class NgramBan {
public:
    // n <= 0 switches the ban off
    explicit NgramBan(int n) : n_(n) {}

    void push(int32_t token) {
        seq_.push_back(token);
        if (n_ <= 0 || seq_.size() < static_cast<size_t>(n_)) return;
        const size_t start = seq_.size() - static_cast<size_t>(n_);
        index_[hash(start)].push_back(start);
    }

    // Tokens the next token must not be, possibly with repeats.
    std::vector<int32_t> banned() const {
        std::vector<int32_t> out;
        if (n_ <= 0 || seq_.size() < static_cast<size_t>(n_)) return out;
        const size_t prefix = seq_.size() - static_cast<size_t>(n_) + 1;
        const auto it = index_.find(hash(prefix));
        if (it == index_.end()) return out;
        for (size_t start : it->second) {
            bool same = true;
            for (int i = 0; i + 1 < n_ && same; ++i) same = seq_[start + i] == seq_[prefix + i];
            if (same) out.push_back(seq_[start + static_cast<size_t>(n_) - 1]);
        }
        return out;
    }

private:
    // FNV-1a over the first n-1 tokens of the window starting at `start`
    uint64_t hash(size_t start) const {
        uint64_t h = 1469598103934665603ULL;
        for (int i = 0; i + 1 < n_; ++i) {
            h = (h ^ static_cast<uint64_t>(static_cast<uint32_t>(seq_[start + i]))) * 1099511628211ULL;
        }
        return h;
    }

    int n_;
    std::vector<int32_t> seq_;
    std::unordered_map<uint64_t, std::vector<size_t>> index_;
};

}  // namespace tona::mineru
