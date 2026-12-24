// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Loop detector on the token stream of one reply. A loop is a unit of tokens that repeats back to back until the token
// limit (low-bit builds do this on some knowledge questions). The
// rule is exact (token equality, no text) and only fires on a LONG exactly periodic run: wanted output such as an
// array of zeros, a table with empty cells or a hex dump is periodic too, and the longest of it in code and data files
// sets the bound (research/measurements/2026-12-24-loop-guard-bound.md). Nothing is held back: the client gets every
// token as it is made, and the reply simply ends where the run reaches the bound.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tona::server {

struct LoopConfig {
    int max_period = 256;  // longest unit; 256 tokens is a paragraph, a longer unit is not seen in loops
    int min_span = 4096;   // tokens of exactly periodic text before the reply is ended; see the bound file above
};

class LoopGuard {
public:
    struct Step {
        int period = 0;  // smallest unit length whose repetition reaches the end of the stream (0: none)
        int span = 0;    // tokens covered by that repetition, the first copy of the unit included
    };

    explicit LoopGuard(const LoopConfig& c = {}) : c_(c) {
        size_t r = 1;
        while (r <= (size_t)c_.max_period) r <<= 1;
        ring_.assign(r, 0), mask_ = r - 1;
        run_.assign((size_t)c_.max_period + 1, 0);
    }

    Step feed(int32_t t) {
        const size_t top = std::min<size_t>((size_t)c_.max_period, n_);
        Step st;
        for (size_t p = 1; p <= (size_t)c_.max_period; p++) {
            int& r = run_[p];
            r = p <= top && ring_[(n_ - p) & mask_] == t ? r + 1 : 0;
            if (!st.period && r >= (int)p) st.period = (int)p, st.span = r + (int)p;
        }
        ring_[n_++ & mask_] = t;
        return st;
    }

    const LoopConfig& config() const { return c_; }

private:
    LoopConfig c_;
    std::vector<int32_t> ring_;
    std::vector<int> run_;  // run_[p]: tokens in a row equal to the token p places before
    size_t mask_ = 0, n_ = 0;
};

// Longest exactly periodic stretch (unit of `period` tokens, first copy included) inside toks; 0 if there is none
inline int longest_periodic_span(const int32_t* toks, size_t n, int period) {
    int best = 0, r = 0;
    for (size_t i = (size_t)period; i < n; i++) {
        r = toks[i] == toks[i - (size_t)period] ? r + 1 : 0;
        if (r >= period) best = std::max(best, r + period);
    }
    return best;
}

}  // namespace tona::server
