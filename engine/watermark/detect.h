// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Detector of the text mark (mark.h): needs the tokens of the text and nothing else, no model weights and no key beyond
// the public one compiled in. The score of a token is the number of its layer bits that are set; unmarked text gives
// fair coin flips, so the sum is binomial and the p-value exact. Each context counts once (the sampler leaves a
// repeated context unmarked), which keeps the flips independent.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "watermark/mark.h"

namespace tona {
class Tokenizer;
}

namespace tona::watermark {

// Below this many scored tokens the verdict is "too short to tell" (research/88-text-watermark.md: detection power)
constexpr size_t kMinScored = 30;
// The verdict "likely marked" needs a p-value at or below this; it is the false-positive rate of one test on text the
// mark never touched (a person's text, another model's text). Several tokenizers: the p-value is multiplied by their
// number.
constexpr double kAlpha = 1e-6;

struct Result {
    size_t tokens = 0;   // all tokens of the text
    size_t scored = 0;   // tokens that counted: prose with a full context and a context not seen before
    uint64_t hits = 0;   // set bits among scored * kLayers
    double mean = 0.5;   // hits / (scored * kLayers); 0.5 for unmarked text
    double p_value = 1;  // P(this many hits or more | no mark)
};

enum class Verdict { marked, none, too_short };

// Scores a token sequence (the gate state is rebuilt with the tables, as in the sampler)
Result detect(const std::vector<int32_t>& ids, const GateTables& tables);
// p-value of the binomial tail P(X >= hits), X ~ Binomial(n, 1/2); exact up to rounding
double binomial_tail(uint64_t n, uint64_t hits);
// tests: how many tokenizers were tried on the same text
Verdict verdict(const Result& r, int tests = 1);
std::string verdict_text(Verdict v);

// Gate tables of a vocabulary: the token ids of <think>, </think>, <tool_call>, </tool_call> and the tokens with
// backticks
GateTables gate_tables(const Tokenizer& tok);

}  // namespace tona::watermark
