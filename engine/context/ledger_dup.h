// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Whether two ledger texts say the same thing. Losing a decision is worse than keeping two alike ones, so texts count
// as the same only when they differ in nothing but case, punctuation, white space, word order or repeated sentences. A
// text that holds all sentences of the other (the longer one) covers it. No word lists, no language: sentences end at
// terminal punctuation of any script, words are runs of letters and digits.
#pragma once

#include <string_view>

namespace tona::context {

enum class TextOverlap {
    None,
    Same,  // the same sentences
    FirstCoversSecond,
    SecondCoversFirst,
};

TextOverlap text_overlap(std::string_view first, std::string_view second);

}  // namespace tona::context
