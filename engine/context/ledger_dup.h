// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Whether two ledger texts say the same thing. Losing a decision is worse than keeping two alike ones, so texts count
// as the same only when they differ in nothing but case, punctuation, white space, word order or repeated sentences. A
// text that holds all sentences of the other (the longer one) covers it. No word lists, no language: sentences end at
// terminal punctuation of any script, words are runs of letters and digits.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace tona::context {

enum class TextOverlap {
    None,
    Same,  // the same sentences
    FirstCoversSecond,
    SecondCoversFirst,
};

TextOverlap text_overlap(std::string_view first, std::string_view second);

// The distinct words of a text (hashed, sorted), kept with the hash of the text they came from. Two texts can only
// overlap when the words of one are all in the other, so a comparison of the sets sorts out almost every pair of a
// large ledger before any sentence is split.
struct WordSet {
    size_t text_hash = 0;
    std::vector<uint64_t> words;
};

// The words of `text`, computed again only when the text changed since `cache` was filled
const std::vector<uint64_t>& words_of(std::string_view text, WordSet& cache);

// One of the two sets holds the other
bool words_nested(const std::vector<uint64_t>& first, const std::vector<uint64_t>& second);

}  // namespace tona::context
