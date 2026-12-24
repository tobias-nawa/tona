// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The numbers of the project memory (#1637). Each value comes with the measurement that set it
// (research/measurements/2026-12-24-memory-thresholds.md, engine/context/tests/test_memory_thresholds.cpp).
#pragma once

#include <cstddef>

namespace tona::context {

// Two entries of one kind with at least this share of their words in common are one statement said twice
inline constexpr double kSameStatement = 0.6;
// A "forget that" names an entry when this share of the words is shared, and no other entry comes close (the best must
// score kForgetMargin times the second)
inline constexpr double kForgetMatch = 0.4;
inline constexpr double kForgetMargin = 1.5;
// The share of an entry's words (by weight) that a request must contain for the entry to be shown, and the fewest
// words that must match
inline constexpr double kEntryCover = 0.35;
inline constexpr size_t kEntryMinWords = 2;
// Below this share of the probability on the six judge letters the model did not answer the question
inline constexpr double kJudgeMinMass = 0.5;

}  // namespace tona::context
