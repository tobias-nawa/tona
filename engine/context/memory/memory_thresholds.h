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

// Cosine similarity thresholds for optional semantic matching with Qwen3-Embedding-0.6B
// (research/measurements/2027-01-01-memory-semantic.md).
inline constexpr double kSameStatementCosine = 0.80;
inline constexpr double kForgetCosine = 0.80;
inline constexpr double kForgetCosineMargin = 1.15;
inline constexpr double kEntryCosine = 0.55;

// Limits that tell a pasted text from something the user typed. Protective limits, not tuned: the repository holds no
// pasted text of real users, the labeled sets (engine/context/tests/data) hold sentences of at most 109 characters
// (test_memory_thresholds checks that all of them stay far below), and a wrong cut only loses a candidate, never stores
// a wrong one. A message over kMaxOwnChars characters or kMaxOwnLines lines is a paste (a log, a diff, an article).
inline constexpr size_t kMaxOwnChars = 1500;
inline constexpr size_t kMaxOwnLines = 30;
// A single line this long is minified code or a long log line; 2/5 of the message cap, so that a message of two such
// lines is already over the cap
inline constexpr size_t kMaxOwnLine = kMaxOwnChars * 2 / 5;
// A paragraph of this many lines without a blank line is a list, a log or a table: a standing rule is one to three
// lines, so eight is more than twice the longest
inline constexpr size_t kMaxParagraphLines = 8;
// A quoted span this long (with a space) is somebody's sentence, not a quoted name. Protective.
inline constexpr size_t kQuoteSpan = 25;

}  // namespace tona::context
