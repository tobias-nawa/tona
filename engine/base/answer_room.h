// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The share of a generation that is held for the visible answer while the model thinks. One rule for both sides: the
// request (cap on the thinking budget of max_tokens) and the compactor (headroom of the window).
#pragma once

#include <cstddef>

namespace tona {

// A quarter of the tokens at hand is the answer's. At max_tokens 1536 (room 384, thinking cap 1152) no reply of 122
// pairs ended without an answer and 104 passed, against 8 empty answers and 100 passed without the room. Above 8,192
// tokens the room is larger than the former ceiling of 2,048: a decision, there is no stored data for that range.
inline constexpr size_t kAnswerShareDivisor = 4;

inline constexpr size_t answer_room(size_t tokens) { return tokens / kAnswerShareDivisor; }

}  // namespace tona
