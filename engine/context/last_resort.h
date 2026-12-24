// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Last resort (#1637): when the normal batch of masks and the compaction leave the prompt above the window, this ladder
// shrinks it without a model, so that a request whose newest message and tool result fit is not answered with "prompt
// is too long". Steps, each only while the prompt does not fit: (1) mask more older tool outputs, including those of
// the current turn (done by compact() with the mask planner); (2) cut the largest remaining tool outputs to head and
// tail and say how to get them back; (3) reduce the oldest finished steps of the current turn to a one-line digest,
// keeping every tool call and result pair; (4) cut the newest tool results when they alone do not fit. Never touched:
// system messages, the frozen head, user messages, the call and result structure.
#pragma once

#include <vector>

#include "context/shape.h"
#include "context/text.h"

namespace tona::context {

struct LadderInput {
    size_t window = 0;          // tokens the prompt may have, output reserve already subtracted
    size_t protected_head = 0;  // leading messages that are never touched (system messages and the frozen head)
};

// Steps 2 to 4 on the sent list; `prompt_tokens` includes the overhead of tools and is updated. Returns the steps
// taken.
LadderStats run_last_resort(std::vector<Message>& sent, size_t& prompt_tokens, const LadderInput& in,
                            const TokenCounter& count);

}  // namespace tona::context
