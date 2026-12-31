// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Frozen head of the Lookback prompt (#74): active ledger plus ranked section summaries, the recalled block for
// returning topics, and the verbatim tail. Split out of compactor.cpp; used by compact().
#pragma once

#include "context/compactor.h"

namespace tona::context {

// First message of the verbatim tail for a tail budget in tokens; never before `floor` and never inside a tool pair.
size_t tail_start(const Snapshot& snap, const std::vector<Message>& msgs, size_t budget, size_t floor);

// Tokens of the frozen head plus the recalled block as they are sent.
size_t head_cost(const Frozen& f, const Recalled& rec, const TokenCounter& count);

// Builds a new frozen head for sections up to `cut` and the sent list for it (a batch event: the prefix changes).
bool compact_fresh(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                   const TokenCounter& count, size_t cut);

// Applies the frozen head and the recalled block of the session, if any. Updates r.msgs, r.prompt_tokens, r.recalled,
// and r.shape.recall_at. Returns false when the session has neither. A change of the recalled set moves text in the
// middle of the prompt, so it is only taken (adopt_recall) at a batch event; otherwise r.recall_pending says it waits.
// A compaction also brings the recalled block that fits the request: the prompt changes once, not at the compaction and
// again at the request after it, when the recall first appears.
void recall_for_fresh(Compacted& c, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                      const TokenCounter& count);

bool apply_head(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                const TokenCounter& count, bool adopt_recall);

}  // namespace tona::context
