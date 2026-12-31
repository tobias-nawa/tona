// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The ledger guard as part of the prompt shape (#1637): the block of rules, decisions and facts that the visible
// history lost is computed at a batch event (a compaction, a client summary, a mask batch) and stored with the shape.
// Between two events the same block goes into the same head message, so the head and every token behind it stay
// unchanged. An item that goes missing between two events (for example a section that an idle summary extracted after
// the compaction) is added at the next event, which is at most one batch later.
#pragma once

#include <vector>

#include "context/compactor.h"

namespace tona::context {

// Tokens that the stored block adds to every prompt; counted before the thresholds are compared.
size_t guard_reserved_tokens(const Compacted& r);

// Adds the block to the head of `r.msgs` (computing it first at a batch event) and settles `r.prompt_tokens`.
// `reserved` is what guard_reserved_tokens returned at the start of the call.
void apply_guard(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                 const TokenCounter& count, size_t reserved);

}  // namespace tona::context
