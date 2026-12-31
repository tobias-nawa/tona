// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Ledger notes bound to user messages (#1637). The head and the guard block are chosen at a batch event and show the
// items that fit the request of that moment. A later request asks for other items. When a new user message arrives,
// the active items that fit it and are not shown yet go in front of exactly this message as one note. The note is
// stored with the message's hash, and every following request puts the same bytes at the same place, so the history
// only grows at its end and the prompt cache keeps hitting. Notes go away at the next batch event (the head and guard
// are then built again with the whole ledger). All notes together stay inside the ledger budget.
//
// A note stays word for word while the ledger goes on. When an item that the head, the guard block or a note shows has
// been replaced or resolved since, the next note names the new item first (or says that the old one no longer
// applies), whether or not it fits the request. When there is no room for that, the notes that show the stale item are
// dropped: the history is computed again from there, correct before fast.
#pragma once

#include <vector>

#include "context/compactor.h"

namespace tona::context {

// Tokens that the stored notes add to every prompt; counted before the thresholds are compared.
size_t notes_reserved_tokens(const ShapeState& st);

// Puts the stored notes into `r.msgs` in front of their user messages, adds a note for the newest user message when it
// has none yet, and settles `r.prompt_tokens`. Call after apply_guard.
void apply_notes(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                 const TokenCounter& count);

}  // namespace tona::context
