// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Passage recall: a section too long to come back whole (a pasted file, a long log) returns the passages that the
// current request names, verbatim and in document order, with the term scoring of section recall (no language lists).
#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include "context/compactor.h"
#include "context/rank.h"
#include "context/text.h"

namespace tona::context {

// True when the messages [first, first + n) hold more than `cap_tokens` tokens, so that they cannot be shown whole.
// Bytes decide first (one token is at least one byte), the bytes per token of a sample decide the rest.
bool exceeds_room(const Message* first, size_t n, size_t cap_tokens, const TokenCounter& count);

// The ranking options a request is scored with, from the parameters
RecallOptions recall_options(const CompactParams& p);

// The sections that share the room left when one of them is served: itself, the pasted texts after it, and as many
// whole sections after it as the count still allows. This one takes a place of the count `count_left` too, a pasted
// text as well as a whole section; nobody reserves room for a section that never comes.
inline size_t sections_to_come(size_t long_left, size_t whole_left, size_t count_left) {
    return 1 + long_left + std::min(whole_left, count_left > 0 ? count_left - 1 : 0);
}

// A text the user pasted (only this section can bring it back again) that is too long to return whole
bool holds_long_user_text(const Message* first, size_t n, size_t cap_tokens, const TokenCounter& count);

// The passages of the messages that the request names, chosen by what each adds to the request words already held
// (rank.h recall_steps), within `cap_tokens`, shown in document order; empty when no passage holds two request words. A
// passage is a run of whole lines (a line longer than a passage is split at a space).
struct PassageAsk {
    const std::string& request;
    size_t cap_tokens;    // the room the passages may take together
    size_t share_tokens;  // the room one long section is entitled to: a passage is a sixteenth of it
};
std::string recall_passages(const Message* first, size_t n, const PassageAsk& ask, const CompactParams& p,
                            const RecallOptions& options, const TokenCounter& count);

// Adds to `hits` the sections with a long text that a request names together: the greedy step of recall_steps over
// them, so that a question about three pasted texts takes each of them although none holds half of the request alone.
// Nothing is added unless together they hold `recall_cover` of the request. `docs[i]` are the terms of candidate i and
// `is_long[i]` tells whether it brings passages.
void add_spread_hits(std::vector<RecallHit>& hits, const std::vector<const std::vector<std::string>*>& docs,
                     const std::vector<bool>& is_long, const std::string& request, const CompactParams& p,
                     const RecallOptions& options);

}  // namespace tona::context
