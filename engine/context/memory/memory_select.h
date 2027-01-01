// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a new chat gets from the project memory (#1642): active rules always; decisions, facts and dead ends when they
// match the request (BM25 and shared terms, as Lookback ranks its sections). Replaced entries never. Age
// does not change the rank. The budget is half of the guard budget, so that the session ledger keeps its priority.
#pragma once

#include <string>
#include <vector>

#include "context/memory/memory_semantic.h"
#include "context/memory/memory_types.h"
#include "context/text.h"

namespace tona::context {

struct MemoryPick {
    std::string id;
    bool always = false;  // a rule; else it matched the request
};

struct MemoryBlock {
    std::string text;  // empty when nothing is selected
    std::vector<MemoryPick> picks;
    size_t tokens = 0;
    size_t omitted = 0;  // active rules that did not fit the budget (reported in the status)
};

// How much of an entry a request holds: the share of the entry's words (by weight) that the request contains, how many
// words matched, and how many words the entry has. The entry is shown when the cover reaches the selection's floor.
struct EntryMatch {
    double cover = 0.0;
    size_t matched = 0;
    size_t words = 0;
};
EntryMatch entry_match(const std::string& entry_text, const std::string& request);

// Budget of the block: half of the ledger guard's budget for a window of `effective_ctx` tokens.
size_t memory_budget_tokens(size_t effective_ctx);

// The same project, query and budget always give the same block, byte for byte.
MemoryBlock select_memory(const MemoryProject& project, const std::string& query, size_t budget_tokens,
                          const TokenCounter& count, const SemanticMatcher* semantic = nullptr);

// The text of the entries as a block, without selecting (the preview of the app uses it with its own picks).
std::string render_memory_block(const std::vector<const MemoryEntry*>& entries);

}  // namespace tona::context
