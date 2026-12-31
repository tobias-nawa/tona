// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Model-free check after every rewrite (#1637): each active rule, decision, key fact, open task and goal of the ledger
// must be findable in the prompt that is sent, else it is added within a token budget. Nothing already in the prompt
// is added twice. Pure text matching, no model call.
#pragma once

#include <string>
#include <vector>

#include "context/ledger/ledger.h"
#include "context/session/session.h"
#include "context/text.h"

namespace tona::context {

struct GuardResult {
    std::string block;   // text to add (empty when nothing is missing)
    size_t checked = 0;  // ledger items that must be visible
    size_t missing = 0;  // of those, not findable in the prompt
    size_t added = 0;    // missing items that fit the budget
};

// One budget for all ledger text of a prompt, the head ledger and the guard block together: a share of the effective
// window (3/20 = the 0.20 summary share times 0.55 for the head ledger, plus 1/25 for what the head leaves out).
// There is no floor and no ceiling: the ledger itself is as large as its active items need, and this is its bound.
size_t ledger_budget_tokens(size_t effective_ctx);

// Budget of the guard block: what the head ledger (`head_ledger_tokens`, 0 without one) leaves of the ledger budget.
size_t guard_budget_tokens(size_t effective_ctx, size_t head_ledger_tokens = 0);

// Lowercased copy with whitespace runs collapsed, for verbatim matching across line breaks and indentation
std::string normalize_for_match(std::string_view text);

// Normalized text of every message (content, reasoning excluded, tool call arguments included)
std::string prompt_match_text(const std::vector<Message>& msgs);

// True when the item's verbatim text occurs in `norm_prompt`. Rules, decisions, goals and open tasks need their exact
// words: a paraphrase that is present can still fail. Only derived facts (file: KEY = value) fall back to their
// anchors.
bool item_in_prompt(const LedgerItem& item, const std::string& norm_prompt);

// The ledger the guard checks: the session ledger plus the rules and decisions of sections not extracted yet (the
// open tail), so a rule from the current turn is guarded too.
Ledger guard_ledger(const Snapshot& snap, const std::vector<Message>& msgs);

// One line of the guard block or of a note for an item, as the prompt shows it
std::string ledger_guard_line(const LedgerItem& item);

// The ids of the ledger items that a rendered ledger, guard block or note shows, in order
std::vector<std::string> shown_ids(std::string_view text);

// The items ordered for a request: pinned items first, then the items whose words fit `request` best (the language-free
// word matching of recall: words of any script, identifier parts, words that start alike), then the rest in the order
// given. With `rules_first` the rules of the session come right after the pinned ones.
std::vector<const LedgerItem*> order_by_fit(std::vector<const LedgerItem*> items, std::string_view request,
                                            bool rules_first = false);

// The items whose words fit `request` (cover of the recall word matching of at least `min_cover`, at least
// `min_terms` words), best fit first. Nothing fits an empty request.
std::vector<const LedgerItem*> fitting_items(const std::vector<const LedgerItem*>& items, std::string_view request,
                                             double min_cover, size_t min_terms);

// Finds the missing items and renders them. Pinned items first, then the items that fit `request` (the newest user
// message; empty: none does), then rules, decisions, open tasks, goals and facts; an item that does not fit the budget
// is skipped, a smaller one after it may still fit.
GuardResult guard_missing(const Ledger& ledger, const std::string& norm_prompt, size_t budget_tokens,
                          const TokenCounter& count, std::string_view request = {});

// Places the block at the END OF THE HEAD: appended to message `head_last`, the last message of the summary that the
// agent wrote (client compaction) or of Lookback's own compacted head. That is as late in the prompt as a position can
// be while it stays the same on every later request: the head only changes at the next compaction, the messages after
// it only grow at the end, so the prefix cache keeps hitting. A block near the end of the prompt would move with every
// request and re-prefill everything behind it. The same ledger and prompt always give the same text.
GuardResult guard_head(const Ledger& ledger, std::vector<Message>& msgs, size_t head_last, size_t budget_tokens,
                       const TokenCounter& count);

// Same check for a compaction request: the block goes in front of the instruction message (`index`), which stays the
// last thing the model reads, so the answer keeps the format the agent asked for.
// `stored` is the block the head already holds (compact_guard.h); it does not count as visible, so the summarizer gets
// the items in front of its instruction as well.
GuardResult guard_instruction(const Ledger& ledger, std::vector<Message>& msgs, size_t index, size_t budget_tokens,
                              const TokenCounter& count, std::string_view stored = {});

}  // namespace tona::context
