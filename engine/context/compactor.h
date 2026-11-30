// Compaction: when the prompt nears the context limit, the old part of the history is replaced by one context
// message (evergreen list and the best-ranked section summaries); the system messages and the last turns stay as
// they are. The replacement is frozen in the session and applied to every later request unchanged.
#pragma once

#include "context/rank.h"
#include "context/session.h"

namespace tona::context {

struct CompactParams {
    size_t n_ctx = 0;
    double trigger = 0.75;       // compact when the prompt exceeds this share of n_ctx
    double summary_frac = 0.20;  // budget of the context message (evergreen and summaries)
    double tail_frac = 0.25;     // budget of the last turns kept verbatim
    size_t evergreen_chars = 4000;
    size_t review_tokens = 600;  // cap of the overview that the review wrote at compaction (0: none)
    double digest_frac =
        0.25;             // share of the summary budget for the structured overview of the whole session (0: none)
    bool ranking = true;  // false: the newest sections first (ablation)
    std::string dump_features;  // file that gets one line per candidate at every compaction (weight fitting)
    // Recall of compacted-away sections when the conversation returns to their topic
    bool recall = true;
    double recall_frac = 0.10;   // budget of the recalled block
    double recall_cover = 0.5;   // share of the request's idf mass a section must contain
    size_t recall_sections = 3;  // at most this many sections per request
    RankWeights weights;
};

struct Compacted {
    std::vector<Message> msgs;  // the rewritten history (equal to the input if nothing applies)
    Frozen frozen;              // set when a new compaction ran: the caller stores it in the session
    bool rewritten = false;     // the frozen head of the session or a new one was applied
    bool fresh = false;         // a new compaction ran for this request
    size_t sections_old = 0, sections_kept = 0, digests = 0;
    Recalled recalled;  // the block now between head and tail; the caller stores it when recall_changed
    bool recall_changed = false;
    size_t prompt_tokens = 0;  // estimate after the rewrite
};

// overhead_tokens: what the prompt holds besides the messages (tool descriptions, template). The snapshot is the
// session state observed for exactly these msgs.
Compacted compact(const Snapshot& snap, const std::vector<Message>& msgs, size_t overhead_tokens,
                  const CompactParams& p, const TokenCounter& count);

}  // namespace tona::context
