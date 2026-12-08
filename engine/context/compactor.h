// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Lookback v2 compactor (#74): prefix-cache-stable frozen head (active ledger + scrubbed ranked section summaries),
// append-only recalled block for returning topics, and recency-protected verbatim tail with unsplit tool pairs.
#pragma once

#include "context/rank.h"
#include "context/session.h"

namespace tona::context {

struct CompactParams {
    size_t n_ctx = 0;
    double trigger = 0.75;       // compact when prompt exceeds this share of n_ctx
    double summary_frac = 0.20;  // budget share for active ledger + ranked section summaries
    double tail_frac = 0.25;     // budget share for verbatim protected tail
    bool ranking = true;         // false: newest sections first (ablation)
    bool recall = true;
    double recall_frac = 0.10;
    double recall_cover = 0.50;
    size_t recall_sections = 3;
    bool mask_tools = true;  // Stage-1 observation masking of oversized old tool outputs (0 LLM calls)
    double mask_trigger = 0.55;
    size_t mask_keep_recent_tools = 6;
    size_t mask_min_chars = 1500;
    RankWeights weights;
};

struct Compacted {
    std::vector<Message> msgs;
    Frozen frozen;
    bool rewritten = false;
    bool fresh = false;
    size_t sections_old = 0;
    size_t sections_kept = 0;
    size_t digests = 0;
    size_t masked_tools = 0;
    Recalled recalled;
    bool recall_changed = false;
    size_t prompt_tokens = 0;
};

Compacted compact(const Snapshot& snap, const std::vector<Message>& msgs, size_t overhead_tokens,
                  const CompactParams& p, const TokenCounter& count);

}  // namespace tona::context
