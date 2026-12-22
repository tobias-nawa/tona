// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Lookback v2 compactor (#74): prefix-cache-stable frozen head (active ledger + scrubbed ranked section summaries),
// append-only recalled block for returning topics, and recency-protected verbatim tail with unsplit tool pairs.
#pragma once

#include <limits>

#include "context/rank.h"
#include "context/session.h"
#include "context/shape.h"

namespace tona::context {

struct CompactParams {
    size_t n_ctx = 0;
    size_t reserved_output_tokens = 0;  // thinking + answer headroom subtracted from n_ctx (clamped <= 0.5 * n_ctx)
    // Upper bound of the compaction trigger as a share of effective_ctx; the trigger is lower when the observed growth
    // needs more room (derive_thresholds). Claude Code compacts itself at 69K to 74K reported tokens in a window of
    // 92,901 (0.74 of the window, captured session); 0.74 of effective_ctx is 0.67 of that window, which leaves the
    // answer and one step of growth below it. Replays of two captured sessions lost under 1% of prefix reuse against
    // 0.90.
    double trigger = 0.74;
    double summary_frac = 0.20;  // budget share for active ledger + ranked section summaries
    double tail_frac = 0.25;     // budget share for verbatim protected tail
    bool ranking = true;         // false: newest sections first (ablation)
    bool recall = true;
    double recall_frac = 0.10;
    double recall_cover = 0.50;
    size_t recall_sections = 3;
    bool mask_tools = true;     // Stage-1 observation masking of oversized old tool outputs (0 LLM calls)
    double mask_trigger = 1.0;  // upper bound of the mask batch trigger as a share of effective_ctx (<= trigger)
    // Cost of one withheld token relative to one recomputed token (derive_thresholds). Below 1 favors fewer, larger
    // batches: replaying two captured agent sessions (research/78-compaction.md, #1637) gave the fewest recomputed
    // tokens at 0.5, and 0.25 gained less than 3% more.
    double batch_weight = 0.5;
    // Newest tool outputs, besides the outputs of the last call, that are masked only when nothing older was enough.
    // Each kept output is recomputed after every batch, so a long window raises the cost of a batch.
    size_t mask_keep_recent_tools = 2;
    size_t mask_min_chars = 1500;
    RankWeights weights;
};

// Effective prompt context window after reserving output/thinking headroom (clamped so eff_ctx >= n_ctx / 2).
// Identical to p.n_ctx when reserved_output_tokens == 0.
size_t effective_ctx(const CompactParams& p);

// Continuous Rule 9 formula for output/thinking headroom from active request parameters (clamped <= 0.5 * n_ctx).
// max_tokens value that means "no limit given" (the OpenAI route fills it in); it reserves nothing, because the
// server caps the answer to the free space anyway
inline constexpr int kMaxTokensUnset = std::numeric_limits<int>::max();
size_t reserved_output_budget(bool thinking, int think_budget, std::string_view effort, int max_tokens, size_t n_ctx);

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
    size_t prompt_tokens = 0;  // the prompt that is sent: overhead, frozen head, recall, masks, verbatim tail
    ShapeState shape;          // session state to store after the call (ContextHook: SessionStore::set_shape)
    size_t recall_anchor = 0;  // client index the recalled block sits before (0: right after the frozen head)
    LadderStats ladder;        // steps of the last resort taken for this request
    bool mask_batch = false;   // new masks were added: the sent prompt changed inside the tail (documented event)
    Thresholds thresholds;
};

Compacted compact(const Snapshot& snap, const std::vector<Message>& msgs, size_t overhead_tokens,
                  const CompactParams& p, const TokenCounter& count);

}  // namespace tona::context
