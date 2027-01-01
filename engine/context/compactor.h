// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Lookback v2 compactor (#74): prefix-cache-stable frozen head (active ledger + scrubbed ranked section summaries),
// append-only recalled block for returning topics, and recency-protected verbatim tail with unsplit tool pairs.
#pragma once

#include <limits>
#include <string>

#include "context/ledger/ledger_guard.h"
#include "context/rank.h"
#include "context/session/session.h"
#include "context/shape.h"

namespace tona::context {

struct CompactParams {
    size_t n_ctx = 0;
    size_t reserved_output_tokens = 0;  // thinking + answer headroom subtracted from n_ctx (clamped <= 0.5 * n_ctx)
    // Explicit upper bound of the compaction trigger as a share of effective_ctx (TONA_LOOKBACK_AT); 0: derived.
    // The derived trigger is effective_ctx minus one step of observed growth (derive_thresholds). An explicit value
    // wins over the two limits below but never exceeds the derived one.
    double trigger = 0.0;
    // Tokens a model is reliable up to, from the model data (0: no limit). The trigger stays below it.
    size_t reliable_fill_tokens = 0;
    // Tokens at which the client compacts by itself, as it counts them (0: no limit, for clients with their own
    // compaction switched off). The trigger stays one step of growth below it.
    size_t client_compact_tokens = 0;
    // Share of the usable window above which the first client replacement counts as its own limit, an automatic
    // compaction comes late in the window, a /compact of the user at any size. Recorded Inkling sessions: Claude Code
    // compacted by itself at 65% of the usable window, pi's user /compact came at 15%; 80% would not trust Claude Code.
    double client_near_share = 0.5;
    // User turns of growth a compaction leaves between its prompt and the trigger (0: keep the full tail budget)
    double room_turns = 5.0;
    double summary_frac = 0.20;  // budget share for active ledger + ranked section summaries
    double tail_frac = 0.25;     // budget share for verbatim protected tail
    bool ranking = true;         // false: newest sections first (ablation)
    bool recall = true;
    double recall_frac = 0.10;
    // 0.50: general and no-match requests fire in at most 2% of the trials in every language on the first-run half, and
    // German same-word recall stays at 62% (0.59 gives 21%); research/measurements/2026-12-22-recall-arms.md
    double recall_cover = 0.50;
    size_t recall_sections = 3;
    // How the words of a request and of the archived sections are formed, and how the share found is counted (#1637,
    // research/92-recall-search.md). None of it depends on a language. TONA_LOOKBACK_RECALL_WORDS=plain gives the
    // plain ASCII words of earlier versions; a list switches single options on from there.
    TermOptions recall_words = kRecallTerms;
    bool recall_cover_known = false;
    bool recall_shared_start = true;     // words that start alike match (retry, retries; Rechnung, Rechnungen)
    bool recall_request_weight = false;  // words that most earlier requests of the session contain count less
    bool recall_contained = false;       // a word inside another matches (merged, gemerged)
    // Search-only words of a section (written with its summary) count only when the words of the sections find no hit
    // (variant F; research/measurements/2026-12-24-recall-words-not-in-section.md)
    bool recall_search_fallback = true;
    double recall_unknown_weight = 0.4;  // share of its mass that a query word counts when no section holds it
    bool mask_tools = true;              // Stage-1 observation masking of oversized old tool outputs (0 LLM calls)
    double mask_trigger =
        0.0;  // explicit upper bound of the mask batch trigger as a share of effective_ctx; 0: the trigger
    // Cost of one withheld token relative to one recomputed token (derive_thresholds). Below 1 favors fewer, larger
    // batches: replaying two captured agent sessions (research/78-compaction.md, #1637) gave the fewest recomputed
    // tokens at 0.5, and 0.25 gained less than 3% more.
    double batch_weight = 0.5;
    // Newest tool outputs, besides the outputs of the last call, that are masked only when nothing older was enough.
    // Each kept output is recomputed after every batch, so a long window raises the cost of a batch.
    size_t mask_keep_recent_tools = 2;
    size_t mask_min_chars = 1500;
    bool hold = false;              // a client compaction request follows: no new batch, summary or recall change
    bool pay_check = true;          // a batch that only the client's limit asks for must pay for itself
    bool mask_newest_first = true;  // a batch masks the newest eligible outputs first: less of the prompt is recomputed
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
    // Index in the sent list of the first message the next mask batch would change (0: none): the engine keeps a
    // checkpoint of the prompt cache just before it, so that batch re-prefills only from there
    size_t checkpoint_msg = 0;
    size_t masked_tools = 0;
    Recalled recalled;
    bool recall_changed = false;
    bool recall_pending =
        false;  // a recall change is waiting for the next batch: it would change the prompt before one is due
    size_t raw_prompt_tokens = 0;  // the prompt as the client sent it (overhead plus all messages), before any change
    size_t prompt_tokens = 0;      // the prompt that is sent: overhead, frozen head, recall, masks, verbatim tail
    ShapeState shape;              // session state to store after the call (ContextHook: SessionStore::set_shape)
    size_t recall_anchor = 0;      // client index the recalled block sits before (0: right after the frozen head)
    LadderStats ladder;            // steps of the last resort taken for this request
    bool mask_batch = false;       // new masks were added: the sent prompt changed inside the tail (documented event)
    Thresholds thresholds;
    GuardResult guard;         // what the ledger guard found at this request (empty when the stored block was kept)
    bool guard_event = false;  // the block was computed anew at this request (a batch event)
    // The prompt changed behind the head with no batch, compaction or client resume at this request (a recall change or
    // a guard block): the engine rule is that this never happens; /status counts it and it must stay 0.
    bool stray_change = false;
};

// The log line of an event that changes the prompt behind the head (empty when the request had none): its kind and the
// tokens before and after, so that a reader of the log sees what happened (/status only counts).
std::string batch_log_line(const Compacted& c, bool client_event);

Compacted compact(const Snapshot& snap, const std::vector<Message>& msgs, size_t overhead_tokens,
                  const CompactParams& p, const TokenCounter& count);

}  // namespace tona::context
