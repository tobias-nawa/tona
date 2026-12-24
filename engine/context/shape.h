// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prompt shape for Lookback (#1637): which tool outputs are masked is session state, applied identically on every
// request, so consecutive prompts stay exact prefix extensions between two batches. A batch (new masks or a new
// compaction) starts only when the prompt that is really sent passes a threshold derived from the context and the
// observed growth, and frees enough room for several turns.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tona::context {

struct CompactParams;

// Steps of the last resort (last_resort.h) that were needed so the prompt fits the window.
struct LadderStats {
    size_t masks = 0;         // older tool outputs masked, including the current turn
    size_t clips = 0;         // large tool outputs cut to head and tail
    size_t dropped = 0;       // finished steps of the current turn reduced to a digest
    size_t newest_clips = 0;  // newest tool results cut because they alone did not fit
    size_t any() const { return masks + clips + dropped + newest_clips; }
    void add(const LadderStats& o) {
        masks += o.masks;
        clips += o.clips;
        dropped += o.dropped;
        newest_clips += o.newest_clips;
    }
};

// Counters for ContextHook::status (field names: masked_items, rereads, mask_batches, ladder_masks, ladder_clips,
// ladder_dropped, ladder_newest_clips).
struct ShapeStats {
    size_t masked_items = 0;  // tool outputs masked so far, summed over batches
    size_t rereads = 0;       // reads of a path after its earlier read was masked (a miss; the new copy is pinned)
    size_t mask_batches = 0;  // batches that added masks
    LadderStats ladder;
};

// ShapeState::recall_at values below a message hash: 0 not decided, 1 the recalled block sits right after the head.
inline constexpr uint64_t kRecallAfterHead = 1;

// Ledger items for one user message (compact_notes.h): the text sits in front of exactly that message on every later
// request, until the next batch event. An empty text records that the message was looked at and needed no note.
struct LedgerNote {
    uint64_t at = 0;  // hash of the user message the note sits before
    std::string text;
    size_t tokens = 0;                  // what the note adds to the prompt (text, acknowledgement, framing)
    std::vector<std::string> ids;       // ledger items the note shows
    std::vector<std::string> replaced;  // items whose earlier appearance the note retires
};

struct ShapeState {
    // Message hash -> token count of the placeholder that replaces the message (frozen once chosen).
    std::unordered_map<uint64_t, size_t> masked;
    size_t last_raw = 0;     // unmasked history tokens at the previous request
    size_t growth = 0;       // peak of the per-request growth with decay, tokens (what the model and its tools add)
    size_t last_model = 0;   // history tokens at the previous request without the user's own messages
    size_t mean_growth = 0;  // running mean of the per-request growth, tokens (the cost of a turn)
    uint64_t recall_at = 0;  // hash of the message the recalled block sits before
    size_t batches = 0;      // mask batches so far
    size_t masked_total = 0;
    size_t rereads = 0;
    // Path -> history length when a read of it was masked. A later read of the same path is a re-read: the agent needed
    // the content back. Its message hash goes to `pinned`, and pinned outputs are masked last, for the whole session
    // (fault-driven pinning as in Pichay, arXiv 2603.09023).
    std::unordered_map<std::string, size_t> masked_at;
    std::unordered_set<uint64_t> pinned;

    // Block of ledger items the visible history lost (ledger_guard.h). It is part of the head and stays the same until
    // the next batch event, so the head, and with it every token behind it, does not change between batches.
    std::string guard_text;
    size_t guard_tokens = 0;        // tokens the block adds to the prompt (0: no block)
    std::vector<LedgerNote> notes;  // dropped at every batch event
    uint64_t guard_key = 0;  // hash of the head message the block sits in, before the block (0: not computed yet)

    // The prompt size sent with the last request, and where the client compacts by itself: the size that was sent just
    // before the history was replaced by the client's summary. Lookback keeps its trigger below it from then on, so the
    // client never reaches its own threshold (0: the client did not compact in this session yet).
    size_t last_sent = 0;
    size_t client_limit = 0;
    size_t client_base = 0;       // the largest prompt the client sent before it replaced its history
    bool client_trusted = false;  // the learned limit is used for the trigger
    size_t client_events = 0;     // times the client replaced its history; the limit is used from the second on

    LadderStats ladder;  // cumulative
    ShapeStats stats() const { return {masked_total, rereads, batches, ladder}; }
    // Records the unmasked history size of the current request and updates the growth estimate.
    // `user_tokens` of them are the user's own messages: a pasted text arrives once and says nothing about what the
    // next request adds, so it does not enter the growth estimate (the answers and tool outputs that repeat do).
    void observe(size_t raw_tokens, size_t user_tokens = 0);
};

struct Thresholds {
    size_t trigger = 0;       // compaction starts above this sent size
    size_t mask_trigger = 0;  // a mask batch starts above this sent size
    size_t target = 0;        // a mask batch frees down to this size
    size_t turns = 0;         // turns of room between two batches at the observed growth
    size_t hard = 0;          // the sent prompt must stay below this: the window less one request
    size_t growth = 0;        // tokens one request adds, as used for the thresholds
    size_t client = 0;        // where the client compacts by itself (0: unknown); the trigger sits one request below
};

// Derives the thresholds for a window of `eff` tokens and a per-request growth of `growth` tokens.
//   g       = clamp(growth, 1, eff / 4)
//   trigger = eff - g                                      the sent prompt stays one request below the window
//             lowered by p.reliable_fill_tokens (model data) and by p.client_compact_tokens - g (a client that
//             compacts by itself), both only when set; an explicit p.trigger * eff replaces these two limits
//             floor (summary_frac + tail_frac) * eff, because a compaction cannot go below the head and the tail
//   n       = sqrt(2 * m / (w * g)), m = mask_trigger      turns between batches, w = p.batch_weight
//   target  = max(m - n * g, p.tail_frac * m)
// n minimizes the tokens that are wasted per turn: a batch recomputes about m tokens and serves n turns (m / n per
// turn), while masked tokens that the model could still use average n * g / 2 over the cycle. Setting the derivative
// of m / n + w * n * g / 2 to zero gives n = sqrt(2 m / (w g)). The same trade-off, tuned from measured step growth, is
// made by OpenCode (reserve from p99 step growth) and TokenPilot (arXiv 2606.17016: batch rewrites keep the prefix
// stable between batches).
Thresholds derive_thresholds(size_t eff, size_t growth, const CompactParams& p);

}  // namespace tona::context
