// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Observation masking in batches (#1637): chooses which old tool outputs become a one-line placeholder and applies the
// choice from the session state. Order: file contents made stale by a later edit, write, or full read of the same path
// first, then other outputs oldest first, then the current version of each file, then the newest outputs.
#pragma once

#include <string>
#include <vector>

#include "context/shape.h"
#include "context/text.h"

namespace tona::context {

// Where the verbatim tail sits in the sent list and in the client's list. sent[sent_from + k] is orig[orig_from + k].
struct MaskView {
    std::vector<Message>* sent = nullptr;
    size_t sent_from = 0;
    size_t orig_from = 0;
    const std::vector<Message>* orig = nullptr;
    const std::vector<uint64_t>* hashes = nullptr;
    const std::vector<size_t>* tokens = nullptr;
    size_t gap_at = 0;  // client index from which the sent list holds `gap` extra messages (the recalled block)
    size_t gap = 0;

    size_t sent_pos(size_t orig_idx) const {
        return sent_from + (orig_idx - orig_from) + (gap > 0 && orig_idx >= gap_at ? gap : 0);
    }
};

// Masking ranks, lower goes first. Rank kMaskKept is the newest outputs; kMaskError the error outputs of the current
// agent loop. The outputs of the last call are never masked.
enum MaskRank : int {
    kMaskStale = 0,
    kMaskOther = 1,
    kMaskCurrent = 2,
    kMaskKept = 3,
    kMaskError = 4,
    kMaskPinned = 5
};

// The call a tool message answers, found in the same user turn, or nullptr.
const ToolCall* find_call(const std::vector<Message>& msgs, size_t tool_idx);

// "To get it back, call <tool> again with <path or arguments>." for a call, "" without one.
std::string restore_hint(const ToolCall* c);

// Label such as "Read(path)" of the call that a tool message answers.
std::string tool_label_for(const std::vector<Message>& msgs, size_t tool_idx);

// Replaces the tool messages whose hash is in `st.masked` and lowers `sent_tokens` accordingly.
size_t apply_masks(const MaskView& v, const ShapeState& st, size_t& sent_tokens);

struct MaskLimits {
    size_t target = 0;  // stop when the sent prompt is at or below this
    int max_rank = kMaskCurrent;
    size_t min_chars = 0;       // outputs up to this size stay
    size_t keep_recent = 0;     // the newest outputs, masked only at rank kMaskKept and above
    bool newest_first = false;  // inside a rank the newest outputs go first: the batch changes the prompt late
};

// Adds masks in plan order, up to limits.max_rank, until sent_tokens <= limits.target. Returns the new masks.
size_t mask_batch(const MaskView& v, ShapeState& st, size_t& sent_tokens, const MaskLimits& lim,
                  const TokenCounter& count);

// Index in the sent list of the first message the next batch can mask (0: none): the oldest output that is not
// masked yet and of a rank the batch reaches (up to kMaskCurrent).
size_t first_change(const MaskView& v, const ShapeState& st, const MaskLimits& lim);

// Marks reads that repeat a path whose earlier read was masked (a miss) as pinned and counts them.
void note_rereads(const MaskView& v, ShapeState& st);

// Drops mask entries whose message is no longer in the session.
void prune_masks(ShapeState& st, const std::vector<uint64_t>& hashes);

}  // namespace tona::context
