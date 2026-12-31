// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/compact_guard.h"

#include <algorithm>

#include "context/client_compact.h"
#include "context/compact_notes.h"
#include "context/section.h"

namespace tona::context {

namespace {

constexpr size_t kJoinTokens = 2;     // "\n\n" in front of the block
constexpr size_t kMessageTokens = 6;  // role and framing of a message of its own

// The message of the sent list that holds the block: Lookback's own head or the summary the agent wrote.
size_t head_message(const Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs) {
    const size_t body = body_start(r.msgs);
    if (r.rewritten || !snap.client_resume) return body;
    const ClientCompaction cc = detect_client_compaction(msgs);
    return cc.kind == CompactionKind::Resume ? cc.index + cc.span - 1 : body;
}

bool applies(const Compacted& r, const Snapshot& snap) {
    return r.rewritten || snap.history_replaced || snap.client_resume;
}

}  // namespace

size_t guard_reserved_tokens(const Compacted& r) { return r.shape.guard_tokens + notes_reserved_tokens(r.shape); }

void apply_guard(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p,
                 const TokenCounter& count, size_t reserved) {
    ShapeState& st = r.shape;
    r.prompt_tokens -= std::min(r.prompt_tokens, reserved);
    const size_t body = body_start(r.msgs);
    if (!applies(r, snap) || body >= r.msgs.size()) return;
    const size_t at = std::clamp(head_message(r, snap, msgs), body, r.msgs.size() - 1);
    const uint64_t key = hash64(r.msgs[at].content) | 1;
    const bool event = st.guard_key != key || r.fresh || r.mask_batch;
    if (event) {
        // The block takes at most half of what the head left of the ledger pool: the notes of later questions need
        // the other half, and a ledger that is smaller than its half leaves all the rest to them
        const size_t budget = guard_budget_tokens(effective_ctx(p), r.frozen.valid() ? r.frozen.ledger_tokens : 0) / 2;
        r.guard =
            guard_missing(guard_ledger(snap, msgs), prompt_match_text(r.msgs), budget, count, current_request(msgs));
        st.guard_text = r.guard.block;
        st.guard_key = key;
        r.guard_event = true;
    }
    const bool own = r.msgs[at].role != "user" && r.msgs[at].role != "assistant";
    st.guard_tokens = st.guard_text.empty() ? 0 : count(st.guard_text) + (own ? kMessageTokens : kJoinTokens);
    if (st.guard_text.empty()) return;
    if (own) {
        r.msgs.insert(r.msgs.begin() + static_cast<ptrdiff_t>(at) + 1, Message{"user", st.guard_text, "", {}});
    } else {
        r.msgs[at].content += "\n\n" + st.guard_text;
    }
    r.prompt_tokens += st.guard_tokens;
    r.rewritten = true;
}

}  // namespace tona::context
