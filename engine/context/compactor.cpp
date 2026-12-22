// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/compactor.h"

#include <algorithm>
#include <numeric>

#include "context/compact_guard.h"
#include "context/compact_head.h"
#include "context/last_resort.h"
#include "context/tool_mask.h"

namespace tona::context {

namespace {

double effort_reserve_fraction(std::string_view effort) {
    const std::string low = to_lower(trim(effort));
    if (low == "none" || low == "minimal" || low == "off") return 0.0;
    if (low == "low") return 0.0625;
    if (low == "medium") return 0.125;
    if (low == "xhigh" || low == "max") return 0.35;
    return 0.25;
}

bool frozen_head_shrunk(const Frozen& f, size_t eff_ctx, double summary_frac, const TokenCounter& count) {
    if (f.built_n_ctx > 0) return eff_ctx < f.built_n_ctx;
    const size_t summary_budget = static_cast<size_t>(summary_frac * static_cast<double>(eff_ctx));
    return summary_budget > 0 && !f.head.empty() && message_tokens(f.head.back(), count) > summary_budget;
}

bool can_advance_cut(size_t cut, size_t body, size_t msg_count, bool frozen, const Frozen& f, bool ctx_shrunk) {
    if (cut <= body || cut >= msg_count) return false;
    if (!frozen) return true;
    return cut > f.cut || (ctx_shrunk && cut == f.cut);
}

// Turns of growth a batch must leave between the prompt it sends and the trigger: with less, the next batch follows
// within one turn of this one and the prompt changes twice for the room of one.
constexpr size_t kBatchMinTurns = 3;

// Everything one compact() call works on.
struct Work {
    Compacted& r;
    const Snapshot& snap;
    const std::vector<Message>& msgs;
    const CompactParams& p;
    const TokenCounter& count;
    size_t overhead = 0;
    size_t eff = 0;
    size_t guard = 0;  // tokens of the stored ledger block, part of every prompt that is sent
};

bool has_frozen(const Snapshot& snap, const std::vector<Message>& msgs) {
    return snap.frozen.valid() && snap.frozen.cut <= msgs.size();
}

// Index in the client's list where the verbatim tail of the sent prompt begins.
size_t tail_origin(const Compacted& c, const Snapshot& snap, const std::vector<Message>& msgs) {
    if (c.fresh) return c.frozen.cut;
    return has_frozen(snap, msgs) ? snap.frozen.cut : body_start(msgs);
}

MaskView make_view(Compacted& c, const Snapshot& snap, const std::vector<Message>& msgs) {
    MaskView v;
    v.sent = &c.msgs;
    v.orig_from = tail_origin(c, snap, msgs);
    v.orig = &msgs;
    v.hashes = &snap.hashes;
    v.tokens = &snap.tokens;
    v.gap = c.recall_anchor > 0 ? 2 : 0;
    v.gap_at = c.recall_anchor;
    v.sent_from = c.msgs.size() - v.gap - (msgs.size() - v.orig_from);
    return v;
}

// Tokens one request adds: the observed growth, or before any was observed the largest message of the tail.
size_t growth_estimate(const Compacted& c, const Snapshot& snap, size_t from) {
    if (c.shape.growth > 0) return c.shape.growth;
    size_t biggest = 0;
    for (size_t i = from; i < snap.tokens.size(); i++) biggest = std::max(biggest, snap.tokens[i]);
    return biggest;
}

// Adds masks for the oldest outputs of the ranks up to `max_rank` until the sent prompt is at `target`.
void mask_to(Work& w, int max_rank, size_t target, size_t min_chars) {
    MaskLimits lim;
    lim.target = target;
    lim.max_rank = max_rank;
    lim.min_chars = min_chars;
    lim.keep_recent = w.p.mask_keep_recent_tools;
    lim.newest_first = w.p.mask_newest_first;
    const MaskView v = make_view(w.r, w.snap, w.msgs);
    const size_t added = mask_batch(v, w.r.shape, w.r.prompt_tokens, lim, w.count);
    if (added == 0) return;
    w.r.masked_tools += added;
    w.r.mask_batch = true;
    w.r.rewritten = true;
}

void reapply_masks(Compacted& c, const Snapshot& snap, const std::vector<Message>& msgs, bool enabled) {
    if (!enabled) return;
    const MaskView v = make_view(c, snap, msgs);
    if (apply_masks(v, c.shape, c.prompt_tokens) > 0) c.rewritten = true;
}

// Replaces the head by a new summary (a batch event) when that sends fewer tokens than the current prompt.
bool try_compaction(Work& w) {
    const Snapshot& snap = w.snap;
    if (snap.sections.size() < 2) return false;
    const bool frozen = has_frozen(snap, w.msgs);
    const size_t body = body_start(w.msgs);
    // A cut inside the turn in progress is allowed: the newest user message is kept verbatim after the summary
    // (build_frozen) and the tail keeps the last steps with their call and result pairs.
    const size_t cut = tail_start(snap, w.msgs, static_cast<size_t>(w.p.tail_frac * static_cast<double>(w.eff)),
                                  frozen ? snap.frozen.cut : body);
    const bool ctx_shrunk = frozen && frozen_head_shrunk(snap.frozen, w.eff, w.p.summary_frac, w.count);
    if (!can_advance_cut(cut, body, w.msgs.size(), frozen, snap.frozen, ctx_shrunk)) return false;
    Compacted c = w.r;
    if (!compact_fresh(c, snap, w.msgs, w.p, w.count, cut)) return false;
    c.recall_changed = !snap.recalled.keys.empty();
    c.recalled = Recalled{};
    c.recall_anchor = 0;
    c.shape.recall_at = 0;
    recall_for_fresh(c, snap, w.msgs, w.p, w.count);
    const size_t head_all =
        std::accumulate(snap.tokens.begin(), snap.tokens.begin() + static_cast<ptrdiff_t>(cut), size_t{0});
    const size_t all = std::accumulate(snap.tokens.begin(), snap.tokens.end(), size_t{0});
    c.prompt_tokens = w.overhead + all - head_all + head_cost(c.frozen, c.recalled, w.count) + w.guard;
    reapply_masks(c, snap, w.msgs, w.p.mask_tools);
    if (c.prompt_tokens >= w.r.prompt_tokens) return false;
    w.r = std::move(c);
    return true;
}

// The prompt still does not fit: mask every older output including those of the current turn, then clip, drop steps of
// the current turn, and clip the newest results (last_resort.h). Deterministic and without a model.
void last_resort(Work& w) {
    Compacted& r = w.r;
    if (w.p.mask_tools) {
        const size_t before = r.masked_tools;
        mask_to(w, kMaskPinned, w.eff, 0);
        r.ladder.masks = r.masked_tools - before;
    }
    if (r.prompt_tokens > w.eff) {
        LadderInput in;
        in.window = w.eff;
        in.protected_head = r.fresh                      ? r.frozen.head.size()
                            : has_frozen(w.snap, w.msgs) ? w.snap.frozen.head.size()
                                                         : body_start(w.msgs);
        const LadderStats st = run_last_resort(r.msgs, r.prompt_tokens, in, w.count);
        r.ladder.clips = st.clips;
        r.ladder.dropped = st.dropped;
        r.ladder.newest_clips = st.newest_clips;
    }
    if (r.ladder.any() > 0) {
        r.rewritten = true;
        r.shape.ladder.add(r.ladder);
    }
}

}  // namespace

size_t effective_ctx(const CompactParams& p) {
    if (p.n_ctx == 0 || p.reserved_output_tokens == 0) return p.n_ctx;
    const size_t reserve = std::min(p.reserved_output_tokens, p.n_ctx / 2);
    return p.n_ctx - reserve;
}

size_t reserved_output_budget(bool thinking, int think_budget, std::string_view effort, int max_tokens, size_t n_ctx) {
    if (n_ctx == 0) return 0;
    const size_t max_reserve = n_ctx / 2;
    const size_t base_headroom = n_ctx / 4;
    const size_t requested_max = max_tokens > 0 && max_tokens != kMaxTokensUnset ? static_cast<size_t>(max_tokens) : 0;
    const size_t excess_answer = requested_max > base_headroom ? requested_max - base_headroom : 0;
    if (!thinking) return std::min(excess_answer, max_reserve);

    size_t think_need = 0;
    if (think_budget >= 0) {
        think_need = static_cast<size_t>(think_budget);
    } else {
        think_need = static_cast<size_t>(effort_reserve_fraction(effort) * static_cast<double>(n_ctx));
    }
    if (requested_max > 0) think_need = std::min(think_need, requested_max);
    return std::min(think_need, max_reserve);
}

namespace {

size_t next_change(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs, const CompactParams& p) {
    if (!p.mask_tools) return 0;
    MaskLimits lim;
    lim.newest_first = p.mask_newest_first;
    lim.min_chars = p.mask_min_chars;
    lim.keep_recent = p.mask_keep_recent_tools;
    return first_change(make_view(r, snap, msgs), r.shape, lim);
}

// Share of the usable window above which one replacement is taken as the client's own limit: an automatic compaction
// comes late in the window, a /compact of the user at any size. The recorded Inkling sessions have two points: Claude
// Code compacted by itself at 65% of the usable window, and pi's user /compact came at 15%. The boundary is between
// them; 80% would not have trusted Claude Code.
constexpr double kNearWindowShare = 0.5;

// Thresholds of this request. Where the client compacts by itself is the size sent just before it replaced its
// history; it is learned once and then keeps the trigger below it.
Thresholds learn_thresholds(Compacted& r, const Snapshot& snap, const std::vector<Message>& msgs,
                            const CompactParams& p, size_t eff) {
    // An explicit limit (X-Tona-Compact) is the client's own word; otherwise it is learned: the largest size sent
    // before the client replaced its history. One replacement far below the window says little (the user may have asked
    // for it, and a large output may have made the client compact early), so it is used from the second one on, or at
    // once when it came near the window. Every batch of ours that passes without the client compacting raises it by one
    // request of growth.
    CompactParams limited = p;
    if (p.client_compact_tokens == 0) {
        if (snap.history_replaced && snap.shape.last_sent > 0) {
            r.shape.client_base = std::max(r.shape.client_base, snap.shape.last_sent);
            r.shape.client_events++;
            r.shape.client_limit = r.shape.client_base;
        }
        r.shape.client_trusted =
            r.shape.client_limit > 0 && (r.shape.client_events >= 2 || static_cast<double>(r.shape.client_base) >=
                                                                           kNearWindowShare * static_cast<double>(eff));
        if (r.shape.client_trusted) limited.client_compact_tokens = r.shape.client_limit;
    }
    return derive_thresholds(eff, growth_estimate(r, snap, tail_origin(r, snap, msgs)), limited);
}

// A change of the recalled set moves text behind the head, so the next request would recompute almost everything for
// it. It is taken when a batch is due anyway (or the client replaced its history): one change instead of two.
void adopt_recall_at_batch(Work& w, size_t before_head) {
    Compacted& r = w.r;
    if (!r.recall_pending) return;
    const size_t due = w.p.mask_tools ? r.thresholds.mask_trigger : r.thresholds.trigger;
    if (!(w.snap.history_replaced || r.prompt_tokens > due)) return;
    r.prompt_tokens = before_head;
    apply_head(r, w.snap, w.msgs, w.p, w.count, true);
    r.prompt_tokens += w.guard;
    reapply_masks(r, w.snap, w.msgs, w.p.mask_tools);
}

// A batch that only the client's own limit asks for must pay for itself: what it frees, in turns of growth, against
// what it makes the engine compute again (everything behind the first masked output). The alternative is that the
// client compacts by itself at its limit L: it then sends a new head of about h tokens and grows back to L, which costs
// about g * L / (L - h) per turn. The batch costs (t - h) / n per turn for n turns of room (n = freed / g). Without the
// window pressing (the prompt is below `hard`), a batch that costs more than that is not started.
bool batch_pays(Work& w) {
    const Thresholds& th = w.r.thresholds;
    Compacted trial = w.r;
    Work wt{trial, w.snap, w.msgs, w.p, w.count, w.overhead, w.eff, w.guard};
    mask_to(wt, kMaskCurrent, th.target, w.p.mask_min_chars);
    if (trial.prompt_tokens >= w.r.prompt_tokens) return false;
    const double freed = static_cast<double>(w.r.prompt_tokens - trial.prompt_tokens);
    size_t d = 0;
    while (d < w.r.msgs.size() && d < trial.msgs.size() && w.r.msgs[d].content == trial.msgs[d].content) d++;
    double head = static_cast<double>(w.overhead);
    for (size_t i = 0; i < d; i++) head += static_cast<double>(message_tokens(w.r.msgs[i], w.count));
    const double g = std::max(1.0, static_cast<double>(std::max(w.r.shape.mean_growth, size_t{1})));
    const double limit = static_cast<double>(th.client);
    const double turns = freed / g;
    const double batch_cost = (static_cast<double>(trial.prompt_tokens) - head) / std::max(turns, 1e-9);
    const double client_cost = limit > head ? g * limit / (limit - head) : g;
    if (batch_cost > client_cost) return false;
    w.r = std::move(trial);
    return true;
}

// Only the client's own limit asks for a batch (the window does not press): it starts when it pays.
bool client_batch_declined(Work& w, bool batch_due) {
    const Thresholds& th = w.r.thresholds;
    const bool client_only = th.client > 0 && th.trigger < th.hard && w.r.prompt_tokens <= th.hard;
    return w.p.pay_check && client_only && batch_due && !batch_pays(w);
}

// A batch that leaves less than kBatchMinTurns of room is followed by another one within a turn: the prompt is changed
// once now, by the deeper step, and not twice.
bool compaction_wanted(const Compacted& r) {
    const Thresholds& th = r.thresholds;
    const bool shallow = r.mask_batch && r.prompt_tokens + kBatchMinTurns * th.growth > th.trigger;
    return r.prompt_tokens > th.trigger || shallow;
}

// Mask batch and compaction of one request, at the thresholds of `w.r`.
void run_batches(Work& w) {
    Compacted& r = w.r;
    const CompactParams& p = w.p;
    const Thresholds& th = r.thresholds;
    const bool batch_due = p.mask_tools && r.prompt_tokens > th.mask_trigger;
    if (client_batch_declined(w, batch_due)) return;
    if (batch_due && !r.mask_batch) mask_to(w, kMaskCurrent, th.target, p.mask_min_chars);
    const bool summarized = compaction_wanted(r) && try_compaction(w);
    if (summarized && p.mask_tools && r.prompt_tokens > th.mask_trigger) {
        mask_to(w, kMaskCurrent, th.target, p.mask_min_chars);
    }
    // The newest outputs, then the errors of the current loop, go only when the window would not hold the prompt.
    if (p.mask_tools && r.prompt_tokens > th.trigger) mask_to(w, kMaskKept, th.target, p.mask_min_chars);
}

// Every batch of ours that passes without the client compacting raises the learned limit by one request of growth.
void probe_client_limit(Compacted& r, const Snapshot& snap) {
    if (!r.shape.client_trusted || snap.history_replaced) return;
    if (r.mask_batch || r.fresh) {
        r.shape.client_limit = std::min(r.shape.client_limit + r.thresholds.growth, r.thresholds.hard);
    }
}

}  // namespace

Compacted compact(const Snapshot& snap, const std::vector<Message>& msgs, size_t overhead_tokens,
                  const CompactParams& p, const TokenCounter& count) {
    Compacted r;
    r.msgs = msgs;
    r.shape = snap.shape;
    const size_t raw = std::accumulate(snap.tokens.begin(), snap.tokens.end(), size_t{0});
    r.shape.observe(raw);
    r.prompt_tokens = overhead_tokens + raw;
    apply_head(r, snap, msgs, p, count, false);
    Work w{r, snap, msgs, p, count, overhead_tokens, effective_ctx(p)};
    if (w.eff == 0) return r;
    w.guard = guard_reserved_tokens(r);
    r.prompt_tokens += w.guard;
    r.thresholds = learn_thresholds(r, snap, msgs, p, w.eff);
    reapply_masks(r, snap, msgs, p.mask_tools);
    if (!p.hold) adopt_recall_at_batch(w, overhead_tokens + raw);
    if (p.mask_tools) note_rereads(make_view(r, snap, msgs), r.shape);
    if (!p.hold) run_batches(w);
    apply_guard(r, snap, msgs, p, count, w.guard);
    if (r.prompt_tokens > w.eff) last_resort(w);
    prune_masks(r.shape, snap.hashes);
    // A request that fits as the client sent it is never made too large by a recalled block.
    if (!r.fresh && r.prompt_tokens > w.eff && overhead_tokens + raw <= w.eff) {
        r.msgs = msgs;
        r.rewritten = false;
        r.recall_anchor = 0;
        r.prompt_tokens = overhead_tokens + raw;
    }
    r.checkpoint_msg = next_change(r, snap, msgs, p);
    probe_client_limit(r, snap);
    r.shape.last_sent = r.prompt_tokens;
    return r;
}

}  // namespace tona::context
