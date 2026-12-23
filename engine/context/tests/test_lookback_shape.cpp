// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prompt shape of Lookback (#1637): batches keep the sent prompt an exact prefix extension between two events, the
// window is used, masking order puts stale file contents first, and summaries are built from the raw history.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "context/tool_digest.h"
#include "context/tool_mask.h"
#include "shape_grid.h"
#include "shape_session.h"

namespace {

using namespace tona::context;
using namespace tona::context::shape_test;

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr)

void report(const char* label, const Shape& sh, const Result& r) {
    std::printf(
        "%s ctx=%zu requests=%zu reused=%.1f%% used=%.1f%% max_sent=%zu eff=%zu batches=%zu compactions=%zu "
        "prefix_violations=%zu prefix_changes=%zu over_window=%zu guard_events=%zu guard_added=%zu recall_changes=%zu "
        "recall_alone=%zu min_batch_gap=%zu ledger_items=%zu observe_ms=%.0f compact_ms=%.0f fresh_ms=%.0f\n",
        label, sh.n_ctx, r.requests, 100.0 * r.reused_share(), 100.0 * r.used_share(), r.max_sent, r.eff, r.batches,
        r.compactions, r.prefix_violations, r.prefix_changes, r.over_window, r.guard_events, r.guard_added,
        r.recall_changes, r.recall_alone, r.min_batch_gap, r.ledger_items, r.observe_ms, r.compact_ms, r.fresh_ms);
    std::fflush(stdout);
}

// Thresholds that the previous behavior (a mask window of the last six outputs that slides on each request, trigger on
// the unmasked history) misses on these sessions: it reaches a reused share of 28 to 44% and uses 14 to 44% of the
// window, with prefix breaks between batches in every session.
void test_shape_of_both_agents_at_all_windows() {
    for (const Agent a : {Agent::Claude, Agent::Pi}) {
        size_t variant = 0;
        for (const size_t ctx : {size_t{16384}, size_t{32768}, size_t{92901}, size_t{262144}}) {
            if (!take(a, variant++, {0, 1, 2, 3}, {0}, true)) continue;
            const Shape sh = shape_for(a, ctx);
            const Result r = run(sh);
            report(a == Agent::Claude ? "claude" : "pi", sh, r);
            CHECK(r.requests >= 30);
            CHECK(r.reused_share() >= 0.60);
            CHECK(r.used_share() >= (ctx <= 16384 ? 0.48 : 0.38));
            CHECK(r.prefix_violations == 0);
            CHECK(r.over_window == 0);
            CHECK(r.fits_broken == 0);
            CHECK(r.last_call_masked == 0);
            CHECK(r.errors_masked == 0);
            CHECK(r.batches >= 1);
            CHECK(r.user_dropped == 0);
            CHECK(r.broken_pairs == 0);
            CHECK(r.ckpt_early == 0);
            CHECK(r.ckpt_hints > 0);
        }
    }
}

// A coding agent works 100 steps on one user message: the turn in progress is compacted too.
void test_one_long_turn() {
    for (const Agent a : {Agent::Claude, Agent::Pi}) {
        size_t variant = 0;
        for (const size_t ctx : {size_t{16384}, size_t{32768}, size_t{92901}, size_t{262144}}) {
            if (!take(a, variant++, {0, 3}, {}, true)) continue;
            Shape sh = shape_for(a, ctx);
            sh.turn_len = 100000;
            sh.min_requests = steps(100);
            const Result r = run(sh);
            report(a == Agent::Claude ? "claude-long" : "pi-long", sh, r);
            CHECK(r.requests >= steps(100));
            CHECK(r.reused_share() >= 0.55);  // 13 to 23 compactions in 100 steps, each one recomputes the head
            CHECK(r.used_share() >= (ctx <= 16384 ? 0.48 : 0.38));
            CHECK(r.prefix_violations == 0);
            CHECK(r.over_window == 0);
            CHECK(r.fits_broken == 0);
            CHECK(r.last_call_masked == 0);
            CHECK(r.user_dropped == 0);
            CHECK(r.broken_pairs == 0);
            CHECK(r.ckpt_early == 0);
            CHECK(r.ckpt_hints > 0);
            CHECK(r.compactions >= 1);
        }
    }
}

// Ledger items change between requests (decisions in the steps): the block of missing items is part of the head and
// stays the same until the next batch, so the sent prompt only grows at the end between events.
// When the client only appends, the prompt changes behind the head at a batch and nowhere else: a change of the
// recalled set, a guard block or a summary waits for the batch that is due, and a batch does not follow the one before
// within a turn. Many turns, questions that return to files of earlier turns.
void test_head_changes_only_at_batches() {
    for (const Agent a : {Agent::Claude, Agent::Pi}) {
        size_t variant = 0;
        for (const size_t ctx : {size_t{32768}, size_t{92901}}) {
            for (const bool words : {false, true}) {
                if (!take(a, variant++, {1, 2}, {0}, false)) continue;
                Shape sh = shape_for(a, ctx);
                sh.min_requests = steps(120);
                sh.recall_questions = true;
                sh.recall_words = words;
                sh.ledger_changes = true;
                const Result r = run(sh);
                report(a == Agent::Claude ? "claude-turns" : "pi-turns", sh, r);
                CHECK(r.prefix_violations == 0);
                CHECK(r.recall_alone == 0);
                CHECK(r.stray_changes == 0);
                CHECK(r.after_fresh == 0);  // a compaction brings its recall with it: one change, not two
                CHECK(r.prefix_changes <= r.batches + r.compactions);
                CHECK(r.batches > 0);
                if (ctx >= 92901)
                    CHECK(r.min_batch_gap > sh.turn_len);  // small windows must batch at every other request
            }
        }
    }
}

// The client names its own limit below the window, so a batch that only that limit asks for may be declined (it does
// not pay for itself). A recalled block must not be taken then: the prompt would change without a batch behind it.
void test_declined_batch_keeps_the_recall() {
    for (const Agent a : {Agent::Claude, Agent::Pi}) {
        size_t variant = 0;
        for (const double share : {0.45, 0.6, 0.75}) {
            if (!take(a, variant++, {0, 2}, {1}, false)) continue;
            const size_t window = grid() == Grid::Sanitized ? 32768 : 92901;  // the limit is a share of the window
            Shape sh = shape_for(a, window);
            sh.min_requests = steps(120);
            sh.recall_questions = true;
            sh.tool_hi = 8000;
            sh.client_limit = static_cast<size_t>(share * static_cast<double>(window));
            const Result r = run(sh);
            report(a == Agent::Claude ? "claude-limit" : "pi-limit", sh, r);
            CHECK(r.stray_changes == 0);
            CHECK(r.recall_alone == 0);
            CHECK(r.prefix_violations == 0);
        }
    }
}

// One huge read, two in a row and a tool loop without an end: the window is never exceeded, the client's limit below it
// does not matter, and no request changes the prompt behind the head outside a batch. Parallel reads, as in Claude
// Code.
void test_huge_reads_keep_the_hard_limit() {
    for (const Agent a : {Agent::Claude, Agent::Pi}) {
        size_t variant = 0;
        for (const double share : {0.2, 0.3}) {  // each read of 20% or 30% of a small window; two in a row
            for (const bool endless : {false, true}) {
                if (!take(a, variant++, {1, 2}, {1}, false)) continue;
                Shape sh = shape_for(a, 32768);
                sh.parallel_reads = true;
                sh.client_limit = static_cast<size_t>(0.7 * 32768);
                sh.tool_lo = sh.tool_hi = static_cast<size_t>(share * 32768);
                if (endless) sh.turn_len = 100000;  // no final answer: a tool loop without an end
                sh.min_requests = steps(60);
                const Result r = run(sh);
                report(a == Agent::Claude ? "claude-huge" : "pi-huge", sh, r);
                CHECK(r.over_window == 0 && r.stray_changes == 0 && r.prefix_violations == 0);
            }
        }
    }
}

// Every event that changes the prompt behind the head writes one log line with its kind and the tokens before and
// after.
void test_every_batch_has_a_log_line() {
    Compacted c;
    CHECK(batch_log_line(c, false).empty());
    c.raw_prompt_tokens = 70255;
    c.prompt_tokens = 23369;
    c.mask_batch = true;
    c.masked_tools = 17;
    const std::string mask = batch_log_line(c, false);
    CHECK(mask.contains("mask batch"));
    CHECK(mask.contains("70255 -> 23369"));
    c.fresh = true;
    CHECK(batch_log_line(c, false).contains("compacted"));
    Compacted g;
    g.guard_event = true;
    CHECK(batch_log_line(g, false).contains("recall change"));
    CHECK(batch_log_line(g, true).contains("client resume"));
    for (const Agent a : {Agent::Claude, Agent::Pi}) {
        if (!take(a, 0, {0}, {0}, false)) continue;
        Shape sh = shape_for(a, 32768);
        sh.min_requests = steps(80);
        const Result r = run(sh);
        CHECK(r.batches + r.compactions > 0);
        CHECK(r.unlogged == 0);
    }
}

void test_ledger_changes_keep_the_prefix() {
    for (const Agent a : {Agent::Claude, Agent::Pi}) {
        size_t variant = 0;
        for (const size_t ctx : {size_t{16384}, size_t{32768}, size_t{92901}, size_t{262144}}) {
            if (!take(a, variant++, {0, 3}, {0}, true)) continue;
            Shape sh = shape_for(a, ctx);
            sh.turn_len = 100000;
            sh.min_requests = steps(100);
            sh.ledger_changes = true;
            const Result r = run(sh);
            report(a == Agent::Claude ? "claude-ledger" : "pi-ledger", sh, r);
            CHECK(r.prefix_violations == 0);
            CHECK(r.over_window == 0);
            CHECK(r.guard_added > 0);  // the block is really part of the head
            CHECK(r.guard_events <= r.batches + r.compactions + 1);
        }
    }
}

// The size that was sent just before the client replaced its history with a summary is where that client compacts: the
// limit is learned once and stays with the session, so Lookback acts below it from then on.
// `near`: the first replacement came late in the window, so it counts at once; otherwise it waits for a second one.
void client_limit_case(size_t n_ctx, bool close_to) {
    SessionStore store(4, 600);
    CompactParams p;
    p.n_ctx = n_ctx;
    const auto step = [&](const std::vector<Message>& msgs) {
        const Snapshot snap = store.observe(msgs, tokens_of, SessionScope{1, "s"});
        const Compacted c = compact(snap, msgs, 100, p, tokens_of);
        store.set_shape(snap.id, c.shape);
        return c;
    };
    std::vector<Message> hist = {{"user", "Fix the parser.", "", {}}};
    Compacted last;
    for (size_t i = 0; i < 12; i++) {
        hist.push_back({"assistant", "Reading file " + std::to_string(i) + ". " + std::string(4800, 'a'), "", {}});
        hist.push_back({"user", "Next step " + std::to_string(i) + ".", "", {}});
        last = step(hist);
    }
    CHECK(last.shape.client_limit == 0);  // the client has not compacted yet
    const size_t sent_before = last.shape.last_sent;
    CHECK(sent_before > 12000);
    // One replacement says little: the user may have asked for it. The limit is stored but not used yet.
    std::vector<Message> summary = {{"user", "Summary of the session so far. " + std::string(1500, 's'), "", {}},
                                    {"assistant", "Understood.", "", {}},
                                    {"user", "Continue.", "", {}}};
    const Compacted resumed = step(summary);
    CHECK(resumed.shape.client_limit == sent_before);
    CHECK(resumed.thresholds.client == (close_to ? sent_before : 0));
    for (size_t i = 0; i < 3; i++) {
        summary.push_back({"assistant", "Working. " + std::string(2400, 'b'), "", {}});
        summary.push_back({"user", "More.", "", {}});
        last = step(summary);
    }
    CHECK(last.thresholds.client == (close_to ? sent_before : 0));
    CHECK(last.shape.last_sent < sent_before);
    // A second replacement, at a smaller size (an early compaction): the largest prompt that went through counts
    std::vector<Message> second = {{"user", "Summary two. " + std::string(1500, 't'), "", {}},
                                   {"assistant", "Understood.", "", {}},
                                   {"user", "Continue.", "", {}}};
    const size_t sent_second = last.shape.last_sent;
    const Compacted again = step(second);
    CHECK(again.shape.client_limit == std::max(sent_before, sent_second));
    CHECK(again.thresholds.client == again.shape.client_limit);    // used from the second one on
    if (close_to) CHECK(again.thresholds.trigger <= sent_before);  // else the floor of the trigger may lie above it
    last = again;
    // A limit the client names itself (X-Tona-Compact) is not replaced by what is learned
    CompactParams named = p;
    named.client_compact_tokens = 9000;
    const Snapshot snap_named = store.observe(second, tokens_of, SessionScope{1, "s"});
    const Compacted cn = compact(snap_named, second, 100, named, tokens_of);
    CHECK(cn.thresholds.client == 9000);
    // Without a learned limit the trigger stays at the window minus one step
    CompactParams free_p = p;
    CHECK(derive_thresholds(effective_ctx(free_p), 500, free_p).trigger > sent_before);
}

// A client compaction request follows at once: it sends what the request before it computed, plus the instruction.
void test_hold_keeps_the_prefix() {
    for (const Agent a : {Agent::Claude, Agent::Pi}) {
        if (!take(a, 0, {0}, {0}, false)) continue;
        Shape sh = shape_for(a, 32768);
        sh.min_requests = steps(60);
        SessionStore store(4, 6000);
        size_t held_batches = 0, held_changes = 0, checked = 0;
        std::vector<Message> prev;
        for (const auto& msgs : Script(sh).build()) {
            CompactParams p;
            p.n_ctx = sh.n_ctx;
            p.reserved_output_tokens = sh.n_ctx / 10;
            const Snapshot snap = store.observe(msgs, tokens_of, SessionScope{1, "s"});
            CompactParams held = p;
            held.hold = true;
            const auto peeked = store.peek(msgs, tokens_of, SessionScope{1, "s"});
            CHECK(peeked.has_value());
            if (!peeked.has_value()) std::abort();
            const Snapshot& peek = peeked.value();
            const Compacted h = compact(peek, msgs, 2000, held, tokens_of);
            const Compacted c = compact(snap, msgs, 2000, p, tokens_of);
            store_results(store, snap, c, true);
            if (!prev.empty() && !c.fresh) {
                checked++;
                held_batches += h.mask_batch || h.fresh;
                const std::vector<Message>& hs = h.rewritten ? h.msgs : msgs;
                held_changes += !extends(prev, hs);
            }
            prev = c.rewritten ? c.msgs : msgs;
        }
        CHECK(checked > 20);
        CHECK(held_batches == 0);
        CHECK(held_changes == 0);
    }
}

void test_client_limit_is_learned() {
    client_limit_case(40000, false);  // a replacement at 35% of the window: maybe the user's /compact
    client_limit_case(16000, true);   // late in the window: the client's own limit
}

// The trigger is the window minus one step of growth; the model and client limits only lower it.
void test_trigger_is_derived() {
    for (const size_t ctx : {size_t{16384}, size_t{32768}, size_t{92901}, size_t{262144}}) {
        CompactParams p;
        p.n_ctx = ctx;
        p.reserved_output_tokens = ctx / 10;
        const size_t eff = effective_ctx(p);
        const size_t g = ctx / 20;
        const Thresholds free_t = derive_thresholds(eff, g, p);
        CHECK(free_t.trigger == eff - g);
        p.reliable_fill_tokens = eff / 2;
        CHECK(derive_thresholds(eff, g, p).trigger == eff / 2);
        p.reliable_fill_tokens = 0;
        p.client_compact_tokens = eff * 3 / 4;
        CHECK(derive_thresholds(eff, g, p).trigger + 1 >= eff * 3 / 4 - g);
        CHECK(derive_thresholds(eff, g, p).trigger <= eff * 3 / 4 - g);
        p.client_compact_tokens = 0;
        p.trigger = 0.6;
        CHECK(derive_thresholds(eff, g, p).trigger == static_cast<size_t>(0.6 * static_cast<double>(eff)));
    }
}

std::vector<Message> stale_session() {
    std::vector<Message> m = {{"user", "Fix the parser.", "", {}}};
    const auto call = [&](const char* name, json args, const std::string& out, const std::string& id) {
        m.push_back({"assistant", "", "", {{id, name, std::move(args)}}});
        Message t{"tool", out, "", {}};
        t.call_id = id;
        m.push_back(std::move(t));
    };
    const std::string big(6000, 'a');
    call("Read", {{"file_path", "src/a.cpp"}}, "A v1 " + big, "t1");  // 2: stale, edited later
    call("Bash", {{"command", "ls"}}, "B listing " + big, "t2");      // 4: other
    call("Read", {{"file_path", "src/b.cpp"}}, "C v1 " + big, "t3");  // 6: stale, full read later
    call("Edit", {{"file_path", "src/a.cpp"}, {"old", "x"}}, "ok", "t4");
    call("Read", {{"file_path", "src/b.cpp"}}, "C v2 " + big, "t5");  // 10: current version of b
    call("Read", {{"file_path", "src/a.cpp"}}, "A v2 " + big, "t6");  // 12: current version of a
    call("Bash", {{"command", "pwd"}}, "D listing " + big, "t7");     // 14: newest
    call("Bash", {{"command", "date"}}, "last call " + big, "t8");    // 16: last call, never masked
    return m;
}

void test_stale_files_are_masked_before_current_ones() {
    const auto msgs = stale_session();
    std::vector<uint64_t> hashes;
    std::vector<size_t> tokens;
    for (const auto& x : msgs) {
        hashes.push_back(hash_message(x));
        tokens.push_back(message_tokens(x, tokens_of));
    }
    std::vector<Message> sent = msgs;
    ShapeState st;
    MaskView v{&sent, 1, 1, &msgs, &hashes, &tokens};
    size_t total = 0;
    for (const size_t t : tokens) total += t;
    MaskLimits lim;
    lim.max_rank = kMaskKept;
    lim.min_chars = 1500;
    lim.keep_recent = 0;
    std::vector<size_t> order;
    for (int step = 0; step < 8; step++) {
        const size_t before = st.masked.size();
        lim.target = total - 1;
        mask_batch(v, st, total, lim, tokens_of);
        CHECK(st.masked.size() <= before + 1);
        for (size_t i = 0; i < msgs.size(); i++) {
            if (st.masked.contains(hashes[i]) && std::find(order.begin(), order.end(), i) == order.end()) {
                order.push_back(i);
            }
        }
    }
    // Stale reads (2 edited later, 6 read in full later), then the other outputs oldest first (4, 14), then the current
    // version of each file (10, 12); the last call (16) stays.
    const std::vector<size_t> want = {2, 6, 4, 14, 10, 12};
    CHECK(order == want);
    CHECK(sent[16].content == msgs[16].content);
    CHECK(sent[2].content.contains("src/a.cpp"));
    CHECK(sent[2].content.contains("call Read again with file_path src/a.cpp"));
    CHECK(sent[4].content.contains("call Bash again"));
    CHECK(st.stats().masked_items == 6);
}

void test_reread_of_a_masked_file_pins_the_new_copy() {
    std::vector<Message> msgs = stale_session();
    SessionStore store(4, 6000);
    CompactParams p;
    p.n_ctx = 12000;
    p.reserved_output_tokens = 0;
    p.mask_min_chars = 1500;
    const Snapshot s1 = store.observe(msgs, tokens_of, SessionScope{1, "s"});
    Compacted c1 = compact(s1, msgs, 0, p, tokens_of);
    CHECK(c1.mask_batch && c1.shape.masked_at.contains("src/a.cpp"));
    CHECK(c1.shape.stats().rereads == 0);
    store.set_shape(s1.id, c1.shape);
    // The agent reads the masked file again: a miss, the new copy is pinned.
    const std::string id = "t9";
    msgs.push_back({"assistant", "", "", {{id, "Read", {{"file_path", "src/a.cpp"}}}}});
    Message t{"tool", "A v2 again " + std::string(6000, 'z'), "", {}};
    t.call_id = id;
    msgs.push_back(t);
    const Snapshot s2 = store.observe(msgs, tokens_of, SessionScope{1, "s"});
    const Compacted c2 = compact(s2, msgs, 0, p, tokens_of);
    CHECK(c2.shape.stats().rereads == 1);
    CHECK(c2.shape.pinned.contains(hash_message(t)));
    CHECK(c2.shape.stats().masked_items >= c1.shape.stats().masked_items);
}

// Summaries come from the raw history of each section, never from an earlier head.
void test_summaries_are_built_from_raw_history() {
    const Shape sh = shape_for(Agent::Claude, 6000);
    SessionStore store(4, 600);
    size_t fresh = 0;
    std::string prev_head;
    for (const auto& msgs : Script(sh).build()) {
        CompactParams p;
        p.n_ctx = sh.n_ctx;
        p.trigger = 0.5;
        p.mask_tools = false;
        const Snapshot snap = store.observe(msgs, tokens_of, SessionScope{1, "s"});
        const Compacted c = compact(snap, msgs, 0, p, tokens_of);
        if (c.recall_changed && !c.fresh) {
            store.set_recalled(snap.id, c.recalled, snap.hashes.size(), prefix_hash(snap.hashes, snap.hashes.size()));
        }
        if (!c.fresh) continue;
        store.set_frozen(snap.id, c.frozen);
        fresh++;
        const std::string marker = "[Context compacted by Lookback v2";
        std::string head;
        for (const Message& m : c.frozen.head)
            if (m.content.contains(marker)) head = m.content;
        CHECK(head.contains(marker));
        CHECK(!head.substr(head.find(marker) + 1).contains(marker));
        // A summary of an earlier head would repeat its parts: every part appears once.
        for (const char* part : {"## Active ledger", "## Earlier sections", "### Section 1 ", "### Section 1\n"}) {
            const size_t at = head.find(part);
            CHECK(at == std::string::npos || !head.substr(at + 1).contains(part));
        }
        CHECK(prev_head.empty() || head != prev_head);
        prev_head = head;
    }
    CHECK(fresh >= 2);
}

}  // namespace

int main() {
    try {
        note_grid();
        test_stale_files_are_masked_before_current_ones();
        test_reread_of_a_masked_file_pins_the_new_copy();
        test_summaries_are_built_from_raw_history();
        test_shape_of_both_agents_at_all_windows();
        test_one_long_turn();
        test_trigger_is_derived();
        test_ledger_changes_keep_the_prefix();
        test_head_changes_only_at_batches();
        test_declined_batch_keeps_the_recall();
        test_huge_reads_keep_the_hard_limit();
        test_every_batch_has_a_log_line();
        test_client_limit_is_learned();
        test_hold_keeps_the_prefix();
        std::puts("test_lookback_shape: all checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_lookback_shape exception: %s\n", e.what());
        return 1;
    }
}
