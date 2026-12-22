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
        "prefix_violations=%zu over_window=%zu\n",
        label, sh.n_ctx, r.requests, 100.0 * r.reused_share(), 100.0 * r.used_share(), r.max_sent, r.eff, r.batches,
        r.compactions, r.prefix_violations, r.over_window);
    std::fflush(stdout);
}

// Thresholds that the previous behavior (a mask window of the last six outputs that slides on each request, trigger on
// the unmasked history) misses on these sessions: it reaches a reused share of 28 to 44% and uses 14 to 44% of the
// window, with prefix breaks between batches in every session.
void test_shape_of_both_agents_at_all_windows() {
    for (const Agent a : {Agent::Claude, Agent::Pi}) {
        for (const size_t ctx : {size_t{16384}, size_t{32768}, size_t{92901}, size_t{262144}}) {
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
        for (const size_t ctx : {size_t{16384}, size_t{32768}, size_t{92901}, size_t{262144}}) {
            Shape sh = shape_for(a, ctx);
            sh.turn_len = 100000;
            sh.min_requests = 100;
            const Result r = run(sh);
            report(a == Agent::Claude ? "claude-long" : "pi-long", sh, r);
            CHECK(r.requests >= 100);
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
        test_stale_files_are_masked_before_current_ones();
        test_reread_of_a_masked_file_pins_the_new_copy();
        test_summaries_are_built_from_raw_history();
        test_shape_of_both_agents_at_all_windows();
        test_one_long_turn();
        test_trigger_is_derived();
        std::puts("test_lookback_shape: all checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_lookback_shape exception: %s\n", e.what());
        return 1;
    }
}
