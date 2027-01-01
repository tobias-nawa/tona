// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Synthetic coding-agent sessions with the shape of Claude Code (Read/Edit/Write/Bash, file_path) and pi (read/edit/
// write/bash, path), and a runner that feeds them through SessionStore and compact() like ContextHook::rewrite does.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "context/compactor.h"
#include "context/ledger/ledger_guard.h"
#include "context/memory/project_memory.h"
#include "context/session/session.h"

namespace tona::context::shape_test {

enum class Agent { Claude, Pi };

inline size_t tokens_of(const std::string& s) { return (s.size() + 3) / 4; }

struct Lcg {
    uint64_t s = 88172645463325252ULL;
    size_t next(size_t n) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<size_t>((s >> 33) % n);
    }
};

struct Shape {
    Agent agent = Agent::Claude;
    size_t n_ctx = 92901;
    size_t min_requests = 30;
    size_t tool_lo = 2000;  // tokens of one tool output
    size_t tool_hi = 8000;
    bool ledger_changes = false;    // some steps state a decision: the ledger grows between requests
    bool hook_guard = false;        // add the ledger block after compact() on every request, as the hook did before
    size_t turn_len = 4;            // requests per user message; a very large value gives one long turn
    bool recall_questions = false;  // the user asks about files of earlier turns, so that recall has something to find
    // Project memory (#1642) as the hook applies it: begin before Lookback, the block after it, chosen at an event
    ProjectMemory* memory = nullptr;
    MemoryScope memory_scope;
    std::function<void(size_t)> before_request;  // called with the index of each request, before it is built
    bool recall_words = true;  // the language-free word search (false: the plain words of earlier versions)
    size_t client_limit = 0;   // the size where the client compacts by itself (X-Tona-Compact), 0: unknown
    bool parallel_reads =
        false;              // the reads of one step are parallel calls of one assistant message, as in Claude Code
    bool pay_check = true;  // CompactParams::pay_check
};

// Scales the tool sizes of the captures (2K to 8K tokens) down for small windows so one output stays below a tenth.
inline Shape shape_for(Agent a, size_t n_ctx) {
    Shape s;
    s.agent = a;
    s.n_ctx = n_ctx;
    s.tool_hi = std::min<size_t>(8000, n_ctx / 10);
    s.tool_lo = std::max<size_t>(s.tool_hi / 4, 200);
    return s;
}

// The plain ASCII words of earlier versions
inline void use_plain_words(CompactParams& p) {
    p.recall_words = TermOptions{};
    p.recall_shared_start = false;
    p.recall_unknown_weight = 1.0;
}

inline void use_term_options(SessionStore& store, const Shape& sh) {
    if (!sh.recall_words) store.set_term_options(TermOptions{});
}

struct Step {
    std::vector<Message> add;  // messages of one request
};

class Script {
public:
    explicit Script(Shape sh) : sh_(std::move(sh)) {}

    // All requests of the session, each the full history at that point.
    std::vector<std::vector<Message>> build() {
        std::vector<std::vector<Message>> out;
        std::vector<Message> hist;
        size_t raw = 0;
        size_t turn = 0;
        while (out.size() < sh_.min_requests || raw < 3 * sh_.n_ctx) {
            if (out.size() % sh_.turn_len == 0) {
                const std::string ask = sh_.recall_questions && turn > 3
                                            ? ": look again at " + path(rng_.next(8)) + " and compare its functions."
                                            : ": continue with the next change.";
                hist.push_back({"user", "Turn " + std::to_string(turn++) + ask, "", {}});
            }
            add_step(hist, out.size() % sh_.turn_len == sh_.turn_len - 1);
            raw = 0;
            for (const auto& m : hist) raw += tokens_of(m.content) + 6;
            out.push_back(hist);
            if (out.size() > 400) break;
        }
        return out;
    }

private:
    std::string tool_name(const char* claude, const char* pi) const { return sh_.agent == Agent::Claude ? claude : pi; }
    const char* key() const { return sh_.agent == Agent::Claude ? "file_path" : "path"; }

    std::string path(size_t i) const { return "src/module_" + std::to_string(i) + ".cpp"; }

    std::string file_text(size_t f, size_t tokens) {
        std::string t;
        const std::string head = "// " + path(f) + " version " + std::to_string(version_[f % 8]) + "\n";
        t = head;
        size_t n = 0;
        while (t.size() < tokens * 4)
            t += "int fn_" + std::to_string(f) + "_" + std::to_string(n++) + "(int x) { return x + 1; }\n";
        return t;
    }

    void call(std::vector<Message>& hist, const std::string& name, json args, const std::string& out) {
        const std::string id = "toolu_" + std::to_string(ids_++);
        hist.push_back({"assistant", "", "", {{id, name, std::move(args)}}});
        Message tool{"tool", out, "", {}};
        tool.call_id = id;
        hist.push_back(std::move(tool));
    }

    // One agent step: read one or two files, sometimes edit one (its earlier reads become stale), sometimes run a
    // failing build, and every fourth request ends the turn with a final answer.
    void add_step(std::vector<Message>& hist, bool final_step) {
        if (sh_.ledger_changes && ids_ % 3 == 0) {
            hist.push_back({"assistant",
                            "I decided to use helper_" + std::to_string(ids_) + " instead of the old code path.",
                            "",
                            {}});
        }
        const size_t reads = 1 + rng_.next(2);
        std::vector<Message> parallel;
        Message calls{"assistant", "", "", {}};
        for (size_t k = 0; k < reads; k++) {
            const size_t f = rng_.next(8);
            const size_t tok = sh_.tool_lo + rng_.next(sh_.tool_hi - sh_.tool_lo + 1);
            if (!sh_.parallel_reads) {
                call(hist, tool_name("Read", "read"), {{key(), path(f)}}, file_text(f, tok));
                continue;
            }
            const std::string id = "toolu_" + std::to_string(ids_++);
            calls.calls.push_back({id, tool_name("Read", "read"), json{{key(), path(f)}}});
            Message tool{"tool", file_text(f, tok), "", {}};
            tool.call_id = id;
            parallel.push_back(std::move(tool));
        }
        if (sh_.parallel_reads) {
            hist.push_back(std::move(calls));
            for (auto& m : parallel) hist.push_back(std::move(m));
        }
        if (rng_.next(3) == 0) {
            const size_t f = rng_.next(8);
            version_[f]++;
            call(hist, tool_name("Edit", "edit"), {{key(), path(f)}, {"old", "a"}, {"new", "b"}},
                 "The file was updated.");
        }
        if (rng_.next(5) == 0) {
            call(hist, tool_name("Bash", "bash"), {{"command", "make"}},
                 "make: error: build failed\n" + std::string(sh_.tool_lo * 4, 'e'));
        }
        if (final_step) hist.push_back({"assistant", "Done with this change.", "", {}});
    }

    Shape sh_;
    Lcg rng_;
    size_t ids_ = 0;
    size_t version_[8] = {};
};

inline bool same_message(const Message& a, const Message& b) {
    if (a.role != b.role || a.content != b.content || a.call_id != b.call_id || a.calls.size() != b.calls.size()) {
        return false;
    }
    for (size_t i = 0; i < a.calls.size(); i++) {
        if (a.calls[i].name != b.calls[i].name || a.calls[i].args != b.calls[i].args) return false;
    }
    return true;
}

struct Result {
    size_t requests = 0;
    size_t sent = 0;    // tokens sent in total
    size_t reused = 0;  // tokens of the common prefix with the previous sent prompt, in total
    size_t max_sent = 0;
    size_t eff = 0;
    size_t over_window = 0;        // requests whose sent prompt exceeds the window
    size_t prefix_violations = 0;  // requests without a documented event whose prompt is not an extension
    size_t last_call_masked = 0;   // outputs of the last call that were not sent verbatim
    size_t errors_masked = 0;      // error outputs of the current loop that were not sent verbatim
    size_t user_dropped = 0;       // requests whose newest user message is not sent verbatim
    size_t broken_pairs = 0;       // requests with a tool result without its call or a call without a result
    size_t ckpt_hints = 0;         // requests that carried a checkpoint hint
    size_t ckpt_early = 0;         // mask batches that changed a message before the hint of the request before
    size_t guard_events = 0;       // requests that computed the ledger block anew
    size_t guard_added = 0;        // ledger items those blocks added
    size_t prefix_changes = 0;     // requests whose prompt does not extend the one before
    size_t batches = 0;
    size_t compactions = 0;
    size_t after_fresh = 0;   // requests right after a compaction whose prompt does not extend the compaction's
    size_t recall_alone = 0;  // requests whose recalled block changed without a batch, a compaction or a client resume
    size_t recall_changes = 0;
    double observe_ms = 0, compact_ms = 0, fresh_ms = 0;  // product time: observe, compact, compact of fresh ones
    size_t ledger_items = 0;                              // most items the session ledger held (all states)
    size_t unlogged = 0;                                  // batches or compactions without a log line (batch_log_line)
    size_t stray_changes =
        0;  // requests that changed the prompt behind the head outside a batch (Compacted::stray_change)
    size_t min_batch_gap = 1000000;  // fewest requests between two batches of ours
    size_t fits_broken = 0;          // requests that fit as sent by the client but not after the rewrite
    double reused_share() const { return sent == 0 ? 0.0 : static_cast<double>(reused) / static_cast<double>(sent); }
    double used_share() const {
        return requests == 0 || eff == 0 ? 0.0 : static_cast<double>(sent) / static_cast<double>(requests * eff);
    }
};

inline size_t current_loop(const std::vector<Message>& m) {
    size_t i = m.size();
    while (i > 0 && !(m[i - 1].role == "user" && !m[i - 1].content.empty())) i--;
    return i;
}

struct Sent {
    size_t tokens = 0;
    size_t reused = 0;
};

// Tokens of the sent list and of its common prefix with the previous one (the fixed overhead counts as reused).
inline Sent measure(const std::vector<Message>& sent, const std::vector<Message>& prev, size_t overhead, bool first) {
    const TokenCounter count = tokens_of;
    Sent out{overhead, first ? 0 : overhead};
    bool diverged = first;
    for (size_t q = 0; q < sent.size(); q++) {
        const size_t t = message_tokens(sent[q], count);
        out.tokens += t;
        if (!diverged && q < prev.size() && same_message(sent[q], prev[q])) {
            out.reused += t;
        } else {
            diverged = true;
        }
    }
    return out;
}

// The outputs of the last call and the error outputs of the current loop must reach the model unchanged.
inline void check_verbatim(const std::vector<Message>& msgs, const std::vector<Message>& sent, Result& r) {
    const size_t loop = current_loop(msgs);
    size_t last_group = msgs.size();
    while (last_group > 0 && msgs[last_group - 1].role == "tool") last_group--;
    for (const auto& m : sent) {
        if (m.role != "tool") continue;
        for (size_t i = last_group; i < msgs.size(); i++) {
            if (msgs[i].call_id == m.call_id && m.content != msgs[i].content) r.last_call_masked++;
        }
        for (size_t i = loop; i < last_group; i++) {
            const bool changed = msgs[i].call_id == m.call_id && m.content != msgs[i].content;
            if (changed && msgs[i].content.contains("error")) r.errors_masked++;
        }
    }
}

inline bool extends(const std::vector<Message>& prev, const std::vector<Message>& sent) {
    return prev.size() <= sent.size() && std::equal(prev.begin(), prev.end(), sent.begin(), same_message);
}

struct Flags {
    bool event = false;  // a documented event: a compaction, a mask batch, a recall change, or the first request
    bool batch = false;
};

inline Flags flags_of(const Compacted& c, bool first) {
#ifdef TONA_SHAPE_MAIN
    return {c.fresh || c.recall_changed || first, c.masked_tools > 0};  // the old masks were no documented event
#else
    return {c.fresh || c.mask_batch || c.recall_changed || first, c.mask_batch};
#endif
}

// Adds the counters of one request to the result.
inline void record(Result& r, const Compacted& c, const Sent& m, size_t eff, bool raw_fits) {
    r.requests++;
    r.sent += m.tokens;
    r.reused += m.reused;
    r.max_sent = std::max(r.max_sent, m.tokens);
    r.eff = eff;
    if (m.tokens > eff) r.over_window++;
    if (raw_fits && m.tokens > eff) r.fits_broken++;
    if (c.fresh) r.compactions++;
    if (c.guard_event) r.guard_events++, r.guard_added += c.guard.added;
    if (flags_of(c, false).batch) r.batches++;
    if (c.recall_changed) r.recall_changes++;
    if (c.stray_change) r.stray_changes++;
    if ((c.mask_batch || c.fresh) && batch_log_line(c, false).empty()) r.unlogged++;
}

// Counts the request in `r` when the newest user message is missing or a call and its result are separated.
inline void check_structure(const std::vector<Message>& msgs, const std::vector<Message>& sent, Result& r) {
    size_t nu = msgs.size();
    while (nu > 0 && !(msgs[nu - 1].role == "user" && !msgs[nu - 1].content.empty())) nu--;
    const bool found = nu > 0 && std::any_of(sent.begin(), sent.end(), [&](const Message& m) {
                           return m.role == "user" && m.content == msgs[nu - 1].content;
                       });
    if (!found) r.user_dropped++;
    std::set<std::string> open;
    bool broken = false;
    for (const Message& m : sent) {
        for (const auto& c : m.calls) open.insert(c.id);
        if (m.role == "tool" && open.erase(m.call_id) == 0) broken = true;
    }
    if (!open.empty()) broken = true;
    if (broken) r.broken_pairs++;
}

// A mask batch must leave every message before the previous request's checkpoint hint unchanged.
inline void check_hint(const std::vector<Message>& prev, const std::vector<Message>& sent, size_t hint, Result& r) {
    size_t d = 0;
    while (d < prev.size() && d < sent.size() && same_message(prev[d], sent[d])) d++;
    if (d < hint) r.ckpt_early++;
}

// What the hook sends: the rewritten history, with the ledger block added after compact() when `hook_guard` asks for
// the behavior from before the block became part of the shape.
inline std::vector<Message> sent_prompt(const Shape& sh, const Snapshot& snap, const std::vector<Message>& msgs,
                                        const Compacted& c, const CompactParams& p) {
    std::vector<Message> sent = c.rewritten ? c.msgs : msgs;
    if (sh.hook_guard && (c.rewritten || snap.history_replaced || snap.client_resume)) {
        guard_head(guard_ledger(snap, msgs), sent, body_start(sent), guard_budget_tokens(effective_ctx(p)), tokens_of);
    }
    return sent;
}

// Hands the results of compact() back to the store as ContextHook::rewrite does.
inline void store_results(SessionStore& store, const Snapshot& snap, const Compacted& c, [[maybe_unused]] bool shape) {
    if (c.fresh) store.set_frozen(snap.id, c.frozen);
    if (c.recall_changed && (!c.fresh || !c.recalled.keys.empty())) {
        store.set_recalled(snap.id, c.recalled, snap.hashes.size(), prefix_hash(snap.hashes, snap.hashes.size()));
    }
#ifndef TONA_SHAPE_MAIN
    if (shape) store.set_shape(snap.id, c.shape);
#endif
}

// Counts a recalled block that changed alone, and the gap to the batch or compaction before.
inline void note_events(Result& r, const Compacted& c, const Snapshot& snap, size_t& last_batch) {
    if (c.recall_changed && !c.fresh && !c.mask_batch && !snap.history_replaced && !snap.recalled.keys.empty()) {
        r.recall_alone++;  // a recalled block that was there changed: text moves behind the head
    }
    if (!c.mask_batch && !c.fresh) return;
    if (last_batch > 0) r.min_batch_gap = std::min(r.min_batch_gap, r.requests - last_batch);
    last_batch = r.requests;
}

// What the previous request left for the checks of the next one
struct RunState {
    std::vector<Message> prev;
    size_t prev_hint = 0;
    size_t last_batch = 0;
    bool prev_fresh = false;
    size_t shifted = 0;  // 1 when project memory put a system message in front of the prompt
};

// Project memory before Lookback, as the hook does: the notes of the session take room out of the window
inline MemoryPass memory_begin(const Shape& sh, const std::vector<Message>& msgs, CompactParams& p, size_t index) {
    if (sh.before_request) sh.before_request(index);
    MemoryPass pass;
    if (sh.memory) {
        std::vector<Message> client = msgs;
        pass = sh.memory->begin(client, sh.memory_scope);
    }
    p.reserved_output_tokens += pass.reserved_tokens;
    return pass;
}

// What a request must keep from the one before it: the prefix, the text of the messages, the hint
inline void check_request(const std::vector<Message>& msgs, const std::vector<Message>& sent, const Compacted& c,
                          bool first, RunState& st, Result& r) {
    const bool event = flags_of(c, first).event;
    const bool extended = extends(st.prev, sent);
    if (!extended) r.prefix_changes++;
    if (st.prev_fresh && !c.fresh && !extended) r.after_fresh++;
    st.prev_fresh = c.fresh;
    if (!event && !extended) r.prefix_violations++;
    check_verbatim(msgs, sent, r);
    check_structure(msgs, sent, r);
    if (!c.fresh && !c.recall_changed && c.mask_batch && st.prev_hint > 0) check_hint(st.prev, sent, st.prev_hint, r);
    st.prev_hint = c.checkpoint_msg > 0 ? c.checkpoint_msg + st.shifted : 0;
    if (st.prev_hint > 0) r.ckpt_hints++;
}

// Feeds the session through the store as the hook does. `use_shape` is false for the reference version.
inline Result run(const Shape& sh, bool use_shape = true) {
    Result r;
    const TokenCounter count = tokens_of;
    SessionStore store(4, 6000);
    use_term_options(store, sh);
    RunState st;
    for (const auto& msgs : Script(sh).build()) {
        CompactParams p;
        p.n_ctx = sh.n_ctx;
        p.reserved_output_tokens = sh.n_ctx / 10;
        if (!sh.recall_words) use_plain_words(p);
        p.client_compact_tokens = sh.client_limit;
        p.pay_check = sh.pay_check;
        const size_t overhead = 2000;
        const MemoryPass pass = memory_begin(sh, msgs, p, r.requests);
        const auto t0 = std::chrono::steady_clock::now();
        const Snapshot snap = store.observe(msgs, count, SessionScope{1, "s"});
        const auto t1 = std::chrono::steady_clock::now();
        Compacted c = compact(snap, msgs, overhead, p, count);
        const auto t2 = std::chrono::steady_clock::now();
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        r.observe_ms += ms(t0, t1), r.compact_ms += ms(t1, t2), r.fresh_ms += c.fresh ? ms(t1, t2) : 0.0;
        store_results(store, snap, c, use_shape);
        std::vector<Message> sent = sent_prompt(sh, snap, msgs, c, p);
        const bool first = r.requests == 0;
        if (sh.memory)
            sh.memory->finish(pass, sent, sh.memory_scope, flags_of(c, first).event, effective_ctx(p), count);
        st.shifted = sh.memory && !sent.empty() && sent.front().role == "system" ? 1 : 0;
        check_request(msgs, sent, c, first, st, r);
        size_t raw = overhead;
        for (const auto& x : msgs) raw += message_tokens(x, count);
        const size_t eff = effective_ctx(p);
        record(r, c, measure(sent, st.prev, overhead, first), eff, raw <= eff);
        note_events(r, c, snap, st.last_batch);
        r.ledger_items = std::max(r.ledger_items, snap.ledger.items().size());
        st.prev = sent;
    }
    return r;
}

}  // namespace tona::context::shape_test
