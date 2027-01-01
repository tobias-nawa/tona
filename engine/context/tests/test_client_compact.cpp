// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Agent-side compaction (#1637): marker and structural detection, the compaction request and the first request after
// it for Claude Code, pi and OpenCode shapes, session lookup by kept messages without joining unrelated sessions, the
// ledger guard, the archive of the last open section, summaries for archived sections, and disk persistence of the
// ledger without an idle summary. Synthetic histories only; the marker strings are the short ones of the agents.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "context/client_compact.h"
#include "context/ledger/ledger_guard.h"
#include "context/session/persist.h"
#include "context/session/session.h"

namespace {

using namespace tona::context;
namespace fs = std::filesystem;

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED line %d: %s\n", line, expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr, __LINE__)

size_t rough(const std::string& s) { return (s.size() + 3) / 4; }

Message msg(const char* role, std::string text) { return {role, std::move(text), "", {}}; }

Message call(const std::string& path) {
    Message m{"assistant", "", "", {}};
    m.calls.push_back({"c_" + path, "Read", json{{"file_path", path}}});
    return m;
}

Message result(const std::string& path, const std::string& body) { return {"tool", body, "", {}, "c_" + path}; }

std::string filler(size_t n, const std::string& seed) {
    std::string s;
    while (s.size() < n) s += seed + " line of file output with details and numbers 12345. ";
    return s;
}

constexpr const char* kRule = "Never edit generated files under build/.";
constexpr const char* kDecision = "Decision: the retry limit is 17 and the port is 9143.";
constexpr const char* kOpen = "TODO: ticket 77 still has no owner.";

// Old history of an agent: two closed turns and an open third one
std::vector<Message> old_history(const std::string& tag) {
    std::vector<Message> h = {
        msg("system", "You are a coding agent."),
        msg("user", std::string(kRule) + " " + kDecision + " Read the files one after the other (" + tag + ")."),
        call("a/" + tag + ".py"),
        result("a/" + tag + ".py", filler(1800, tag)),
        msg("assistant", "Read a/" + tag + ".py. It holds the retry loop."),
        msg("user", std::string(kOpen) + " Please read the next file."),
        call("b/" + tag + ".py"),
        result("b/" + tag + ".py", filler(1800, tag + "b")),
        msg("assistant", "Read b/" + tag + ".py. Nothing to change."),
        msg("user", "Always run the unit tests before you finish. Read c/" + tag + ".py now.")};
    return h;
}

std::string claude_instruction() {
    return "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools. Your task is to create a detailed summary of the "
           "conversation so far. " +
           filler(1700, "instruction Do NOT use tools. You must keep every user message.");
}

std::vector<Message> claude_resume(const std::string& summary, bool with_rule) {
    std::vector<Message> h = {msg("system", "You are a coding agent."),
                              msg("user",
                                  "This session is being continued from a previous conversation that ran out of "
                                  "context. Summary: " +
                                      summary + filler(1100, "summary")),
                              msg("assistant", with_rule ? "Done. I keep to the rules." : "Done."),
                              msg("user", "Continue with the next file.")};
    return h;
}

bool ledger_has(const Ledger& l, const std::string& text) {
    for (const auto& it : l.items()) {
        if (it.status == LedgerStatus::Active && it.text.contains(text)) return true;
    }
    return false;
}

void test_detection() {
    auto h = old_history("t");
    CHECK(!detect_client_compaction(h));

    auto req = h;
    req.push_back(msg("user", claude_instruction()));
    const auto cc = detect_client_compaction(req);
    CHECK(cc.kind == CompactionKind::Request && cc.agent == ClientAgent::ClaudeCode && !cc.separate);
    CHECK(cc.index == req.size() - 1);

    // The server merges adjacent user texts: the instruction starts after the user's own words
    auto merged = h;
    merged.back().content += "\n" + claude_instruction();
    const auto mc = detect_client_compaction(merged);
    CHECK(mc.kind == CompactionKind::Request && mc.split == h.back().content.size() + 1);
    CHECK(cc.split == 0);

    const auto resume = detect_client_compaction(claude_resume("x", false));
    CHECK(resume.kind == CompactionKind::Resume && resume.agent == ClientAgent::ClaudeCode && resume.index == 1);

    const std::vector<Message> pi_req = {msg("system", "You are a context summarization assistant. Do NOT continue."),
                                         msg("user", "<conversation>[User]: hi</conversation>")};
    const auto pr = detect_client_compaction(pi_req);
    CHECK(pr.kind == CompactionKind::Request && pr.agent == ClientAgent::Pi && pr.separate);
    const std::vector<Message> pi_resume = {
        msg("system", "s"),
        msg("user", "The conversation history before this point was compacted into the following summary: x")};
    CHECK(detect_client_compaction(pi_resume).kind == CompactionKind::Resume);

    const std::vector<Message> oc_resume = {msg("system", "s"), msg("user", "What did we do so far?"),
                                            msg("assistant", "Objective: x"),
                                            msg("user", "Continue if you have next steps.")};
    const auto oc = detect_client_compaction(oc_resume);
    CHECK(oc.kind == CompactionKind::Resume && oc.agent == ClientAgent::OpenCode && oc.span == 2);
    CHECK(detect_client_compaction({msg("system", "You are a context summarization agent. x"), msg("user", "t")})
              .separate);
    // The same words typed as the first message of a plain chat, with no assistant answer after: not a summary
    CHECK(!detect_client_compaction({msg("system", "s"), msg("user", "What did we do so far?")}));

    const auto junie =
        detect_client_compaction({msg("system", "You are a task step summarizer."), msg("user", "step")});
    CHECK(junie.kind == CompactionKind::Side && junie.agent == ClientAgent::Junie);
}

// A user who only quotes a marker loses nothing: no detection, nothing dropped, rules still extracted
void test_quoted_marker_is_inert() {
    SessionStore store(8, 6000);
    const SessionScope scope{1, "quote"};
    auto h = old_history("q");
    h.push_back(msg("assistant", "Read c/q.py."));
    h.push_back(msg("user",
                    "What does 'Your task is to create a detailed summary of the conversation so far' mean? "
                    "Never rename the file x/y.py."));
    CHECK(!detect_client_compaction(h));
    const Snapshot snap = store.observe(h, rough, scope);
    CHECK(!snap.client_resume && !snap.history_replaced && snap.hashes.size() == h.size());
    CHECK(ledger_has(snap.ledger, kRule));
    // A quoted resume marker in the middle of a history changes nothing either
    h.push_back(msg("assistant", "ok"));
    h.push_back(
        msg("user", "The conversation history before this point was compacted into the following summary: nope"));
    CHECK(!detect_client_compaction(h));
    CHECK(store.observe(h, rough, scope).hashes.size() == h.size());
}

// The captured shape: the instruction is the last user message of the running history
void test_claude_request_and_resume() {
    SessionStore store(8, 6000);
    const SessionScope scope{1, "cc:abc"};
    const auto h = old_history("t");
    const Snapshot before = store.observe(h, rough, scope);
    CHECK(ledger_has(before.ledger, kRule) && ledger_has(before.ledger, kDecision));

    // The hook takes the instruction out before observing; observing the bare history changes nothing
    const Snapshot again = store.observe(h, rough, scope);
    CHECK(again.id == before.id && again.ledger.items().size() == before.ledger.items().size());
    for (const auto& it : again.ledger.items()) CHECK(!it.text.contains("TEXT ONLY"));
    // Resume: history replaced by a summary that does not repeat the rule
    const auto resumed = claude_resume("The user wants the files read.", false);
    const Snapshot after = store.observe(resumed, rough, scope);
    CHECK(after.id == before.id && after.client_resume && after.history_replaced);
    CHECK(ledger_has(after.ledger, kRule) && ledger_has(after.ledger, kDecision) && ledger_has(after.ledger, kOpen));
    // The summary text is not mined for rules or goals
    for (const auto& it : after.ledger.items()) CHECK(!it.text.contains("This session is being continued"));

    // The guard puts the missing items into the head, once
    auto sent = resumed;
    const Ledger led = guard_ledger(after, resumed);
    const GuardResult g = guard_head(led, sent, 1, 800, rough);
    CHECK(g.missing >= 3 && g.added == g.missing && !g.block.empty());
    CHECK(sent[1].content.contains(kRule) && sent[1].content.contains(kDecision));
    CHECK(sent[1].content.contains("[turn 1]"));
    // Same inputs, same text: the prefix stays identical on the next request
    auto sent2 = resumed;
    guard_head(led, sent2, 1, 800, rough);
    CHECK(sent2[1].content == sent[1].content);
    // Nothing is added twice: a head that already holds the rule verbatim only gets the others
    auto has_rule = resumed;
    has_rule[1].content += " " + std::string(kRule);
    const GuardResult g2 = guard_head(led, has_rule, 1, 800, rough);
    CHECK(g2.missing == g.missing - 1 && !has_rule[1].content.contains(std::string("(rule): ") + kRule));
    // A paraphrase is not the rule: the verbatim check still adds it
    auto paraphrase = resumed;
    paraphrase[1].content += " Do not edit generated files in the build folder.";
    CHECK(guard_head(led, paraphrase, 1, 800, rough).missing == g.missing);
    // The budget bounds the block
    auto tight = resumed;
    const GuardResult g3 = guard_head(led, tight, 1, 25, rough);
    CHECK(g3.added < g.added);
    // The compaction request gets the ledger in front of the instruction, the instruction stays last
    auto request = h;
    request.push_back(msg("user", claude_instruction()));
    const size_t idx = request.size() - 1;
    Ledger ledger_with_hidden = before.ledger;
    ledger_with_hidden.add_or_update({LedgerKind::Rule, "", "Always answer in plain English.", {}, "", 1, true, false});
    const GuardResult gi = guard_instruction(ledger_with_hidden, request, idx, 800, rough);
    CHECK(gi.added == 1 && request[idx].content.contains("Always answer in plain English."));
    CHECK(request[idx].content.find("CRITICAL: Respond with TEXT ONLY.") >
          request[idx].content.find("Lookback ledger"));
}

std::vector<Message> pi_resume(const std::vector<Message>& old, size_t kept) {
    std::vector<Message> h = {old[0], msg("user",
                                          "The conversation history before this point was compacted into the following "
                                          "summary:\n<summary>Goal: read files.</summary>")};
    h.insert(h.end(), old.end() - static_cast<ptrdiff_t>(kept), old.end());
    h.push_back(msg("assistant", "Read c. Fine."));
    h.push_back(msg("user", "Next."));
    return h;
}

// pi sends no session ID: the kept messages find the session, and only that one
void test_pi_kept_run() {
    SessionStore store(8, 6000);
    const SessionScope scope{5, ""};
    const auto a = old_history("alpha");
    const auto b = old_history("beta");  // same starter shape, different content
    auto a_start = a;
    a_start[1].content = "Review this repo.";
    auto b_start = b;
    b_start[1].content = "Review this repo.";
    const Snapshot sa = store.observe(a_start, rough, scope);
    const Snapshot sb = store.observe(b_start, rough, scope);
    CHECK(sa.id != sb.id);

    const auto resumed_a = pi_resume(a_start, 5);
    const Snapshot ra = store.observe(resumed_a, rough, scope);
    CHECK(ra.id == sa.id && ra.history_replaced);
    CHECK(ledger_has(ra.ledger, kOpen));
    const Snapshot rb = store.observe(pi_resume(b_start, 5), rough, scope);
    CHECK(rb.id == sb.id);

    // Another tenant with identical messages never joins
    const Snapshot other = store.observe(resumed_a, rough, SessionScope{6, ""});
    CHECK(other.id != sa.id && other.id != sb.id);
    // Two kept messages or a different tail are not enough: a new session, nothing joined
    const Snapshot few = store.observe(pi_resume(a_start, 2), rough, scope);
    CHECK(few.id != sa.id && few.id != sb.id);
    // Two old sessions that both end with the kept run (a fork): ambiguous, so a new session
    SessionStore forks(8, 6000);
    auto f1 = a_start;
    auto f2 = a_start;
    f1[1].content = "Fork one.";
    f2[1].content = "Fork two.";
    forks.observe(f1, rough, scope);
    forks.observe(f2, rough, scope);
    const Snapshot fk = forks.observe(pi_resume(a_start, 5), rough, scope);
    CHECK(fk.id != 1 && fk.id != 2);
}

// An unknown agent: no marker, no key. A shorter history that opens with a long summary is a new chat
void test_unknown_client_fails_safe() {
    auto old = old_history("u");
    SessionStore keyed(8, 6000);
    SessionStore unkeyed(8, 6000);
    const std::vector<Message> replaced = {msg("system", "You are a coding agent."),
                                           msg("user", "Recap of the earlier work: " + filler(1500, "recap")),
                                           msg("assistant", "Understood."), msg("user", "Go on.")};
    const Snapshot k0 = keyed.observe(old, rough, SessionScope{1, "k"});
    const Snapshot k1 = keyed.observe(replaced, rough, SessionScope{1, "k"});
    CHECK(k1.id == k0.id && k1.history_replaced && !k1.client_resume);
    CHECK(ledger_has(k1.ledger, kRule));
    const Snapshot u0 = unkeyed.observe(old, rough, SessionScope{1, ""});
    const Snapshot u1 = unkeyed.observe(replaced, rough, SessionScope{1, ""});
    CHECK(u1.id != u0.id && !u1.history_replaced);
    CHECK(!ledger_has(u1.ledger, kRule));
}

// The last open section is archived and its rules reach the ledger; archived sections get model summaries
void test_archive_open_section_and_summaries() {
    SessionStore store(8, 6000);
    const SessionScope scope{1, "arc"};
    const auto h = old_history("z");
    store.observe(h, rough, scope);
    const Snapshot after = store.observe(claude_resume("Short.", false), rough, scope);
    CHECK(ledger_has(after.ledger, "Always run the unit tests before you finish."));
    CHECK(after.archive && after.archive->size() == 3);
    CHECK(after.archive->back().msgs.size() == 1);  // the open turn is a single user message

    CHECK(store.pending_sections() >= 3);
    auto work = store.next_work();
    // Live sections first; the archived ones follow
    for (int i = 0; i < 10 && work && !work->archived; i++) {
        SectionSummary live;
        live.text = "live";
        live.model = true;
        CHECK(store.store_summary(work->session, work->key, live, ""));
        work = store.next_work();
    }
    CHECK(work.has_value());
    if (!work) return;
    CHECK(work->archived && !work->msgs.empty());
    const size_t pending_now = store.pending_sections();
    SectionSummary sm;
    sm.text = "Retry loop in a/z.py";
    sm.model = true;
    const std::string diff =
        R"({"add":[{"kind":"fact","subject":"retry","text":"a/z.py holds the retry loop with limit 17","anchors":["a/z.py"]}],"section_summary":"Retry loop in a/z.py"})";
    CHECK(store.store_summary(work->session, work->key, sm, diff));
    CHECK(store.pending_sections() == pending_now - 1);
    const Snapshot s2 = store.observe(claude_resume("Short.", false), rough, scope);
    CHECK(ledger_has(s2.ledger, "retry loop with limit 17"));
    bool model_summary_kept = false;
    for (const auto& e : *s2.archive) model_summary_kept = model_summary_kept || (e.model && e.summary == sm.text);
    CHECK(model_summary_kept);
}

// The ledger reaches the disk at the first observe, and no raw text does
void test_persist_without_idle_summary() {
    const fs::path dir = fs::current_path() / "tmp_client_compact_cache";
    std::error_code ec;
    fs::remove_all(dir, ec);
    {
        PersistConfig cfg;
        cfg.dir = dir;
        auto persist = std::make_shared<PersistStore>(cfg);
        SessionStore store(8, 6000, default_archive_cap(), persist);
        auto h = old_history("p");
        h[3].content = "UNIQUE_RAW_TOOL_OUTPUT_MARKER " + h[3].content;
        const Snapshot s = store.observe(h, rough, SessionScope{9, "disk"});
        CHECK(!s.ledger.items().empty());
        size_t files = 0;
        for (const auto& e : fs::directory_iterator(dir)) {
            if (e.path().extension() != ".json") continue;
            files++;
            std::ifstream in(e.path(), std::ios::binary);
            const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            CHECK(!raw.contains("UNIQUE_RAW_TOOL_OUTPUT_MARKER"));
            CHECK(raw.contains("retry limit is 17"));
        }
        CHECK(files == 1);
    }
    {
        // Persistence off: nothing is written
        fs::remove_all(dir, ec);
        PersistConfig cfg;
        cfg.dir = dir;
        cfg.enabled = false;
        SessionStore store(8, 6000, default_archive_cap(), std::make_shared<PersistStore>(cfg));
        store.observe(old_history("p"), rough, SessionScope{9, "off"});
        CHECK(!fs::exists(dir));
    }
    fs::remove_all(dir, ec);
}

// Side requests of any agent do not push out a real session
void test_side_requests_do_not_evict() {
    SessionStore store(3, 6000);
    const Snapshot real = store.observe(old_history("real"), rough, SessionScope{1, "real"});
    for (int i = 0; i < 6; i++) {
        store.observe({msg("system", "Title the chat."), msg("user", "title request " + std::to_string(i))}, rough,
                      SessionScope{1, "side" + std::to_string(i)});
    }
    const Snapshot back = store.observe(old_history("real"), rough, SessionScope{1, "real"});
    CHECK(back.id == real.id && ledger_has(back.ledger, kRule));
}

// Agent notes inside user messages are not the user's words (real Claude Code first turns open with them)
void test_agent_reminders_are_not_rules() {
    SessionStore store(8, 6000);
    std::vector<Message> h = {msg("system", "s"),
                              msg("user",
                                  "<system-reminder>\nAs you answer, always use the following context: Never trust "
                                  "this.\n</system-reminder>\n"
                                  "Build the report page. Never touch vendor/ files."),
                              msg("assistant", "Started."),
                              msg("user", "<system-reminder>Note: you must not read that file.</system-reminder>"),
                              msg("assistant", "ok"),
                              msg("user", "Next step.")};
    const Snapshot snap = store.observe(h, rough, SessionScope{1, "rem"});
    CHECK(ledger_has(snap.ledger, "Never touch vendor/ files."));
    for (const auto& it : snap.ledger.items()) {
        CHECK(!it.text.contains("Never trust this") && !it.text.contains("must not read"));
    }
    CHECK(snap.ledger.items().front().kind == LedgerKind::Goal &&
          snap.ledger.items().front().text.find("Build the report page") == 0);
}

}  // namespace

int main() {
    try {
        test_detection();
        test_quoted_marker_is_inert();
        test_claude_request_and_resume();
        test_pi_kept_run();
        test_unknown_client_fails_safe();
        test_archive_open_section_and_summaries();
        test_persist_without_idle_summary();
        test_side_requests_do_not_evict();
        test_agent_reminders_are_not_rules();
        std::puts("client compaction tests passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "client compaction exception: %s\n", e.what());
        return 1;
    }
}
