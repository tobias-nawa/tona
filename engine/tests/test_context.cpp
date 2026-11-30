// Context module: sections, session store, evergreen list, ranking and the compaction rewrite
#include <algorithm>
#include <cmath>

#include "context/compactor.h"
#include "context/features.h"
#include "context/summary.h"
#include "tests/test_support.h"

namespace {

using namespace tona::context;

size_t chars4(const std::string& s) { return s.size() / 4 + 1; }

Message msg(const char* role, std::string content) { return {role, std::move(content), "", {}}; }

Message call(const char* tool, const char* key, const std::string& value) {
    Message m{"assistant", "", "", {}};
    m.calls.push_back({"id", tool, {{key, value}}});
    return m;
}

// A user turn with `steps` tool steps; each result is `size` characters long
void turn(std::vector<Message>& h, int n, int steps, size_t size) {
    h.push_back(msg("user", "task " + std::to_string(n) + ": change src/mod" + std::to_string(n) + ".cpp"));
    for (int s = 0; s < steps; s++) {
        h.push_back(call("Read", "file_path", "src/mod" + std::to_string(n) + ".cpp"));
        h.push_back(msg("tool", std::string(size, 'x') + " function_" + std::to_string(n) + "()"));
    }
    h.push_back(msg("assistant", "done with task " + std::to_string(n)));
}

std::vector<Message> history(int turns, size_t size = 800) {
    std::vector<Message> h{msg("system", "You are an agent.")};
    for (int i = 0; i < turns; i++) turn(h, i, 2, size);
    return h;
}

void hashes_of(const std::vector<Message>& h, std::vector<uint64_t>& hs, std::vector<size_t>& ts) {
    for (const auto& m : h) hs.push_back(hash_message(m)), ts.push_back(chars4(m.content) + 6);
}

void test_text() {
    const auto a =
        anchors("edit src/a/b.cpp:12:3 and call parse_header() or std::vector\nBuild error: undefined x", 10);
    EXPECT(a.size() >= 3);
    EXPECT(a[0] == "src/a/b.cpp");
    bool err = false;
    for (const auto& s : a) err = err || s.starts_with("Build error");
    EXPECT(err);
    EXPECT(terms("Hello, World_1 42 a").size() == 2);
    EXPECT(clip("abcdef", 3) == "abc...");
    EXPECT(clip_middle(std::string(1000, 'a'), 100, 100).contains("left out"));
}

void test_sections() {
    const auto h = history(4);
    std::vector<uint64_t> hs;
    std::vector<size_t> ts;
    hashes_of(h, hs, ts);
    const auto sec = split_sections(h, hs, ts, 1, 1000000);
    EXPECT(sec.size() == 4);
    for (size_t i = 0; i + 1 < sec.size(); i++) EXPECT(sec[i].closed && sec[i].last == sec[i + 1].first);
    EXPECT(!sec.back().closed);
    // A prefix of the history gives the same keys for the sections it closes
    std::vector<Message> p(h.begin(), h.begin() + (ptrdiff_t)sec[2].first + 3);
    std::vector<uint64_t> hp;
    std::vector<size_t> tp;
    hashes_of(p, hp, tp);
    const auto sp = split_sections(p, hp, tp, 1, 1000000);
    EXPECT(sp.size() == 3 && sp[0].key == sec[0].key && sp[1].key == sec[1].key);
    // Step boundaries inside a long loop keep a call with its results together
    const auto loop = split_sections(h, hs, ts, 1, 300);
    EXPECT(loop.size() > 4);
    for (const auto& s : loop) EXPECT(h[s.first].role != "tool");
}

void test_evergreen() {
    Evergreen e;
    EXPECT(e.apply("+ goal: ship the parser\n+ rule: never edit generated files\nnoise\n+ nokind: x") == 2);
    EXPECT(e.items().size() == 2 && e.items()[0].id == "E1");
    EXPECT(e.apply("~ E1: ship the parser and tests\n- E2\n- E9") == 2);
    // Nothing is deleted: E1 is superseded by E3, E2 is closed; the prompt shows only what is in force
    EXPECT(e.items().size() == 3 && e.current() == 1 && e.items()[0].status == "superseded" &&
           e.items()[0].link == "E3");
    EXPECT(e.items()[1].status == "closed" && e.items()[2].text == "ship the parser and tests");
    EXPECT(!e.render().contains("ship the parser\n") && e.render().contains("ship the parser and tests"));
    e.apply("+ open: " + std::string(300, 'o'));
    e.enforce_cap(100);
    EXPECT(e.current() == 1 && e.render().contains("[goal]"));  // the open item goes first
    // The model copies the listing form: "+ E4 [decision] text" and "+ [open] text" are adds, an unknown kind is not
    Evergreen f;
    EXPECT(f.apply("+ E4 [decision] use a table\n+ [open] write tests\n+ E5 [nokind] x\n+ E6 [rule]") == 2);
    EXPECT(f.items().size() == 2 && f.items()[0].id == "E1" && f.items()[0].kind == "decision");
    EXPECT(f.items()[1].text == "write tests");
}

void test_ledger_scope_duplicate_and_conflict() {
    Evergreen e;
    EXPECT(e.apply("+ decision: the header colour is blue\n+ decision: the header colour is blue.", "website", 3) == 1);
    EXPECT(e.apply("+ decision: the header colour is red", "app", 4) == 1);  // same subject, other scope: no conflict
    EXPECT(e.current() == 2 && e.items()[0].status == "current" && e.items()[1].status == "current");
    EXPECT(e.render().contains("(website) the header colour is blue") &&
           e.render().contains("(app) the header colour is red"));
    // Same scope, similar wording, other value: both stay, marked, the agent is told to ask
    EXPECT(e.apply("+ decision: the header colour is green", "website", 7) == 1);
    EXPECT(e.items()[0].status == "conflict" && e.items()[2].status == "conflict" && e.items()[0].link == "E3");
    EXPECT(e.render().contains("possible conflict with E3: ask the user"));
    EXPECT(e.items()[0].history.size() == 2 && e.listing().contains("E1 [decision] (website)"));
    // The explicit replace of the model works on a conflicting entry too, and it keeps the scope
    EXPECT(e.apply("~ E3: the header colour is green, final", "", 9) == 1);
    EXPECT(e.items()[2].status == "superseded" && e.items()[3].scope == "website" && e.items()[3].turn == 9);
    EXPECT(e.items()[0].status == "current" && e.items()[0].link.empty());
}

void test_ledger_scope_prefix_shown_once() {
    Evergreen f;
    // The model copies the "(scope) " prefix of the listing into the text: shown once
    EXPECT(f.apply("+ rule: (docs) never use tabs", "docs", 5) == 1 && f.render().contains("(docs) never use tabs"));
    EXPECT(!f.render().contains("(docs) (docs)"));
}

void test_summary_parse() {
    const auto r =
        parse_summary("SUMMARY\nChanged src/a.cpp to fix the parser bug.\nEVERGREEN\n+ decision: use a table\n");
    EXPECT(r.ok && r.text.contains("src/a.cpp"));
    EXPECT(r.edits.contains("decision"));
    EXPECT(!parse_summary("nothing useful").ok);
    EXPECT(parse_summary("SUMMARY\nA long enough summary text here.\nEVERGREEN\nNONE").edits.empty());
    std::vector<Message> sec{msg("user", "fix it"), call("Edit", "file_path", "src/a.cpp"), msg("tool", "ok"),
                             call("Read", "file_path", "src/b.cpp"), msg("tool", "Error: boom happened")};
    const std::string t = artifact_trail(sec);
    EXPECT(t.contains("Files edited: src/a.cpp"));
    EXPECT(t.contains("Files read: src/b.cpp"));
    EXPECT(t.contains("boom"));
    const auto req = summary_request(sec, "", 4000);
    EXPECT(req.size() == 2 && req[1].content.contains("[call] Edit"));
}

void test_rank() {
    const auto s = bm25({"fix the parser grammar", "database migration script", "parser tests"}, "parser grammar");
    EXPECT(s[0] == 1.0 && s[1] == 0.0 && s[2] > 0 && s[2] < 1);
    // Demand: a later assistant call names a path of section 0; a tool message naming a path of section 1 does not
    std::vector<Message> m{msg("user", "a"),
                           msg("tool", "in src/old.cpp"),
                           msg("user", "b"),
                           msg("tool", "in src/other.cpp"),
                           msg("user", "c"),
                           call("Read", "file_path", "src/old.cpp"),
                           msg("tool", "src/other.cpp again")};
    std::vector<uint64_t> hs;
    std::vector<size_t> ts;
    hashes_of(m, hs, ts);
    const auto sec = split_sections(m, hs, ts, 0, 100000);
    std::vector<Candidate> c(2);
    c[0].section = 0, c[0].items = {"src/old.cpp"};
    c[1].section = 1, c[1].items = {"src/other.cpp"};
    const auto ev = demand_events(m, sec, c, 6);
    EXPECT(ev[0] > 0 && ev[1] == 0);
}

CompactParams params(size_t n_ctx) {
    CompactParams p;
    p.n_ctx = n_ctx;
    return p;
}

bool has(const std::vector<Message>& msgs, const std::string& needle) {
    for (const auto& m : msgs)
        if (m.content.contains(needle)) return true;
    return false;
}

// Observes the history and compacts; stores the frozen head like the server does
Compacted step(SessionStore& st, const std::vector<Message>& h, size_t n_ctx) {
    const Snapshot snap = st.observe(h, chars4);
    Compacted c = compact(snap, h, 100, params(n_ctx), chars4);
    if (c.recall_changed && !c.fresh) st.set_recalled(snap.id, c.recalled);
    if (c.fresh) st.set_frozen(snap.id, c.frozen);
    return c;
}

void test_compact_stable_head() {
    SessionStore st(4, 1000000);
    std::vector<Message> h = history(10);
    EXPECT(!step(st, h, 100000).rewritten);  // small: untouched
    const Compacted a = step(st, h, 2000);
    EXPECT(a.fresh && a.rewritten && a.sections_old > 0);
    EXPECT(a.msgs[0].role == "system" && a.msgs[1].role == "user" && a.msgs[1].content.contains("Context compacted"));
    EXPECT(a.msgs[2].role == "assistant");  // acknowledgement before a user turn
    EXPECT(a.msgs.back().content == h.back().content);
    EXPECT(a.msgs.size() < h.size());
    // The next request of the session carries the identical head
    turn(h, 10, 2, 800);
    const Compacted b = step(st, h, 2000);
    EXPECT((b.rewritten && !b.fresh) || b.fresh);
    EXPECT(b.msgs[1].content == a.msgs[1].content || b.fresh);
    // The sections the model summarized come before digests and appear in the head
    const auto work = st.next_work();
    EXPECT(work.has_value());
    if (!work) return;
    EXPECT(!work->msgs.empty());
    EXPECT(st.store_summary(work->session, work->key, {"MODEL SUMMARY of the first section.", 9, 4, true, ""},
                            "+ goal: g", 4000));
    EXPECT(st.pending_sections() > 0 && st.sessions() == 1);
    st.clear();
    EXPECT(st.sessions() == 0);
}

void test_digest_fold_and_render() {
    SessionStore st(4, 1000000);
    const std::vector<Message> h = history(10);
    st.observe(h, chars4);
    EXPECT(!st.next_digest_work());  // no summary yet: nothing to fold
    const auto w1 = st.next_work();
    EXPECT(w1.has_value());
    if (!w1) return;
    st.store_summary(w1->session, w1->key, {"FIRST SUMMARY", 3, 3, true, ""}, "NONE", 4000);
    const auto d1 = st.next_digest_work();
    EXPECT(d1 && d1->digest.empty() && d1->section_summary == "FIRST SUMMARY" && d1->sections == 1);
    if (!d1) return;
    st.store_digest(d1->session, "OVERVIEW A", d1->sections);
    EXPECT(!st.next_digest_work());  // the second section has no summary yet: folded in order
    const auto w2 = st.next_work();
    if (!w2) return;
    st.store_summary(w2->session, w2->key, {"SECOND SUMMARY", 3, 3, true, ""}, "NONE", 4000);
    const auto d2 = st.next_digest_work();
    EXPECT(d2 && d2->digest == "OVERVIEW A" && d2->sections == 2);
    // The overview goes into the context message only when the share is on
    CompactParams on = params(2000), off = params(2000);
    on.digest_frac = 0.3, off.digest_frac = 0;
    EXPECT(CompactParams{}.digest_frac == 0.25);  // the share is part of the design, not an ablation
    const Snapshot snap = st.observe(h, chars4);
    EXPECT(compact(snap, h, 100, on, chars4).msgs[1].content.contains("OVERVIEW A"));
    EXPECT(!compact(snap, h, 100, off, chars4).msgs[1].content.contains("OVERVIEW A"));
    EXPECT(digest_request("", "x", 90)[0].content.contains("At most 90 words"));
    // Summaries are contextual: the request asks for the scope line and carries the opening of the section before
    const std::vector<Message> sec{msg("user", "fix it"), msg("assistant", "done")};
    const auto ctx = summary_request(sec, "", 4000, "Fixed the parser.");
    EXPECT(ctx[0].content.contains("Scope:") && ctx[1].content.contains("Fixed the parser."));
    EXPECT(scope_of("Scope: website > start page\nText", sec) == "website > start page");
    EXPECT(scope_of("no scope line", {call("Edit", "file_path", "tools/tests/x.py")}) == "tests");
    EXPECT(scope_of("", sec).empty());
    const auto first = st.next_work();
    EXPECT(!first || first->previous.contains("SECOND SUMMARY"));
}

void test_compact_history_diverges() {
    SessionStore st(4, 1000000);
    std::vector<Message> h = history(10);
    const Compacted a = step(st, h, 2000);
    EXPECT(a.fresh);
    // The harness edited an old message (its own compaction): the frozen head no longer applies
    h[3].content += " edited";
    const Compacted b = step(st, h, 100000);
    EXPECT(!b.rewritten);
    EXPECT(b.msgs.size() == h.size());
}

void test_ranking_prefers_relevant() {
    SessionStore st(4, 1000000);
    std::vector<Message> h = history(12);
    h[1].content = "task 0: rewrite the zebra allocator in src/zebra.cpp";
    h.push_back(msg("user", "back to the zebra allocator: continue with src/zebra.cpp"));
    const Snapshot snap = st.observe(h, chars4);
    CompactParams p = params(1500);
    p.summary_frac = 0.12;  // room for only a few sections
    const Compacted c = compact(snap, h, 100, p, chars4);
    EXPECT(c.fresh && c.sections_kept < c.sections_old);
    EXPECT(c.msgs[1].content.contains("zebra"));
    p.ranking = false;
    const Compacted n = compact(snap, h, 100, p, chars4);
    EXPECT(!n.msgs[1].content.contains("zebra"));  // newest first drops the old task
}

void test_tool_pairs_whole() {
    SessionStore st(4, 400);
    std::vector<Message> h = history(8, 1200);
    const Compacted c = step(st, h, 2500);
    EXPECT(c.fresh);
    size_t i = 0;
    while (i < c.msgs.size() && (c.msgs[i].role == "system")) i++;
    EXPECT(c.msgs[i].role == "user");
    for (size_t k = i + 1; k < c.msgs.size(); k++)
        if (c.msgs[k].role == "tool") EXPECT(c.msgs[k - 1].role == "assistant" || c.msgs[k - 1].role == "tool");
}

// A topic from turn 3 is compacted away (the head has room for few sections), then the user returns to it
void test_recall_returns() {
    SessionStore st(4, 1000000);
    std::vector<Message> h = history(12);
    const size_t zebra = 1 + 3 * 6;  // first message of turn 3 (a turn has 1 + 2 * 2 + 1 = 6 messages)
    EXPECT(h[zebra].role == "user");
    h[zebra].content = "task 3: the zebra allocator signs blocks with salt_x93k";
    Snapshot snap = st.observe(h, chars4);
    CompactParams p = params(1500);
    p.summary_frac = 0.05;
    Compacted c = compact(snap, h, 100, p, chars4);
    EXPECT(c.fresh && !has(c.msgs, "salt_x93k"));
    st.set_frozen(snap.id, c.frozen);
    // Unrelated request: nothing comes back
    h.push_back(msg("user", "now rename a variable in src/mod2.cpp"));
    snap = st.observe(h, chars4);
    c = compact(snap, h, 100, p, chars4);
    EXPECT(c.rewritten && c.recalled.keys.empty() && !has(c.msgs, "Recalled context"));
    // The return: the block sits between head and tail and carries the original text
    h.push_back(msg("assistant", "ok"));
    h.push_back(msg("user", "back to the zebra allocator: which salt_x93k signs the blocks?"));
    snap = st.observe(h, chars4);
    c = compact(snap, h, 100, p, chars4);
    EXPECT(c.recall_changed && c.recalled.keys.size() == 1 && has(c.msgs, "salt_x93k"));
    size_t at = 0;
    while (at < c.msgs.size() && !c.msgs[at].content.contains("Recalled context")) at++;
    EXPECT(at > 1 && at + 1 < c.msgs.size() && c.msgs[at].role == "user");
    EXPECT(c.msgs[1].content.contains("Context compacted"));  // the head is untouched
    st.set_recalled(snap.id, c.recalled);
    // The block stays for the next request of the turn and does not change
    h.push_back(msg("assistant", "checking"));
    h.push_back(msg("tool", "result"));
    snap = st.observe(h, chars4);
    const Compacted d = compact(snap, h, 100, p, chars4);
    EXPECT(!d.recall_changed && d.recalled.text == c.recalled.text);
}

// The harness drops its old history: the sections that fell out stay in the archive and can still come back
void test_archive_recall() {
    SessionStore st(4, 1000000);
    std::vector<Message> h = history(8);
    const size_t zebra = 1 + 4 * 6;
    h[zebra].content = "task 4: the zebra allocator signs blocks with salt_x93k";
    st.observe(h, chars4);
    // The harness keeps system, first turn and a short new tail
    std::vector<Message> h2(h.begin(), h.begin() + 8);
    turn(h2, 20, 1, 100);
    h2.push_back(msg("user", "back to the zebra allocator: which salt_x93k signs the blocks?"));
    const Snapshot snap = st.observe(h2, chars4);
    EXPECT(snap.archive && !snap.archive->empty());
    const Compacted c = compact(snap, h2, 100, params(100000), chars4);
    EXPECT(c.rewritten && c.recalled.keys.size() == 1 && has(c.msgs, "salt_x93k"));
    EXPECT(c.msgs[0].role == "system");
}

// Sections: 0 reads a file and states a rule, 1 edits the file (so 0 is stale), 2 has a failing test no later section
// clears, 3 only lists
void test_features() {
    std::vector<Message> h{msg("system", "s")};
    h.push_back(msg("user", "Never touch vendor/. Read ledger/a.py please."));
    h.push_back(call("Read", "file_path", "ledger/a.py"));
    h.push_back(msg("tool", "def f(): pass"));
    h.push_back(msg("assistant", "read it"));
    h.push_back(msg("user", "now edit ledger/a.py"));
    h.push_back(call("Edit", "file_path", "ledger/a.py"));
    h.push_back(msg("tool", "ok"));
    h.push_back(msg("assistant", "Decision: keep it simple."));
    h.push_back(msg("user", "run the tests"));
    Message bash = call("Bash", "command", "pytest -q");
    h.push_back(bash);
    h.push_back(msg("tool", "FAILED tests/test_a.py\nE   KeyError: 'x'\n1 failed"));
    h.push_back(msg("assistant", "failing"));
    h.push_back(msg("user", "list the files"));
    h.push_back(call("Bash", "command", "ls ledger"));
    h.push_back(msg("tool", "a.py b.py"));
    std::vector<uint64_t> hs;
    std::vector<size_t> ts;
    hashes_of(h, hs, ts);
    const auto sec = split_sections(h, hs, ts, 1, 1000000);
    EXPECT(sec.size() == 4);
    const HistoryIndex idx(h, sec);
    const auto f0 = idx.features(0), f1 = idx.features(1), f2 = idx.features(2), f3 = idx.features(3);
    EXPECT(f0.importance > f3.importance);     // a user rule beats a listing
    EXPECT(f0.stale > 0.9 && f1.stale < 0.1);  // the read before the edit is overwritten, the edit is not
    // research/79 section 1: refetch is the share of the section's text that is output of reads and listings. Section
    // 0: 13 of 65 characters (the user's 45 and the assistant's 7 count too), section 3: 9 of 23, section 2 (pytest):
    // none
    EXPECT(std::abs(f0.refetch - 13.0 / 65.0) < 1e-9 && std::abs(f3.refetch - 9.0 / 23.0) < 1e-9 && f2.refetch == 0);
    EXPECT(f2.open == 1 && f1.open == 0 && f0.open == 0);  // the failing test stays open
}

// A later statement that replaces a value marks the section that held the old one as stale, not its own section
void test_stale_reversal() {
    std::vector<Message> h{msg("system", "s")};
    std::string filler;  // more than 40 anchors before the one that is replaced later
    for (int i = 0; i < 60; i++) filler += " src/file" + std::to_string(i) + ".cpp";
    h.push_back(msg("user", "Look at" + filler + ". Use rates_ab12cd.csv for the exchange rates."));
    h.push_back(msg("assistant", "ok, rates_ab12cd.csv it is"));
    h.push_back(msg("user", "now something else"));
    h.push_back(call("Edit", "file_path", "ledger/rules.py"));
    h.push_back(msg("tool", "ok"));
    h.push_back(
        msg("assistant", "Reversal: rates now come from rates_ff00ee.json, not from rates_ab12cd.csv any more."));
    h.push_back(msg("user", "edit ledger/rules.py again"));
    h.push_back(call("Edit", "file_path", "ledger/rules.py"));
    h.push_back(msg("tool", "ok"));
    std::vector<uint64_t> hs;
    std::vector<size_t> ts;
    hashes_of(h, hs, ts);
    const auto sec = split_sections(h, hs, ts, 1, 1000000);
    EXPECT(sec.size() == 3);
    const HistoryIndex idx(h, sec);
    EXPECT(idx.features(0).stale == 1);    // names the replaced file
    EXPECT(idx.features(1).stale == 0.5);  // holds the reversal; its file is edited again, which counts half
    EXPECT(idx.features(2).stale == 0);
}

// Value per token and redundancy: a small section beats a big one, a copy of a chosen section stays out
void test_selection() {
    std::vector<Candidate> c(3);
    c[0].section = 0, c[0].summary = "alpha beta gamma delta epsilon", c[0].tokens = 400;
    c[1].section = 1, c[1].summary = "alpha beta gamma delta epsilon", c[1].tokens = 100;  // copy of 0, smaller
    c[2].section = 2, c[2].summary = "completely different words here", c[2].tokens = 100;
    std::vector<RankedSection> ranked(3);
    for (size_t i = 0; i < 3; i++) ranked[i].section = i, ranked[i].score = 1.0 - 0.1 * (double)i;
    RankWeights w;
    w.mmr = 1.0;
    auto chosen = select_by_value(ranked, c, 1000, w);
    EXPECT(chosen.size() == 2 && chosen[0] == 1 && chosen[1] == 2);  // the copy (0) is penalized below zero value
    w.mmr = 0;
    EXPECT(select_by_value(ranked, c, 1000, w).size() == 3);
    ranked[2].score = 0.8;
    w.knapsack = false;
    chosen = select_by_value(ranked, c, 500, w);
    EXPECT(chosen[0] == 0);
    EXPECT(select_by_value(ranked, c, 50, w).empty());
}

// Edge cases: nothing to compact, session eviction, a rating out of range, identical input gives an identical head
void test_edges() {
    SessionStore st(2, 1000000);
    const std::vector<Message> only_system{msg("system", "You are an agent.")};
    EXPECT(!step(st, only_system, 100).rewritten);
    for (int i = 0; i < 3; i++) {
        std::vector<Message> h{msg("system", "agent " + std::to_string(i))};
        turn(h, i, 1, 100);
        step(st, h, 100000);
    }
    EXPECT(st.sessions() == 2);  // the least recently seen session went
    EXPECT(parse_summary("SUMMARY\nA long enough summary text here.\nIMPORTANCE: 9\n").rating == 0);
    EXPECT(parse_summary("SUMMARY\nA long enough summary text here.\nIMPORTANCE: 4\n").rating == 4);
    SessionStore a(4, 1000000), b(4, 1000000);
    const std::vector<Message> h = history(10);
    EXPECT(step(a, h, 2000).msgs[1].content == step(b, h, 2000).msgs[1].content);
}

}  // namespace

int main() {
    return tona::test::run("test_context", [] {
        test_text();
        test_sections();
        test_evergreen();
        test_ledger_scope_duplicate_and_conflict();
        test_ledger_scope_prefix_shown_once();
        test_summary_parse();
        test_rank();
        test_compact_stable_head();
        test_digest_fold_and_render();
        test_compact_history_diverges();
        test_ranking_prefers_relevant();
        test_tool_pairs_whole();
        test_recall_returns();
        test_archive_recall();
        test_features();
        test_stale_reversal();
        test_selection();
        test_edges();
    });
}
