// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Forgetting a ledger item erases it, and values that look like secrets never enter the ledger.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "context/extractor.h"
#include "context/ledger/ledger.h"
#include "context/session/persist.h"
#include "context/session/session.h"
#include "context/summary.h"

namespace {

using namespace tona::context;
namespace fs = std::filesystem;

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr)

size_t rough_tokens(const std::string& s) { return (s.size() + 3) / 4; }

struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& tag) {
        path = fs::current_path() / ("tmp_ledger_privacy_" + tag);
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

std::string hex_fp(uint64_t fp) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << fp;
    return oss.str();
}

std::string read_all(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string dir_text(const fs::path& dir) {
    std::string all;
    for (const auto& e : fs::directory_iterator(dir)) all += read_all(e.path());
    return all;
}

const char* kSentence = "Decision: store audit logs in audit_v2.log.";

std::vector<Message> history(size_t extra) {
    std::vector<Message> msgs = {
        {"system", "System.", "", {}},
        {"user", "Rule: never modify legacy_db.sql.", "", {}},
        {"assistant", kSentence, "", {}},
        {"user", "Next step.", "", {}},
    };
    for (size_t i = 0; i < extra; i++) msgs.push_back({"assistant", "Working on step " + std::to_string(i), "", {}});
    return msgs;
}

// Forget erases the item, not only hides it; the client sends the sentence again with every request and it stays gone.
void test_forget_erases_and_stays_gone() {
    TempDir tmp("forget");
    auto persist = std::make_shared<PersistStore>(PersistConfig{true, tmp.path});
    SessionStore store(4, 20, 4 << 20, persist);
    (void)store.observe(history(0), rough_tokens);
    auto sessions = store.ledger_sessions();
    CHECK(sessions.size() == 1);
    std::string id;
    for (const auto& it : sessions[0].ledger.items()) {
        if (it.text.contains("audit_v2.log")) id = it.id;
    }
    CHECK(!id.empty());
    const std::string sid = hex_fp(sessions[0].fingerprint);
    CHECK(dir_text(tmp.path).contains("audit_v2.log"));

    CHECK(store.mutate_ledger_item(sid, id, LedgerAction::Forget).ok);
    const auto live = store.ledger_sessions();
    CHECK(!live[0].ledger.to_json().dump().contains("audit_v2"));
    CHECK(!dir_text(tmp.path).contains("audit_v2"));  // rewritten at once
    const LedgerItem* tomb = live[0].ledger.find(id);
    CHECK(tomb != nullptr && tomb->status == LedgerStatus::Resolved && tomb->text.empty() && tomb->anchors.empty() &&
          tomb->subject.empty());

    // The same history again, with one more message: extraction must not bring the sentence back
    (void)store.observe(history(1), rough_tokens);
    (void)store.observe(history(2), rough_tokens);
    const auto again = store.ledger_sessions();
    CHECK(!again[0].ledger.to_json().dump().contains("audit_v2"));
    CHECK(!again[0].ledger.render().contains("audit_v2"));
    CHECK(!dir_text(tmp.path).contains("audit_v2"));
    CHECK(again[0].ledger.render().contains("legacy_db.sql"));  // other items stay

    // A fresh process: the tombstone lives on disk, the sentence does not
    SessionStore cold(4, 20, 4 << 20, persist);
    (void)cold.observe(history(3), rough_tokens);
    CHECK(!cold.ledger_sessions()[0].ledger.to_json().dump().contains("audit_v2"));
}

// A forgotten sentence leaves the section summaries too.
void test_forget_scrubs_summaries() {
    TempDir tmp("summary");
    auto persist = std::make_shared<PersistStore>(PersistConfig{true, tmp.path});
    SessionStore store(4, 20, 4 << 20, persist);
    std::vector<Message> msgs = history(0);
    for (int i = 0; i < 8; i++) {
        msgs.push_back({"user", "Question " + std::to_string(i) + " " + std::string(300, 'q'), "", {}});
        msgs.push_back({"assistant", "Answer " + std::to_string(i) + " " + std::string(300, 'a'), "", {}});
    }
    (void)store.observe(msgs, rough_tokens);
    bool stored = false;
    while (const auto w = store.next_work()) {
        SectionSummary sm{std::string("Earlier: ") + kSentence + "\nOther line stays.", 0, true, "", ""};
        stored = store.store_summary(w->session, w->key, std::move(sm), "") || stored;
    }
    CHECK(stored);
    CHECK(dir_text(tmp.path).contains("audit_v2.log"));
    const auto sessions = store.ledger_sessions();
    std::string id;
    for (const auto& it : sessions[0].ledger.items()) {
        if (it.text.contains("audit_v2.log")) id = it.id;
    }
    CHECK(!id.empty());
    CHECK(store.mutate_ledger_item(hex_fp(sessions[0].fingerprint), id, LedgerAction::Forget).ok);
    CHECK(!dir_text(tmp.path).contains("audit_v2"));
}

// A section is summarized in chunks; finished chunks survive until the section is complete, and a forget drops the
// chunk that holds the sentence.
void test_chunked_summary_keeps_finished_chunks() {
    std::vector<Message> sec;
    sec.reserve(6);
    for (int i = 0; i < 6; i++) sec.push_back({"user", std::string(400, 'x'), "", {}});
    const auto whole = section_chunks(sec, 0, rough_tokens);
    CHECK(whole.size() == 1 && whole[0] == std::make_pair(size_t{0}, size_t{6}));
    const auto parts = section_chunks(sec, 250, rough_tokens);  // a message is about 106 tokens
    CHECK(parts.size() == 3);
    size_t at = 0;
    for (const auto& [first, last] : parts) {
        CHECK(first == at && last > first);
        at = last;
    }
    CHECK(at == sec.size());

    TempDir tmp("chunks");
    auto persist = std::make_shared<PersistStore>(PersistConfig{true, tmp.path});
    SessionStore store(4, 20, 4 << 20, persist);
    std::vector<Message> msgs = history(0);
    for (int i = 0; i < 8; i++) {
        msgs.push_back({"user", "Question " + std::to_string(i) + " " + std::string(300, 'q'), "", {}});
        msgs.push_back({"assistant", "Answer " + std::to_string(i) + " " + std::string(300, 'a'), "", {}});
    }
    (void)store.observe(msgs, rough_tokens);
    const auto work = store.next_work();
    CHECK(work.has_value());
    if (!work.has_value()) std::abort();
    const std::string d1 =
        R"({"add":[{"kind":"fact","text":"Chunk one fact retry_limit_41"}],"section_summary":"One."})";
    const std::string d2 = std::string(R"({"add":[{"kind":"fact","text":"Chunk two fact )") + kSentence +
                           R"("}],"section_summary":"Two."})";
    CHECK(store.partial_chunks(work.value().session, work.value().key, 3).empty());
    store.add_partial_chunk(work.value().session, work.value().key, 3, d1);
    store.add_partial_chunk(work.value().session, work.value().key, 3, d2);
    CHECK(store.partial_chunks(work.value().session, work.value().key, 3).size() == 2);
    CHECK(store.partial_chunks(work.value().session, work.value().key, 4).empty());  // another plan: nothing counts

    // Forget of a sentence that sits in the second chunk drops that chunk, the first stays
    const auto sessions = store.ledger_sessions();
    CHECK(!sessions.empty());
    std::string id;
    for (const auto& it : sessions[0].ledger.items()) {
        if (it.text.contains("audit_v2.log")) id = it.id;
    }
    CHECK(!id.empty());
    CHECK(store.mutate_ledger_item(hex_fp(sessions[0].fingerprint), id, LedgerAction::Forget).ok);
    CHECK(store.partial_chunks(work.value().session, work.value().key, 3).size() == 1);

    // The summary of the finished section applies every diff of its chunks
    store.add_partial_chunk(work.value().session, work.value().key, 3, d2);
    SectionSummary sm{"One.\nTwo.", 0, true, "", ""};
    const std::vector<std::string> outs = {d1, R"({"add":[{"kind":"fact","text":"Chunk two fact port_9143"}]})"};
    CHECK(store.store_summary_parts(work.value().session, work.value().key, sm, outs));
    CHECK(store.partial_chunks(work.value().session, work.value().key, 3).empty());
    const std::string ledger = store.ledger_sessions()[0].ledger.render();
    CHECK(ledger.contains("retry_limit_41") && ledger.contains("port_9143"));
}

// The search words of the chunks of one section merge: no duplicates, a count limit, a secret check of the merged list,
// and a forget removes the words that sit inside the erased sentence.
void test_search_words_of_chunks() {
    std::vector<std::string> words = {"retries"};
    merge_search_words(words, {"Retries", "backoff", "limit"});
    CHECK((words == std::vector<std::string>{"retries", "backoff", "limit"}));
    std::vector<std::string> many;
    many.reserve(40);
    for (int i = 0; i < 40; i++) many.push_back("w" + std::to_string(i));
    merge_search_words(words, many);
    merge_search_words(words, {"later"});
    CHECK(words.size() == kMaxSummarySearchWords);
    CHECK(std::find(words.begin(), words.end(), "later") == words.end());
    std::vector<std::string> split = {"api_key"};  // harmless alone, a secret once joined with the next chunk's word
    merge_search_words(split, {"=sk-ABCDEFGHIJKLMNOPQRSTUVWX"});
    CHECK(split.empty());

    TempDir tmp("words_en");
    auto persist = std::make_shared<PersistStore>(PersistConfig{true, tmp.path});
    SessionStore store(4, 20, 4 << 20, persist);
    std::vector<Message> msgs = history(0);
    for (int i = 0; i < 8; i++) {
        msgs.push_back({"user", "Question " + std::to_string(i) + " " + std::string(300, 'q'), "", {}});
        msgs.push_back({"assistant", "Answer " + std::to_string(i) + " " + std::string(300, 'a'), "", {}});
    }
    (void)store.observe(msgs, rough_tokens);
    const auto work = store.next_work();
    CHECK(work.has_value());
    if (!work.has_value()) std::abort();
    const std::string d1 =
        R"({"add":[{"kind":"fact","text":"Chunk one fact retry_limit_41"}],"section_summary":"One.",)"
        R"("words_en":["retry_limit_41","backoff"]})";
    const std::string d2 = std::string(R"({"add":[{"kind":"fact","text":"Chunk two fact )") + kSentence +
                           R"("}],"section_summary":"Two.","words_en":["backoff","audit_v2.log","spool"]})";
    SectionSummary sm{"One.\nTwo.", 0, true, "", ""};
    CHECK(store.store_summary_parts(work.value().session, work.value().key, sm, {d1, d2}));
    const std::string disk = dir_text(tmp.path);
    CHECK(disk.contains("retry_limit_41") && disk.contains("spool") && disk.contains("audit_v2.log"));
    CHECK(disk.find("backoff") == disk.rfind("backoff") || disk.find("\"backoff\"") == disk.rfind("\"backoff\""));

    const auto sessions = store.ledger_sessions();
    std::vector<std::string> ids;
    for (const auto& it : sessions[0].ledger.items()) {
        if (it.text.contains("audit_v2.log")) ids.push_back(it.id);
    }
    CHECK(!ids.empty());
    for (const auto& id : ids) {
        CHECK(store.mutate_ledger_item(hex_fp(sessions[0].fingerprint), id, LedgerAction::Forget).ok);
    }
    const std::string after = dir_text(tmp.path);
    CHECK(!after.contains("audit_v2"));
    CHECK(after.contains("spool"));
}

// A store written before the words existed loads; the words of a damaged file stay within the bounds of a section
void test_store_without_words_loads() {
    TempDir tmp("nowords");
    PersistStore persist(PersistConfig{true, tmp.path});
    std::unordered_map<uint64_t, SectionSummary> sums;
    sums[1] = SectionSummary{"Old summary.", 0, true, "", ""};
    sums[2] = SectionSummary{"New summary.", 0, true, "", ""};
    for (size_t i = 0; i < 5 * kMaxSummarySearchWords; i++) sums[2].search_words.push_back("w" + std::to_string(i));
    sums[2].search_words.emplace_back(kMaxSearchWordBytes + 1, 'z');
    Ledger ledger;
    CHECK(persist.save(77, sums, ledger));
    std::unordered_map<uint64_t, SectionSummary> back;
    Ledger loaded;
    CHECK(persist.load(77, back, loaded));
    CHECK(back.size() == 2 && back[1].text == "Old summary." && back[1].search_words.empty());
    CHECK(back[2].text == "New summary." && back[2].search_words.size() == kMaxSummarySearchWords);
    CHECK(dir_text(tmp.path).contains("Old summary."));
}

std::vector<Message> edit_result(const std::string& result) {
    Message call{"assistant", "", "", {}};
    call.calls.push_back({"c1", "Edit", json{{"file_path", "config.py"}}});
    Message res{"tool", result, "", {}};
    res.call_id = "c1";
    return {{"user", "Change the config.", "", {}}, call, res};
}

std::string ledger_text(const Ledger& l) { return l.to_json().dump(); }

// Assignments in the output of an edit tool become facts, except for secrets.
void test_secrets_never_enter_the_ledger() {
    Ledger l;
    extract_section(edit_result("API_KEY = " + std::string("sk-") +
                                "live-9f8e7d6c5b4a39281706f5e4d3c2b1a0\n"
                                "DB_PASSWORD = hunter2hunter2\n"
                                "GITHUB_TOKEN = " +
                                std::string("ghp") +
                                "_abcdefghijklmnopqrstuvwxyz0123456789\n"
                                "AWS_ID = " +
                                std::string("AKIA") +
                                "IOSFODNN7EXAMPLE\n"
                                "export STRIPE_SECRET=" +
                                std::string("rk_") +
                                "live_00112233445566778899\n"
                                "RETRY_LIMIT = 250\n"),
                    1, l);
    const std::string all = ledger_text(l);
    CHECK(!all.contains("sk-live"));
    CHECK(!all.contains("hunter2"));
    CHECK(!all.contains("ghp_abc"));
    CHECK(!all.contains("" + std::string("AKIA") + "IOSFODNN7EXAMPLE"));
    CHECK(!all.contains("rk_live"));
    CHECK(all.contains("RETRY_LIMIT"));  // ordinary assignments still work

    // No kind of item takes them, also from the model diff
    Ledger m;
    m.add_or_update({LedgerKind::Fact,
                     "",
                     "The token is " + std::string("ghp") + "_abcdefghijklmnopqrstuvwxyz0123456789",
                     {},
                     "",
                     1});
    m.add_or_update({LedgerKind::Decision, "", "Use password = hunter2hunter2 for the database", {}, "", 1});
    m.add_or_update({LedgerKind::Rule,
                     "",
                     "Key " + std::string("sk-") + "live-9f8e7d6c5b4a39281706f5e4d3c2b1a0 is the live key",
                     {},
                     "",
                     1});
    CHECK(!ledger_text(m).contains("ghp_abc"));
    CHECK(!ledger_text(m).contains("hunter2"));
    CHECK(!ledger_text(m).contains("sk-live"));
    CHECK(!m.add_or_update({LedgerKind::Fact, "", "The cache directory is work/cache.", {}, "", 1}).empty());
}

// Regression test (P2-5): wrong JSON field types in model diffs and persisted ledgers must never throw.
void test_ledger_diff_bad_types() {
    Ledger l;
    const std::string bad_diff =
        R"({"section_summary":42,"add":[{"kind":"rule","text":123},{"kind":null,"text":"skip"},{"kind":"fact","text":"keep me","subject":99,"scope":false}],"supersede":[{"id":null,"reason":123}],"resolve":[{"id":"F1","note":null}]})";
    const DiffResult r = l.apply_json_diff(bad_diff, 1, "ctx", "");
    CHECK(r.parsed_json);
    CHECK(r.added == 1);
    CHECK(ledger_text(l).contains("keep me"));

    const json bad_doc = {{"items", json::array({{{"id", "F9"},
                                                  {"kind", "fact"},
                                                  {"text", "loaded ok"},
                                                  {"status", 123},
                                                  {"section_id", "bad"},
                                                  {"t_invalid", nullptr},
                                                  {"pinned", "yes"},
                                                  {"model_added", 1}}})}};
    const Ledger restored = Ledger::from_json(bad_doc);
    CHECK(restored.items().size() == 1);
    CHECK(restored.items()[0].section_id == 0);
    CHECK(!restored.items()[0].pinned);
    CHECK(restored.items()[0].status == LedgerStatus::Active);
}

// Regression test (P2-10): Ledger::mutations() advances on in-place and paired changes so save_if_changed persists.
void test_ledger_mutation_stamp() {
    Ledger l;
    const uint64_t m0 = l.mutations();
    const std::string id = l.add_or_update({LedgerKind::Fact, "", "Initial fact alpha.", {}, "", 1});
    CHECK(l.mutations() > m0);
    const uint64_t m1 = l.mutations();
    CHECK(l.set_pinned(id, true));
    CHECK(l.mutations() > m1);
    const uint64_t m2 = l.mutations();
    CHECK(l.resolve_by_id(id, "done", 2));
    CHECK(l.mutations() > m2);
    const uint64_t m3 = l.mutations();
    CHECK(l.forget_by_id(id));
    CHECK(l.mutations() > m3);
}

}  // namespace

int main() {
    try {
        test_forget_erases_and_stays_gone();
        test_forget_scrubs_summaries();
        test_search_words_of_chunks();
        test_store_without_words_loads();
        test_chunked_summary_keeps_finished_chunks();
        test_secrets_never_enter_the_ledger();
        test_ledger_diff_bad_types();
        test_ledger_mutation_stamp();
        std::printf("ledger_privacy ok\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ledger_privacy exception: %s\n", e.what());
        return 1;
    }
}
