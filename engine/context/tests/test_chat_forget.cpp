// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deleting a chat (#1644): nothing Lookback or the project memory stored for it stays, what another chat stored does,
// and what the user asked the memory to keep stays too. Two chats begin alike; one is deleted.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "context/chat_tag.h"
#include "context/memory/project_memory.h"
#include "context/session/persist.h"
#include "context/session/session.h"
#include "context/tests/memory_testkit.h"

namespace {

using namespace tona::context;
using namespace tona::context::memory_test;

constexpr uint64_t kTenant = 7;
constexpr const char* kProject = "0123456789abcdef";

size_t rough_tokens(const std::string& s) { return (s.size() + 3) / 4; }

// The two chats share the system prompt, the first question and its answer; the later decision is each one's own
std::vector<Message> chat_with(const std::string& secret_file) {
    return {{"system", "System.", "", {}},
            {"user", "Build the invoice exporter. Never edit vendor/ files.", "", {}},
            {"assistant", "Decision: use rates_shared.json for FX.", "", {}},
            {"user", "Continue with tests.", "", {}},
            {"assistant", "Decision: keep the amounts in " + secret_file + ".", "", {}},
            {"user", "Now the last step.", "", {}},
            {"assistant", "Done.", "", {}}};
}

SessionScope scope_of(const std::string& chat, bool keyed) {
    SessionScope s;
    s.tenant_hash = kTenant;
    if (keyed) s.session_key = chat;
    s.chat_tag = chat_tag_of(chat);
    return s;
}

size_t json_files(const fs::path& dir) {
    size_t n = 0;
    for (const auto& de : fs::directory_iterator(dir)) n += de.path().extension() == ".json";
    return n;
}

void run_two_chats(bool keyed) {
    Scratch tmp(keyed ? "forget-keyed" : "forget-local");
    PersistConfig cfg;
    cfg.dir = tmp.dir;
    auto persist = std::make_shared<PersistStore>(cfg);
    const std::string a = "tona-chat-aaaa", b = "tona-chat-bbbb";
    {
        SessionStore store(4, 20, 4 << 20, persist);
        (void)store.observe(chat_with("alpha_private.csv"), rough_tokens, scope_of(a, keyed));
        (void)store.observe(chat_with("beta_notes.csv"), rough_tokens, scope_of(b, keyed));
        CHECK(json_files(tmp.dir) == 2);
        CHECK(anywhere_below(tmp.dir, "alpha_private.csv"));
        // Another tenant with the same chat id deletes nothing here
        CHECK(store.forget_chat(kTenant + 1, chat_tag_of(a)) == 0);
        CHECK(store.forget_chat(kTenant, chat_tag_of(a)) == 1);
        CHECK(store.forget_chat(kTenant, chat_tag_of(a)) == 0);  // idempotent
        CHECK(store.sessions() == 1);
    }
    CHECK(json_files(tmp.dir) == 1);
    CHECK(!anywhere_below(tmp.dir, "alpha_private.csv"));
    CHECK(anywhere_below(tmp.dir, "beta_notes.csv"));
    // A new store restores the other chat and holds nothing of the deleted one
    SessionStore reloaded(4, 20, 4 << 20, persist);
    const Snapshot kept = reloaded.observe(chat_with("beta_notes.csv"), rough_tokens, scope_of(b, keyed));
    CHECK(kept.ledger.render().contains("beta_notes.csv"));
    CHECK(kept.ledger.render().contains("rates_shared.json"));
    const Snapshot fresh =
        reloaded.observe({{"system", "System.", "", {}}, {"user", "Hello.", "", {}}}, rough_tokens, scope_of(a, keyed));
    CHECK(!fresh.ledger.render().contains("alpha_private.csv"));
    // Delete all: the tenant's files go, the summaries too
    CHECK(reloaded.forget_tenant(kTenant) >= 1);
    CHECK(json_files(tmp.dir) == 0);
}

// Regression test (P1-1): store_summary_parts() must preserve chat_tag on disk so delete-chat removes the file.
void test_summary_preserves_chat_tag() {
    Scratch tmp("summary-tag");
    PersistConfig cfg;
    cfg.dir = tmp.dir;
    auto persist = std::make_shared<PersistStore>(cfg);
    const std::string a = "tona-chat-sum-a", b = "tona-chat-sum-b";
    {
        SessionStore store(4, 20, 4 << 20, persist);
        (void)store.observe(chat_with("sum_alpha.csv"), rough_tokens, scope_of(a, false));
        (void)store.observe(chat_with("sum_beta.csv"), rough_tokens, scope_of(b, false));
        const auto w = store.next_work();
        CHECK(w.has_value());
        if (!w) return;
        SectionSummary sm;
        sm.text = "Alpha summary text.";
        sm.tokens = 5;
        sm.model = true;
        CHECK(store.store_summary_parts(w->session, w->key, std::move(sm), {}));
        CHECK(json_files(tmp.dir) == 2);
        CHECK(store.forget_chat(kTenant, chat_tag_of(a)) == 1);
        CHECK(store.forget_chat(kTenant, chat_tag_of(b)) == 1);
        CHECK(json_files(tmp.dir) == 0);
    }
}

// Regression test (P1-2): locate_by_kept_run() must not attach one unscoped chat to another chat's session.
void test_kept_run_rejects_other_chat_tag() {
    SessionStore store(4, 20, 4 << 20);
    const std::string shared_tail_1(120, 'x');
    const std::string shared_tail_2(120, 'y');
    const std::vector<Message> chat_a = {
        {"system", "System.", "", {}},
        {"user", "Start alpha task with secret_alpha_token.key.", "", {}},
        {"assistant", "Decision: store alpha secret in secret_alpha_token.key.", "", {}},
        {"user", "Step two " + shared_tail_1, "", {}},
        {"assistant", "Output " + shared_tail_2, "", {}},
        {"user", "Final confirmation.", "", {}},
    };
    const std::string long_summary(1100, 's');
    const std::vector<Message> chat_b_resumed = {
        {"system", "System.", "", {}},
        {"user", long_summary, "", {}},
        {"user", "Step two " + shared_tail_1, "", {}},
        {"assistant", "Output " + shared_tail_2, "", {}},
        {"user", "Final confirmation.", "", {}},
    };
    const Snapshot a = store.observe(chat_a, rough_tokens, scope_of("tona-chat-a", false));
    const Snapshot b = store.observe(chat_b_resumed, rough_tokens, scope_of("tona-chat-b", false));
    CHECK(b.id != a.id);
    CHECK(!b.ledger.render().contains("secret_alpha_token.key"));
}

NewEntry note(MemoryKind k, const std::string& text, const std::string& chat, bool kept) {
    NewEntry e;
    e.kind = k;
    e.text = text;
    e.chat = chat;
    e.kept = kept;
    e.session = chat;
    return e;
}

void test_project_memory() {
    Scratch tmp("forget-memory");
    MemoryStore st(tmp.dir / "projects");
    CHECK(st.set_enabled(kTenant, kProject, true, {"repo", "/work/repo"}) == StoreResult::Ok);
    const std::string a = chat_tag_hex(chat_tag_of("tona-chat-aaaa")), b = chat_tag_hex(chat_tag_of("tona-chat-bbbb"));
    CHECK(st.add(kTenant, kProject, note(MemoryKind::Decision, "The exporter writes cents as integers.", a, false)) ==
          StoreResult::Ok);
    CHECK(st.add(kTenant, kProject, note(MemoryKind::Rule, "Always run the formatter before a commit.", a, true)) ==
          StoreResult::Ok);
    CHECK(st.add(kTenant, kProject, note(MemoryKind::Fact, "The vendor folder holds generated code.", b, false)) ==
          StoreResult::Ok);
    const ChatForgot gone = st.forget_chat(kTenant, a);
    CHECK(gone.removed == 1 && gone.kept == 1);
    CHECK(!anywhere_below(tmp.dir, "cents as integers"));
    CHECK(anywhere_below(tmp.dir, "Always run the formatter"));
    CHECK(anywhere_below(tmp.dir, "vendor folder holds"));
    // The same statement may come back from another chat: nothing was added to the erased hashes
    CHECK(st.add(kTenant, kProject, note(MemoryKind::Decision, "The exporter writes cents as integers.", b, false)) ==
          StoreResult::Ok);
    // Two chats state the same note and it is merged into one entry: deleting one of them leaves it for the other
    const std::string c = chat_tag_hex(chat_tag_of("tona-chat-cccc"));
    const std::string twice = "The importer rejects files above ten megabytes.";
    CHECK(st.add(kTenant, kProject, note(MemoryKind::Fact, twice, b, false)) == StoreResult::Ok);
    CHECK(st.add(kTenant, kProject, note(MemoryKind::Fact, twice, c, false)) == StoreResult::Ok);
    CHECK(st.forget_chat(kTenant, b).removed == 2);  // the vendor and cents notes of b; the shared note stays
    CHECK(anywhere_below(tmp.dir, "above ten megabytes"));
    CHECK(st.forget_chat(kTenant, c).removed == 1);  // the last source goes, the entry with it
    CHECK(!anywhere_below(tmp.dir, "above ten megabytes"));
    // Delete all: every entry with a tag that the user did not ask for goes
    CHECK(st.add(kTenant, kProject, note(MemoryKind::Fact, "The vendor folder holds generated code.", b, false)) ==
          StoreResult::Ok);
    const ChatForgot all = st.forget_chat(kTenant, "");
    CHECK(all.removed == 1 && all.kept == 1);
    CHECK(!anywhere_below(tmp.dir, "vendor folder holds"));
    // Without a tenant the notes of every tenant of the chat go (the delete route), another chat's stay
    CHECK(st.add(kTenant, kProject, note(MemoryKind::Fact, "Tenant one wrote this note.", b, false)) ==
          StoreResult::Ok);
    CHECK(st.set_enabled(kTenant + 2, kProject, true, {"repo", "/work/repo"}) == StoreResult::Ok);
    CHECK(st.add(kTenant + 2, kProject, note(MemoryKind::Fact, "Tenant three wrote this note.", b, false)) ==
          StoreResult::Ok);
    CHECK(st.add(kTenant + 2, kProject, note(MemoryKind::Fact, "Tenant three other chat note.", a, false)) ==
          StoreResult::Ok);
    CHECK(st.forget_chat(std::nullopt, b).removed == 2);
    CHECK(!anywhere_below(tmp.dir, "Tenant one wrote") && !anywhere_below(tmp.dir, "Tenant three wrote"));
    CHECK(anywhere_below(tmp.dir, "Tenant three other chat"));
    CHECK(st.forget_chat(std::nullopt, "").removed == 1);
    // Another tenant keeps its notes
    CHECK(st.set_enabled(kTenant + 1, kProject, true, {"repo", "/work/repo"}) == StoreResult::Ok);
    CHECK(st.add(kTenant + 1, kProject, note(MemoryKind::Fact, "Other tenant fact stays here.", a, false)) ==
          StoreResult::Ok);
    CHECK(st.forget_chat(kTenant, "").removed == 0);
    CHECK(anywhere_below(tmp.dir, "Other tenant fact"));
}

}  // namespace

int main() {
    run_two_chats(true);
    run_two_chats(false);
    test_summary_preserves_chat_tag();
    test_kept_run_rejects_other_chat_tag();
    test_project_memory();
    std::puts("chat forget tests passed");
    return 0;
}
