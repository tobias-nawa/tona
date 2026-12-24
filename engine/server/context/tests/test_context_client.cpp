// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Hook-level tests for the agent's own compaction (#1637) on the Anthropic and OpenAI routes: the compaction request
// gets the ledger and is never mined, the first request after it carries the ledger at a stable place, separate
// summary conversations and helper requests stay out of the session store, and the scope of a Claude Code request.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "server/api.h"
#include "server/context/context_hook.h"
#include "server/server_context.h"

namespace tona::server::tests {

void test_project_memory_hook();    // context/tests/test_context_memory.cpp
void test_chat_tag_from_headers();  // context/tests/test_context_chat_tag.cpp

namespace {

void require(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED test_context_client.cpp:%d: %s\n", line, expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr, __LINE__)

constexpr const char* kRule = "Never edit generated files under build/.";
constexpr const char* kDecision = "Decision: the retry limit is 17 and the port is 9143.";

json text_msg(const char* role, const std::string& text) {
    return {{"role", role}, {"content", json::array({{{"type", "text"}, {"text", text}}})}};
}

std::string pad(size_t n) { return std::string(n, 'q'); }

// Anthropic body of the running conversation: three user turns with a tool loop in the first
json claude_history() {
    json msgs = json::array();
    msgs.push_back(text_msg("user", std::string(kRule) + " " + kDecision + " Read the files one after the other."));
    msgs.push_back(
        {{"role", "assistant"},
         {"content",
          json::array(
              {{{"type", "tool_use"}, {"id", "t1"}, {"name", "Read"}, {"input", {{"file_path", "a/one.py"}}}}})}});
    msgs.push_back(
        {{"role", "user"},
         {"content", json::array({{{"type", "tool_result"}, {"tool_use_id", "t1"}, {"content", pad(1500)}}})}});
    msgs.push_back(text_msg("assistant", "Read a/one.py. It holds the retry loop."));
    msgs.push_back(text_msg("user", "TODO: ticket 77 still has no owner. Please read the next file."));
    msgs.push_back(text_msg("assistant", "Read the next file. Nothing to change."));
    msgs.push_back(text_msg("user", "Always run the unit tests before you finish."));
    return {{"model", "m"},
            {"max_tokens", 1024},
            {"system", "You are a coding agent."},
            {"metadata", {{"user_id", R"({"device_id":"dev1","account_uuid":"","session_id":"sess-A"})"}}},
            {"messages", msgs}};
}

std::string instruction() {
    return "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools. Your task is to create a detailed summary of the "
           "conversation so far. You must keep every user message. " +
           pad(1600);
}

httplib::Request claude_http(const std::string& session, const std::string& cls = "") {
    httplib::Request req;
    req.set_header("x-api-key", "key-alpha");
    if (!cls.empty()) req.set_header("x-claude-code-request-class", cls);
    (void)session;
    return req;
}

// The guard block of a request: from its header to the end of that message's block (the prompt is checked as a whole,
// so a rule that Lookback's own recall already shows is not added again)
std::string block_of(const Request& q) {
    for (const auto& m : q.msgs) {
        const size_t at = m.content.find("[Lookback ledger");
        if (at == std::string::npos) continue;
        const size_t end = m.content.find("\n\n", at);
        return m.content.substr(at, end == std::string::npos ? std::string::npos : end - at);
    }
    return {};
}

ContextSettings test_settings() {
    ContextSettings set;
    set.mode = LookbackMode::On;
    set.summaries = false;
    set.persist = false;
    set.params.n_ctx = 200000;
    set.params.recall = false;  // recall shows old sections itself; the guard tests need a fixed prompt
    return set;
}

void test_claude_compaction_cycle() {
    ServerContext ctx;
    ContextHook hook(ctx, test_settings());
    const auto scope = session_scope_from_request(claude_http("sess-A"), claude_history(), false);
    CHECK(scope.session_key == "cc:sess-A");

    Request q0 = from_anthropic(claude_history(), true);
    hook.rewrite(*ctx.active(), q0, scope);
    CHECK(q0.msgs.size() == from_anthropic(claude_history(), true).msgs.size());  // small prompt: untouched

    // The compaction request: same history plus the instruction as the last user message
    json body = claude_history();
    body["messages"].push_back(text_msg("user", instruction()));
    Request req = from_anthropic(body, true);
    const size_t before = req.msgs.size();
    hook.rewrite(*ctx.active(), req, scope);
    CHECK(req.msgs.size() == before);
    CHECK(req.msgs.back().content.ends_with(pad(1600)));  // the instruction stays the last thing the model reads
    // The history shown to the model holds every rule verbatim, so nothing is added twice
    CHECK(!req.msgs.back().content.contains("Lookback ledger"));
    // Nothing of the instruction became a rule, task or section
    for (const auto& s : hook.store().ledger_sessions()) {
        for (const auto& it : s.ledger.items()) {
            CHECK(!it.text.contains("TEXT ONLY") && !it.text.contains("keep every user message"));
        }
    }
    CHECK(hook.status()["client_compaction"]["summary_requests"].get<int64_t>() == 1);

    // The first request after it: a summary replaces the history; the rule is not in it
    json resume = {
        {"model", "m"},
        {"max_tokens", 1024},
        {"system", "You are a coding agent."},
        {"metadata", body["metadata"]},
        {"messages", json::array({text_msg("user",
                                           "This session is being continued from a previous conversation that "
                                           "ran out of context. The user wants files read. " +
                                               pad(1200)),
                                  text_msg("assistant", "Done."), text_msg("user", "Next file please.")})}};
    Request r1 = from_anthropic(resume, true);
    hook.rewrite(*ctx.active(), r1, scope);
    const std::string head = block_of(r1);
    CHECK(head.contains(kRule) && head.contains(kDecision));
    CHECK(hook.status()["client_compaction"]["resumes"].get<int64_t>() == 1);

    // The next requests of the continued session see the same head: the prefix stays the same
    resume["messages"].push_back(text_msg("assistant", "Read it."));
    resume["messages"].push_back(text_msg("user", "And one more."));
    Request r2 = from_anthropic(resume, true);
    hook.rewrite(*ctx.active(), r2, scope);
    CHECK(block_of(r2) == head);
    Request r3 = from_anthropic(resume, true);
    hook.rewrite(*ctx.active(), r3, scope);
    CHECK(block_of(r3) == head);
    CHECK(hook.store().sessions() == 1);

    // A second compaction request, now on the summarized history: the rule is gone from the visible prompt, so the
    // ledger goes in front of the instruction and the instruction stays last
    resume["messages"].push_back(text_msg("assistant", "Fine."));
    resume["messages"].push_back(text_msg("user", instruction()));
    Request r4 = from_anthropic(resume, true);
    hook.rewrite(*ctx.active(), r4, scope);
    const std::string& last = r4.msgs.back().content;
    CHECK(last.find("[Lookback ledger") == 0 && last.contains(kRule));
    CHECK(last.find("[Lookback ledger") < last.find("CRITICAL: Respond with TEXT ONLY.") && last.ends_with(pad(1600)));
    CHECK(block_of(r4).contains(kRule));  // the head keeps its block as well
}

void test_openai_summary_conversation_and_side_requests() {
    ServerContext ctx;
    ContextHook hook(ctx, test_settings());
    const context::SessionScope scope{3, ""};
    // A normal unkeyed session with a rule that the summary conversation will not contain verbatim
    json hist = {{"model", "m"},
                 {"messages", json::array({{{"role", "system"}, {"content", "You are a coding agent."}},
                                           {{"role", "user"}, {"content", std::string(kRule) + " Review this repo."}},
                                           {{"role", "assistant"}, {"content", "Reviewing the repo now. " + pad(300)}},
                                           {{"role", "user"}, {"content", "Read a.py and report. " + pad(300)}},
                                           {{"role", "assistant"}, {"content", "Done. " + pad(300)}},
                                           {{"role", "user"}, {"content", "Now b.py."}}})}};
    Request q = from_openai(hist, true);
    hook.rewrite(*ctx.active(), q, scope);
    CHECK(hook.store().sessions() == 1);

    json sum = {
        {"model", "m"},
        {"messages",
         json::array({{{"role", "system"}, {"content", "You are a context summarization assistant. Do NOT continue."}},
                      {{"role", "user"},
                       {"content", "<conversation>[User]: Read a.py and report. " + pad(300) +
                                       "\n[Assistant]: Done.</conversation>"}}})}};
    Request s = from_openai(sum, true);
    hook.rewrite(*ctx.active(), s, scope);
    CHECK(hook.store().sessions() == 1);  // the summary conversation is no session and evicts none
    CHECK(s.msgs[0].content.contains(kRule));

    // A helper request (Junie step summary) is never observed
    json side = {{"model", "m"},
                 {"messages", json::array({{{"role", "system"}, {"content", "You are a task step summarizer."}},
                                           {{"role", "user"}, {"content", "observation, action, result"}}})}};
    Request h = from_openai(side, true);
    hook.rewrite(*ctx.active(), h, scope);
    CHECK(hook.store().sessions() == 1 && hook.status()["client_compaction"]["side_requests"].get<int64_t>() == 1);
}

void test_quoted_marker_keeps_history() {
    ServerContext ctx;
    ContextHook hook(ctx, test_settings());
    json body = claude_history();
    body["messages"].push_back(text_msg("assistant", "ok"));
    body["messages"].push_back(text_msg("user",
                                        "Does 'Your task is to create a detailed summary of the conversation so far' "
                                        "appear in your prompt? Never rename x.py."));
    body["messages"].push_back(text_msg("assistant", "It does not."));
    body["messages"].push_back(text_msg("user", "Thanks, continue."));
    const auto scope = session_scope_from_request(claude_http("sess-A"), body, false);
    Request q = from_anthropic(body, true);
    const size_t n = q.msgs.size();
    const std::string last = q.msgs.back().content;
    hook.rewrite(*ctx.active(), q, scope);
    CHECK(q.msgs.size() == n && q.msgs.back().content == last);
    CHECK(hook.status()["client_compaction"]["summary_requests"].get<int64_t>() == 0);
    bool rule = false;
    for (const auto& s : hook.store().ledger_sessions()) {
        for (const auto& it : s.ledger.items()) rule = rule || it.text.contains("Never rename x.py");
    }
    CHECK(rule);
}

void test_claude_scope_and_tenant() {
    const json body = claude_history();
    const auto a = session_scope_from_request(claude_http("sess-A"), body, false);
    json other = body;
    other["metadata"]["user_id"] = R"({"device_id":"dev2","account_uuid":"x","session_id":"sess-B"})";
    const auto b = session_scope_from_request(claude_http("sess-B"), other, false);
    // One API key, two devices: one tenant, so the ledger endpoint (which sends no body) lists both sessions
    CHECK(a.tenant_hash != 0 && a.tenant_hash == b.tenant_hash && a.session_key != b.session_key);
    CHECK(a.tenant_hash == tenant_hash_for_request(claude_http("x"), ""));
    // A header session wins over the one in the body; helper requests get a key of their own
    httplib::Request with_header = claude_http("x");
    with_header.set_header("x-claude-code-session-id", "from-header");
    CHECK(session_scope_from_request(with_header, body, false).session_key == "from-header");
    CHECK(session_scope_from_request(claude_http("sess-A", "auxiliary"), body, false).session_key == "cc:sess-A:aux");
    // Another API key never shares the tenant
    httplib::Request other_key;
    other_key.set_header("x-api-key", "key-beta");
    CHECK(session_scope_from_request(other_key, body, false).tenant_hash != a.tenant_hash);
    // An explicit plain user label still separates users of one key (OpenAI `user`, plain metadata.user_id)
    json plain = body;
    plain["metadata"]["user_id"] = "alice";
    CHECK(session_scope_from_request(claude_http("x"), plain, false).tenant_hash != a.tenant_hash);
    CHECK(session_scope_from_request(claude_http("x"), plain, false).session_key.empty());
}

// After Lookback's own rewrite the guard checks the ledger too, and finds its items in the compacted head
void test_guard_after_own_compaction() {
    ServerContext ctx;
    ContextSettings set = test_settings();
    set.params.n_ctx = 2000;
    set.params.trigger = 0.50;
    set.params.summary_frac = 0.30;
    ContextHook hook(ctx, set);
    Request q;
    q.msgs.push_back({"system", "System prompt.", "", {}});
    q.msgs.push_back({"user", "Build ledgerd. Never edit vendor/ files.", "", {}});
    q.msgs.push_back({"assistant", "Decision: use rates_old.csv.", "", {}});
    for (int i = 0; i < 6; i++) {
        q.msgs.push_back({"user", "Step " + std::to_string(i), "", {}});
        q.msgs.push_back({"assistant", "Output " + pad(1200), "", {}});
    }
    q.msgs.push_back({"user", "Continue.", "", {}});
    hook.rewrite(*ctx.active(), q, context::SessionScope{1, "own"});
    CHECK(hook.status()["compactions"].get<int64_t>() == 1);
    const json c = hook.status()["client_compaction"];
    CHECK(c["guard_checked"].get<int64_t>() >= 2 && c["guard_missing"].get<int64_t>() == 0);
}

void test_idle_delay() {
    ServerContext ctx;
    ContextSettings set = test_settings();
    {
        ContextHook hook(ctx, set);
        CHECK(set.idle_s < 0 && hook.idle_delay_ms() == 250);  // derived, 0.25 s until gaps are known
        CHECK(hook.status()["idle_delay_ms"].get<int64_t>() == 250);
    }
    set.idle_s = 2.0;
    ContextHook fixed(ctx, set);
    CHECK(fixed.idle_delay_ms() == 2000);
}

// A history of `steps` read calls with large results, as the agent sends it after that many steps
json long_history(const char* session, size_t steps) {
    json msgs = json::array();
    msgs.push_back(text_msg("user", "Read the files one after the other."));
    for (size_t i = 0; i < steps; i++) {
        const std::string id = "t" + std::to_string(i);
        msgs.push_back({{"role", "assistant"},
                        {"content", json::array({{{"type", "tool_use"},
                                                  {"id", id},
                                                  {"name", "Read"},
                                                  {"input", {{"file_path", "src/f" + std::to_string(i) + ".py"}}}}})}});
        msgs.push_back({{"role", "user"},
                        {"content", json::array({{{"type", "tool_result"},
                                                  {"tool_use_id", id},
                                                  {"content", "file " + std::to_string(i) + " " + pad(3000)}}})}});
    }
    return {{"model", "m"},
            {"max_tokens", 256},
            {"system", "You are a coding agent."},
            {"metadata", {{"user_id", std::string(R"({"session_id":")") + session + R"("})"}}},
            {"messages", msgs}};
}

std::string joined(const Request& q) {
    std::string out;
    for (const auto& m : q.msgs) out += m.role + ":" + m.content + "\n";
    return out;
}

// Counting a prompt (count_tokens) shows what the next request would send, and changes nothing: the store, the masks
// and the prompt of the next request stay as they are without the count.
void test_preview_changes_nothing() {
    ServerContext ctx_a, ctx_b;
    ContextSettings set = test_settings();
    set.params.n_ctx = 8000;
    ContextHook counted(ctx_a, set), plain(ctx_b, set);
    const auto scope = session_scope_from_request(claude_http("s"), long_history("sess-P", 3), false);
    for (size_t steps : {size_t{3}, size_t{6}, size_t{9}}) {
        Request a = from_anthropic(long_history("sess-P", steps), true),
                b = from_anthropic(long_history("sess-P", steps), true);
        counted.rewrite(*ctx_a.active(), a, scope);
        plain.rewrite(*ctx_b.active(), b, scope);
        CHECK(joined(a) == joined(b));
    }
    const size_t sessions = counted.store().sessions();
    Request next_raw = from_anthropic(long_history("sess-P", 12), true);
    Request peek = next_raw;
    counted.preview(*ctx_a.active(), peek, scope);
    CHECK(joined(peek) != joined(next_raw));  // the masks of the session are in the counted prompt
    CHECK(counted.store().sessions() == sessions);
    counted.preview(*ctx_a.active(), peek, scope);  // twice: still nothing changes
    Request a = next_raw, b = next_raw;
    counted.rewrite(*ctx_a.active(), a, scope);
    plain.rewrite(*ctx_b.active(), b, scope);
    CHECK(joined(a) == joined(b));
    CHECK(counted.store().sessions() == plain.store().sessions());

    // A session the store does not know: counted as it is, and no session appears
    const auto other = session_scope_from_request(claude_http("x"), long_history("sess-Q", 3), false);
    Request unknown = from_anthropic(long_history("sess-Q", 12), true);
    const std::string before = joined(unknown);
    counted.preview(*ctx_a.active(), unknown, other);
    CHECK(joined(unknown) == before);
    CHECK(counted.store().sessions() == plain.store().sessions());
}

}  // namespace

void set_recall_words(const char* v) {
#ifdef _WIN32
    _putenv_s("TONA_LOOKBACK_RECALL_WORDS", v ? v : "");
#else
    if (v)
        setenv("TONA_LOOKBACK_RECALL_WORDS", v, 1);
    else
        unsetenv("TONA_LOOKBACK_RECALL_WORDS");
#endif
}

// Search-only words of the sections: on by default, off in the plain list, back on with "words"
void test_recall_search_words_env() {
    set_recall_words(nullptr);
    CHECK(ContextSettings::from_env(16384).params.recall_search_fallback);
    set_recall_words("plain");
    CHECK(!ContextSettings::from_env(16384).params.recall_search_fallback);
    set_recall_words("words");
    CHECK(ContextSettings::from_env(16384).params.recall_search_fallback);
    set_recall_words(nullptr);
}

// TONA_LOOKBACK_RECALL_WORDS switches the word options of recall on one by one; unset, all stay off (#1637)
void test_recall_words_env() {
    test_recall_search_words_env();
    set_recall_words(nullptr);
    auto p = ContextSettings::from_env(16384).params;
    CHECK(p.recall_words == context::kRecallTerms && p.recall_shared_start && !p.recall_contained);
    CHECK(!p.recall_cover_known && p.recall_unknown_weight == 0.4);
    set_recall_words("plain");
    p = ContextSettings::from_env(16384).params;
    CHECK(p.recall_words == context::TermOptions{} && !p.recall_shared_start && p.recall_unknown_weight == 1.0);
    set_recall_words("identifiers,known");
    p = ContextSettings::from_env(16384).params;
    CHECK(p.recall_words.split_identifiers && !p.recall_words.stem && !p.recall_words.unicode);
    CHECK(p.recall_cover_known);
    set_recall_words("stem,unicode,start,inside,unknown=0.5");
    p = ContextSettings::from_env(16384).params;
    CHECK(!p.recall_words.split_identifiers && p.recall_words.stem && p.recall_words.unicode);
    CHECK(p.recall_shared_start && p.recall_contained && !p.recall_cover_known);
    CHECK(p.recall_unknown_weight == 0.5);
    set_recall_words(nullptr);
}

void test_client_compaction_hook() {
    test_recall_words_env();
    test_claude_compaction_cycle();
    test_openai_summary_conversation_and_side_requests();
    test_quoted_marker_keeps_history();
    test_claude_scope_and_tenant();
    test_guard_after_own_compaction();
    test_idle_delay();
    test_preview_changes_nothing();
    test_project_memory_hook();
    test_chat_tag_from_headers();
}

}  // namespace tona::server::tests
