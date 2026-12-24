// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which sentences of a client request reach project memory and its judge (#1642). The requests have the shape of the
// recorded ones of Claude Code (reminder blocks, the date and the environment as system messages in the middle of
// the history), pi (a compaction summary in a user turn) and OpenCode (OpenAI form, a system message after the user's
// turn). Only what the user typed may reach the judge.
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "context/memory/memory_gate.h"
#include "server/api.h"

namespace {

using namespace tona::server;

int g_fail = 0;

json J(const char* s) { return json::parse(s); }

// Every sentence that the judge would see, over all user messages of the request
std::vector<std::string> judged(const Request& q) {
    std::vector<std::string> out;
    for (const Message& m : q.msgs) {
        if (m.role != "user") continue;
        for (const std::string& s : tona::context::judge_sentences(m.content)) out.push_back(s);
    }
    return out;
}

bool has(const std::vector<std::string>& v, const std::string& part) {
    return std::any_of(v.begin(), v.end(), [&](const std::string& s) { return s.contains(part); });
}

void expect(bool ok, const char* what, const std::vector<std::string>& seen) {
    if (ok) return;
    g_fail++;
    std::fprintf(stderr, "FAIL: %s\nsentences:\n", what);
    for (const std::string& s : seen) std::fprintf(stderr, "  %s\n", s.c_str());
}

void check(const std::vector<std::string>& seen, const char* user_part) {
    expect(has(seen, user_part), "the sentence of the user is judged", seen);
    for (const char* harness : {"Today's date", "git status", "Claude Code attached", "Attribution", "Environment",
                                "Primary working directory", "powered by", "You have been invoked"})
        expect(!has(seen, harness), harness, seen);
}

void test_claude_code() {
    const Request q =
        from_anthropic(J(R"({"system": [{"type": "text", "text": "You are a Claude agent."}], "messages": [
        {"role": "user", "content": [
          {"type": "text", "text": "<system-reminder>\nAs you answer the user's questions, you can use the following context:\n# gitStatus\nThis is the git status at the start of the conversation.\n\nCurrent branch: master\n\nStatus:\n(clean)\n\nClaude Code attached this context automatically; it isn't part of the user's message.\n</system-reminder>"},
          {"type": "text", "text": "<system-reminder>\nAttribution for git commits you create from here on: End git commit messages with the attribution line.\n</system-reminder>\n"},
          {"type": "text", "text": "Remember that we decided to use the database Tegumibu17 for the billing service. Reply with the word noted."}]},
        {"role": "system", "content": "# Environment\nYou have been invoked in the following environment: \n - Primary working directory: <repo>\n - Platform: linux\n\nYou are powered by the model m.\n\nToday's date is 2026-12-23."}]})"),
                       false);
    check(judged(q), "billing service");
    // The date alone, as a late system message of its own after an answer
    const Request d = from_anthropic(J(R"({"messages": [
        {"role": "user", "content": "We never push directly to main."},
        {"role": "assistant", "content": "Understood."},
        {"role": "system", "content": "Today's date is 2026-12-23."},
        {"role": "user", "content": "Now fix the login test."}]})"),
                                     false);
    check(judged(d), "never push directly to main");
}

void test_pi_and_opencode() {
    const Request p = from_anthropic(J(R"({"system": "You are a coding assistant running inside pi.", "messages": [
        {"role": "user", "content": "The conversation history before this point was compacted into the following summary:\n\n<summary>\nThe user decided that the port is 9143 and we use SQLite.\n</summary>"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "Change of plan: the retry limit is now 23."}]})"),
                                     false);
    const std::vector<std::string> seen = judged(p);
    expect(has(seen, "retry limit is now 23"), "the user's change of plan is judged", seen);
    expect(!has(seen, "port is 9143"), "the text of a summary is not the user's", seen);
    const Request o = from_openai(J(R"({"messages": [
        {"role": "system", "content": "You are OpenCode."},
        {"role": "user", "content": "We use pnpm, not npm."},
        {"role": "system", "content": "Today's date is Wed Dec 23 2026"}]})"),
                                  false);
    check(judged(o), "pnpm");
}

// `opencode run` puts the whole message into one pair of quotation marks (recorded request, without paths): the
// decision of chat 1 reaches the gate and the judge, the question of chat 2 is read as words of the user
void test_opencode_quoted_message() {
    const Request q = from_openai(J(R"({"messages": [
        {"role": "system", "content": "You are opencode, an interactive CLI tool that helps users with software engineering tasks."},
        {"role": "user", "content": "\"Remember that we decided to use the database Dabebugi26 for the billing service. Reply with the word noted.\""}]})"),
                                  false);
    const std::vector<std::string> seen = judged(q);
    expect(has(seen, "billing service"), "the quoted decision is judged", seen);
    bool found = false;
    for (const Message& m : q.msgs)
        if (m.role == "user") {
            for (const auto& g : tona::context::gate_user_message(m.content)) found = found || g.explicit_request;
        }
    expect(found, "the quoted decision is an explicit request of the gate", seen);
}

}  // namespace

int main() try {
    test_claude_code();
    test_pi_and_opencode();
    test_opencode_quoted_message();
    if (g_fail) return 1;
    std::printf("memory request tests passed\n");
    return 0;
} catch (...) {
    return 2;
}
