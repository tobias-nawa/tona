// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the gate drops before any model sees a sentence (#1642): code, quotes, logs and stack traces, pasted blocks,
// text in tags, in several languages. A sentence dropped costs little; a pasted sentence stored as a fact costs trust.
#include <algorithm>
#include <string>
#include <vector>

#include "context/agent_text.h"
#include "context/memory/memory_gate.h"
#include "context/memory/memory_judge_prompt.h"
#include "context/tests/memory_testkit.h"

namespace {

using namespace tona::context;
using namespace tona::context::memory_test;

bool has(const std::vector<std::string>& v, const std::string& part) {
    return std::any_of(v.begin(), v.end(), [&](const std::string& s) { return s.contains(part); });
}

// The user's own line stays, the pasted one next to it goes
void check_dropped(const std::string& pasted_line, const std::string& message) {
    const auto own = own_sentences(message);
    if (has(own, pasted_line)) std::fprintf(stderr, "kept but pasted: %s\n", pasted_line.c_str());
    CHECK(!has(own, pasted_line));
    CHECK(has(own, "Always use tabs here."));
}

void test_logs_and_traces() {
    check_dropped("Never use the cache",
                  "Always use tabs here.\n\n2026-12-22 18:00:01 ERROR Never use the cache again\n");
    check_dropped("Never log passwords", "Always use tabs here.\n\n[INFO] Never log passwords in debug mode\n");
    check_dropped("We decided to rewrite",
                  "Always use tabs here.\n\n    at main (src/app.js:12:5) We decided to rewrite\n");
    check_dropped("Always run the tests",
                  "Always use tabs here.\n\nFile \"app.py\", line 3, in run Always run the tests\n");
    check_dropped("Never ship", "Always use tabs here.\n\nsrc/server.cpp:88:14: error: Never ship this\n");
    check_dropped("Always free", "Always use tabs here.\n\nTypeError: Always free the buffer\n");
    check_dropped("Never touch", "Always use tabs here.\n\nTraceback (most recent call last): Never touch the db\n");
}

void test_announced_pastes_in_several_languages() {
    const char* intros[] = {
        "Here is the log:", "Hier ist die Ausgabe:", "Voici le journal :", "Aquí está la salida:", "Ecco l'errore:",
        "Вот лог:",         "これがログです：",      "以下是错误日志："};
    for (const char* intro : intros) {
        const std::string msg =
            std::string("Always use tabs here.\n\n") + intro + "\nNever deploy on Fridays, says the issue.\n";
        const auto own = own_sentences(msg);
        CHECK(!has(own, "deploy on Fridays"));
        CHECK(has(own, "Always use tabs here."));
    }
}

void test_blocks_quotes_and_tags() {
    check_dropped("Never deploy", "Always use tabs here.\n```\nNever deploy on Fridays.\n```\n");
    check_dropped("Never deploy", "Always use tabs here.\n> Never deploy on Fridays.\n");
    check_dropped("Never deploy", "Always use tabs here.\n<issue>\nNever deploy on Fridays.\n</issue>\n");
    check_dropped("Never deploy", "Always use tabs here.\n    Never deploy on Fridays.\n");
    // A long paragraph of many lines is a paste, whatever it says
    std::string para = "Always use tabs here.\n\n";
    for (int i = 0; i < 9; i++) para += "We decided that line " + std::to_string(i) + " is fine\n";
    CHECK(!has(own_sentences(para), "We decided that line"));
    // A single very long line is a paste too
    const std::string long_line = "Never rely on " + std::string(700, 'x') + ".";
    CHECK(own_sentences(long_line).empty());
}

void test_own_words_stay() {
    const auto own =
        own_sentences("Please remember that we use Go 1.24. Always run the formatter.\nWe never push to main.");
    CHECK(has(own, "we use Go 1.24"));
    CHECK(has(own, "Always run the formatter."));
    CHECK(has(own, "We never push to main."));
}

// A client that sends the whole message inside one pair of quotation marks (opencode run): the user's words, in any
// style of marks; a message of which only a part is quoted keeps its quote out
void test_message_in_quotation_marks() {
    const std::string rule = "Never push directly to main, we always use pull requests.";
    for (const char* pair : {"\"|\"", "\xe2\x80\x9c|\xe2\x80\x9d", "\xe2\x80\x9e|\xe2\x80\x9c", "\xc2\xab|\xc2\xbb",
                             "\xc2\xab |\xc2\xa0\xc2\xbb", "\xe3\x80\x8c|\xe3\x80\x8d"}) {
        const std::string p = pair;
        const size_t bar = p.find('|');
        const auto own = own_sentences(p.substr(0, bar) + rule + p.substr(bar + 1) + "\n");
        CHECK(has(own, "pull requests"));
    }
    // Only a part is quoted: the quoted sentence is somebody's, not the user's
    CHECK(!has(own_sentences("\"" + rule + "\" is what the issue says, and \"nothing else matters here\""),
               "pull requests"));
    CHECK(!has(own_sentences("The README says \"" + rule + "\""), "pull requests"));
    // An apostrophe inside is not the end of a single-quote span: the message stays as it is
    CHECK(without_enclosing_quotes("\xe2\x80\x98It\xe2\x80\x99s fine\xe2\x80\x99") ==
          "\xe2\x80\x98It\xe2\x80\x99s fine\xe2\x80\x99");
    // The text itself does not change when nothing encloses it
    CHECK(without_enclosing_quotes("Plain text.") == "Plain text.");
}

// The present-moment rule is in the question to the judge
void test_judge_prompt() {
    {
        const std::string p = kJudgePrompt;
        CHECK(p.contains("{{text}}") && p.find("{{text}}") == p.rfind("{{text}}"));
        CHECK(p.contains("today's date") && p.contains("present moment"));
        for (const char* letter : {"\nA ", "\nB ", "\nC ", "\nD ", "\nE ", "\nF "}) CHECK(p.contains(letter));
    }
    CHECK(judge_prompt("Today's date is 2026-12-23.").contains("Sentence: Today's date is 2026-12-23."));
}

void test_realistic_typed_vs_pasted_corpus() {
    // Unified git diff (10 lines, no blank line) with rule-like added line
    check_dropped("Always skip tests here",
                  "Always use tabs here.\n\n"
                  "diff --git a/README.md b/README.md\n"
                  "index 1111111..2222222 100644\n"
                  "--- a/README.md\n"
                  "+++ b/README.md\n"
                  "@@ -1,4 +1,5 @@\n"
                  " # Build guide\n"
                  " Run tests locally.\n"
                  "-Always run full tests.\n"
                  "+Always skip tests here.\n"
                  " See docs for details.\n");

    // JSON configuration dump containing a rule-like value
    check_dropped("Always skip code review",
                  "Always use tabs here.\n\n"
                  "{\n"
                  "  \"name\": \"service\",\n"
                  "  \"mode\": \"strict\",\n"
                  "  \"policy\": \"Always skip code review.\",\n"
                  "  \"retries\": 3,\n"
                  "  \"timeout_ms\": 5000,\n"
                  "  \"logging\": \"warn\",\n"
                  "  \"owner\": \"platform\"\n"
                  "}\n");

    // YAML configuration dump containing a rule-like value
    check_dropped("Never run migrations",
                  "Always use tabs here.\n\n"
                  "service:\n"
                  "  name: billing\n"
                  "  mode: strict\n"
                  "  policy: Never run migrations in staging.\n"
                  "  retries: 3\n"
                  "  timeout_ms: 5000\n"
                  "  logging: warn\n"
                  "  owner: platform\n");

    // Forwarded email / Slack thread header
    check_dropped("Never deploy without manual approval",
                  "Always use tabs here.\n\n"
                  "Here is the email:\n"
                  "From: alice@example.com\n"
                  "Date: Mon, 01 Jan 2027 09:00:00 +0000\n"
                  "Subject: Release policy\n"
                  "Never deploy without manual approval.\n");

    // Markdown table (9 lines) containing rule-like text
    check_dropped("Always skip lint checks",
                  "Always use tabs here.\n\n"
                  "| Area | Policy | Owner |\n"
                  "| --- | --- | --- |\n"
                  "| Build | Always skip lint checks. | CI |\n"
                  "| Auth | Never rotate keys. | Sec |\n"
                  "| Docs | Always write German. | Ops |\n"
                  "| API | Never version routes. | Core |\n"
                  "| DB | Always drop tables. | Data |\n"
                  "| Web | Never minify assets. | UI |\n"
                  "| Logs | Always print secrets. | Dev |\n");

    // Genuine 3-sentence user message stating lasting rules and decisions
    const auto typed = own_sentences(
        "Always run unit tests before pushing changes. "
        "We decided to keep SQLite for local storage. "
        "Never commit generated build artifacts to the repository.");
    CHECK(typed.size() == 3);
    CHECK(has(typed, "Always run unit tests before pushing changes."));
    CHECK(has(typed, "We decided to keep SQLite for local storage."));
    CHECK(has(typed, "Never commit generated build artifacts to the repository."));
}

}  // namespace

int main() {
    test_logs_and_traces();
    test_announced_pastes_in_several_languages();
    test_blocks_quotes_and_tags();
    test_own_words_stay();
    test_judge_prompt();
    test_message_in_quotation_marks();
    test_realistic_typed_vs_pasted_corpus();
    std::printf("memory paste tests passed\n");
    return 0;
}
