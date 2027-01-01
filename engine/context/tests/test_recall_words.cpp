// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests of the word options of Lookback recall (#1637): identifier parts, light stemming, German words, and the
// share found counted over words that occur in the archive. Every option is off by default and then changes nothing.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "base/sha256.h"
#include "context/ledger/ledger.h"
#include "context/rank.h"
#include "context/session/session.h"
#include "context/summary.h"
#include "testing/test_guard.h"

namespace {

using namespace tona::context;

#define CHECK(expr)                                            \
    do {                                                       \
        if (!(expr)) {                                         \
            std::fprintf(stderr, "CHECK FAILED: %s\n", #expr); \
            std::abort();                                      \
        }                                                      \
    } while (0)

bool has(const std::vector<std::string>& v, const std::string& w) {
    return std::find(v.begin(), v.end(), w) != v.end();
}

void test_defaults_are_the_plain_words() {
    const auto t = terms("retry_limit retryLimit Größe limits");
    CHECK(has(t, "retry_limit"));
    CHECK(has(t, "retrylimit"));
    CHECK(!has(t, "retry"));
    CHECK(has(t, "limits"));
    CHECK(!has(t, "größe"));
    CHECK(terms("retry_limit", TermOptions{}) == terms("retry_limit"));
}

void test_identifier_parts() {
    TermOptions o;
    o.split_identifiers = true;
    const auto t = terms("retry_limit and retryLimit in HTTPServer2", o);
    CHECK(has(t, "retry_limit"));  // the whole identifier stays
    CHECK(has(t, "retry"));
    CHECK(has(t, "limit"));
    CHECK(has(terms("loadConfigFile", o), "config"));
    CHECK(!has(terms("plain words", o), "pla"));
}

void test_stemming_maps_forms_to_one_word() {
    TermOptions o;
    o.stem = true;
    const auto a = terms("limits", o);
    CHECK(a == terms("limit", o));
    CHECK(a == terms("limited", o));
    CHECK(a == terms("limiting", o));
    CHECK(terms("changed", o) == terms("change", o));
    CHECK(terms("policies", o) == terms("policy", o));
    CHECK(terms("class", o) == std::vector<std::string>{"class"});
}

void test_unicode_words() {
    TermOptions o;
    o.unicode = true;
    // umlauts, accents and Cyrillic letters stay inside a word, and capitals fold to lowercase
    CHECK(has(terms("Pr\303\274fprotokoll", o), "pr\303\274fprotokoll"));
    CHECK(!has(terms("Pr\303\274fprotokoll"), "pr\303\274fprotokoll"));  // plain: split at the umlaut
    CHECK(has(terms("\303\211v\303\251nement", o), "\303\251v\303\251nement"));
    CHECK(has(terms("\320\240\320\265\321\202\321\200\320\260\320\271", o),
              "\321\200\320\265\321\202\321\200\320\260\320\271"));
    CHECK(has(terms("Ekran\304\261", o), "ekran\304\261"));
    // a run of Han characters gives overlapping pairs; punctuation of that script separates
    const auto zh = terms("\345\217\221\347\245\250\345\257\274\345\207\272\343\200\202", o);
    CHECK(zh.size() == 3);
    CHECK(has(zh, "\345\217\221\347\245\250"));
    CHECK(has(zh, "\345\257\274\345\207\272"));
}

void test_words_that_start_alike() {
    const std::vector<std::string> d0 = {"export", "invoice", "retry", "unlimited"};
    const std::vector<std::string> d1 = {"parser", "report"};
    const std::vector<const std::vector<std::string>*> docs = {&d0, &d1};
    RecallOptions o;
    CHECK(recall_hits(docs, "retries exports", 0.5, 2, o).empty());
    o.shared_start = true;
    const auto hits = recall_hits(docs, "retries exports", 0.5, 2, o);
    CHECK(hits.size() == 1);
    CHECK(hits[0].cand == 0);
    CHECK(recall_hits(docs, "expert reporting", 0.5, 2, o).empty());  // export and expert share three letters only
    o.shared_start = false;
    o.contained = true;
    CHECK(recall_hits(docs, "limited invoices", 0.5, 2, o).size() == 1);  // inside unlimited and invoice+s
    CHECK(recall_hits(docs, "unlimited", 0.5, 1, o).size() == 1);
}

void test_cover_counts_known_words_only() {
    const std::vector<std::string> d0 = {"export", "invoice", "limit", "retry"};
    const std::vector<std::string> d1 = {"parser", "report"};
    const std::vector<const std::vector<std::string>*> docs = {&d0, &d1};
    const std::string q = "retry limit welchen wert festgelegt hatten";  // two known words, three that no section has
    CHECK(recall_hits(docs, q, 0.5, 2).empty());
    RecallOptions o;
    o.cover_known_only = true;
    const auto hits = recall_hits(docs, q, 0.5, 2, o);
    CHECK(hits.size() == 1);
    CHECK(hits[0].cand == 0);
    CHECK(hits[0].matched == 2);
}

void test_words_of_most_requests_count_less() {
    const std::vector<std::string> d0 = {"export", "files", "invoice", "notes", "read", "retry"};
    const std::vector<std::string> d1 = {"files", "notes", "parser", "read", "report"};
    const std::vector<const std::vector<std::string>*> docs = {&d0, &d1};
    // the wording of a tool-driven session: every request reads files and writes notes, only the names differ
    const std::vector<std::vector<std::string>> reqs = {{"files", "notes", "read", "scan"},
                                                        {"files", "notes", "read", "tidy"},
                                                        {"files", "notes", "parser", "read"},
                                                        {"files", "notes", "read", "tool"}};
    const std::string q = "read files notes export";
    RecallOptions o;
    CHECK(recall_hits(docs, q, 0.5, 2, o).size() == 2);  // both sections match the repeated wording
    o.requests = &reqs;
    const auto hits = recall_hits(docs, q, 0.5, 2, o);
    CHECK(hits.size() == 1);  // only the section that holds the word that differs is left
    CHECK(hits[0].cand == 0);
    o.min_requests = 5;  // too few requests: no statistics
    CHECK(recall_hits(docs, q, 0.5, 2, o).size() == 2);
}

void test_current_request_and_request_sets() {
    const std::vector<Message> msgs = {{"user", "Read the parser", "", {}},
                                       {"assistant", "ok", "", {}},
                                       {"user", "Read the parser again", "", {}},
                                       {"assistant", "done", "", {}}};
    const std::string q = current_request(msgs);
    CHECK(q.contains("again"));
    CHECK(q.contains("done"));
    CHECK(request_term_sets(msgs, TermOptions{}, false).size() == 2);
    const auto earlier = request_term_sets(msgs, TermOptions{}, true);
    CHECK(earlier.size() == 1);
    CHECK(has(earlier[0], "parser") && !has(earlier[0], "again"));
}

void test_search_words_of_a_diff() {
    Ledger ledger;
    const auto diff = ledger.apply_json_diff(
        R"({"add":[],"resolve":[],"section_summary":"x","words_en":["retries","api_key=sk-ABCDEFGHIJKLMNOPQRSTUVWX","limit"," ", 5]})",
        1);
    CHECK(diff.search_words.size() == 2);
    CHECK(diff.search_words[0] == "retries" && diff.search_words[1] == "limit");
    CHECK(ledger.apply_json_diff(R"({"add":[],"resolve":[],"section_summary":"x"})", 1).search_words.empty());
    std::vector<std::string> sorted = {"limit", "parser"};
    add_search_terms(sorted, {"Retries", "limit"}, TermOptions{});
    CHECK(sorted == std::vector<std::string>({std::string(1, kSearchMark) + "retries", "limit", "parser"}));
}

void test_store_indexes_with_the_options() {
    SessionStore store(4, 6000);
    TermOptions o;
    o.split_identifiers = true;
    store.set_term_options(o);
    std::vector<Message> msgs = {{"user", "set retry_limit in config", "", {}},
                                 {"assistant", "done", "", {}},
                                 {"user", "next topic", "", {}},
                                 {"assistant", "ok", "", {}},
                                 {"user", "last", "", {}},
                                 {"assistant", "ok", "", {}}};
    const auto count = [](const std::string& s) { return s.size() / 4 + 1; };
    const Snapshot snap = store.observe(msgs, count);
    CHECK(snap.terms && !snap.terms->empty());
    bool found = false;
    for (const auto& [key, ts] : *snap.terms) found = found || has(ts, "retry");
    CHECK(found);
}

void test_search_words_match_exactly_only() {
    std::vector<std::string> goal = {"bookkeeping", "ledgerd", "service", "small"};
    add_search_terms(goal, {"test suite", "service"}, TermOptions{});
    CHECK(has(goal, std::string(1, kSearchMark) + "suite") && has(goal, std::string(1, kSearchMark) + "test"));
    CHECK(!has(goal, std::string(1, kSearchMark) + "service"));  // the section text holds it already
    const std::vector<std::string> other = {"parser", "report"};
    const std::vector<const std::vector<std::string>*> docs = {&goal, &other};
    RecallOptions o;
    o.shared_start = true;
    o.contained = true;
    CHECK(recall_hits(docs, "which suite", 0.5, 1, o).size() == 1);  // the exact word finds the section
    CHECK(recall_hits(docs, "which suit", 0.5, 1, o).empty());       // a start-alike word does not
    CHECK(recall_hits(docs, "ledgers", 0.5, 1, o).size() == 1);      // the section text itself still does
}

// Fallback: search words act only when the words of the sections find nothing, so a request that the plain ranking
// answers cannot change
void test_search_words_as_fallback() {
    std::vector<std::string> a = {"ledgerd", "retries", "service"}, b = {"parser", "report", "tests"};
    add_search_terms(b, {"ledgerd", "bookkeeping"}, TermOptions{});
    const std::vector<const std::vector<std::string>*> docs = {&a, &b};
    RecallOptions mixed, fall;
    fall.search_fallback = true;
    CHECK(recall_hits(docs, "bookkeeping", 0.5, 1, mixed).size() == 1);
    CHECK(recall_hits(docs, "bookkeeping", 0.5, 1, fall).size() == 1);  // nothing else finds it: the words answer
    CHECK(recall_hits(docs, "ledgerd", 0.5, 1, fall).size() == 1);      // the plain ranking answers: section a only
    CHECK(recall_hits(docs, "ledgerd", 0.5, 1, fall)[0].cand == 0);
    CHECK(recall_hits(docs, "unrelated", 0.5, 1, fall).empty());
}

// The words are added to the summary answer: a missing, broken, or oversized list never costs the summary
std::string summary_head() {
    return R"({"add":[],"supersede":[],"resolve":[],"section_summary":"Set the retry limit.")";
}

std::vector<std::string> kept_words(const std::string& raw) {
    Ledger ledger;
    const auto d = ledger.apply_json_diff(raw, 1);
    CHECK(d.parsed_json && d.section_summary == "Set the retry limit.");
    return d.search_words;
}

void test_summary_survives_the_words() {
    const std::string head = summary_head();
    const auto keeps = kept_words;
    CHECK(keeps(head + "}").empty());                                        // no words
    CHECK(keeps(head + R"(,"words_en":"retry, backoff"})").empty());         // not a list
    CHECK(keeps(head + R"(,"words_en":[1,null,{"a":2}]})").empty());         // no strings
    CHECK(keeps(head + R"(,"words_en":["retry","backoff"]})").size() == 2);  // whole answer
}

// A list is bounded: by its length, by the bytes of a word, and a word that stands in both lists counts once
void test_word_lists_are_bounded() {
    const std::string head = summary_head();
    const auto keeps = kept_words;
    std::string many = head + R"(,"words_en":[)";
    for (size_t i = 0; i < 3 * kMaxDiffSearchWords; i++) many += (i ? ",\"w" : "\"w") + std::to_string(i) + "\"";
    many += ",\"" + std::string(kMaxSearchWordBytes + 1, 'x') + "\"]}";
    CHECK(keeps(many).size() == kMaxDiffWordsPerList);
    // Both lists: the user's first, a word that stands in both once (the user writes English, the lists overlap)
    const auto both = keeps(head + R"(,"words_en":["Retry","limit"],"words_user":["limit","Wiederholung"]})");
    CHECK(both == std::vector<std::string>({"limit", "Wiederholung", "Retry"}));  // a list is bounded
    const std::string long_word = R"(,"words_en":[")" + std::string(kMaxSearchWordBytes + 1, 'y') + R"(","ok"]})";
    CHECK(keeps(head + long_word) == std::vector<std::string>({"ok"}));  // a word over the byte bound is dropped
}

// Per section, over all chunks: at most kMaxSummarySearchWords words of kMaxSearchWordBytes bytes
void test_words_of_all_chunks_are_bounded() {
    std::vector<std::string> all;
    for (int chunk = 0; chunk < 6; chunk++) {
        std::vector<std::string> more;
        more.reserve(kMaxDiffSearchWords);
        for (size_t i = 0; i < kMaxDiffSearchWords; i++)
            more.push_back("c" + std::to_string(chunk) + "w" + std::to_string(i));
        merge_search_words(all, more);
    }
    CHECK(all.size() == kMaxSummarySearchWords);
}

// The summary call is the one of rc.9 before the words: the same prompt and schema, byte for byte (sha256 of the system
// and user text of a fixed section, and of the schema, whose keys are declared in the order the answer is written in);
// the words come from a second call
void test_summary_request_is_unchanged() {
    const auto req = summary_request({{"user", "Set the retry limit to 5.", "", {}}}, "- [1] a fact", 1000, "Before.");
    const std::string schema_text = ledger_diff_json_schema().dump();
    CHECK(tona::sha256_hex(req[0].content.data(), req[0].content.size()) ==
          "393b21c817dc0fddee24ac920b34b3ce311de0319d8222a1e3f6a3e2b346db02");
    CHECK(tona::sha256_hex(req[1].content.data(), req[1].content.size()) ==
          "bd6967881e6fe068fc0ec36b1ebd743b4760ac1290a4bea368e0ddb14dca1b34");
    CHECK(tona::sha256_hex(schema_text.data(), schema_text.size()) ==
          "de9ada8c9f8bd1bebeca9bb819f0288e5b5c4f60465083651deac8c1bdbcb722");
}

// The instruction of the second call: asks once for English and once for the user's language, and its schema needs both
void check_words_ask(const std::vector<Message>& req, const Message& last, const std::string& sample) {
    const std::string& ask = last.content;
    CHECK(last.role == "user" && ask.contains(kWordsEn) && ask.contains(kWordsUser));
    CHECK(ask.contains(std::to_string(kMaxDiffWordsPerList)) && ask.contains(sample));
    CHECK(!ask.contains("German") && !ask.contains("Deutsch"));
    // the user's list asks for the key terms of the section as a compound, as parts and as variants (measured in
    // research/measurements/2026-12-24-recall-cross-language.md); the English list for other names
    CHECK(ask.contains("compound") && ask.contains("separate parts") && ask.contains("other English names"));
    CHECK(!words_request(req, "{}", "").back().content.contains("How the user writes"));
    const json schema = words_json_schema();
    CHECK(schema["required"].size() == 2 && schema["properties"].size() == 2);
}

// The second call: the conversation goes on (request, the answer as the model's turn, the instruction)
void test_words_call() {
    const auto req = summary_request({{"user", "Set the retry limit to 5.", "", {}}}, "", 1000);
    const std::string sample = "- Setz das Limit auf 5.\n";
    const auto next = words_request(req, R"({"section_summary":"x"})", sample);
    CHECK(next.size() == req.size() + 2);
    for (size_t i = 0; i < req.size(); i++) CHECK(next[i].content == req[i].content);  // the cached prefix
    CHECK(next[req.size()].role == "assistant" && next[req.size()].content == R"({"section_summary":"x"})");
    check_words_ask(req, next.back(), sample);
}

// The answer is added to the summary answer; the summary stays, a broken answer changes nothing
void test_words_answer_joins_the_summary() {
    const std::string summary = R"({"add":[],"supersede":[],"resolve":[],"section_summary":"S."})";
    Ledger ledger;
    const auto d =
        ledger.apply_json_diff(with_words(summary, R"({"words_en":["retry","backoff"],"words_user":["wdh"]})"), 1);
    CHECK(d.section_summary == "S." && d.search_words == std::vector<std::string>({"wdh", "retry", "backoff"}));
    CHECK(with_words(summary, R"({"words_en":["retry")") == summary && with_words("{cut", "{}") == "{cut");
    CHECK(kWordsAnswerTokens >= kMaxDiffSearchWords * 4);
}

// The language sample of the user's own messages
void test_user_language_sample() {
    const std::vector<Message> chat = {{"user", "Bitte  setz das\nLimit auf 5.", "", {}},
                                       {"assistant", "ok", "", {}},
                                       {"user", "<system-reminder>date</system-reminder>", "", {}},
                                       {"user", std::string(400, 'x'), "", {}},
                                       {"user", "Und jetzt die Tests.", "", {}}};
    const std::string got = user_language_sample(chat);
    CHECK(got.contains("- Bitte setz das Limit auf 5.\n"));  // spread from the first to the last user message
    CHECK(got.contains("- Und jetzt die Tests.\n") && !got.contains("system-reminder"));
    CHECK(got.size() <= kSampleMessages * (kSampleChars + 8));
}

// The retry after a cut summary: the same conversation, a last line for the summary alone, a schema with that key only
void test_summary_retry_request() {
    const auto req = summary_request({{"user", "Set the retry limit to 5.", "", {}}}, "", 1000);
    const auto retry = summary_only_request(req);
    CHECK(retry.size() == req.size() && retry[0].content == req[0].content);
    CHECK(retry.back().content.starts_with(req.back().content) && retry.back().content.contains("only the key"));
    CHECK(retry.back().content.contains(std::to_string(kSummaryWords)));
    const json schema = summary_only_json_schema();
    CHECK(schema["required"].size() == 1 && schema["properties"].contains("section_summary"));
    Ledger ledger;
    const auto d = ledger.apply_json_diff(R"({"section_summary":"Set the limit."})", 1);
    CHECK(d.parsed_json && d.section_summary == "Set the limit." && d.added == 0);
    CHECK(kSummaryOnlyTokens >= kSummaryWords * 2);
}

// Six sections of three words each, with search words of their own
std::vector<std::vector<std::string>> fallback_sections(const std::vector<std::string>& vocab) {
    std::vector<std::vector<std::string>> secs(6);
    for (size_t i = 0; i < secs.size(); i++) {
        for (size_t k = 0; k < 3; k++) secs[i].push_back(vocab[(i * 3 + k * 5) % vocab.size()]);
        std::sort(secs[i].begin(), secs[i].end());
        secs[i].erase(std::unique(secs[i].begin(), secs[i].end()), secs[i].end());
        add_search_terms(secs[i],
                         {vocab[(i + 1) % vocab.size()], "general" + std::to_string(i), "term" + std::to_string(i % 2)},
                         TermOptions{});
    }
    return secs;
}

struct FallbackCounts {
    size_t checked = 0;  // questions the plain words answer: the fallback must give the same hits
    size_t rescued = 0;  // hits the fallback adds to questions the plain words leave empty
};

void tally_fallback(const std::vector<const std::vector<std::string>*>& docs, const std::string& q,
                    const RecallOptions& plain, const RecallOptions& fall, FallbackCounts& counts) {
    const auto want = recall_hits(docs, q, 0.5, 2, plain);
    const auto got = recall_hits(docs, q, 0.5, 2, fall);
    if (want.empty()) {
        counts.rescued += got.size();
        return;
    }
    counts.checked++;
    CHECK(got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); i++) {
        CHECK(got[i].cand == want[i].cand && got[i].cover == want[i].cover);
    }
}

// Zero changed answers: wherever the sections' own words find a hit, the fallback returns the same hits, in the same
// order with the same cover, whatever search words the sections carry
void test_fallback_changes_no_plain_answer() {
    const std::vector<std::string> vocab = {"retry", "limit", "parser", "report", "export", "cache", "token", "queue"};
    const auto secs = fallback_sections(vocab);
    std::vector<const std::vector<std::string>*> docs;
    docs.reserve(secs.size());
    for (const auto& d : secs) docs.push_back(&d);
    RecallOptions plain, fall;
    plain.search_terms = false;
    fall.search_fallback = true;
    FallbackCounts counts;
    for (size_t a = 0; a < vocab.size(); a++) {
        for (size_t b = 0; b < vocab.size(); b++) {
            for (const char* extra : {"", " general1", " term0"}) {
                tally_fallback(docs, vocab[a] + " " + vocab[b] + extra, plain, fall, counts);
            }
        }
    }
    CHECK(counts.checked > 20);
    CHECK(counts.rescued > 0);  // the words do answer something the plain words do not
}

}  // namespace

int main() {
    return tona::test::guard("recall_words", [] {
        test_defaults_are_the_plain_words();
        test_identifier_parts();
        test_stemming_maps_forms_to_one_word();
        test_unicode_words();
        test_words_that_start_alike();
        test_words_of_most_requests_count_less();
        test_search_words_of_a_diff();
        test_current_request_and_request_sets();
        test_cover_counts_known_words_only();
        test_search_words_match_exactly_only();
        test_store_indexes_with_the_options();
        test_search_words_as_fallback();
        test_fallback_changes_no_plain_answer();
        test_summary_survives_the_words();
        test_word_lists_are_bounded();
        test_words_of_all_chunks_are_bounded();
        test_summary_request_is_unchanged();
        test_words_call();
        test_words_answer_joins_the_summary();
        test_user_language_sample();
        test_summary_retry_request();
        std::puts("recall_words: ok");
        return 0;
    });
}
