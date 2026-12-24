// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests of the word options of Lookback recall (#1637): identifier parts, light stemming, German words, and the
// share found counted over words that occur in the archive. Every option is off by default and then changes nothing.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "context/ledger.h"
#include "context/rank.h"
#include "context/session.h"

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
    CHECK(q.find("again") != std::string::npos);
    CHECK(q.find("done") != std::string::npos);
    CHECK(request_term_sets(msgs, TermOptions{}, false).size() == 2);
    const auto earlier = request_term_sets(msgs, TermOptions{}, true);
    CHECK(earlier.size() == 1);
    CHECK(has(earlier[0], "parser") && !has(earlier[0], "again"));
}

void test_search_words_of_a_diff() {
    Ledger ledger;
    const auto diff = ledger.apply_json_diff(
        R"({"add":[],"resolve":[],"section_summary":"x","search_words":["retries","api_key=sk-ABCDEFGHIJKLMNOPQRSTUVWX","limit"," ", 5]})",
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

}  // namespace

int main() {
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
    std::puts("recall_words: ok");
    return 0;
}
