// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests of the word options of Lookback recall (#1637): identifier parts, light stemming, German words, and the
// share found counted over words that occur in the archive. Every option is off by default and then changes nothing.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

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

void test_german_words() {
    TermOptions o;
    o.german = true;
    const auto t = terms("Für den Bereich gilt: Blockgröße ist 500", o);
    CHECK(has(t, "blockgröße"));
    CHECK(has(t, "bereich"));
    CHECK(!has(t, "für"));
    CHECK(!has(t, "den"));
    CHECK(has(terms("Prüfprotokoll", o), "prüfprotokoll"));
    CHECK(!has(terms("Prüfprotokoll"), "prüfprotokoll"));  // plain: split at the umlaut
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

}  // namespace

int main() {
    test_defaults_are_the_plain_words();
    test_identifier_parts();
    test_stemming_maps_forms_to_one_word();
    test_german_words();
    test_cover_counts_known_words_only();
    test_store_indexes_with_the_options();
    std::puts("recall_words: ok");
    return 0;
}
