// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for optional semantic matching in project memory: SemanticMatcher (L2 norm, cosine, LRU cache, fallback),
// paraphrase supersede in MemoryStore::add, semantic forget_best with ambiguity margin, and select_memory recall.
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "context/memory/memory_select.h"
#include "context/memory/memory_semantic.h"
#include "context/memory/memory_store.h"
#include "context/tests/memory_testkit.h"

namespace {

using namespace tona::context;
using namespace tona::context::memory_test;

bool close_to(double a, double b, double eps = 1e-4) { return std::fabs(a - b) < eps; }

size_t simple_tokens(const std::string& s) { return (s.size() + 3) / 4; }

NewEntry make_new(MemoryKind kind, const std::string& text) {
    NewEntry e;
    e.kind = kind;
    e.text = text;
    e.strength = MemoryStrength::Sure;
    return e;
}

MemoryEntry make_entry(const std::string& id, MemoryKind kind, const std::string& text) {
    MemoryEntry e;
    e.id = id;
    e.kind = kind;
    e.text = text;
    e.date = "2027-01-01";
    e.strength = MemoryStrength::Sure;
    e.status = MemoryStatus::Active;
    return e;
}

std::shared_ptr<SemanticMatcher> table_matcher(std::map<std::string, std::vector<float>> vecs, size_t* calls = nullptr,
                                               size_t cap = 2048) {
    return std::make_shared<SemanticMatcher>(
        [vecs = std::move(vecs), calls](std::string_view text) -> std::vector<float> {
            if (calls) (*calls)++;
            if (text == "__throw__") throw std::runtime_error("embed failure");
            const auto it = vecs.find(std::string(text));
            return it == vecs.end() ? std::vector<float>{} : it->second;
        },
        cap);
}

void test_matcher_basics() {
    const SemanticMatcher inactive(EmbedFn{});
    CHECK(!inactive.active());
    CHECK(inactive.embed("hello").empty());
    CHECK(close_to(inactive.cosine("hello", "hello"), 0.0));
    CHECK(inactive.cached() == 0);

    size_t calls = 0;
    const auto m = table_matcher(
        {
            {"a", {3.0f, 4.0f, 0.0f, 0.0f}},
            {"b", {0.0f, 0.0f, 2.0f, 0.0f}},
            {"c", {-6.0f, -8.0f, 0.0f, 0.0f}},
            {"zero", {0.0f, 0.0f, 0.0f, 0.0f}},
            {"short", {1.0f, 0.0f}},
        },
        &calls);
    CHECK(m->active());

    const std::vector<float> va = m->embed("a");
    CHECK(va.size() == 4 && close_to(va[0], 0.6) && close_to(va[1], 0.8));
    CHECK(calls == 1 && m->cached() == 1);

    // Cache hit avoids recomputation
    CHECK(close_to(m->cosine("a", "a"), 1.0));
    CHECK(calls == 1);

    CHECK(close_to(m->cosine("a", "b"), 0.0));
    CHECK(close_to(m->cosine("a", "c"), -1.0));
    CHECK(calls == 3 && m->cached() == 3);

    // Empty, zero-norm, throwing, and mismatched-dimension inputs fail gracefully
    CHECK(m->embed("").empty());
    CHECK(m->embed("zero").empty());
    CHECK(m->embed("__throw__").empty());
    CHECK(close_to(m->cosine("a", "zero"), 0.0));
    CHECK(close_to(m->cosine("a", "__throw__"), 0.0));
    CHECK(close_to(m->cosine("a", "short"), 0.0));
    CHECK(close_to(m->cosine("", "a"), 0.0));
}

void test_matcher_lru_eviction() {
    size_t calls = 0;
    const auto m = table_matcher(
        {
            {"k1", {1.0f, 0.0f, 0.0f, 0.0f}},
            {"k2", {0.0f, 1.0f, 0.0f, 0.0f}},
            {"k3", {0.0f, 0.0f, 1.0f, 0.0f}},
            {"k4", {0.0f, 0.0f, 0.0f, 1.0f}},
            {"k5", {1.0f, 1.0f, 0.0f, 0.0f}},
        },
        &calls, 4);

    CHECK(!m->embed("k1").empty() && !m->embed("k2").empty() && !m->embed("k3").empty() && !m->embed("k4").empty());
    CHECK(m->cached() == 4 && calls == 4);

    // Touch k1 so k2 becomes least recently used
    CHECK(!m->embed("k1").empty());
    CHECK(calls == 4);

    // Inserting k5 evicts k2
    CHECK(!m->embed("k5").empty());
    CHECK(m->cached() == 4 && calls == 5);

    // k1 stays cached; k2 must be recomputed
    CHECK(!m->embed("k1").empty());
    CHECK(calls == 5);
    CHECK(!m->embed("k2").empty());
    CHECK(calls == 6 && m->cached() == 4);
}

void test_store_semantic_supersede() {
    Scratch s("mem-sem-sup");
    MemoryStore store(s.dir);
    store.set_clock([] { return "2027-01-01"; });
    CHECK(store.set_enabled(1, kKeyA, true) == StoreResult::Ok);

    const std::string orig = "Keep source indentation at four spaces.";
    const std::string para = "Indent every block by four columns.";
    const std::string near_text = "Use trailing commas in multi-line lists.";
    const std::string diff_kind = "Tabs are forbidden across the repo.";

    store.set_semantic(table_matcher({
        {orig, {1.0f, 0.0f, 0.0f, 0.0f}},
        {para, {0.85f, 0.526783f, 0.0f, 0.0f}},       // cosine 0.85 with orig (>= 0.80)
        {near_text, {0.65f, 0.0f, 0.759934f, 0.0f}},  // cosine 0.65 with orig, 0.55 with para (< 0.80)
        {diff_kind, {0.95f, 0.0f, 0.0f, 0.312250f}},  // cosine 0.95 with orig, different kind
    }));

    std::string id_orig, id_near, id_fact, id_para;
    CHECK(store.add(1, kKeyA, make_new(MemoryKind::Rule, orig), &id_orig) == StoreResult::Ok);
    CHECK(store.add(1, kKeyA, make_new(MemoryKind::Rule, near_text), &id_near) == StoreResult::Ok);
    CHECK(store.add(1, kKeyA, make_new(MemoryKind::Fact, diff_kind), &id_fact) == StoreResult::Ok);

    // Neither cosine 0.65 nor different kind replaces orig
    auto p = must(store.get(1, kKeyA));
    CHECK(p.entries[0].status == MemoryStatus::Active);

    // Cosine 0.85 with same kind supersedes orig (and leaves near_text & Fact active)
    CHECK(store.add(1, kKeyA, make_new(MemoryKind::Rule, para), &id_para) == StoreResult::Ok);
    p = must(store.get(1, kKeyA));
    CHECK(p.entries[0].id == id_orig && p.entries[0].status == MemoryStatus::Replaced);
    CHECK(p.entries[0].superseded_by == id_para);
    CHECK(p.entries[1].id == id_near && p.entries[1].status == MemoryStatus::Active);
    CHECK(p.entries[2].id == id_fact && p.entries[2].status == MemoryStatus::Active);
    CHECK(p.entries[3].id == id_para && p.entries[3].status == MemoryStatus::Active);
}

void test_store_semantic_forget() {
    Scratch s("mem-sem-fgt");
    MemoryStore store(s.dir);
    store.set_clock([] { return "2027-01-01"; });
    CHECK(store.set_enabled(1, kKeyA, true) == StoreResult::Ok);

    const std::string e1 = "Deployments happen only on Tuesdays.";
    const std::string e2 = "Database runs PostgreSQL sixteen.";
    std::string id1, id2;
    CHECK(store.add(1, kKeyA, make_new(MemoryKind::Fact, e1), &id1) == StoreResult::Ok);
    CHECK(store.add(1, kKeyA, make_new(MemoryKind::Fact, e2), &id2) == StoreResult::Ok);

    // Unit vectors: e1=(1,0,0,0), e2=(0.6,0.8,0,0).
    // q_low: cos(e1)=0.75 (< 0.80); q_ambig: cos(e1)=0.86, cos(e2)=0.84 (0.86 < 0.84*1.15);
    // q_clear: cos(e1)=0.88, cos(e2)=0.528 (0.88 >= 0.528*1.15).
    store.set_semantic(table_matcher({
        {e1, {1.0f, 0.0f, 0.0f, 0.0f}},
        {e2, {0.6f, 0.8f, 0.0f, 0.0f}},
        {"shipping cadence", {0.75f, 0.0f, 0.661438f, 0.0f}},
        {"weekly storage release", {0.86f, 0.405f, 0.310443f, 0.0f}},
        {"we ship releases every Tuesday", {0.88f, 0.0f, 0.474974f, 0.0f}},
    }));

    CHECK(store.forget_best(1, kKeyA, "shipping cadence", "s1").empty());
    CHECK(store.forget_best(1, kKeyA, "weekly storage release", "s1").empty());
    CHECK(must(store.get(1, kKeyA)).entries.size() == 2);

    CHECK(store.forget_best(1, kKeyA, "we ship releases every Tuesday", "s1") == id1);
    CHECK(must(store.get(1, kKeyA)).entries.size() == 1);

    // Lexical forget still works with semantic disabled
    store.set_semantic(nullptr);
    CHECK(store.forget_best(1, kKeyA, "PostgreSQL sixteen", "s1") == id2);
    CHECK(must(store.get(1, kKeyA)).entries.empty());
}

void test_select_memory_semantic() {
    MemoryProject p;
    p.key = kKeyA;
    p.enabled = true;
    p.entries.push_back(make_entry("M1", MemoryKind::Fact, "The build system uses Ninja on Linux."));
    p.entries.push_back(make_entry("M2", MemoryKind::Fact, "Production backups run nightly at midnight."));

    const std::string query = "Which tool compiles the project?";
    // Without semantic matcher, zero lexical overlap selects nothing
    const MemoryBlock lex_only = select_memory(p, query, 2000, simple_tokens);
    CHECK(lex_only.picks.empty());

    // With semantic matcher, cosine 0.72 >= 0.55 recalls M1 while cosine 0.15 excludes M2
    const auto matcher = table_matcher({
        {p.entries[0].text, {1.0f, 0.0f, 0.0f, 0.0f}},
        {p.entries[1].text, {0.0f, 1.0f, 0.0f, 0.0f}},
        {query, {0.72f, 0.15f, 0.677569f, 0.0f}},
    });
    const MemoryBlock sem = select_memory(p, query, 2000, simple_tokens, matcher.get());
    CHECK(sem.picks.size() == 1 && sem.picks[0].id == "M1" && !sem.picks[0].always);
}

}  // namespace

int main() {
    test_matcher_basics();
    test_matcher_lru_eviction();
    test_store_semantic_supersede();
    test_store_semantic_forget();
    test_select_memory_semantic();
    std::printf("memory semantic tests passed\n");
    return 0;
}
