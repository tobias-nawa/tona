// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for repeated-correction rule proposals (#1640): single vs. repeated corrections, unrelated topics,
// semantic similarity matching, one-time/question/paste/secret exclusions, and chat erasure.
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "context/memory/memory_corrections.h"
#include "context/memory/memory_semantic.h"
#include "context/memory/project_memory.h"
#include "context/tests/memory_testkit.h"

namespace {

using namespace tona::context;
using namespace tona::context::memory_test;

void test_repeat_threshold_and_clear() {
    CorrectionTracker tracker;
    // First correction is tracked as pending and does not propose a rule yet
    const auto first = tracker.observe(1, kKeyA, "No, use tabs instead of spaces.", "s1", "c1");
    CHECK(first.empty());
    CHECK(tracker.pending_count(1, kKeyA) == 1);

    // Repeating the same correction within one message counts only once
    const auto intra =
        tracker.observe(1, kKeyB, "No, use tabs instead of spaces. Actually, use tabs instead of spaces.", "s1", "c1");
    CHECK(intra.empty());
    CHECK(tracker.pending_count(1, kKeyB) == 1);

    // Second turn on the same subject triggers one proposal and clears the pending entry
    const auto second = tracker.observe(1, kKeyA, "Please use tabs instead of spaces.", "s2", "c2");
    CHECK(second.size() == 1);
    CHECK(second[0] == "Use tabs instead of spaces.");
    CHECK(tracker.pending_count(1, kKeyA) == 0);

    // A third unrelated correction starts fresh without proposing
    const auto third = tracker.observe(1, kKeyA, "Don't use raw pointers in engine modules.", "s3", "c2");
    CHECK(third.empty());
    CHECK(tracker.pending_count(1, kKeyA) == 1);
}

void test_semantic_paraphrase_matching() {
    CorrectionTracker tracker;
    const auto sim = [](std::string_view a, std::string_view b) -> double {
        const bool tabs_a = a.contains("tabs") || a.contains("blank characters");
        const bool tabs_b = b.contains("tabs") || b.contains("blank characters");
        return (tabs_a && tabs_b) ? 0.88 : 0.20;
    };

    CHECK(tracker.observe(1, kKeyA, "No, use tabs instead of spaces.", "s1", "c1", sim).empty());
    CHECK(tracker.pending_count(1, kKeyA) == 1);

    // Low lexical overlap, high semantic similarity -> matches and proposes
    const auto out = tracker.observe(1, kKeyA, "Stop indenting source files with blank characters.", "s2", "c2", sim);
    CHECK(out.size() == 1);
    CHECK(out[0] == "Stop indenting source files with blank characters.");
    CHECK(tracker.pending_count(1, kKeyA) == 0);
}

void test_exclusions() {
    CorrectionTracker tracker;
    // One-time cues ("this file", "now")
    CHECK(tracker.observe(1, kKeyA, "No, don't edit this file now.", "s1", "c1").empty());
    CHECK(tracker.pending_count(1, kKeyA) == 0);

    // Questions
    CHECK(tracker.observe(1, kKeyA, "No, should we use tabs instead of spaces?", "s1", "c1").empty());
    CHECK(tracker.pending_count(1, kKeyA) == 0);

    // Fenced code blocks
    CHECK(tracker.observe(1, kKeyA, "```\nNo, use tabs instead of spaces.\n```", "s1", "c1").empty());
    CHECK(tracker.pending_count(1, kKeyA) == 0);

    // Secrets
    CHECK(tracker.observe(1, kKeyA, "No, use key sk-abcdef1234567890abcdef1234 instead of old.", "s1", "c1").empty());
    CHECK(tracker.pending_count(1, kKeyA) == 0);

    // Hidden characters
    CHECK(tracker.observe(1, kKeyA, "No, use tabs\xe2\x80\x8b instead of spaces.", "s1", "c1").empty());
    CHECK(tracker.pending_count(1, kKeyA) == 0);

    // Plain conversational denial without a directive
    CHECK(tracker.observe(1, kKeyA, "No, that was a completely different bug.", "s1", "c1").empty());
    CHECK(tracker.pending_count(1, kKeyA) == 0);
}

void test_multilingual_and_erase_chat() {
    CorrectionTracker tracker;
    CHECK(tracker.observe(1, kKeyA, "Nein, nutze Tabs statt Leerzeichen.", "s1", "chat-del").empty());
    CHECK(tracker.observe(1, kKeyA, "Non, utilise des tabulations au lieu d'espaces.", "s2", "chat-keep").empty());
    CHECK(tracker.pending_count(1, kKeyA) == 2);

    // Erasing chat-del removes only its pending entry
    tracker.erase_chat(1, "chat-del");
    CHECK(tracker.pending_count(1, kKeyA) == 1);

    // Second turn for the German rule starts over (does not propose yet)
    CHECK(tracker.observe(1, kKeyA, "Verwende stattdessen Tabs statt Leerzeichen.", "s3", "chat-new").empty());
    CHECK(tracker.pending_count(1, kKeyA) == 2);

    // Erasing with nullopt tenant removes matching chat across tenants
    tracker.erase_chat(std::nullopt, "chat-keep");
    CHECK(tracker.pending_count(1, kKeyA) == 1);
}

void test_project_memory_integration() {
    Scratch dir("proj-corr");
    ProjectMemory pm(dir.dir);
    auto sem = std::make_shared<SemanticMatcher>([](std::string_view text) -> std::vector<float> {
        if (text.contains("tabs") || text.contains("Tabulatoren") || text.contains("indentation")) return {1.0f, 0.0f};
        return {0.0f, 1.0f};
    });
    pm.set_semantic(sem);
    CHECK(pm.status()["semantic_embeddings"] == true);

    const MemoryScope s{1, kKeyA, "shop", "/p", "sess-1", "chat-1"};
    std::vector<Message> turn1 = {{"user", "No, use tabs instead of spaces.", "", {}}};
    (void)pm.begin(turn1, s);
    CHECK(must(pm.store().get(1, kKeyA)).entries.empty());

    std::vector<Message> turn2 = {{"user", "No, use tabs instead of spaces.", "", {}},
                                  {"assistant", "Fixed.", "", {}},
                                  {"user", "Please use tabs instead of spaces.", "", {}}};
    (void)pm.begin(turn2, s);
    const MemoryProject proj = must(pm.store().get(1, kKeyA));
    CHECK(proj.entries.size() == 1);
    CHECK(proj.entries[0].kind == MemoryKind::Rule && proj.entries[0].strength == MemoryStrength::Noted);
    CHECK(pm.status()["corrections_proposed"] == 1);

    // Cross-lingual semantic preview recalls the noted rule via cosine similarity
    const TokenCounter count = [](const std::string& t) { return (t.size() + 3) / 4; };
    const auto blk = pm.preview(1, kKeyA, "Welche Tabulatoren brauchen wir?", 4096, count);
    CHECK(blk.picks.size() == 1 && blk.picks[0].id == proj.entries[0].id);

    // [tona:no-memory] suppresses repeated-correction tracking completely
    const MemoryScope opt_out{1, kKeyB, "other", "/q", "sess-2", "chat-2"};
    std::vector<Message> m1 = {{"user", "[tona:no-memory]\nNo, use snake_case instead of camelCase.", "", {}}};
    (void)pm.begin(m1, opt_out);
    std::vector<Message> m2 = {{"user", "[tona:no-memory]\nNo, use snake_case instead of camelCase.", "", {}},
                               {"assistant", "Ok.", "", {}},
                               {"user", "Please use snake_case instead of camelCase.", "", {}}};
    (void)pm.begin(m2, opt_out);
    CHECK(!pm.store().get(1, kKeyB).has_value());
}

}  // namespace

int main() try {
    test_repeat_threshold_and_clear();
    test_semantic_paraphrase_matching();
    test_exclusions();
    test_multilingual_and_erase_chat();
    test_project_memory_integration();
    std::printf("memory corrections tests passed\n");
    return 0;
} catch (...) {
    return 2;
}
