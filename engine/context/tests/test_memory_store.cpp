// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The files of project memory (#1642): separation of tenants and projects, erase (the text is in no file afterwards),
// caps, permissions, and the refusal of texts that must not be kept.
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>

#ifndef _WIN32
#include <sys/stat.h>
#endif

#include "context/memory/memory_filters.h"
#include "context/memory/memory_store.h"
#include "context/memory/memory_store_io.h"
#include "context/tests/memory_testkit.h"
#include "testing/sanitizer.h"

namespace {

using namespace tona::context;
using namespace tona::context::memory_test;

NewEntry entry(MemoryKind k, const std::string& text, bool by_hand = true) {
    NewEntry e;
    e.kind = k;
    e.text = text;
    e.by_hand = by_hand;
    return e;
}

void test_off_writes_nothing() {
    Scratch s("mem-off");
    MemoryStore st(s.dir / "projects");
    // Global opt-out: turning an unknown project off writes no project file, and add refuses it
    CHECK(st.set_default(1, false) == StoreResult::Ok);
    CHECK(st.set_enabled(1, kKeyA, false) == StoreResult::Ok);
    CHECK(!st.get(1, kKeyA).has_value());
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Rule, "Always run the formatter.")) == StoreResult::NotFound);
    CHECK(st.set_enabled(1, kKeyA, true, {"repo", "/work/repo"}) == StoreResult::Ok);
    CHECK(st.set_enabled(1, kKeyA, false) == StoreResult::Ok);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Rule, "Always run the formatter.")) == StoreResult::Disabled);
    // With default on (tenant 2): per-project off writes `"enabled": false` and persists over restarts
    CHECK(st.default_enabled(2) && st.effective_enabled(2, kKeyA));
    CHECK(st.set_enabled(2, kKeyA, false) == StoreResult::Ok);
    CHECK(!st.effective_enabled(2, kKeyA));
    CHECK(st.add(2, kKeyA, entry(MemoryKind::Rule, "Always run the formatter.")) == StoreResult::Disabled);
    MemoryStore again(s.dir / "projects");
    CHECK(again.default_enabled(2) && !again.effective_enabled(2, kKeyA));
    CHECK(again.get(2, kKeyA).has_value() && !must(again.get(2, kKeyA)).enabled);
}

void test_round_trip_and_permissions() {
    Scratch s("mem-roundtrip");
    MemoryStore st(s.dir / "projects");
    CHECK(st.set_enabled(1, kKeyA, true, {"repo", "/work/repo"}) == StoreResult::Ok);
    std::string id;
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Rule, "Never commit directly to main."), &id) == StoreResult::Ok);
    CHECK(id == "M1");
    // A new store reads the same file
    MemoryStore again(s.dir / "projects");
    const auto p = again.get(1, kKeyA);
    CHECK(p.has_value() && p->enabled && p->name == "repo" && p->path == "/work/repo");
    CHECK(must(p).entries.size() == 1 && must(p).entries[0].text == "Never commit directly to main.");
    CHECK(must(p).entries[0].status == MemoryStatus::Active && !must(p).entries[0].date.empty());
#ifndef _WIN32
    struct stat st_dir{};
    CHECK(::stat((s.dir / "projects").c_str(), &st_dir) == 0 && (st_dir.st_mode & 0777) == 0700);
    for (const auto& de : fs::directory_iterator(s.dir / "projects")) {
        struct stat st_file{};
        CHECK(::stat(de.path().c_str(), &st_file) == 0 && (st_file.st_mode & 0777) == 0600);
    }
#endif
}

void test_tenants_and_projects_never_mix() {
    Scratch s("mem-mix");
    MemoryStore st(s.dir / "projects");
    CHECK(st.set_enabled(1, kKeyA, true) == StoreResult::Ok);
    CHECK(st.set_enabled(2, kKeyA, true) == StoreResult::Ok);
    CHECK(st.set_enabled(1, kKeyB, true) == StoreResult::Ok);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Fact, "Tenant one secretless fact about project A.")) == StoreResult::Ok);
    CHECK(must(st.get(2, kKeyA)).entries.empty());
    CHECK(must(st.get(1, kKeyB)).entries.empty());
    CHECK(st.list(1).size() == 2 && st.list(2).size() == 1 && st.list(3).empty());
    // A file moved to another tenant's name is not read
    fs::copy_file(s.dir / "projects" / "0000000000000001-00000000000000a1.json",
                  s.dir / "projects" / "0000000000000003-00000000000000a1.json");
    MemoryStore fresh(s.dir / "projects");
    CHECK(!fresh.get(3, kKeyA).has_value());
    // A key that is no 16 hex digits never reaches a path
    CHECK(st.set_enabled(1, "../../escape", true) == StoreResult::BadKey);
    CHECK(!st.get(1, "../../escape").has_value());
    CHECK(files_below(s.dir) == 4);
}

void test_refused_texts() {
    Scratch s("mem-refuse");
    MemoryStore st(s.dir / "projects");
    CHECK(st.set_enabled(1, kKeyA, true) == StoreResult::Ok);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Fact, "  ")) == StoreResult::Empty);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Fact, std::string(kMemoryMaxTextChars + 1, 'x'))) == StoreResult::TooLong);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Fact, "The key is sk-abcdef1234567890abcdef1234 for uploads.")) ==
          StoreResult::Secret);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Rule, "Always\xe2\x80\x8b use tabs.")) == StoreResult::Hidden);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Rule, "Never commit API keys to the repository.")) == StoreResult::Ok);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Fact, "The token limit is 8,192 for this model.")) == StoreResult::Ok);
    CHECK(!anywhere_below(s.dir, "sk-abcdef"));
}

void test_dedupe_and_replacement() {
    Scratch s("mem-replace");
    MemoryStore st(s.dir / "projects");
    CHECK(st.set_enabled(1, kKeyA, true) == StoreResult::Ok);
    std::string a, b, c;
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Decision, "We use PostgreSQL for the billing service."), &a) ==
          StoreResult::Ok);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Decision, "we use  postgresql for the billing service."), &b) ==
          StoreResult::Ok);
    CHECK(a == b && must(st.get(1, kKeyA)).entries.size() == 1);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Decision, "We use MySQL for the billing service."), &c) ==
          StoreResult::Ok);
    const auto p = st.get(1, kKeyA);
    CHECK(must(p).entries.size() == 2);
    CHECK(must(p).entries[0].status == MemoryStatus::Replaced && must(p).entries[0].superseded_by == c);
    CHECK(must(p).entries[1].status == MemoryStatus::Active);
    // Erasing the new entry erases the one it replaced, text and all
    CHECK(st.erase(1, kKeyA, c) == StoreResult::Ok);
    CHECK(must(st.get(1, kKeyA)).entries.empty());
    CHECK(!anywhere_below(s.dir, "PostgreSQL") && !anywhere_below(s.dir, "MySQL"));
}

void test_edit_keeps_the_old_text_until_delete() {
    Scratch s("mem-edit");
    MemoryStore st(s.dir / "projects");
    CHECK(st.set_enabled(1, kKeyA, true) == StoreResult::Ok);
    std::string id;
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Rule, "Use tabs for indentation in this repo."), &id) == StoreResult::Ok);
    CHECK(st.edit(1, kKeyA, id, "Use two spaces for indentation in this repo.") == StoreResult::Ok);
    const auto p = st.get(1, kKeyA);
    CHECK(must(p).entries[0].text == "Use two spaces for indentation in this repo.");
    CHECK(must(p).entries[0].replaced == "Use tabs for indentation in this repo.");
    CHECK(st.erase(1, kKeyA, id) == StoreResult::Ok);
    CHECK(!anywhere_below(s.dir, "tabs for indentation") && !anywhere_below(s.dir, "two spaces"));
    CHECK(st.erase(1, kKeyA, id) == StoreResult::NotFound);
}

void test_noted_and_sure() {
    Scratch s("mem-noted");
    MemoryStore st(s.dir / "projects");
    CHECK(st.set_enabled(1, kKeyA, true) == StoreResult::Ok);
    NewEntry m = entry(MemoryKind::Decision, "We decided to use Redis for the cache.", false);
    m.strength = MemoryStrength::Noted;
    m.session = "chat1";
    std::string id;
    CHECK(st.add(1, kKeyA, m, &id) == StoreResult::Ok);
    CHECK(must(st.get(1, kKeyA)).entries[0].strength == MemoryStrength::Noted);
    // The same statement in the same chat changes nothing; in another chat it becomes sure
    CHECK(st.add(1, kKeyA, m) == StoreResult::Ok);
    CHECK(must(st.get(1, kKeyA)).entries[0].strength == MemoryStrength::Noted);
    m.session = "chat2";
    CHECK(st.add(1, kKeyA, m) == StoreResult::Ok);
    CHECK(must(st.get(1, kKeyA)).entries.size() == 1 &&
          must(st.get(1, kKeyA)).entries[0].strength == MemoryStrength::Sure);
    // An entry made by hand is sure whatever the caller asks
    NewEntry h = entry(MemoryKind::Fact, "The staging database lives in Frankfurt.", true);
    h.strength = MemoryStrength::Noted;
    CHECK(st.add(1, kKeyA, h, &id) == StoreResult::Ok);
    CHECK(must(st.get(1, kKeyA)).entries[1].strength == MemoryStrength::Sure);
    // The noted entries have a cap: the oldest goes
    for (size_t i = 0; i < kMemoryMaxNoted + 5; i++) {
        NewEntry n = entry(MemoryKind::Rule,
                           "Note number " + std::to_string(i) + " about unrelated thing " +
                               std::string(1, static_cast<char>('a' + i % 26)) + std::to_string(i * 7),
                           false);
        n.strength = MemoryStrength::Noted;
        (void)st.add(1, kKeyA, n);
    }
    size_t noted = 0;
    const auto project = st.get(1, kKeyA);
    for (const auto& e : must(project).entries)
        noted += e.strength == MemoryStrength::Noted && e.status == MemoryStatus::Active;
    CHECK(noted <= kMemoryMaxNoted);
}

void test_forget_best() {
    Scratch s("mem-forget");
    MemoryStore st(s.dir / "projects");
    CHECK(st.set_enabled(1, kKeyA, true) == StoreResult::Ok);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Rule, "Use tabs for indentation in this repo.", true)) == StoreResult::Ok);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Rule, "Run the formatter before every commit here.", true)) ==
          StoreResult::Ok);
    // Nothing close: nothing changes
    CHECK(st.forget_best(1, kKeyA, "the deployment pipeline", "").empty());
    CHECK(must(st.get(1, kKeyA)).entries.size() == 2);
    // One clear match goes, the other stays
    CHECK(st.forget_best(1, kKeyA, "tabs for indentation", "") == "M1");
    CHECK(must(st.get(1, kKeyA)).entries.size() == 1);
    CHECK(!anywhere_below(s.dir, "tabs for indentation"));
    // Two that fit equally: nothing is deleted
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Rule, "Run the linter before every merge here.", true)) ==
          StoreResult::Ok);
    CHECK(st.forget_best(1, kKeyA, "run before every here", "").empty());
    CHECK(must(st.get(1, kKeyA)).entries.size() == 2);
}

void test_default_setting() {
    Scratch s("mem-default");
    MemoryStore st(s.dir / "projects");
    // On by default for every tenant
    CHECK(st.default_enabled(1) && st.default_enabled(2));
    CHECK(st.effective_enabled(1, kKeyA));
    // Per-project off overrides the default and persists
    CHECK(st.set_enabled(1, kKeyA, false) == StoreResult::Ok);
    CHECK(!st.effective_enabled(1, kKeyA) && st.effective_enabled(1, kKeyB));
    // Enable project B on disk, then switch all projects of tenant 1 off (`tona memory off --all`)
    CHECK(st.set_enabled(1, kKeyB, true, {"repo", "/work/repo"}) == StoreResult::Ok);
    CHECK(st.set_enabled(2, kKeyB, true, {"other", "/work/other"}) == StoreResult::Ok);
    CHECK(st.set_default(1, false) == StoreResult::Ok);
    CHECK(!st.default_enabled(1) && st.default_enabled(2));
    CHECK(!st.effective_enabled(1, kKeyB) && !must(st.get(1, kKeyB)).enabled);
    CHECK(st.effective_enabled(2, kKeyB) && must(st.get(2, kKeyB)).enabled);
    // Persists across restart; re-enabling one project overrides the off default
    MemoryStore again(s.dir / "projects");
    CHECK(!again.default_enabled(1) && again.default_enabled(2));
    CHECK(!again.effective_enabled(1, kKeyB) && !again.effective_enabled(1, kKeyA));
    CHECK(again.set_enabled(1, kKeyB, true) == StoreResult::Ok);
    CHECK(!again.default_enabled(1) && again.effective_enabled(1, kKeyB) && !again.effective_enabled(1, kKeyA));
    // `tona memory on --all` turns the default and existing projects of tenant 1 back on
    CHECK(again.set_default(1, true) == StoreResult::Ok);
    CHECK(again.default_enabled(1) && again.effective_enabled(1, kKeyA) && again.effective_enabled(1, kKeyB));
}

void test_erased_text_does_not_come_back() {
    Scratch s("mem-erased");
    MemoryStore st(s.dir / "projects");
    CHECK(st.set_enabled(1, kKeyA, true) == StoreResult::Ok);
    std::string id;
    NewEntry from_chat = entry(MemoryKind::Rule, "Always sign the release tags.", false);
    CHECK(st.add(1, kKeyA, from_chat, &id) == StoreResult::Ok);
    CHECK(st.erase(1, kKeyA, id) == StoreResult::Ok);
    CHECK(st.refuses(1, kKeyA, "always  sign the release tags."));
    CHECK(st.add(1, kKeyA, from_chat) == StoreResult::Erased);
    CHECK(!anywhere_below(s.dir, "sign the release tags"));
    // The user's own entry overrides the hash
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Rule, "Always sign the release tags.", true)) == StoreResult::Ok);
    CHECK(!st.refuses(1, kKeyA, "Always sign the release tags."));
}

void test_caps() {
    Scratch s("mem-cap");
    MemoryStore st(s.dir / "projects");
    CHECK(st.set_enabled(1, kKeyA, true) == StoreResult::Ok);
    StoreResult last = StoreResult::Ok;
    size_t added = 0;
    for (size_t i = 0; i < kMemoryMaxEntries + 20 && last == StoreResult::Ok; i++) {
        // Distinct words, so that no entry replaces another
        const auto word = [](size_t n) {
            std::string w = "w";
            for (; n > 0; n /= 26) w.push_back(static_cast<char>('a' + n % 26));
            return w;
        };
        std::string text =
            "Fact " + word(i + 1) + " " + word(i * 31 + 7) + " " + word(i * 17 + 3) + " " + word(i * 13 + 5);
        // Under AddressSanitizer an add costs the square of the entries, so three-byte letters fill the file cap with
        // about half the entries; the cap of 500 entries is the other branch and runs in the normal build
        const bool san = tona::test::kAddressSanitized;
        for (int k = 0; k < (san ? 55 : 30); k++)
            text += san ? " \xE3\x81\x82\xE3\x81\x84\xE3\x81\x86\xE3\x81\x88\xE3\x81\x8A" : " lorem ipsum";
        last = st.add(1, kKeyA, entry(MemoryKind::Fact, text));
        added += last == StoreResult::Ok;
    }
    CHECK(last == StoreResult::Full);
    CHECK(must(st.get(1, kKeyA)).entries.size() <= kMemoryMaxEntries && added > 100);
    for (const auto& de : fs::directory_iterator(s.dir / "projects"))
        CHECK(fs::file_size(de.path()) <= kMemoryMaxFileBytes);
}

void test_erase_project_and_adopt() {
    Scratch s("mem-adopt");
    MemoryStore st(s.dir / "projects");
    CHECK(st.set_enabled(1, kKeyA, true, {"old", "/gone/old"}) == StoreResult::Ok);
    CHECK(st.set_enabled(1, kKeyB, true, {"new", "/here/new"}) == StoreResult::Ok);
    CHECK(st.add(1, kKeyA, entry(MemoryKind::Rule, "Always keep the changelog current.")) == StoreResult::Ok);
    const auto exists = [](const std::string& p) { return p == "/here/new"; };
    CHECK(st.adopt(1, kKeyA, kKeyB, exists) == StoreResult::StillThere);  // the folder of B exists
    CHECK(st.adopt(1, kKeyB, kKeyA, exists) == StoreResult::Ok);          // the folder of A is gone
    CHECK(!st.get(1, kKeyA).has_value());
    CHECK(must(st.get(1, kKeyB)).entries.size() == 1);
    CHECK(st.get(2, kKeyB).has_value() == false);
    CHECK(st.erase_project(1, kKeyB) == StoreResult::Ok);
    CHECK(files_below(s.dir) == 0);
    CHECK(!anywhere_below(s.dir, "changelog"));
}

// An entry of the most characters, in a script with three-byte characters (20,992 Han characters: two entries share
// almost no word), drawn from a fixed generator
std::string longest_text(uint64_t& rng) {
    std::string text;
    for (size_t j = 0; j < kMemoryMaxTextChars; j++) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const auto cp = static_cast<uint32_t>(0x4E00 + (rng >> 33) % 20992);
        text += static_cast<char>(0xE0 | (cp >> 12));
        text += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        text += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return text;
}

// Writes the project file with `n` entries at once. Under a sanitizer an add costs the square of the entries, so the
// file is made directly and only the last add goes through the store.
void write_entries_directly(const fs::path& dir, const MemoryProject& base, size_t n, uint64_t& rng) {
    MemoryProject p = base;
    for (size_t i = 0; i < n; i++) {
        MemoryEntry e;
        e.id = "M" + std::to_string(p.next_id++);
        e.text = longest_text(rng);
        e.date = "2026-12-23";
        p.entries.push_back(e);
    }
    for (const auto& de : fs::directory_iterator(dir)) {
        std::ofstream out(de.path(), std::ios::binary | std::ios::trunc);
        out << project_to_json(1, p);
    }
}

// A project of the most entries, each as long as an entry may be in a script with three-byte characters, still saves:
// the file cap follows from the entry caps (memory_filters.h), not the other way round.
void test_a_full_project_saves() {
    Scratch s("mem-full");
    uint64_t rng = 12345;
    size_t first = 0;
    {
        MemoryStore st(s.dir / "projects");
        CHECK(st.set_enabled(1, kKeyA, true, {"repo", "/work/repo"}) == StoreResult::Ok);
        if (tona::test::kAddressSanitized) {
            first = kMemoryMaxEntries - 1;
            write_entries_directly(s.dir / "projects", must(st.get(1, kKeyA)), first, rng);
        }
    }
    MemoryStore st(s.dir / "projects");
    for (size_t i = first; i < kMemoryMaxEntries; i++) {
        const StoreResult r = st.add(1, kKeyA, entry(MemoryKind::Fact, longest_text(rng)));
        if (r != StoreResult::Ok)
            std::fprintf(stderr, "add %zu of %zu returned result %d\n", i, kMemoryMaxEntries, static_cast<int>(r));
        CHECK(r == StoreResult::Ok);
    }
    CHECK(must(st.get(1, kKeyA)).entries.size() == kMemoryMaxEntries);
}

// The fixed part of an entry and of an erased hash stay inside the constants the file cap is made of
void test_file_cap_overheads() {
    MemoryProject p;
    p.key = kKeyA;
    MemoryEntry e;
    e.id = "M99999";
    e.kind = MemoryKind::DeadEnd;
    e.date = "2026-12-23";
    e.session = "0123456789abcdef";
    e.strength = MemoryStrength::Noted;
    e.status = MemoryStatus::Replaced;
    e.superseded_by = "M99999";
    p.entries.push_back(e);
    const size_t with_entry = project_to_json(1, p).size();
    p.entries.clear();
    CHECK(with_entry - project_to_json(1, p).size() <= kMemoryEntryOverheadBytes);
    p.salt = std::string("0123456789abcdef0123456789abcdef");
    p.erased = {erased_hash(p.salt, "a"), erased_hash(p.salt, "b")};
    const size_t two = project_to_json(1, p).size();
    p.erased.clear();
    CHECK((two - project_to_json(1, p).size()) / 2 <= kMemoryErasedJsonBytes);
}

}  // namespace

int main() {
    test_off_writes_nothing();
    test_round_trip_and_permissions();
    test_tenants_and_projects_never_mix();
    test_refused_texts();
    test_dedupe_and_replacement();
    test_edit_keeps_the_old_text_until_delete();
    test_noted_and_sure();
    test_forget_best();
    test_default_setting();
    test_erased_text_does_not_come_back();
    test_caps();
    test_a_full_project_saves();
    test_file_cap_overheads();
    test_erase_project_and_adopt();
    std::printf("memory store tests passed\n");
    return 0;
}
