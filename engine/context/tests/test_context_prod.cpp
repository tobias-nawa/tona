// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for Lookback v2.4 production features (#74): RAM-proportional archive_cap_, 0600 disk persistence
// (round-trip, POSIX permissions, TTL/LRU eviction, corrupt-file resilience), Stage-1 deterministic observation
// masking, and multilingual (DE/EN/FR/ES/IT) non-coding extractor cues.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#endif

#include "context/compactor.h"
#include "context/extractor.h"
#include "context/session/persist.h"
#include "context/session/session.h"
#include "context/tool_digest.h"

namespace {

using namespace tona::context;
namespace fs = std::filesystem;

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr)

size_t rough_tokens(const std::string& s) { return (s.size() + 3) / 4; }

struct TempCacheDir {
    fs::path path;
    explicit TempCacheDir(const std::string& tag) {
        path = fs::current_path() / ("tmp_lookback_" + tag);
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    ~TempCacheDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TempCacheDir(const TempCacheDir&) = delete;
    TempCacheDir& operator=(const TempCacheDir&) = delete;
};

void test_ram_archive_cap_formula() {
    constexpr uint64_t kGiB = 1ULL << 30;
    constexpr size_t kMiB = size_t{1} << 20;
    CHECK(archive_cap_for_ram(0) == 8 * kMiB);
    CHECK(archive_cap_for_ram(2 * kGiB) == 4 * kMiB);
    CHECK(archive_cap_for_ram(8 * kGiB) == 8 * kMiB);
    CHECK(archive_cap_for_ram(16 * kGiB) == 16 * kMiB);
    CHECK(archive_cap_for_ram(32 * kGiB) == 32 * kMiB);
    CHECK(archive_cap_for_ram(64 * kGiB) == 32 * kMiB);
    CHECK(archive_cap_for_ram(128 * kGiB) == 32 * kMiB);
    const size_t host_cap = default_archive_cap();
    CHECK(host_cap >= 4 * kMiB && host_cap <= 32 * kMiB);

    // Verify oversized archived tool outputs are clipped to ~4096 chars when closed sections are archived on branch.
    SessionStore store(4, 200, 4 * kMiB);
    std::vector<Message> msgs = {
        {"system", "System.", "", {}},
        {"user", "Section 0 setup.", "", {}},
        {"assistant", "Setup complete.", "", {}},
        {"user", "Section 1 read big log.", "", {}},
        {"assistant", "Reading big file.", "", {{"c1", "Read", {{"file_path", "big.log"}}}}},
        {"tool", std::string(12000, 'X'), "c1", {}},
        {"user", "Section 2 follow-up.", "", {}},
        {"assistant", "Done reading.", "", {}},
    };
    (void)store.observe(msgs, rough_tokens);
    // Keep section 0 (indices 0..2), replace section 1+ so closed section 1 (sec.first == 3 >= keep) gets archived.
    std::vector<Message> diverged = {
        {"system", "System.", "", {}},
        {"user", "Section 0 setup.", "", {}},
        {"assistant", "Setup complete.", "", {}},
        {"user", "Different direction.", "", {}},
    };
    const Snapshot snap = store.observe(diverged, rough_tokens);
    CHECK(snap.archive != nullptr && !snap.archive->empty());
    bool checked_tool = false;
    for (const auto& entry : *snap.archive) {
        for (const auto& m : entry.msgs) {
            if (m.role == "tool") {
                CHECK(m.content.size() < 4300);
                CHECK(m.content.contains("bytes omitted"));
                checked_tool = true;
            }
        }
    }
    CHECK(checked_tool);
}

void test_persist_roundtrip_and_permissions() {
    TempCacheDir tmp("roundtrip");
    PersistConfig cfg;
    cfg.enabled = true;
    cfg.dir = tmp.path;
    auto persist = std::make_shared<PersistStore>(cfg);

    std::vector<Message> msgs = {
        {"system", "System.", "", {}},
        {"user", "Build invoice exporter. Never edit vendor/ files.", "", {}},
        {"assistant", "Decision: use rates_new.json for FX.", "", {}},
        {"user", "Continue with tests.", "", {}},
        {"assistant", "Tests passed.", "", {}},
    };

    {
        SessionStore store(4, 20, 4 << 20, persist);
        const Snapshot snap = store.observe(msgs, rough_tokens);
        const auto work = store.next_work();
        if (!work.has_value()) std::abort();
        SectionSummary sm;
        sm.text = "Set up FX rates using rates_new.json.";
        sm.tokens = 12;
        sm.model = true;
        sm.scope = "billing";
        CHECK(store.store_summary(work->session, work->key, std::move(sm), ""));
        CHECK(snap.id == work->session);
    }

#ifndef _WIN32
    struct stat dir_st{};
    CHECK(::stat(tmp.path.c_str(), &dir_st) == 0);
    CHECK((dir_st.st_mode & 0777) == 0700);
    size_t json_count = 0;
    for (const auto& entry : fs::directory_iterator(tmp.path)) {
        if (entry.path().extension() != ".json") continue;
        json_count++;
        struct stat file_st{};
        CHECK(::stat(entry.path().c_str(), &file_st) == 0);
        CHECK((file_st.st_mode & 0777) == 0600);
        // Verify raw conversation text is never written verbatim outside summaries/ledger.
        std::ifstream in(entry.path());
        const std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        CHECK(content.contains("rates_new.json"));
        CHECK(!content.contains("Continue with tests."));
    }
    CHECK(json_count == 1);
#endif

    // Recreate SessionStore from scratch and verify persisted summaries + ledger hydrate immediately.
    SessionStore reloaded(4, 20, 4 << 20, persist);
    const Snapshot snap2 = reloaded.observe(msgs, rough_tokens);
    CHECK(!snap2.summaries.empty());
    CHECK(reloaded.pending_sections() == 0);
    CHECK(snap2.ledger.render().contains("rates_new.json"));

    // RAM-only mode (enabled = false) writes no files.
    TempCacheDir ram_only("ramonly");
    PersistConfig off_cfg;
    off_cfg.enabled = false;
    off_cfg.dir = ram_only.path;
    auto off_store = std::make_shared<PersistStore>(off_cfg);
    CHECK(!off_store->active());
    CHECK(!off_store->save(12345, snap2.summaries, snap2.ledger));
    CHECK(!fs::exists(ram_only.path));
}

void test_persist_symlink_guard() {
#ifndef _WIN32
    // Pre-planted symlink at <target>.tmp must be unlinked and never followed to overwrite the target.
    TempCacheDir sym_dir("symlink_guard");
    const fs::path sentinel = sym_dir.path.parent_path() / "tmp_lookback_sentinel.txt";
    {
        std::ofstream s(sentinel);
        s << "untouched";
    }
    PersistConfig sym_cfg;
    sym_cfg.enabled = true;
    sym_cfg.dir = sym_dir.path;
    PersistStore sym_store(sym_cfg);
    std::unordered_map<uint64_t, SectionSummary> sums;
    sums[1] = {"Guard summary", 4, true, "", ""};
    Ledger ledger;
    CHECK(sym_store.save(42, sums, ledger, 2000));
    const fs::path tmp_link = sym_store.file_for(42).string() + ".tmp";
    fs::create_symlink(sentinel, tmp_link);
    CHECK(sym_store.save(42, sums, ledger, 2001));
    {
        std::ifstream s(sentinel);
        const std::string body((std::istreambuf_iterator<char>(s)), {});
        CHECK(body == "untouched");
    }
    std::error_code rm_ec;
    fs::remove(sentinel, rm_ec);
#endif
}

// A session resumed long after its last write keeps its summaries: by default only the size cap evicts (#1472)
void test_persist_default_keeps_old_sessions() {
    TempCacheDir tmp("noage");
    PersistConfig cfg;
    cfg.enabled = true;
    cfg.dir = tmp.path;
    PersistStore store(cfg);

    Ledger l;
    l.add_or_update({LedgerKind::Decision, "", "Decision: keep alpha_1.", {"alpha_1"}, "", 1, false, false});
    std::unordered_map<uint64_t, SectionSummary> sums;
    sums[1] = {"Summary of an old section", 10, true, "", ""};
    CHECK(store.save(201, sums, l, 1000));  // written decades before now

    std::unordered_map<uint64_t, SectionSummary> loaded;
    Ledger loaded_ledger;
    CHECK(store.load(201, loaded, loaded_ledger));
    CHECK(loaded.size() == 1);
    CHECK(store.prune() == 0);
    CHECK(fs::exists(store.file_for(201)));
}

void test_persist_ttl_lru_and_corrupt() {
    TempCacheDir tmp("ttllru");
    PersistConfig cfg;
    cfg.enabled = true;
    cfg.dir = tmp.path;
    cfg.max_age_s = 100;
    cfg.max_total_bytes = 600;
    PersistStore store(cfg);

    Ledger l;
    l.add_or_update({LedgerKind::Decision, "", "Decision: keep alpha_1.", {"alpha_1"}, "", 1, false, false});
    std::unordered_map<uint64_t, SectionSummary> sums;
    sums[1] = {"Summary text padding " + std::string(160, 'a'), 40, true, "", ""};

    CHECK(store.save(101, sums, l, 1000));
    CHECK(store.save(102, sums, l, 1050));
    // Saving at t=1150 expires fp=101 (age 150 > 100) and keeps fp=102 (age 100 <= 100) + fp=103 if within cap.
    CHECK(store.save(103, sums, l, 1150));
    CHECK(!fs::exists(store.file_for(101)));
    CHECK(fs::exists(store.file_for(103)));

    // LRU cap: saving another large file at t=1160 forces oldest (102) eviction to stay <= 600 bytes.
    CHECK(store.save(104, sums, l, 1160));
    CHECK(!fs::exists(store.file_for(102)));

    // Corrupt file resilience: truncated / malformed / wrong-version JSON must return false cleanly.
    const fs::path bad = store.file_for(999);
    {
        std::ofstream out(bad, std::ios::binary | std::ios::trunc);
        out << "{not valid json";
    }
    std::unordered_map<uint64_t, SectionSummary> out_sums;
    Ledger out_ledger;
    CHECK(!store.load(999, out_sums, out_ledger));
    {
        std::ofstream out(bad, std::ios::binary | std::ios::trunc);
        out << R"({"version":99,"updated_epoch_s":1160})";
    }
    CHECK(!store.load(999, out_sums, out_ledger));

    const size_t cleared = store.clear_all();
    CHECK(cleared >= 2);
    CHECK(store.clear_all() == 0);
}

void test_stage1_observation_masking() {
    std::vector<Message> msgs = {{"system", "System prompt.", "", {}}};
    for (int i = 0; i < 10; i++) {
        const std::string cid = "call_" + std::to_string(i);
        const std::string path = "src/mod_" + std::to_string(i) + ".cpp";
        msgs.push_back({"user", "Inspect file " + std::to_string(i), "", {}});
        msgs.push_back({"assistant", "Reading " + path, "", {{cid, "Read", {{"file_path", path}}}}});
        msgs.push_back({"tool", "CONTENT_" + std::to_string(i) + "_" + std::string(2000, 'z'), cid, {}});
    }

    SessionStore store(4, 2000);
    const Snapshot snap = store.observe(msgs, rough_tokens);

    // Choose n_ctx so total prompt tokens (~5300) sit between 0.55 * n_ctx (4950) and 0.75 * n_ctx (6750).
    CompactParams p;
    p.n_ctx = 9000;
    p.trigger = 0.75;
    p.mask_trigger = 0.55;
    p.mask_tools = true;
    p.mask_keep_recent_tools = 6;
    p.mask_min_chars = 1500;

    const Compacted res = compact(snap, msgs, 0, p, rough_tokens);
    CHECK(res.rewritten);
    CHECK(!res.fresh);
    CHECK(res.masked_tools == 4);
    CHECK(res.msgs.size() == msgs.size());

    int tool_seen = 0;
    for (size_t i = 0; i < res.msgs.size(); i++) {
        if (res.msgs[i].role != "tool") {
            CHECK(res.msgs[i].content == msgs[i].content);
            continue;
        }
        if (tool_seen < 4) {
            CHECK(res.msgs[i].content.starts_with("[output omitted: Read(src/mod_"));
            CHECK(res.msgs[i].content.contains("chars]"));
            CHECK(res.msgs[i].call_id == msgs[i].call_id);
        } else {
            CHECK(res.msgs[i].content == msgs[i].content);
        }
        tool_seen++;
    }
    CHECK(tool_seen == 10);

    // Disabled mask_tools leaves all messages untouched before trigger.
    p.mask_tools = false;
    const Compacted untouched = compact(snap, msgs, 0, p, rough_tokens);
    CHECK(!untouched.rewritten);
    CHECK(untouched.masked_tools == 0);
}

void test_multilingual_german_and_eu_cues() {
    Ledger ledger;
    const std::vector<Message> sec1 = {
        {"user", "Erstelle eine Steuerabrechnung. Regel: Alle Rechnungen immer in EUR-2026 ausstellen.", "", {}},
        {"assistant",
         "Entscheidung: Wir nutzen Steuerkonto DE89_alt. Offener Punkt: Beleg INV-4012 noch offen.",
         "",
         {}},
    };
    extract_section(sec1, 1, ledger);

    const std::vector<Message> sec2 = {
        {"user", "Achtung: Wir nehmen stattdessen konto_neu.csv, nicht mehr DE89_alt.", "", {}},
        {"assistant", "Verstanden, wir verwenden ab jetzt konto_neu.csv.", "", {}},
    };
    extract_section(sec2, 2, ledger);

    const std::string rendered = ledger.render();
    CHECK(rendered.contains("EUR-2026"));
    CHECK(rendered.contains("konto_neu.csv"));
    CHECK(rendered.contains("INV-4012"));
    CHECK(!rendered.contains("DE89_alt"));
    // Non-coding German chat must not hallucinate file_state / code entries.
    for (const auto& it : ledger.items()) {
        CHECK(it.kind != LedgerKind::FileState);
    }

    // Also verify French, Spanish, and Italian cues plus UTF-8 uppercase folding.
    Ledger eu;
    const std::vector<Message> sec_eu = {
        {"user", "R\xc3\x88GLE: Toujours valider le dossier FR-2026. Regola: sempre usare codice IT-2026.", "", {}},
        {"assistant",
         "D\xc3\x89"
         "CISION: Utiliser tarif_fr_v2.pdf. Decisi\xc3\xb3n: usar plan_es_v2.pdf. Decisione: adottare file_it_v2.pdf.",
         "",
         {}},
    };
    extract_section(sec_eu, 1, eu);
    const std::string eu_rendered = eu.render();
    CHECK(eu_rendered.contains("FR-2026"));
    CHECK(eu_rendered.contains("tarif_fr_v2.pdf"));
    CHECK(eu_rendered.contains("plan_es_v2.pdf"));
    CHECK(eu_rendered.contains("IT-2026"));
    CHECK(eu_rendered.contains("file_it_v2.pdf"));
}

void test_deeply_nested_tool_digest_safe() {
    const std::string deep = std::string(100000, '[') + std::string(100000, ']');
    const std::string out = compress_tool_output("tool", deep);
    CHECK(out.starts_with("[output omitted:"));
    CHECK(!out.contains("JSON array"));
}

}  // namespace

int main() {
    try {
        test_ram_archive_cap_formula();
        test_persist_roundtrip_and_permissions();
        test_persist_symlink_guard();
        test_persist_default_keeps_old_sessions();
        test_persist_ttl_lru_and_corrupt();
        test_stage1_observation_masking();
        test_multilingual_german_and_eu_cues();
        test_deeply_nested_tool_digest_safe();
        std::puts("test_context_prod: all checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_context_prod exception: %s\n", e.what());
        return 1;
    }
}
