// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for Lookback session isolation (#767): strict tenant partitioning (RAM + 0600 disk), explicit
// session/agent keying, unscoped starter-prompt collision prevention, RAM-scaled max_sessions, global archive cap
// eviction, and O(1) keyed observe latency across 4-8 concurrent sessions.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#include "context/compactor.h"
#include "context/session/persist.h"
#include "context/session/session.h"
#include "testing/sanitizer.h"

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
        path = fs::current_path() / ("tmp_lookback_iso_" + tag);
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

std::vector<Message> make_secret_convo(const std::string& secret_file) {
    return {
        {"system", "You are a helpful assistant.", "", {}},
        {"user", "Hi", "", {}},
        {"assistant", "Decision: store credentials only in " + secret_file + ".", "", {}},
        {"user", "Continue working on " + secret_file + ".", "", {}},
        {"assistant", "Confirmed, using " + secret_file + ".", "", {}},
    };
}

void test_tenant_isolation_ram_and_disk() {
    TempCacheDir tmp("tenant");
    PersistConfig cfg;
    cfg.enabled = true;
    cfg.dir = tmp.path;
    auto persist = std::make_shared<PersistStore>(cfg);

    const std::vector<Message> identical = make_secret_convo("tenant_a_vault.json");
    const SessionScope tenant_a{0x1111222233334444ULL, ""};
    const SessionScope tenant_b{0x9999aaaabbbbccccULL, ""};

    {
        SessionStore store(16, 20, 4 << 20, persist);
        const Snapshot snap_a = store.observe(identical, rough_tokens, tenant_a);
        Frozen f;
        f.cut = 2;
        f.prefix = prefix_hash(snap_a.hashes, f.cut);
        CHECK(store.set_frozen(snap_a.id, f));

        const auto work = store.next_work();
        if (!work.has_value()) std::abort();
        CHECK(work->session == snap_a.id);
        SectionSummary sm;
        sm.text = "Tenant A private summary.";
        sm.tokens = 8;
        sm.model = true;
        CHECK(store.store_summary(work->session, work->key, std::move(sm), ""));

        // Tenant B sends the exact same prompt: must get a brand-new session with zero shared frozen head or summaries.
        const Snapshot snap_b = store.observe(identical, rough_tokens, tenant_b);
        CHECK(snap_b.id != snap_a.id);
        CHECK(!snap_b.frozen.valid());
        CHECK(snap_b.summaries.empty());
        CHECK(store.sessions() == 2);
    }

    // After restart: Tenant B must NEVER load Tenant A's persisted disk ledger/summaries.
    SessionStore reloaded(16, 20, 4 << 20, persist);
    const Snapshot reload_b = reloaded.observe(identical, rough_tokens, tenant_b);
    CHECK(reload_b.summaries.empty());

    const Snapshot reload_a = reloaded.observe(identical, rough_tokens, tenant_a);
    CHECK(!reload_a.summaries.empty());
    CHECK(reload_a.summaries.begin()->second.text == "Tenant A private summary.");

    // Defense-in-depth: direct PersistStore::load with wrong tenant_hash must fail even given the exact fingerprint.
    const auto sessions = reloaded.ledger_sessions();
    uint64_t fp_a = 0;
    for (const auto& s : sessions) {
        if (s.id == reload_a.id) fp_a = s.fingerprint;
    }
    CHECK(fp_a != 0);
    std::unordered_map<uint64_t, SectionSummary> leaked_sums;
    Ledger leaked_ledger;
    CHECK(!persist->load(fp_a, leaked_sums, leaked_ledger, tenant_b.tenant_hash));
    CHECK(persist->load(fp_a, leaked_sums, leaked_ledger, tenant_a.tenant_hash));
}

void test_explicit_session_and_agent_keying() {
    TempCacheDir tmp("keyed");
    PersistConfig cfg;
    cfg.enabled = true;
    cfg.dir = tmp.path;
    auto persist = std::make_shared<PersistStore>(cfg);

    const std::vector<Message> shared_history = make_secret_convo("agent_alpha.cfg");
    const SessionScope agent_1{0xabc123ULL, "sess-1:agent=worker-1"};
    const SessionScope agent_2{0xabc123ULL, "sess-1:agent=worker-2"};
    const SessionScope unscoped{0xabc123ULL, ""};
    const SessionScope other_tenant_same_key{0xdef456ULL, "sess-1:agent=worker-1"};

    {
        SessionStore store(16, 20, 4 << 20, persist);
        const Snapshot s1 = store.observe(shared_history, rough_tokens, agent_1);
        Frozen f;
        f.cut = 2;
        f.prefix = prefix_hash(s1.hashes, f.cut);
        CHECK(store.set_frozen(s1.id, f));
        const auto w1 = store.next_work();
        if (!w1.has_value()) std::abort();
        CHECK(w1->session == s1.id);
        CHECK(store.store_summary(w1->session, w1->key, {"Agent 1 private summary", 6, true, "a1", ""}, ""));

        // Different agent key, unscoped client, and different tenant with same key must all stay isolated.
        const Snapshot s2 = store.observe(shared_history, rough_tokens, agent_2);
        const Snapshot su = store.observe(shared_history, rough_tokens, unscoped);
        const Snapshot st = store.observe(shared_history, rough_tokens, other_tenant_same_key);
        CHECK(s2.id != s1.id && !s2.frozen.valid() && s2.summaries.empty());
        CHECK(su.id != s1.id && su.id != s2.id && !su.frozen.valid() && su.summaries.empty());
        CHECK(st.id != s1.id && !st.frozen.valid() && st.summaries.empty());
        CHECK(store.sessions() == 4);

        // Revisiting agent_1 hits the exact same session in O(1) with its frozen head intact.
        const Snapshot s1_again = store.observe(shared_history, rough_tokens, agent_1);
        CHECK(s1_again.id == s1.id);
        CHECK(s1_again.frozen.valid());
    }

    // Disk persistence reloads ONLY for the exact matching (tenant_hash, session_key).
    SessionStore cold(16, 20, 4 << 20, persist);
    CHECK(cold.observe(shared_history, rough_tokens, agent_2).summaries.empty());
    CHECK(cold.observe(shared_history, rough_tokens, other_tenant_same_key).summaries.empty());
    const Snapshot hydrated = cold.observe(shared_history, rough_tokens, agent_1);
    CHECK(hydrated.summaries.size() == 1);
    CHECK(hydrated.summaries.begin()->second.text == "Agent 1 private summary");
}

void test_unscoped_starter_prompt_no_hijack_or_disk_leak() {
    TempCacheDir tmp("unscoped_hi");
    PersistConfig cfg;
    cfg.enabled = true;
    cfg.dir = tmp.path;
    auto persist = std::make_shared<PersistStore>(cfg);

    const std::vector<Message> starter = {
        {"system", "System.", "", {}},
        {"user", "Hi", "", {}},
    };
    const std::vector<Message> convo_a = {
        {"system", "System.", "", {}},
        {"user", "Hi", "", {}},
        {"assistant", "Hello! Decision: use secret_billing_a.sql.", "", {}},
        {"user", "Check invoice totals.", "", {}},
        {"assistant", "Done checking secret_billing_a.sql.", "", {}},
    };
    const std::vector<Message> convo_b = {
        {"system", "System.", "", {}},
        {"user", "Hi", "", {}},
        {"assistant", "Hello! How can I help with cooking?", "", {}},
        {"user", "Give me a pasta recipe.", "", {}},
    };

    {
        SessionStore store(16, 20, 4 << 20, persist);
        // Session A starts with "Hi", then grows into a multi-turn billing chat and persists its summary.
        const Snapshot a1 = store.observe(starter, rough_tokens);
        const Snapshot a2 = store.observe(convo_a, rough_tokens);
        CHECK(a2.id == a1.id);
        Frozen f;
        f.cut = 2;
        f.prefix = prefix_hash(a2.hashes, f.cut);
        CHECK(store.set_frozen(a2.id, f));
        const auto w = store.next_work();
        if (!w.has_value()) std::abort();
        CHECK(w->session == a2.id);
        CHECK(store.store_summary(w->session, w->key, {"Billing A summary", 5, true, "billing", ""}, ""));

        // Session B sends 1-word starter "Hi": must NOT hijack Session A or inherit its ledger/frozen head/archive.
        const Snapshot b1 = store.observe(starter, rough_tokens);
        CHECK(b1.id != a2.id);
        CHECK(!b1.frozen.valid());
        CHECK(b1.summaries.empty());
        CHECK(b1.ledger.items().empty());

        // Session B diverges on turn 2: must stay isolated from A and keep its own session.
        const Snapshot b2 = store.observe(convo_b, rough_tokens);
        CHECK(b2.id == b1.id);
        CHECK(b2.id != a2.id);
        CHECK(!b2.ledger.render().contains("secret_billing_a.sql"));
        CHECK(b2.summaries.empty());
    }

    // Cold restart: a 1-message "Hi" starter prompt must NEVER resurrect Session A's persisted disk ledger.
    SessionStore cold(16, 20, 4 << 20, persist);
    const Snapshot cold_hi = cold.observe(starter, rough_tokens);
    CHECK(cold_hi.summaries.empty());
    CHECK(cold_hi.ledger.items().empty());
    const Snapshot cold_b = cold.observe(convo_b, rough_tokens);
    CHECK(cold_b.summaries.empty());
    CHECK(!cold_b.ledger.render().contains("secret_billing_a.sql"));

    // Replaying Session A's multi-turn prefix DOES hydrate Session A's persisted summaries + ledger.
    const Snapshot cold_a = cold.observe(convo_a, rough_tokens);
    CHECK(cold_a.summaries.size() == 1);
    CHECK(cold_a.summaries.begin()->second.text == "Billing A summary");
}

void test_ram_scaled_max_sessions_and_global_archive_cap() {
    constexpr uint64_t kGiB = 1ULL << 30;
    constexpr size_t kMiB = size_t{1} << 20;

    CHECK(max_sessions_for_ram(0) == 16);
    CHECK(max_sessions_for_ram(4 * kGiB) == 16);
    CHECK(max_sessions_for_ram(8 * kGiB) == 16);
    CHECK(max_sessions_for_ram(16 * kGiB) == 16);
    CHECK(max_sessions_for_ram(32 * kGiB) == 16);
    CHECK(max_sessions_for_ram(48 * kGiB) == 24);
    CHECK(max_sessions_for_ram(64 * kGiB) == 32);
    CHECK(max_sessions_for_ram(128 * kGiB) == 32);
    const size_t def_max = default_max_sessions();
    CHECK(def_max >= 16 && def_max <= 32);

    CHECK(total_archive_cap_for_ram(8 * kGiB) == 32 * kMiB);
    CHECK(total_archive_cap_for_ram(16 * kGiB) == 64 * kMiB);
    CHECK(total_archive_cap_for_ram(64 * kGiB) == 128 * kMiB);

    // Enforce global total archive RAM cap across multiple sessions: oldest/LRU sessions evict lowest-score entries.
    constexpr size_t kPerSessionCap = 3000;
    constexpr size_t kGlobalCap = 3500;
    SessionStore store(16, 100, kPerSessionCap, nullptr, kGlobalCap);
    CHECK(store.total_archive_cap() == kGlobalCap);

    const std::string payload(1500, 'x');
    for (int i = 0; i < 4; i++) {
        const SessionScope scope{1, "agent-" + std::to_string(i)};
        const std::vector<Message> full = {
            {"system", "System.", "", {}},   {"user", "Setup " + std::to_string(i), "", {}},
            {"assistant", "Ready.", "", {}}, {"user", "Big work " + std::to_string(i), "", {}},
            {"assistant", payload, "", {}},  {"user", "Wrap up.", "", {}},
        };
        const Snapshot s_full = store.observe(full, rough_tokens, scope);
        // Branch after section 0 so closed section 1 (~1500 chars) is archived into this session.
        const std::vector<Message> branched = {
            {"system", "System.", "", {}},
            {"user", "Setup " + std::to_string(i), "", {}},
            {"assistant", "Ready.", "", {}},
            {"user", "New branch " + std::to_string(i), "", {}},
        };
        const Snapshot s_arc = store.observe(branched, rough_tokens, scope);
        CHECK(s_arc.id == s_full.id);
        CHECK(!s_arc.archive->empty());
        CHECK(store.total_archive_chars() <= kGlobalCap);
    }
    CHECK(store.total_archive_chars() <= kGlobalCap);
    CHECK(store.total_archive_chars() > 0);
}

void test_concurrent_sessions_observe_latency() {
    constexpr int kSessions = 8;
    constexpr int kIterations = 200;
    SessionStore store(32, 6000);

    std::vector<std::vector<Message>> convos;
    std::vector<SessionScope> scopes;
    for (int i = 0; i < kSessions; i++) {
        std::vector<Message> msgs = {{"system", "System prompt shared across agents.", "", {}}};
        for (int t = 0; t < 10; t++) {
            msgs.push_back({"user", "Agent " + std::to_string(i) + " turn " + std::to_string(t), "", {}});
            msgs.push_back({"assistant", "Reply " + std::to_string(i) + "_" + std::to_string(t), "", {}});
        }
        convos.push_back(std::move(msgs));
        scopes.push_back(SessionScope{42, "bench-session-" + std::to_string(i)});
        (void)store.observe(convos.back(), rough_tokens, scopes.back());
    }
    CHECK(store.sessions() == static_cast<size_t>(kSessions));

    const auto t0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < kIterations; iter++) {
        const size_t idx = static_cast<size_t>(iter % kSessions);
        const Snapshot snap = store.observe(convos[idx], rough_tokens, scopes[idx]);
        CHECK(snap.id > 0);
    }
    const auto elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    const double keyed_us = static_cast<double>(elapsed_us) / static_cast<double>(kIterations);

    SessionStore unscoped_store(32, 6000);
    for (int i = 0; i < kSessions; i++) (void)unscoped_store.observe(convos[static_cast<size_t>(i)], rough_tokens);
    const auto u0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < kIterations; iter++) {
        const size_t idx = static_cast<size_t>(iter % kSessions);
        const Snapshot snap = unscoped_store.observe(convos[idx], rough_tokens);
        CHECK(snap.id > 0);
    }
    const auto unscoped_elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - u0).count();
    const double unscoped_us = static_cast<double>(unscoped_elapsed_us) / static_cast<double>(kIterations);

    std::printf("test_session_isolation: %d-session observe avg: keyed=%.2f us/call, unscoped=%.2f us/call\n",
                kSessions, keyed_us, unscoped_us);
    // Sub-millisecond guard even on busy CI runners, scaled for sanitizers.
    const double limit_us = 1000.0 * tona::test::kTimeFactor;
    CHECK(!tona::test::kOptimizedBuild || (keyed_us < limit_us && unscoped_us < limit_us));
}

void test_set_frozen_rejects_stale_rewind_and_prunes_terms() {
    SessionStore store(16, 40, 2000, nullptr, 2500);
    const SessionScope scope{7, "rewind-session"};
    std::vector<Message> convo = {{"system", "System.", "", {}}};
    const std::string body(600, 'a');
    for (int i = 0; i < 6; i++) {
        convo.push_back({"user", "UniqueTurn" + std::to_string(i) + " keyword_" + std::to_string(i), "", {}});
        convo.push_back({"assistant", "Output " + std::to_string(i) + " " + body, "", {}});
    }

    const Snapshot snap1 = store.observe(convo, rough_tokens, scope);
    CompactParams p;
    p.n_ctx = 1000;
    p.trigger = 0.50;
    p.summary_frac = 0.30;
    p.tail_frac = 0.25;
    p.mask_tools = false;
    const Compacted c1 = compact(snap1, convo, 0, p, rough_tokens);
    CHECK(c1.fresh && c1.frozen.valid());
    CHECK(c1.frozen.prefix == prefix_hash(snap1.hashes, c1.frozen.cut));

    // Concurrent rewind/branch modifies the session before set_frozen commits c1.frozen -> must be rejected.
    std::vector<Message> rewound = {
        {"system", "System.", "", {}},
        {"user", "Different branch.", "", {}},
        {"assistant", "Branch reply.", "", {}},
    };
    const Snapshot snap_rewound = store.observe(rewound, rough_tokens, scope);
    CHECK(snap_rewound.id == snap1.id);
    CHECK(!store.set_frozen(snap1.id, c1.frozen));  // cut > hashes.size() and prefix mismatch

    // Same length but diverged content must also be rejected by prefix hash verification.
    std::vector<Message> diverged = convo;
    diverged[1].content = "Tampered first user message";
    const Snapshot snap_div = store.observe(diverged, rough_tokens, scope);
    CHECK(snap_div.id == snap1.id);
    CHECK(!store.set_frozen(snap1.id, c1.frozen));

    // Fresh compaction against the current snapshot succeeds.
    const Compacted c2 = compact(snap_div, diverged, 0, p, rough_tokens);
    CHECK(c2.fresh && store.set_frozen(snap_div.id, c2.frozen));

    // Archive eviction must prune evicted section keys from s.terms so term index never grows unboundedly.
    const SessionScope victim_scope{7, "terms-victim"};
    std::vector<Message> v_full = {{"system", "System.", "", {}}};
    for (int i = 0; i < 6; i++) {
        v_full.push_back({"user", "AlphaTopic" + std::to_string(i), "", {}});
        v_full.push_back({"assistant", std::string(700, static_cast<char>('b' + i)), "", {}});
    }
    const Snapshot v1 = store.observe(v_full, rough_tokens, victim_scope);
    CHECK(v1.terms && v1.terms->size() >= 4);
    // Branching back to turn 0 drops all closed sections; archive_cap=2000 evicts multiple entries and prunes terms.
    const std::vector<Message> v_short = {{"system", "System.", "", {}}, {"user", "Reset.", "", {}}};
    const Snapshot v2 = store.observe(v_short, rough_tokens, victim_scope);
    CHECK(v2.terms != nullptr && v2.archive != nullptr);
    size_t live_closed = 0;
    for (const auto& sec : v2.sections) {
        if (sec.closed) live_closed++;
    }
    CHECK(v2.terms->size() <= live_closed + v2.archive->size());
    CHECK(v2.terms->size() < v1.terms->size());
}

void test_set_recalled_rejects_stale_rewind() {
    SessionStore store(16, 40, 2000, nullptr, 2500);
    const SessionScope scope{9, "recall-rewind"};
    const std::vector<Message> convo = {
        {"system", "System.", "", {}},
        {"user", "Turn 1: configure billing pipeline.", "", {}},
        {"assistant", "Configured billing pipeline.", "", {}},
        {"user", "Turn 2: verify ledger export.", "", {}},
        {"assistant", "Verified ledger export.", "", {}},
    };
    const Snapshot snap1 = store.observe(convo, rough_tokens, scope);
    const size_t len1 = snap1.hashes.size();
    const uint64_t pref1 = prefix_hash(snap1.hashes, len1);

    Recalled r1;
    r1.keys = {12345ULL};
    r1.text = "Recalled billing context";
    r1.tokens = 12;

    // Concurrent rewind shortens the live session before set_recalled() runs -> must be rejected.
    const std::vector<Message> rewound = {
        {"system", "System.", "", {}},
        {"user", "New shorter branch.", "", {}},
    };
    const Snapshot snap_rewound = store.observe(rewound, rough_tokens, scope);
    CHECK(snap_rewound.id == snap1.id);
    CHECK(!store.set_recalled(snap1.id, r1, len1, pref1));
    const Snapshot after_rewind = store.observe(rewound, rough_tokens, scope);
    CHECK(after_rewind.recalled.text.empty());

    // Diverged content of the same length must also be rejected by prefix hash verification.
    std::vector<Message> diverged = convo;
    diverged[3].content = "Turn 2: completely different topic.";
    const Snapshot snap_div = store.observe(diverged, rough_tokens, scope);
    CHECK(snap_div.id == snap1.id);
    CHECK(!store.set_recalled(snap1.id, r1, len1, pref1));
    CHECK(store.observe(diverged, rough_tokens, scope).recalled.text.empty());

    // Matching prefix commits cleanly.
    const uint64_t div_pref = prefix_hash(snap_div.hashes, snap_div.hashes.size());
    CHECK(store.set_recalled(snap_div.id, r1, snap_div.hashes.size(), div_pref));
    CHECK(store.observe(diverged, rough_tokens, scope).recalled.text == "Recalled billing context");
}

void test_ledger_list_and_mutate_tenant_isolation() {
    TempCacheDir tmp("ledger_tenant");
    auto persist = std::make_shared<PersistStore>(PersistConfig{true, tmp.path});
    const SessionScope ta{0x1111222233334444ULL, "sess-a"};
    const SessionScope tb{0x9999aaaabbbbccccULL, "sess-b"};
    std::string sid_a, item_a;
    {
        SessionStore store(16, 20, 4 << 20, persist);
        (void)store.observe(make_secret_convo("tenant_a_secret.key"), rough_tokens, ta);
        (void)store.observe(make_secret_convo("tenant_b_public.cfg"), rough_tokens, tb);
        const auto la = store.ledger_sessions(ta.tenant_hash);
        const auto lb = store.ledger_sessions(tb.tenant_hash);
        CHECK(la.size() == 1 && lb.size() == 1 && la[0].fingerprint != lb[0].fingerprint);
        CHECK(!la[0].ledger.items().empty() && !lb[0].ledger.items().empty());
        char hex_a[17], hex_b[17];
        std::snprintf(hex_a, sizeof(hex_a), "%016llx", static_cast<unsigned long long>(la[0].fingerprint));
        std::snprintf(hex_b, sizeof(hex_b), "%016llx", static_cast<unsigned long long>(lb[0].fingerprint));
        sid_a = hex_a;
        item_a = la[0].ledger.items().front().id;
        const std::string num_a = "session-" + std::to_string(la[0].id);
        CHECK(!store.mutate_ledger_item(sid_a, item_a, LedgerAction::Forget, tb.tenant_hash).session_found);
        CHECK(!store.mutate_ledger_item(num_a, item_a, LedgerAction::Pin, tb.tenant_hash).session_found);
        CHECK(store.mutate_ledger_item(sid_a, item_a, LedgerAction::Pin, ta.tenant_hash).ok);
        CHECK(store.mutate_ledger_item(hex_b, lb[0].ledger.items().front().id, LedgerAction::Pin, tb.tenant_hash).ok);
    }
    CHECK(persist->load_all_ledgers(ta.tenant_hash).size() == 1);
    CHECK(persist->load_all_ledgers(tb.tenant_hash).size() == 1);
    SessionStore cold(16, 20, 4 << 20, persist);
    CHECK(!cold.mutate_ledger_item(sid_a, item_a, LedgerAction::Forget, tb.tenant_hash).session_found);
    CHECK(cold.mutate_ledger_item(sid_a, item_a, LedgerAction::Forget, ta.tenant_hash).ok);
}

}  // namespace

int main() {
    try {
        test_tenant_isolation_ram_and_disk();
        test_explicit_session_and_agent_keying();
        test_unscoped_starter_prompt_no_hijack_or_disk_leak();
        test_ram_scaled_max_sessions_and_global_archive_cap();
        test_concurrent_sessions_observe_latency();
        test_set_frozen_rejects_stale_rewind_and_prunes_terms();
        test_set_recalled_rejects_stale_rewind();
        test_ledger_list_and_mutate_tenant_isolation();
        std::puts("test_session_isolation: all checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_session_isolation exception: %s\n", e.what());
        return 1;
    }
}
