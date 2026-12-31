// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for Lookback v2.5 (#74): thinking-effort output reserve, model-switch n_ctx-shrink re-compaction,
// tool-type-aware Stage-1 digests, disk-cache model provenance/upgrade, and user-controllable ledger pin/forget.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "context/compactor.h"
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
        path = fs::current_path() / ("tmp_lookback_v25_" + tag);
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

std::string hex_fp(uint64_t fp) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << fp;
    return oss.str();
}

std::vector<Message> build_long_history(int turns, size_t pad_chars) {
    std::vector<Message> msgs = {
        {"system", "System prompt.", "", {}},
        {"user", "Build invoice exporter. Never edit vendor/ files.", "", {}},
        {"assistant", "Decision: use rates_v2.json for currency conversion.", "", {}},
    };
    const std::string pad(pad_chars, 'a');
    for (int i = 0; i < turns; i++) {
        msgs.push_back({"user", "Work step " + std::to_string(i), "", {}});
        msgs.push_back({"assistant", "Step " + std::to_string(i) + " details: " + pad, "", {}});
    }
    return msgs;
}

void test_thinking_effort_output_reserve() {
    CompactParams p;
    p.n_ctx = 16384;
    CHECK(effective_ctx(p) == 16384);
    p.reserved_output_tokens = 4096;
    CHECK(effective_ctx(p) == 12288);
    // Clamped to at most 0.5 * n_ctx so effective_ctx never drops below n_ctx / 2.
    p.reserved_output_tokens = 99999;
    CHECK(effective_ctx(p) == 8192);
    p.n_ctx = 0;
    CHECK(effective_ctx(p) == 0);

    // Continuous monotonicity: Off < Low < Medium < High < Max across small (16K) and large (64K) contexts.
    for (const size_t n_ctx : {size_t{16384}, size_t{65536}}) {
        const int big_max = static_cast<int>(n_ctx);
        const size_t r_off = reserved_output_budget(false, -1, "off", static_cast<int>(n_ctx / 4), n_ctx);
        const size_t r_low = reserved_output_budget(true, -1, "low", big_max, n_ctx);
        const size_t r_med = reserved_output_budget(true, -1, "medium", big_max, n_ctx);
        const size_t r_high = reserved_output_budget(true, -1, "high", big_max, n_ctx);
        const size_t r_max = reserved_output_budget(true, -1, "max", big_max, n_ctx);
        CHECK(r_off == 0);
        CHECK(r_off < r_low && r_low < r_med && r_med < r_high && r_high < r_max);
        CHECK(r_max <= n_ctx / 2);
    }

    // Explicit think_budget and large non-thinking max_tokens are respected and capped at n_ctx / 2.
    CHECK(reserved_output_budget(true, 3000, "low", 8192, 16384) == 3000);
    CHECK(reserved_output_budget(false, -1, "high", 8192, 16384) == 4096);
    CHECK(reserved_output_budget(true, -1, "high", 4096, 0) == 0);
    // No max_tokens (OpenAI route sends kMaxTokensUnset) must not halve the window when thinking is off, and with
    // thinking only the effort-based need counts
    CHECK(reserved_output_budget(false, -1, "off", kMaxTokensUnset, 16384) == 0);
    CHECK(reserved_output_budget(false, -1, "off", kMaxTokensUnset, 16384) ==
          reserved_output_budget(false, -1, "off", 0, 16384));
    CHECK(reserved_output_budget(true, -1, "high", kMaxTokensUnset, 16384) ==
          reserved_output_budget(true, -1, "high", 0, 16384));

    // Switching Thinking Effort from Off -> High compacts proactively before the thought block gets truncated.
    const auto msgs = build_long_history(8, 1200);
    SessionStore store(4, 400);
    const Snapshot snap = store.observe(msgs, rough_tokens);
    CompactParams cp;
    cp.n_ctx = 4000;
    cp.trigger = 0.75;
    cp.mask_tools = false;
    cp.reserved_output_tokens = reserved_output_budget(false, -1, "off", 1000, cp.n_ctx);
    const Compacted off_res = compact(snap, msgs, 0, cp, rough_tokens);
    CHECK(!off_res.fresh);

    cp.reserved_output_tokens = reserved_output_budget(true, -1, "high", 4000, cp.n_ctx);
    const Compacted high_res = compact(snap, msgs, 0, cp, rough_tokens);
    CHECK(high_res.fresh);
    CHECK(high_res.frozen.built_n_ctx == effective_ctx(cp));
}

void test_model_switch_nctx_shrink_recompaction() {
    auto msgs = build_long_history(14, 1600);
    SessionStore store(4, 500);
    const Snapshot snap1 = store.observe(msgs, rough_tokens);

    // First compact on a large 8000-token context window.
    CompactParams large;
    large.n_ctx = 8000;
    large.trigger = 0.70;
    large.summary_frac = 0.30;
    large.tail_frac = 0.20;
    large.mask_tools = false;
    const Compacted c1 = compact(snap1, msgs, 0, large, rough_tokens);
    CHECK(c1.fresh);
    CHECK(c1.frozen.built_n_ctx == 8000);
    store.set_frozen(snap1.id, c1.frozen);

    // Steady-state next turn on the same 8000-token context keeps frozen head 100% prefix-cache immutable.
    msgs.push_back({"user", "Short follow-up question.", "", {}});
    const Snapshot snap2 = store.observe(msgs, rough_tokens);
    const Compacted steady = compact(snap2, msgs, 0, large, rough_tokens);
    CHECK(steady.rewritten);
    CHECK(!steady.fresh);

    // Hot-switch to a smaller 2600-token model (cut stays equal to snap.frozen.cut, yet frozen head must re-compact).
    CompactParams tiny = large;
    tiny.n_ctx = 2600;
    const Compacted shrunk = compact(snap2, msgs, 0, tiny, rough_tokens);
    CHECK(shrunk.fresh);
    CHECK(shrunk.frozen.built_n_ctx == 2600);
    CHECK(shrunk.prompt_tokens < steady.prompt_tokens);
    store.set_frozen(snap2.id, shrunk.frozen);

    // Next turn on the smaller 2600-token model restores prefix-cache immutability (no repeated thrashing).
    msgs.push_back({"assistant", "Short reply.", "", {}});
    msgs.push_back({"user", "Another short question.", "", {}});
    const Snapshot snap3 = store.observe(msgs, rough_tokens);
    const Compacted steady_small = compact(snap3, msgs, 0, tiny, rough_tokens);
    CHECK(steady_small.rewritten);
    CHECK(!steady_small.fresh);
}

void test_tool_type_aware_stage1_digests() {
    // 1. Unified diff: keeps changed files, hunk count, and +/- line counts.
    const std::string diff_text =
        "diff --git a/engine/context/compactor.cpp b/engine/context/compactor.cpp\n"
        "--- a/engine/context/compactor.cpp\n"
        "+++ b/engine/context/compactor.cpp\n"
        "@@ -10,4 +10,5 @@\n"
        " unchanged\n"
        "-old_line();\n"
        "+new_line_1();\n"
        "+new_line_2();\n"
        "diff --git a/engine/context/ledger.cpp b/engine/context/ledger.cpp\n"
        "--- a/engine/context/ledger.cpp\n"
        "+++ b/engine/context/ledger.cpp\n"
        "@@ -40,2 +40,3 @@\n"
        "+pinned_guard();\n";
    const std::string d_out = compress_tool_output("Bash", diff_text);
    CHECK(d_out.starts_with("[output omitted: Bash, "));
    CHECK(d_out.contains("Diff: 2 files (+3/-1, 2 hunks)"));
    CHECK(d_out.contains("engine/context/compactor.cpp"));
    CHECK(d_out.contains("engine/context/ledger.cpp"));

    // 2. Test/build failure log: preserves failures while dropping passing noise.
    std::string log_text;
    for (int i = 0; i < 40; i++) log_text += "PASSED tests/test_ok_" + std::to_string(i) + ".py\n";
    log_text += "FAILED tests/test_auth.py::test_refresh - AssertionError: expected 200\n";
    log_text += "engine/server/api.cpp:42: error: undefined reference to `foo`\n";
    const std::string f_out = compress_tool_output("Bash", log_text);
    CHECK(f_out.contains("Failures (2 of "));
    CHECK(f_out.contains("FAILED tests/test_auth.py::test_refresh"));
    CHECK(f_out.contains("error: undefined reference"));
    CHECK(!f_out.contains("test_ok_0"));

    // 3. Structured JSON object and array.
    const std::string json_obj = R"({"api_version":"1","models":[1,2,3],"hardware":{"ram":16},"status":"ok"})";
    const std::string j_out = compress_tool_output("Fetch", json_obj);
    CHECK(j_out.contains("JSON object (4 keys)"));
    CHECK(j_out.contains("api_version"));
    CHECK(j_out.contains("hardware"));

    const std::string json_arr = R"([{"id":"D1","status":"active"},{"id":"D2","status":"resolved"}])";
    const std::string ja_out = compress_tool_output("Fetch", json_arr);
    CHECK(ja_out.contains("JSON array (2 items, keys: id, status)"));

    // 4. Generic multi-line and single-line text.
    const std::string multi = "First header line\nsecond\nthird\n";
    const std::string m_out = compress_tool_output("Read(notes.txt)", multi);
    CHECK(m_out.contains("Preview (4 lines): First header line"));
    const std::string single = std::string(1800, 'x');
    const std::string s_out = compress_tool_output("Read(blob.txt)", single);
    CHECK(s_out == "[output omitted: Read(blob.txt), 1800 chars]");
}

void test_disk_cache_model_provenance_and_upgrade() {
    TempCacheDir tmp("provenance");
    PersistConfig cfg;
    cfg.enabled = true;
    cfg.dir = tmp.path;
    auto persist = std::make_shared<PersistStore>(cfg);

    const std::vector<Message> msgs = {
        {"system", "System.", "", {}},
        {"user", "Build invoice exporter. Never edit vendor/ files.", "", {}},
        {"assistant", "Decision: use rates_new.json for FX.", "", {}},
        {"user", "Proceed to tests.", "", {}},
        {"assistant", "Running tests now.", "", {}},
    };

    // First process stores an extractive fallback (model=false, model_id="") and must not spin on next_work().
    {
        SessionStore store(4, 20, 4 << 20, persist);
        (void)store.observe(msgs, rough_tokens);
        const auto w = store.next_work();
        if (!w.has_value()) std::abort();
        CHECK(!w->is_upgrade);
        SectionSummary extractive;
        extractive.text = "Extractive digest.";
        extractive.tokens = 5;
        extractive.model = false;
        extractive.scope = "billing";
        CHECK(store.store_summary(w->session, w->key, std::move(extractive), ""));
        CHECK(store.pending_sections() == 0);
        CHECK(!store.next_work().has_value());
    }

    // Second process reloads the 0600 cache: extractive summary is queued cleanly for model upgrade.
    {
        SessionStore reloaded(4, 20, 4 << 20, persist);
        const Snapshot snap = reloaded.observe(msgs, rough_tokens);
        CHECK(snap.summaries.size() == 1);
        CHECK(!snap.summaries.begin()->second.model);
        CHECK(snap.summaries.begin()->second.model_id.empty());
        CHECK(reloaded.pending_sections() == 1);

        const auto upgrade_work = reloaded.next_work();
        if (!upgrade_work.has_value()) std::abort();
        CHECK(upgrade_work->is_upgrade);
        SectionSummary upgraded;
        upgraded.text = "Model summary: configured FX exporter with rates_new.json.";
        upgraded.tokens = 14;
        upgraded.model = true;
        upgraded.scope = "billing";
        upgraded.model_id = "qwen4-35b-a3b";
        CHECK(reloaded.store_summary(upgrade_work->session, upgrade_work->key, std::move(upgraded), ""));
        CHECK(reloaded.pending_sections() == 0);
    }

    // Third process reloads upgraded cache: model=true + model_id persisted, zero pending upgrades.
    SessionStore final_store(4, 20, 4 << 20, persist);
    const Snapshot snap_final = final_store.observe(msgs, rough_tokens);
    CHECK(final_store.pending_sections() == 0);
    CHECK(snap_final.summaries.size() == 1);
    CHECK(snap_final.summaries.begin()->second.model);
    CHECK(snap_final.summaries.begin()->second.model_id == "qwen4-35b-a3b");
}

void test_ledger_pin_and_forget() {
    // 1. Pinned items are NEVER evicted by enforce_budget, survive tight render(), and resist LLM resolve.
    Ledger l;
    const std::string id_pin = l.add_or_update(
        {LedgerKind::Fact, "key_fact", "Keep tax_code_2026 in all exports", {"tax_code_2026"}, "billing", 1});
    const std::string id_drop = l.add_or_update({LedgerKind::OpenTask,
                                                 "noise_task",
                                                 "Check verbose scratch output " + std::string(120, 'x'),
                                                 {},
                                                 "billing",
                                                 1});
    CHECK(l.set_pinned(id_pin, true));
    l.enforce_budget(40);  // smaller than the pinned item itself: unpinned evicted, pinned stays Active!
    const LedgerItem* pinned = l.find(id_pin);
    const LedgerItem* dropped = l.find(id_drop);
    CHECK(pinned != nullptr && pinned->status == LedgerStatus::Active && pinned->pinned);
    CHECK(dropped != nullptr && dropped->status == LedgerStatus::Resolved);
    CHECK(l.render(40).contains("tax_code_2026"));

    // Model JSON diff cannot resolve a pinned item.
    const auto diff = l.apply_json_diff(
        R"({"add":[],"supersede":[],"resolve":[{"id":")" + id_pin + R"(","note":"done"}],"section_summary":"done"})", 2,
        "billing", "tax_code_2026");
    CHECK(diff.resolved == 0);
    CHECK(l.find(id_pin)->status == LedgerStatus::Active);

    // Forget removes item from active prompts, clears pinned, and blocks re-pinning.
    CHECK(l.forget_by_id(id_pin));
    CHECK(l.find(id_pin)->status == LedgerStatus::Resolved);
    CHECK(!l.find(id_pin)->pinned);
    CHECK(l.find(id_pin)->reason == "forgotten by user");
    CHECK(!l.render().contains("tax_code_2026"));
    CHECK(!l.set_pinned(id_pin, true));

    // 2. SessionStore::mutate_ledger_item updates live session, invalidates frozen, persists 0600, and works on disk.
    TempCacheDir tmp("pinforget");
    PersistConfig cfg;
    cfg.enabled = true;
    cfg.dir = tmp.path;
    auto persist = std::make_shared<PersistStore>(cfg);

    const std::vector<Message> msgs = {
        {"system", "System.", "", {}},
        {"user", "Rule: never modify legacy_db.sql.", "", {}},
        {"assistant", "Decision: store audit logs in audit_v2.log.", "", {}},
        {"user", "Next step.", "", {}},
    };
    SessionStore store(4, 20, 4 << 20, persist);
    const Snapshot snap = store.observe(msgs, rough_tokens);
    Frozen dummy;
    dummy.cut = 2;
    dummy.prefix = prefix_hash(snap.hashes, dummy.cut);
    CHECK(store.set_frozen(snap.id, dummy));
    const auto sessions = store.ledger_sessions();
    CHECK(sessions.size() == 1 && !sessions[0].ledger.items().empty());
    const std::string sid = hex_fp(sessions[0].fingerprint);
    const std::string first_id = sessions[0].ledger.items().front().id;

    const MutateResult pin_res = store.mutate_ledger_item(sid, first_id, LedgerAction::Pin);
    CHECK(pin_res.ok && pin_res.item.pinned);
    // Live mutation invalidates frozen head so next turn re-renders updated ledger immediately.
    const Snapshot after_pin = store.observe(msgs, rough_tokens);
    CHECK(!after_pin.frozen.valid());

    // Persisted-only mutation (in a fresh store without live sessions loaded in RAM).
    SessionStore cold(4, 20, 4 << 20, persist);
    const MutateResult forget_res = cold.mutate_ledger_item(sid, first_id, LedgerAction::Forget);
    CHECK(forget_res.ok && !forget_res.item.pinned && forget_res.item.status == LedgerStatus::Resolved);
    CHECK(!cold.mutate_ledger_item("deadbeef00000000", first_id, LedgerAction::Pin).session_found);
    CHECK(!cold.mutate_ledger_item(sid, "NO_SUCH_ID", LedgerAction::Pin).item_found);
}

}  // namespace

int main() {
    try {
        test_thinking_effort_output_reserve();
        test_model_switch_nctx_shrink_recompaction();
        test_tool_type_aware_stage1_digests();
        test_disk_cache_model_provenance_and_upgrade();
        test_ledger_pin_and_forget();
        std::puts("test_lookback_v25: all checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_lookback_v25 exception: %s\n", e.what());
        return 1;
    }
}
