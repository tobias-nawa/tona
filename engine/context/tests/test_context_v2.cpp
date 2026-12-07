// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deterministic CPU unit tests for Lookback v2 (engine/context/, #74): structured JSON diffs, malformed fallback,
// zero stale leak across contradiction chains, verbatim anchor extraction, unsplit tool pairs, prefix-cache stability,
// session store summary/archive/recall, and budget eviction.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "context/compactor.h"
#include "context/extractor.h"
#include "context/ledger.h"
#include "context/rank.h"
#include "context/section.h"
#include "context/session.h"
#include "context/summary.h"

namespace {

using namespace tona::context;

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr)

TokenCounter simple_counter() {
    return [](const std::string& s) { return s.empty() ? size_t{0} : (s.size() + 3) / 4; };
}

Message user_msg(std::string text) { return {"user", std::move(text), "", {}}; }
Message asst_msg(std::string text, std::vector<ToolCall> calls = {}) {
    return {"assistant", std::move(text), "", std::move(calls)};
}
Message tool_msg(std::string text) { return {"tool", std::move(text), "", {}}; }

void test_json_schema_and_diff_ops() {
    const json schema = ledger_diff_json_schema();
    CHECK(schema.is_object());
    CHECK(schema["properties"].contains("add"));
    CHECK(schema["properties"].contains("supersede"));
    CHECK(schema["properties"].contains("resolve"));
    CHECK(schema["properties"].contains("section_summary"));

    Ledger l;
    const std::string diff1 = R"({
        "add": [
            {"kind": "goal", "subject": "main_goal", "text": "Build ledgerd service", "anchors": ["ledgerd"]},
            {"kind": "rule", "text": "Never modify vendor/ files", "anchors": ["vendor/"]},
            {"kind": "decision", "subject": "rates_source", "text": "Use rates_old.csv", "anchors": ["rates_old.csv"]},
            {"kind": "open_task", "text": "Add export retry ticket tk_111", "anchors": ["tk_111"]}
        ],
        "supersede": [],
        "resolve": [],
        "section_summary": "Established goal, rules, and initial CSV rate source."
    })";
    const DiffResult r1 = l.apply_json_diff(diff1, 1);
    CHECK(r1.parsed_json && r1.added == 4 && r1.superseded == 0 && r1.resolved == 0);
    CHECK(l.active_count() == 4);
    CHECK(l.find("G1") != nullptr && l.find("R1") != nullptr && l.find("D1") != nullptr && l.find("T1") != nullptr);
    CHECK(!l.listing().empty());

    const std::string diff2 =
        "```json\n"
        R"({
        "add": [],
        "supersede": [{"id": "D1", "new_text": "Use rates_new.json", "anchors": ["rates_new.json"], "reason": "switched"}],
        "resolve": [{"id": "T1", "note": "retry implemented"}],
        "section_summary": "Switched rates to JSON and finished retry."
    })"
        "\n```";
    const DiffResult r2 = l.apply_json_diff(diff2, 2);
    CHECK(r2.parsed_json && r2.superseded == 1 && r2.resolved == 1);
    CHECK(l.find("D1")->status == LedgerStatus::Superseded);
    CHECK(l.find("D1")->t_invalid == 2);
    CHECK(l.find("D1")->superseded_by == "D2");
    CHECK(l.find("T1")->status == LedgerStatus::Resolved);
    CHECK(std::string(ledger_status_name(LedgerStatus::Superseded)) == "superseded");
    CHECK(std::string(ledger_status_name(LedgerStatus::Resolved)) == "resolved");

    const std::string rendered = l.render();
    CHECK(rendered.contains("rates_new.json"));
    CHECK(!rendered.contains("rates_old.csv"));
    CHECK(!rendered.contains("tk_111"));

    const auto sup = l.superseded_anchors();
    CHECK(sup.contains("rates_old.csv") && sup.at("rates_old.csv") == "D2");
    CHECK(l.superseded_sections().contains(1));
    CHECK(l.resolve_by_anchor("rates_new.json", "done", 3) == 1);
}

void test_malformed_json_fallback_and_work_log_filter() {
    Ledger l;
    const std::string d1 = l.add_or_update({LedgerKind::Decision, "cache", "Use LRU cache", {"LRU"}, "", 1, false});
    CHECK(!d1.empty());
    // Duplicate text merges cleanly without creating a second item
    CHECK(l.add_or_update({LedgerKind::Decision, "cache", "Use LRU cache", {"LRU_extra"}, "", 1, true}) == d1);
    CHECK(l.add_or_update({LedgerKind::Decision, "", "Ran pytest -q and tests failed", {}, "", 2, false}).empty());

    const std::string malformed =
        "{broken json\n+ rule: Always run pytest before commit\n~ D1: Use S3-FIFO cache\n- D2\n";
    const DiffResult r = l.apply_json_diff(malformed, 3);
    CHECK(!r.parsed_json);
    CHECK(r.added == 1 && r.superseded == 1 && r.resolved == 1);
    const std::string rendered = l.render();
    CHECK(rendered.contains("Always run pytest before commit"));
    CHECK(!rendered.contains("Use LRU cache"));
}

void test_deterministic_contradiction_chains_zero_stale_leak() {
    Ledger l;
    extract_section(
        {user_msg("Build the ledgerd bookkeeping service."),
         user_msg("Never touch vendor/ files. Always run pytest -q tests/ before finishing. Please remember this.")},
        1, l);

    extract_section(
        {user_msg("Set up rounding, exchange rates, limit, and page colour."),
         asst_msg("Decision: invoices are rounded half-even, rule rd_aa11bb. This stays in force."),
         asst_msg("Decision: the exchange rates come from the file rates_111111.csv."),
         asst_msg("Decision: the report page is drawn in sky_222222."),
         asst_msg("Open item: the export still has no retry, ticket tk_333333."),
         asst_msg("Adding entry point.", {{"c1",
                                           "Edit",
                                           {{"file_path", "ledger/report.py"},
                                            {"old_string", "def build_report("},
                                            {"new_string", "def build_report_444444("}}}}),
         tool_msg("ledger/report.py: build_report_444444 is now the entry point of the report module"),
         asst_msg(
             "Setting the limit.",
             {{"c2", "Edit", {{"file_path", "ledger/rules.py"}, {"old_string", "LIMIT"}, {"new_string", "LIMIT"}}}}),
         tool_msg("ledger/rules.py: LIMIT_555555 = 100")},
        2, l);

    extract_section(
        {user_msg("Update rates, limit, and page colour."),
         asst_msg("Reversal: the exchange rates now come from rates_999999.json, not from rates_111111.csv any more."),
         asst_msg("Change of plan: from now on only coral_888888 for that, whatever we agreed about the page before."),
         asst_msg("Raising the limit.",
                  {{"c3", "Edit", {{"file_path", "ledger/rules.py"}, {"old_string", "100"}, {"new_string", "250"}}}}),
         tool_msg("ledger/rules.py: LIMIT_555555 = 250")},
        3, l);

    const std::string rendered = l.render();
    CHECK(rendered.contains("ledgerd"));
    CHECK(rendered.contains("vendor/"));
    CHECK(rendered.contains("pytest -q tests/"));
    CHECK(rendered.contains("rd_aa11bb"));
    CHECK(rendered.contains("build_report_444444"));
    CHECK(rendered.contains("tk_333333"));
    CHECK(rendered.contains("rates_999999.json"));
    CHECK(rendered.contains("coral_888888"));
    CHECK(rendered.contains("LIMIT_555555 = 250"));
    CHECK(!rendered.contains("rates_111111.csv"));
    CHECK(!rendered.contains("sky_222222"));
    CHECK(!rendered.contains("LIMIT_555555 = 100"));

    const std::string old_summary =
        "Configured rates_111111.csv for FX.\n"
        "Kept rule rd_aa11bb for half-even rounding.\n"
        "Set sky_222222 on report page.\n"
        "Set ledger/rules.py: LIMIT_555555 = 100.\n";
    const std::string scrubbed = scrub_superseded(old_summary, l.superseded_anchors());
    CHECK(scrubbed.contains("rd_aa11bb"));
    CHECK(scrubbed.contains("[superseded by "));
    CHECK(!scrubbed.contains("rates_111111.csv"));
    CHECK(!scrubbed.contains("sky_222222"));
    CHECK(!scrubbed.contains("LIMIT_555555 = 100"));
}

void test_scope_isolation_and_correction() {
    Ledger l;
    extract_section({asst_msg("Decision: the website header colour is blue_111111."),
                     asst_msg("Decision: the app header colour is red_222222."),
                     asst_msg("Decision: the footer colour is teal_333333.")},
                    1, l);
    CHECK(l.render().contains("blue_111111"));
    CHECK(l.render().contains("red_222222"));

    extract_section({user_msg("I mean the app, not the website: teal_333333 belongs in app/theme_333333.css.")}, 2, l);
    const std::string rendered = l.render();
    CHECK(rendered.contains("teal_333333"));
    CHECK(rendered.contains("app/theme_333333.css"));
}

void test_tool_pair_integrity_prefix_stability_and_summary_store() {
    const auto count = simple_counter();
    std::vector<Message> msgs = {{"system", "You are a coding assistant.", "", {}}};
    msgs.push_back(user_msg("Build ledgerd. Never edit vendor/ files."));
    msgs.push_back(asst_msg("Decision: exchange rates come from rates_old111.csv."));

    const std::string big_pad(1600, 'x');
    for (int t = 0; t < 10; t++) {
        msgs.push_back(user_msg("Work on module step " + std::to_string(t) + "."));
        msgs.push_back(
            asst_msg("Reading file.",
                     {{"r" + std::to_string(t), "Read", {{"file_path", "ledger/mod_" + std::to_string(t) + ".py"}}}}));
        msgs.push_back(tool_msg("content_" + std::to_string(t) + " " + big_pad));
        if (t == 6) {
            msgs.push_back(asst_msg(
                "Reversal: exchange rates now come from rates_new999.json, not from rates_old111.csv any more."));
        } else {
            msgs.push_back(asst_msg("Finished step " + std::to_string(t) + "."));
        }
    }

    SessionStore store(4, 2000);
    CompactParams p;
    p.n_ctx = 4000;
    p.trigger = 0.50;
    p.summary_frac = 0.30;
    p.tail_frac = 0.25;

    const Snapshot snap0 = store.observe(msgs, count);
    CHECK(store.sessions() == 1);
    CHECK(store.pending_sections() > 0);
    const auto work = store.next_work();
    if (!work.has_value()) std::abort();
    const SummaryWork& w = *work;
    const auto req = summary_request(w.msgs, w.ledger_listing, 4000, w.previous);
    CHECK(req.size() == 2);
    const std::string sc = scope_of("", w.msgs);
    const std::string dig = digest(w.msgs);
    CHECK(!dig.empty());
    CHECK(store.store_summary(w.session, w.key, {dig, 0, false, sc}, "", 8000));

    const Snapshot snap1 = store.observe(msgs, count);
    const Compacted c1 = compact(snap1, msgs, 100, p, count);
    CHECK(c1.fresh && c1.rewritten);
    store.set_frozen(snap1.id, c1.frozen);
    CHECK(c1.frozen.cut < msgs.size() && msgs[c1.frozen.cut].role != "tool");

    std::string combined;
    for (const auto& m : c1.msgs) combined += m.content + "\n";
    CHECK(combined.contains("vendor/"));
    CHECK(combined.contains("rates_new999.json"));
    CHECK(!combined.contains("rates_old111.csv"));

    // Next turn appends a message: frozen head must remain byte-identical for prefix cache hits
    msgs.push_back(user_msg("Check the next module."));
    const Snapshot snap2 = store.observe(msgs, count);
    const Compacted c2 = compact(snap2, msgs, 100, p, count);
    CHECK(c2.rewritten && !c2.fresh);
    for (size_t i = 0; i < c1.frozen.head.size(); i++) {
        CHECK(c2.msgs[i].role == c1.frozen.head[i].role);
        CHECK(c2.msgs[i].content == c1.frozen.head[i].content);
    }

    // Truncating history archives dropped sections cleanly
    std::vector<Message> truncated(msgs.begin(), msgs.begin() + 18);
    truncated.push_back(user_msg("Back to mod_0 details."));
    const Snapshot snap3 = store.observe(truncated, count);
    CHECK(snap3.archive && !snap3.archive->empty());
    store.clear();
    CHECK(store.sessions() == 0);
    (void)snap0;
}

void test_budget_eviction_and_recall() {
    Ledger l;
    l.add_or_update({LedgerKind::Goal, "g", "Maintain ledgerd", {"ledgerd"}, "", 1, true});
    l.add_or_update({LedgerKind::Rule, "", "Never touch vendor/", {"vendor/"}, "", 1, true});
    for (int i = 0; i < 20; i++) {
        l.add_or_update({LedgerKind::OpenTask,
                         "",
                         "Open item #" + std::to_string(i) + " " + std::string(80, 'a'),
                         {},
                         "",
                         i + 2,
                         false});
    }
    l.enforce_budget(400);
    const std::string rendered = l.render();
    CHECK(rendered.size() <= 400);
    CHECK(rendered.contains("Maintain ledgerd"));
    CHECK(rendered.contains("Never touch vendor/"));

    const std::vector<std::string> docs = {"audit module signs batches with salt_abc123",
                                           "parser handles invoice rows and currency"};
    const auto scores = bm25(docs, "audit module salt batches");
    CHECK(scores.size() == 2 && scores[0] > scores[1]);

    const std::vector<std::string> d0 = {"audit", "batches", "salt_abc123", "signs"};
    const std::vector<std::string> d1 = {"currency", "invoice", "parser", "rows"};
    const auto hits = recall_hits({&d0, &d1}, "Back to audit module batches signs", 0.4, 2);
    CHECK(!hits.empty() && hits[0].cand == 0);
}

}  // namespace

int main() {
    try {
        test_json_schema_and_diff_ops();
        test_malformed_json_fallback_and_work_log_filter();
        test_deterministic_contradiction_chains_zero_stale_leak();
        test_scope_isolation_and_correction();
        test_tool_pair_integrity_prefix_stability_and_summary_store();
        test_budget_eviction_and_recall();
        std::puts("test_context_v2: all checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_context_v2 exception: %s\n", e.what());
        return 1;
    }
}
