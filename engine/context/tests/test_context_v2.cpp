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
    p.mask_tools = false;  // this test covers the compaction path; masks would bring the prompt below the trigger first

    const Snapshot snap0 = store.observe(msgs, count);
    CHECK(store.sessions() == 1);
    CHECK(store.pending_sections() > 0);
    const auto work = store.next_work();
    if (!work.has_value()) std::abort();
    const SummaryWork& w = *work;
    const auto req = summary_request_in(w.msgs, w.ledger, 4000, w.previous, 32768, count);
    CHECK(req.size() == 2);
    const std::string sc = scope_of("", w.msgs);
    const std::string dig = digest(w.msgs);
    CHECK(!dig.empty());
    CHECK(store.store_summary(w.session, w.key, {dig, 0, false, sc, ""}, ""));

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

void test_resolve_evidence_guard_and_monologue_filter() {
    Ledger l;
    const std::string t1 = l.add_or_update({LedgerKind::OpenTask,
                                            "export_retry",
                                            "Export still has no retry, ticket tk_cc3d55.",
                                            {"tk_cc3d55"},
                                            "",
                                            1,
                                            false});
    const std::string t2 =
        l.add_or_update({LedgerKind::OpenTask, "pooling", "Add PostgreSQL connection pooling.", {}, "", 1, false});
    CHECK(t1 == "T1" && t2 == "T2");

    // Unrelated section ending with "Tests passed. Done." must NOT resolve T1 or T2, and monologue adds are rejected
    const std::string unrelated_section =
        "[user] Rename balance to entry in parser.\n[result] 15 passed in 1.2s\n[assistant] Tests passed. Done.\n";
    const std::string bad_diff = R"({
        "add": [
            {"kind": "fact", "text": "I will keep T1 open and add a file state for parser."},
            {"kind": "fact", "text": "Note: tests passed after renaming balance to entry."}
        ],
        "supersede": [],
        "resolve": [
            {"id": "T1", "note": "tests passed"},
            {"id": "T2", "note": "task done"}
        ],
        "section_summary": "Renamed balance to entry in parser; tests passed."
    })";
    const DiffResult r_blocked = l.apply_json_diff(bad_diff, 2, "", unrelated_section);
    CHECK(r_blocked.parsed_json && r_blocked.resolved == 0 && r_blocked.added == 0);
    CHECK(l.find("T1")->status == LedgerStatus::Active);
    CHECK(l.find("T2")->status == LedgerStatus::Active);

    // Section explicitly mentioning tk_cc3d55 and PostgreSQL DOES resolve both
    const std::string fix_section = "[assistant] Fixed tk_cc3d55 retry logic and implemented PostgreSQL pooling.\n";
    const std::string good_diff = R"({
        "add": [],
        "supersede": [],
        "resolve": [
            {"id": "T1", "note": "retry added"},
            {"id": "T2", "note": "pooling implemented"}
        ],
        "section_summary": "Fixed tk_cc3d55 retry logic and added PostgreSQL pooling."
    })";
    const DiffResult r_ok = l.apply_json_diff(good_diff, 3, "", fix_section);
    CHECK(r_ok.parsed_json && r_ok.resolved == 2);
    CHECK(l.find("T1")->status == LedgerStatus::Resolved);
    CHECK(l.find("T2")->status == LedgerStatus::Resolved);

    // SessionStore::store_summary also enforces the evidence guard from the stored section messages
    SessionStore store(2, 2000);
    const auto count = simple_counter();
    std::vector<Message> msgs = {
        user_msg("Build ledgerd."),
        asst_msg("Open item: export still has no retry, ticket tk_cc3d55."),
        user_msg("Rename balance in parser."),
        asst_msg("Tests passed. Done."),
        user_msg("Next step."),
    };
    store.observe(msgs, count);
    while (const auto w = store.next_work()) {
        const std::string diff =
            w->section_id == 2
                ? R"({"add":[],"supersede":[],"resolve":[{"id":"T1","note":"done"}],"section_summary":"Done."})"
                : "";
        CHECK(store.store_summary(w->session, w->key, {"Done.", 0, true, "", ""}, diff));
    }
    const Snapshot snap = store.observe(msgs, count);
    CHECK(snap.ledger.render().contains("tk_cc3d55"));
}

void test_model_eviction_priority_and_worklog_rejection() {
    Ledger l;
    // Verbatim extracted items (model_added = false)
    l.add_or_update(
        {LedgerKind::OpenTask, "retry", "Open item: export retry ticket tk_999.", {"tk_999"}, "", 1, false, false});
    l.add_or_update({LedgerKind::Fact,
                     "assign:LIMIT_999",
                     "ledger/rules.py: LIMIT_999 = 250",
                     {"LIMIT_999 = 250"},
                     "",
                     1,
                     false,
                     false});
    l.add_or_update({LedgerKind::FileState,
                     "file:report",
                     "ledger/report.py: build_report_999 entry point",
                     {"build_report_999"},
                     "",
                     1,
                     false,
                     false});

    // Routine work-log model adds are rejected by apply_json_adds()
    const std::string noisy_diff = R"({
        "add": [
            {"kind": "decision", "text": "Renamed foo to bar. Tests passed (15)."},
            {"kind": "decision", "text": "Ran pytest -q on parser module."},
            {"kind": "decision", "text": "No-op edit in ledger/cli.py."}
        ],
        "supersede": [],
        "resolve": [],
        "section_summary": "Routine refactor."
    })";
    const DiffResult rn = l.apply_json_diff(noisy_diff, 2);
    CHECK(rn.parsed_json && rn.added == 0);

    // Non-worklog model_added decisions MUST evict BEFORE any verbatim OpenTask, Fact, or FileState
    for (int i = 0; i < 12; i++) {
        l.add_or_update({LedgerKind::Decision,
                         "",
                         "Model architecture note #" + std::to_string(i) + " " + std::string(60, 'm'),
                         {},
                         "",
                         i + 3,
                         false,
                         true});
    }
    l.enforce_budget(420);
    const std::string rendered = l.render();
    CHECK(rendered.size() <= 420);
    CHECK(rendered.contains("tk_999"));
    CHECK(rendered.contains("LIMIT_999 = 250"));
    CHECK(rendered.contains("build_report_999"));
    // Render order puts Open tasks / Key facts / File state before Decisions
    const size_t pos_open = rendered.find("### Open tasks");
    const size_t pos_fact = rendered.find("### Key facts");
    const size_t pos_file = rendered.find("### File state");
    CHECK(pos_open != std::string::npos && pos_fact != std::string::npos && pos_file != std::string::npos);
    CHECK(pos_open < pos_fact && pos_fact < pos_file);
}

void test_bitemporal_late_summary_cannot_resurrect_superseded() {
    Ledger l;
    // Section 15 sets initial rate file; section 22 supersedes it with rates_3f712c.json (t_invalid = 22)
    extract_section({asst_msg("Decision: the exchange rates come from the file rates_d7f38b.csv.")}, 15, l);
    extract_section(
        {asst_msg("Reversal: the exchange rates now come from rates_3f712c.json, not from rates_d7f38b.csv any more.")},
        22, l);
    CHECK(l.render().contains("rates_3f712c.json"));
    CHECK(!l.render().contains("rates_d7f38b.csv"));

    // Late-arriving idle LLM JSON summary for section 15 tries to add rates_d7f38b.csv again
    const std::string late_diff = R"({
        "add": [
            {"kind": "decision", "subject": "exchange_rates",
             "text": "Exchange rates come from rates_d7f38b.csv.",
             "anchors": ["rates_d7f38b.csv"]}
        ],
        "supersede": [],
        "resolve": [],
        "section_summary": "Initial FX rates configured from rates_d7f38b.csv."
    })";
    const DiffResult r_late = l.apply_json_diff(late_diff, 15);
    CHECK(r_late.parsed_json && r_late.added == 0);
    const std::string rendered = l.render();
    CHECK(rendered.contains("rates_3f712c.json"));
    CHECK(!rendered.contains("rates_d7f38b.csv"));
}

// Two decisions that differ only in an identifier or a value are two decisions, in any language; a repeated one is one
void test_alike_decisions_with_other_values_stay_apart() {
    Ledger l;
    const auto add = [&](const std::string& text) {
        AddSpec spec;
        spec.kind = LedgerKind::Decision;
        spec.text = text;
        return l.add_or_update(spec);
    };
    const std::string a =
        add("Decision: the retention of mod3156x is v8592a. The reason is the load of the last review.");
    const std::string b =
        add("Decision: the retention of mod3193x is v8591a. The reason is the load of the last review.");
    const std::string c =
        add("Decision : la duree de conservation de mod3156x vaut v8592a. La raison est la charge vue.");
    const std::string d =
        add("Decision : la duree de conservation de mod3193x vaut v8591a. La raison est la charge vue.");
    CHECK(!a.empty() && !b.empty() && !c.empty() && !d.empty());
    CHECK(a != b && c != d);
    CHECK(add("Decision: the retention of mod3156x is v8592a. The reason is the load of the last review") == a);
    CHECK(l.items().size() == 4);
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
        test_resolve_evidence_guard_and_monologue_filter();
        test_model_eviction_priority_and_worklog_rejection();
        test_bitemporal_late_summary_cannot_resurrect_superseded();
        test_alike_decisions_with_other_values_stay_apart();
        std::puts("test_context_v2: all checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_context_v2 exception: %s\n", e.what());
        return 1;
    }
}
