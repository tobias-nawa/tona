// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Last resort of Lookback (#1637): sessions that the normal batch cannot shrink (one long turn, parallel calls, one
// result larger than the window, a large system prompt plus tools) still fit the window, keep every tool call and
// result pair, and leave the system prompt and the newest user message alone.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <set>
#include <string>
#include <vector>

#include "context/compactor.h"
#include "context/last_resort.h"
#include "context/ledger.h"
#include "context/ledger_guard.h"
#include "context/session.h"
#include "context/summary.h"
#include "shape_session.h"
#include "testing/sanitizer.h"

namespace {

using namespace tona::context;
using tona::context::shape_test::tokens_of;

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr)

std::string body(const std::string& tag, size_t tokens) {
    std::string t = tag + "\n";
    size_t n = 0;
    while (t.size() < tokens * 4) {
        t += "line " + std::to_string(n) + " of " + tag + ": value = " + std::to_string(n * 7) + "\n";
        n++;
    }
    return t;
}

size_t g_ids = 0;

void step(std::vector<Message>& m, size_t calls, size_t result_tokens, const std::string& tag) {
    Message a{"assistant", "", "", {}};
    std::vector<Message> results;
    for (size_t k = 0; k < calls; k++) {
        const std::string id = "toolu_" + std::to_string(g_ids++);
        a.calls.push_back({id, "Read", {{"file_path", "src/" + tag + std::to_string(k) + ".cpp"}}});
        Message t{"tool", body(tag + std::to_string(k), result_tokens), "", {}};
        t.call_id = id;
        results.push_back(std::move(t));
    }
    m.push_back(std::move(a));
    for (auto& r : results) m.push_back(std::move(r));
}

// Every assistant message with calls is followed by exactly its results, and results appear nowhere else (valid for the
// Anthropic and OpenAI formats alike).
bool valid_structure(const std::vector<Message>& m) {
    for (size_t i = 0; i < m.size(); i++) {
        if (m[i].role == "tool") return false;
        if (m[i].role != "assistant" || m[i].calls.empty()) continue;
        std::set<std::string> want;
        for (const auto& c : m[i].calls) want.insert(c.id);
        size_t k = i + 1;
        std::set<std::string> got;
        while (k < m.size() && m[k].role == "tool") got.insert(m[k++].call_id);
        if (got != want || k - i - 1 != m[i].calls.size()) return false;
        i = k - 1;
    }
    return true;
}

struct Case {
    std::string name;
    size_t n_ctx = 0;
    size_t overhead = 0;
    std::vector<Message> msgs;
};

size_t total(const std::vector<Message>& m, size_t overhead) {
    size_t n = overhead;
    for (const auto& x : m) n += message_tokens(x, tokens_of);
    return n;
}

bool has_user(const std::vector<Message>& sent, const std::vector<Message>& orig) {
    size_t nu = orig.size();
    while (nu > 0 && !(orig[nu - 1].role == "user" && !orig[nu - 1].content.empty())) nu--;
    return nu > 0 && std::any_of(sent.begin(), sent.end(), [&](const Message& m) {
               return m.role == "user" && m.content == orig[nu - 1].content;
           });
}

void run_case(const Case& c, bool fits_expected, bool mask_tools = true) {
    SessionStore store(4, 6000);
    CompactParams p;
    p.n_ctx = c.n_ctx;
    p.reserved_output_tokens = c.n_ctx / 10;
    p.mask_tools = mask_tools;
    const size_t eff = effective_ctx(p);
    const Snapshot snap = store.observe(c.msgs, tokens_of, SessionScope{1, "s"});
    const Compacted r = compact(snap, c.msgs, c.overhead, p, tokens_of);
    const std::vector<Message>& sent = r.rewritten ? r.msgs : c.msgs;
    const size_t tokens = total(sent, c.overhead);
    std::printf("%s ctx=%zu raw=%zu sent=%zu eff=%zu masks=%zu clips=%zu dropped=%zu newest=%zu\n", c.name.c_str(),
                c.n_ctx, total(c.msgs, c.overhead), tokens, eff, r.ladder.masks, r.ladder.clips, r.ladder.dropped,
                r.ladder.newest_clips);
    std::fflush(stdout);
    CHECK(valid_structure(sent));
    if (!mask_tools && total(c.msgs, c.overhead) > eff) CHECK(r.ladder.clips + r.ladder.dropped > 0 || r.fresh);
    CHECK(sent.front().role == c.msgs.front().role && sent.front().content == c.msgs.front().content);
    CHECK(has_user(sent, c.msgs));
    CHECK(sent.back().role == c.msgs.back().role);
    if (fits_expected) {
        CHECK(tokens <= eff);
        if (total(c.msgs, c.overhead) > eff) CHECK(r.ladder.any() > 0 || r.masked_tools > 0 || r.fresh);
    } else {
        CHECK(tokens > eff);  // system and tools alone are too large: the server keeps its clear error
        CHECK(sent.front().content == c.msgs.front().content);
    }
}

std::vector<Message> base(size_t system_tokens) {
    return {{"system", body("system", system_tokens), "", {}}, {"user", "Fix every failing module in src.", "", {}}};
}

void test_all_windows() {
    // The work of a case grows with the window; a sanitized run (about 200 times slower) leaves out the largest
    if (tona::test::kAddressSanitized)
        tona::test::note_skipped_under_asan("ladder window 92901", "16384 and 32768 only");
    for (const size_t ctx : {size_t{16384}, size_t{32768}, size_t{92901}}) {
        if (tona::test::kAddressSanitized && ctx > 32768) continue;
        const size_t result = ctx / 12;
        {
            Case c{"sixty-calls", ctx, 1500, base(500)};
            for (int i = 0; i < 60; i++) step(c.msgs, 1, result, "s" + std::to_string(i) + "_");
            run_case(c, true);
        }
        {
            // Without masks the clip and drop steps carry the whole load.
            Case c{"sixty-calls-no-masks", ctx, 1500, base(500)};
            for (int i = 0; i < 60; i++) step(c.msgs, 1, result, "n" + std::to_string(i) + "_");
            run_case(c, true, false);
        }
        {
            Case c{"huge-result", ctx, 1500, base(500)};
            step(c.msgs, 1, 2 * ctx, "huge");
            run_case(c, true);
        }
        {
            Case c{"parallel", ctx, 1500, base(500)};
            step(c.msgs, 40, ctx / 20, "p");
            run_case(c, true);
        }
        {
            Case c{"half-overhead", ctx, ctx / 2, base(ctx / 20)};
            for (int i = 0; i < 40; i++) step(c.msgs, 1, result, "h" + std::to_string(i) + "_");
            run_case(c, true);
        }
        {
            Case c{"impossible", ctx, ctx, base(500)};
            step(c.msgs, 2, result, "i");
            run_case(c, false);
        }
    }
}

// The cut is sized with the bytes per token of the message itself: English prose and code are denser than 4 bytes per
// token, Russian and Japanese sparser. Whatever the density, the newest result is cut once to just fit, neither
// short of the window nor far below it.
void test_density_of_the_text() {
    for (const double bytes_per_token : {2.6, 3.0, 4.7, 6.5, 7.8}) {
        const TokenCounter count = [bytes_per_token](const std::string& s) {
            return static_cast<size_t>(std::ceil(static_cast<double>(s.size()) / bytes_per_token));
        };
        const size_t window = 8192;
        std::vector<Message> m = {{"system", "System.", "", {}}, {"user", "Read the file.", "", {}}};
        Message a{"assistant", "", "", {}};
        a.calls.push_back({"c1", "Read", {{"file_path", "src/big.cpp"}}});
        m.push_back(a);
        Message t{"tool", body("big", 3 * window), "", {}};
        t.content.resize(static_cast<size_t>(3.0 * static_cast<double>(window) * bytes_per_token), 'x');
        t.call_id = "c1";
        m.push_back(t);
        size_t prompt = 0;
        for (const auto& x : m) prompt += message_tokens(x, count);
        LadderInput in;
        in.window = window;
        in.protected_head = 2;
        const LadderStats st = run_last_resort(m, prompt, in, count);
        size_t counted = 0;
        for (const auto& x : m) counted += message_tokens(x, count);
        std::printf("density %.1f bytes per token: prompt %zu of window %zu, newest clips %zu\n", bytes_per_token,
                    counted, window, st.newest_clips);
        CHECK(counted == prompt);
        CHECK(counted <= window);
        CHECK(counted >= window - window / 10);
    }
}

// The byte cap of a ledger comes from the ledger's own bytes per token: whatever the script, the rendered text stays
// within the token budget and is not much smaller than it.
void test_ledger_cap_in_tokens() {
    const std::vector<std::pair<std::string, double>> scripts = {{"retry limit of the invoice export is seven ", 3.0},
                                                                 {"Wiederholungsgrenze des Rechnungsexports ", 4.7},
                                                                 {"предел повторных попыток экспорта счетов ", 7.8},
                                                                 {"請求書のエクスポートの再試行回数の上限 ", 6.2}};
    for (const auto& [unit, bytes_per_token] : scripts) {
        const TokenCounter count = [bytes_per_token](const std::string& t) {
            return static_cast<size_t>(std::ceil(static_cast<double>(t.size()) / bytes_per_token));
        };
        Ledger l;
        for (int i = 0; i < 60; i++) {
            std::string distinct;  // items that share most words would merge into one
            for (int k = 0; k < 5; k++) {
                for (int c = 0; c < 6; c++) distinct += static_cast<char>('a' + (i * (k + 3) + c * (i + k + 1)) % 26);
                distinct += ' ';
            }
            l.add_or_update({LedgerKind::OpenTask, "", unit + distinct, {}, "", i + 1, false});
        }
        const size_t budget = 300;
        const size_t cap = l.byte_cap_for(budget, count);
        const size_t used = count(l.render(cap));
        std::printf("ledger cap %.1f bytes per token: %zu bytes, %zu of %zu tokens\n", bytes_per_token, cap, used,
                    budget);
        CHECK(cap > 0);
        CHECK(used <= budget);
        CHECK(used >= budget - budget / 4);  // eviction is by whole items: the last one that fits may leave a gap
        CHECK(l.byte_cap_for(100000, count) == 0);  // everything fits: no cap
    }
}

// One ledger budget for the head and the guard block, a share of the window without floor or ceiling; replaced and
// resolved items never take room from active ones when the budget binds.
void test_one_ledger_budget() {
    CHECK(ledger_budget_tokens(8192) == 1228 && ledger_budget_tokens(32768) == 4915);
    CHECK(ledger_budget_tokens(131072) == 19660 && ledger_budget_tokens(262144) == 39321);
    CHECK(guard_budget_tokens(32768) == ledger_budget_tokens(32768));
    CHECK(guard_budget_tokens(32768, 1000) == ledger_budget_tokens(32768) - 1000);
    CHECK(guard_budget_tokens(8192, 5000) == 0);  // the head took all of it

    Ledger l;
    const TokenCounter count = [](const std::string& t) { return (t.size() + 3) / 4; };
    std::vector<std::string> active_ids;
    for (int i = 0; i < 12; i++) {
        const std::string text = "Rule number " + std::to_string(i) + " keep module" + std::to_string(i * 131) + "_x";
        const std::string id = l.add_or_update({LedgerKind::Rule, "", text, {}, "", i + 1, false});
        if (i % 2 == 0) {
            active_ids.push_back(id);
        } else {
            CHECK(l.resolve_by_id(id, "done", 20));
        }
    }
    const std::string old = l.render();
    const size_t cap = l.byte_cap_for(count(old) / 2, count);
    CHECK(cap > 0);
    const std::string tight = l.render(cap);
    for (const auto& item : l.items()) {
        if (item.status != LedgerStatus::Active) CHECK(!tight.contains(item.text));
    }
    CHECK(count(tight) <= count(old) / 2);
    // The same budget bounds the guard block: it holds missing active items only, in rank order
    const GuardResult g = guard_missing(l, "nothing of the ledger is in this prompt", count(old) * 4 / 5, count);
    std::printf("guard budget %zu: added %zu of %zu missing\n", count(old) * 4 / 5, g.added, g.missing);
    CHECK(g.added > 0 && g.added < g.missing);
    for (const auto& item : l.items()) {
        if (item.status != LedgerStatus::Active) CHECK(!g.block.contains(item.text));
    }
}

// Edges of the byte cap: a budget of 0, and pinned items that alone exceed the budget. Both end (no loop), keep every
// pinned item and drop nothing else than the unpinned ones.
void test_byte_cap_edges() {
    const TokenCounter count = [](const std::string& t) { return (t.size() + 3) / 4; };
    Ledger l;
    l.add_or_update(
        {LedgerKind::Rule, "", "Never edit vendor/ because it is copied upstream and reviewed", {}, "", 1, true});
    l.add_or_update({LedgerKind::Rule, "", "Always run the parser tests before finishing any change", {}, "", 2, true});
    l.add_or_update({LedgerKind::OpenTask, "", "Check the retry limit of the invoice export again", {}, "", 3, false});
    for (const size_t budget : {size_t{0}, size_t{5}}) {
        const size_t cap = l.byte_cap_for(budget, count);
        CHECK(cap > 0);
        Ledger copy = l;
        copy.enforce_budget(cap);
        const std::string out = copy.render(cap);
        CHECK(out.contains("vendor/") && out.contains("parser tests"));  // pinned stay, over any budget
        CHECK(!out.contains("retry limit"));
    }
    Ledger empty;
    CHECK(empty.byte_cap_for(0, count) == 0);
}

// The summary request lists only what the window allows, the items that the section talks about first: the old item
// that a section changes is in the listing even when most of 200 items are left out, so it ends Superseded and does not
// stay beside the new one. The same for German and Japanese words.
void test_listing_keeps_the_item_a_section_changes() {
    const TokenCounter count = [](const std::string& t) { return (t.size() + 3) / 4; };
    const std::vector<std::pair<std::string, std::string>> topics = {
        {"the retry limit of the invoice export ", " is set to "},
        {"die Wiederholungsgrenze des Rechnungsexports ", " ist festgelegt auf "},
        {"請求書エクスポートの再試行回数の上限 ", " は次の値に決定 "}};
    for (const auto& [phrase, middle] : topics) {
        Ledger l;
        std::string target;
        for (int i = 0; i < 200; i++) {
            std::string key = "mod" + std::to_string(i * 37 + 11) + "x";
            const std::string id = l.add_or_update({LedgerKind::Decision,
                                                    "",
                                                    phrase + key + middle + "value" + std::to_string(i),
                                                    {key},
                                                    "",
                                                    i + 1,
                                                    false});
            if (i == 123) target = id;
        }
        CHECK(!target.empty());
        const std::string section =
            "User: " + phrase + "mod" + std::to_string(123 * 37 + 11) + "x" + " needs a new value now.";
        const size_t room = count(l.listing()) / 4;  // a quarter of the whole listing
        const std::string listing = ledger_listing_for(l, section, room, count);
        CHECK(count(listing) <= room && count(listing) > room / 2);
        CHECK(listing.contains(target + " "));
        const std::string diff = "{\"supersede\":[{\"id\":\"" + target + "\",\"new_text\":\"" + phrase + "mod" +
                                 std::to_string(123 * 37 + 11) + "x" + middle +
                                 "nine\",\"subject\":\"s\",\"reason\":\"changed\"}]}";
        CHECK(l.apply_json_diff(diff, 300).superseded == 1);
        CHECK(l.find(target)->status == LedgerStatus::Superseded);
    }
}

// Time of the head's budget work on a large ledger (printed; the check only guards against a runaway loop)
void test_budget_time_with_many_items() {
    const TokenCounter count = [](const std::string& t) { return (t.size() + 3) / 4; };
    Ledger l;
    // Every add compares the new text with all items: the work grows with the square of the count, so a sanitized run
    // (about 100 times slower) takes a fifth of the items
    const int items = tona::test::kAddressSanitized ? 400 : 2000;
    if (tona::test::kAddressSanitized) tona::test::note_skipped_under_asan("2000 ledger items", "400 items instead");
    for (int i = 0; i < items; i++) {
        l.add_or_update({LedgerKind::Decision,
                         "",
                         "decision " + std::to_string(i * 7919) + " about module_" + std::to_string(i * 31) +
                             " sets limit " + std::to_string(i),
                         {},
                         "",
                         i + 1,
                         false});
    }
    const auto t0 = std::chrono::steady_clock::now();
    const size_t cap = l.byte_cap_for(count(l.render()) / 5, count);
    const auto t1 = std::chrono::steady_clock::now();
    l.enforce_budget(cap);
    const auto t2 = std::chrono::steady_clock::now();
    const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::printf("%d items: byte_cap_for %.2f ms, enforce_budget %.2f ms\n", items, ms(t0, t1), ms(t1, t2));
    CHECK(ms(t0, t2) < 5000.0);
}

// The guard block fills its budget with the items that fit the newest request, in any script, before the rest; pinned
// items stay first.
void test_guard_follows_the_request() {
    const TokenCounter count = [](const std::string& t) { return (t.size() + 3) / 4; };
    const std::vector<std::pair<std::string, std::string>> topics = {
        {"the retry limit of the invoice export ", "retry"},
        {"die Wiederholungsgrenze des Rechnungsexports ", "grenze"},
        {"請求書エクスポートの再試行回数の上限 ", "上限"}};
    for (const auto& [phrase, tag] : topics) {
        Ledger l;
        std::string wanted;
        for (int i = 0; i < 80; i++) {
            const std::string key = "mod" + std::to_string(i * 37 + 11) + "x";
            const std::string id = l.add_or_update(
                {LedgerKind::Decision, "", phrase + key + " value" + std::to_string(i), {key}, "", i + 1, false});
            if (i == 61) wanted = id;
        }
        const std::string request = "What was decided about " + phrase + "mod" + std::to_string(61 * 37 + 11) + "x?";
        const size_t budget = count(l.listing()) / 8;
        const GuardResult without = guard_missing(l, "nothing", budget, count);
        const GuardResult with = guard_missing(l, "nothing", budget, count, request);
        CHECK(!without.block.contains("[" + wanted + "]") && !without.block.contains("- " + wanted + " "));
        CHECK(with.block.contains("- " + wanted + " "));
        CHECK(with.added > 0 && count(with.block) <= budget);
        // the same ledger, prompt and request always give the same block (the prefix cache keeps hitting)
        CHECK(guard_missing(l, "nothing", budget, count, request).block == with.block);
        (void)tag;
    }
}

}  // namespace

int main() {
    try {
        test_all_windows();
        test_density_of_the_text();
        test_ledger_cap_in_tokens();
        test_one_ledger_budget();
        test_byte_cap_edges();
        test_guard_follows_the_request();
        test_budget_time_with_many_items();
        test_listing_keeps_the_item_a_section_changes();
        std::puts("test_lookback_ladder: all checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_lookback_ladder exception: %s\n", e.what());
        return 1;
    }
}
