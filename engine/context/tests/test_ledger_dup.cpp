// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Ledger duplicates (#1637): alike decisions that differ in a name or a value stay apart in six languages; only case,
// punctuation, white space, word order or a repeated sentence merge.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "context/ledger.h"

namespace {

using namespace tona::context;

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr)

// Losing a decision is worse than keeping two alike ones: decisions that differ in a name or a value stay apart in any
// language, and only case, punctuation, white space, word order or a repeated sentence make a duplicate
void test_alike_decisions_stay_apart_and_repeats_merge() {
    const std::vector<std::pair<std::string, std::string>> apart = {
        {"Decision: use tabs in the Go files because the formatter does it.",
         "Decision: use tabs in the shell files because the formatter does it."},
        {"Customer Meier pays by invoice and gets the long payment term.",
         "Customer Huber pays by invoice and gets the long payment term."},
        {"Entscheidung: Kunde Meier zahlt auf Rechnung mit dem langen Zahlungsziel.",
         "Entscheidung: Kunde Huber zahlt auf Rechnung mit dem langen Zahlungsziel."},
        {"Decision: le client Meier paie sur facture avec le long delai de paiement.",
         "Decision: le client Huber paie sur facture avec le long delai de paiement."},
        {"Decision: el cliente Meier paga con factura y tiene el plazo largo de pago.",
         "Decision: el cliente Huber paga con factura y tiene el plazo largo de pago."},
        {"Решение: клиент Майер платит по счёту с длинным сроком оплаты.",
         "Решение: клиент Хубер платит по счёту с длинным сроком оплаты."},
        {"決定: 顧客マイヤーは長い支払期限で請求書払いにする。",
         "決定: 顧客フーバーは長い支払期限で請求書払いにする。"},
        {"Decision: the retention of mod3156x is v8592a. The reason is the load of the last review.",
         "Decision: the retention of mod3193x is v8591a. The reason is the load of the last review."},
        {"Decision: do not use tabs.", "Decision: use tabs."}};
    for (const auto& [x, y] : apart) {
        Ledger l;
        AddSpec spec;
        spec.kind = LedgerKind::Decision;
        spec.text = x;
        const std::string a = l.add_or_update(spec);
        spec.text = y;
        const std::string b = l.add_or_update(spec);
        CHECK(!a.empty() && !b.empty() && a != b && l.items().size() == 2);
    }
    Ledger l;
    AddSpec spec;
    spec.kind = LedgerKind::Decision;
    spec.text = "Decision: the retry limit is 5. Reason: load.";
    const std::string id = l.add_or_update(spec);
    for (const char* same :
         {"decision: THE RETRY LIMIT IS 5, reason: load", "Reason: load. Decision: the retry limit is 5.",
          "Decision: the limit retry is 5. Reason: load. Reason: load.", "  Decision:  the retry limit is 5.  "}) {
        spec.text = same;
        CHECK(l.add_or_update(spec) == id);
    }
    CHECK(l.items().size() == 1);
    spec.text = "Decision: the retry limit is 5. Reason: load. Owner: ops.";  // covers the first: the longer text stays
    CHECK(l.add_or_update(spec) == id && l.items().size() == 1 && l.items()[0].text.contains("Owner: ops"));
    spec.text = "[S17] Decision: the retry limit is 5.";  // the extractor's own copy with its section tag
    CHECK(l.add_or_update(spec) == id && l.items().size() == 1 && l.items()[0].text.contains("Owner: ops"));
}

// A status that repeats with a counter differs in a number each time. With a subject (the slot key the extractor sets)
// the newest value replaces the old one; without a subject every value stays, and the number of active items is printed
void test_counter_status_repeats() {
    Ledger with_subject;
    Ledger without_subject;
    for (int n = 1; n <= 60; n++) {
        AddSpec spec;
        spec.kind = LedgerKind::Fact;
        spec.text = "Status: tests " + std::to_string(n) + " of 90 passed.";
        without_subject.add_or_update(spec);
        spec.subject = "test_status";
        with_subject.add_or_update(spec);
    }
    const auto active = [](const Ledger& l) {
        size_t n = 0;
        for (const auto& it : l.items()) n += it.status == LedgerStatus::Active ? 1 : 0;
        return n;
    };
    std::printf("counter status: 60 repeats, active with subject %zu, without subject %zu\n", active(with_subject),
                active(without_subject));
    CHECK(active(with_subject) == 1);
}

// When the head cannot hold everything it is filled by families (items that differ only in numbers): one item of each
// family per round, the newest first. A family of counters cannot push out single decisions.
void test_budget_fills_by_family() {
    Ledger l;
    for (int n = 1; n <= 60; n++) {
        AddSpec spec;
        spec.kind = LedgerKind::Fact;
        spec.text = "Status: tests " + std::to_string(n) + " of 90 passed.";
        l.add_or_update(spec);
    }
    for (int n = 1; n <= 20; n++) {
        AddSpec spec;
        spec.kind = LedgerKind::Decision;
        spec.text = "Decision: module " + std::string(1, static_cast<char>('a' + n)) + " uses the cache.";
        l.add_or_update(spec);
    }
    const std::string whole = l.render();
    CHECK(l.render(whole.size()) == whole);  // everything fits: nothing changes
    // Room for the 20 decisions, their title, and about 5 counters
    size_t decisions = 0;
    for (const auto& it : l.items())
        if (it.kind == LedgerKind::Decision) decisions += it.text.size() + it.id.size() + 8;
    const std::string cut = l.render(decisions + 5 * 40 + 40);
    size_t found = 0;
    for (char c = 'b'; c <= 'u'; c++) found += cut.contains(std::string("module ") + c + " uses");
    CHECK(found == 20);
    CHECK(cut.contains("tests 60 of 90") && !cut.contains("tests 1 of 90") && cut.size() < whole.size());
    // Two services that differ only in a port: both stay when there is room for two
    Ledger s;
    AddSpec spec;
    spec.kind = LedgerKind::Fact;
    spec.text = "Service 1 uses port 8080.";
    s.add_or_update(spec);
    spec.text = "Service 2 uses port 8081.";
    s.add_or_update(spec);
    const std::string both = s.render();
    CHECK(s.render(both.size()).contains("Service 1") && s.render(both.size()).contains("Service 2"));
}

}  // namespace

int main() {
    test_alike_decisions_stay_apart_and_repeats_merge();
    test_counter_status_repeats();
    test_budget_fills_by_family();
    std::puts("test_ledger_dup: all checks passed");
    return 0;
}
