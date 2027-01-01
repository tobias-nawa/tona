// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Ledger notes bound to user messages (#1637): a later question gets its items without changing anything before it,
// a replaced item is never left standing, the notes stay inside the ledger budget, a repeated request gives the same
// bytes.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <set>
#include <string>
#include <vector>

#include "context/compact_notes.h"
#include "context/compactor.h"
#include "context/ledger/ledger_guard.h"
#include "context/session/session.h"
#include "shape_session.h"
#include "testing/test_guard.h"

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

constexpr size_t kItems = 120;
constexpr size_t kSections = 30;

std::string key_of(size_t i) { return "mod" + std::to_string(i * 37 + 11) + "x"; }
std::string value_of(size_t i, int version) { return "v" + std::to_string(i * 101 + 7) + (version ? "b" : "a"); }
// A change is worded differently, as in a real session (a near copy of the sentence would merge into the old item)
std::string statement(size_t i, int version) {
    if (version == 0) return "Decision: the retry limit of " + key_of(i) + " is " + value_of(i, 0);
    return "After the review " + key_of(i) + " keeps no more than " + value_of(i, 1) + " attempts";
}

struct Rig {
    SessionStore store{4, 1200};
    CompactParams p;
    std::vector<Message> msgs;
    std::vector<Message> prev;
    size_t next_section = 0;
    Compacted last;

    Rig() {
        p.n_ctx = 12000;
        p.trigger = 0.6;
        p.mask_tools = false;
        std::string filler;
        for (int i = 0; i < 40; i++) filler += "line " + std::to_string(i) + " of neutral tool output text\n";
        for (size_t s = 0; s < kSections; s++) {
            std::string said;
            for (size_t i = s * kItems / kSections; i < (s + 1) * kItems / kSections; i++)
                said += statement(i, 0) + ". ";
            msgs.push_back({"user", "[S" + std::to_string(s) + "] " + said + "Continue with the module work.", "", {}});
            msgs.push_back({"assistant", "Working on it. " + filler, "", {}});
        }
    }

    // The model's summaries: every section adds its decisions to the ledger
    void summarize(size_t changed_from = 0, const std::string& supersede = "") {
        const Snapshot warm = store.observe(msgs, tokens_of);
        (void)warm;
        while (const auto w = store.next_work()) {
            const size_t s = std::stoul(w->msgs.front().content.substr(w->msgs.front().content.find("[S") + 2));
            std::string add;
            for (size_t i = s * kItems / kSections; i < (s + 1) * kItems / kSections; i++) {
                add += std::format(R"({}{{"kind":"decision","text":"{}","anchors":["{}"]}})", add.empty() ? "" : ",",
                                   statement(i, 0), key_of(i));
            }
            SectionSummary sm;
            sm.text = "Section " + std::to_string(s) + " decisions";
            sm.model = true;
            CHECK(store.store_summary(w->session, w->key, std::move(sm), "{\"add\":[" + add + "]}"));
        }
        (void)changed_from;
        (void)supersede;
    }

    // One request as the hook sends it; the result is kept in `last`
    std::vector<Message> request() {
        const Snapshot snap = store.observe(msgs, tokens_of);
        last = compact(snap, msgs, 0, p, tokens_of);
        if (last.fresh) store.set_frozen(snap.id, last.frozen);
        store.set_shape(snap.id, last.shape);
        return last.rewritten ? last.msgs : msgs;
    }

    std::vector<Message> ask(size_t item) {
        msgs.push_back({"user", "What is the retry limit of " + key_of(item) + "?", "", {}});
        return request();
    }
    void answer() { msgs.push_back({"assistant", "Noted the answer.", "", {}}); }
};

bool contains(const std::vector<Message>& m, const std::string& needle) {
    return std::any_of(m.begin(), m.end(), [&](const Message& x) { return x.content.contains(needle); });
}

bool extends(const std::vector<Message>& a, const std::vector<Message>& b) {
    if (b.size() < a.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i].role != b[i].role || a[i].content != b[i].content) return false;
    }
    return true;
}

size_t first_not_shown(const std::vector<Message>& sent) {
    for (size_t i = 0; i < kItems; i++) {
        if (!contains(sent, value_of(i, 0))) return i;
    }
    return kItems;
}

void test_later_question_gets_a_note() {
    Rig rig;
    rig.summarize();
    const auto sent0 = rig.request();
    CHECK(rig.last.fresh);
    const size_t beyond = first_not_shown(sent0);
    CHECK(beyond < kItems);  // the head and the guard block cannot show all 120 decisions at 12K
    rig.answer();
    // the event of another question happened; this one comes after it
    const size_t later = (beyond + 50) % kItems;
    const auto sent1 = rig.ask(later);
    CHECK(!rig.last.fresh);
    CHECK(rig.last.shape.notes.size() == 1);
    CHECK(contains(sent1, value_of(later, 0)));
    CHECK(extends(sent0, std::vector<Message>(sent1.begin(), sent1.begin() + static_cast<ptrdiff_t>(sent0.size()))));
    // a request sent again gives the same bytes (retry, a second agent on the session)
    const auto again = rig.request();
    CHECK(again.size() == sent1.size());
    for (size_t i = 0; i < again.size(); i++) CHECK(again[i].content == sent1[i].content);
    // the next requests of the same turn do not change what is before the end
    rig.msgs.push_back({"assistant", "Let me check.", "", {}});
    const auto sent2 = rig.request();
    CHECK(extends(sent1, sent2));
    CHECK(rig.last.shape.notes.size() == 1);
}

// A later section changes the decision of `target` (the model supersedes it); the ledger goes on. Returns the old ids.
std::vector<std::string> change_decision(Rig& rig, size_t target) {
    std::vector<std::string> old_ids;  // the extractor and the model's diff both made an item of the sentence
    const auto snapshot =
        rig.store.observe(rig.msgs, tokens_of);  // named: gcc 14 does not extend a temporary in a range
    for (const auto& it : snapshot.ledger.items()) {
        if (it.status == LedgerStatus::Active && it.text.contains(statement(target, 0))) old_ids.push_back(it.id);
    }
    CHECK(!old_ids.empty());
    rig.msgs.push_back({"user", "[S99] " + statement(target, 1) + ". " + std::string(6000, 'z'), "", {}});
    rig.msgs.push_back({"assistant", "Done. " + std::string(2000, 'y'), "", {}});
    rig.msgs.push_back({"user", "Next topic please.", "", {}});
    rig.store.observe(rig.msgs, tokens_of);
    while (const auto w = rig.store.next_work()) {
        SectionSummary sm;
        sm.text = "later";
        sm.model = true;
        std::string diff = "{}";
        if (w->msgs.front().content.contains("[S99]")) {
            diff = "{\"supersede\":[";
            for (const auto& id : old_ids) {
                diff += std::format(R"({}{{"id":"{}","new_text":"{}","subject":"limit {}","anchors":["{}"]}})",
                                    id == old_ids.front() ? "" : ",", id, statement(target, 1), key_of(target),
                                    key_of(target));
            }
            diff += "]}";
        }
        CHECK(rig.store.store_summary(w->session, w->key, std::move(sm), diff));
    }
    rig.answer();
    return old_ids;
}

void test_replaced_item_never_stays_standing() {
    Rig rig;
    rig.summarize();
    const size_t target = first_not_shown(rig.request());
    CHECK(target < kItems);
    rig.answer();
    CHECK(contains(rig.ask(target), value_of(target, 0)));
    rig.answer();
    const std::string old_id = change_decision(rig, target).front();
    const auto sent = rig.ask(target);
    CHECK(rig.last.shape.notes.size() >= 2);
    CHECK(contains(sent, value_of(target, 1)));
    const LedgerNote& newest = rig.last.shape.notes.back();
    CHECK(newest.text.contains("replaces " + old_id) && newest.text.contains(value_of(target, 1)));
    CHECK(!newest.text.contains(value_of(target, 0)));
}

// With the pool used up there is no room for the replacement: the note that shows the stale item is dropped, so the
// old value does not stand in any note any more
void test_note_of_a_stale_item_is_dropped_without_room() {
    Rig rig;
    rig.summarize();
    rig.request();
    const size_t first = (first_not_shown(rig.last.rewritten ? rig.last.msgs : rig.msgs));
    rig.answer();
    rig.ask(first);
    const std::string stale_text = value_of(first, 0);
    CHECK(rig.last.shape.notes.size() == 1 && rig.last.shape.notes[0].text.contains(stale_text));
    for (size_t i = 0; i < kItems; i++) {
        rig.answer();
        rig.ask((first + 1 + i) % kItems);
    }
    // Head, guard block and notes together stay inside the one ledger budget
    const size_t head = rig.store.observe(rig.msgs, tokens_of).frozen.ledger_tokens;
    const size_t sum = head + rig.last.shape.guard_tokens + notes_reserved_tokens(rig.last.shape);
    CHECK(sum <= ledger_budget_tokens(effective_ctx(rig.p)));
    CHECK(notes_reserved_tokens(rig.last.shape) > 0);
    const uint64_t first_at = rig.last.shape.notes[0].at;
    change_decision(rig, first);
    rig.ask(first);
    for (const auto& n : rig.last.shape.notes) CHECK(n.at != first_at);  // the note that showed the old value is gone
    for (const auto& n : rig.last.shape.notes)
        CHECK(!n.text.contains(stale_text) || n.text.contains(value_of(first, 1)));
}

void test_notes_stay_inside_the_budget() {
    Rig rig;
    rig.summarize();
    rig.request();
    const size_t whole = ledger_budget_tokens(effective_ctx(rig.p));
    size_t written = 0;
    for (size_t i = 0; i < 200; i++) {
        rig.answer();
        const auto sent = rig.ask((i * 13 + 5) % kItems);
        const size_t used =
            rig.last.frozen.ledger_tokens + rig.last.shape.guard_tokens + notes_reserved_tokens(rig.last.shape);
        CHECK(used <= whole);
        if (!rig.last.fresh) written = std::max(written, rig.last.shape.notes.size());
        (void)sent;
    }
    std::printf("notes written: %zu of 200 questions, budget %zu tokens\n", written, whole);
    CHECK(written > 0);
}

}  // namespace

int main() {
    return tona::test::guard("test_compact_notes", [] {
        test_later_question_gets_a_note();
        test_replaced_item_never_stays_standing();
        test_note_of_a_stale_item_is_dropped_without_room();
        test_notes_stay_inside_the_budget();
        std::puts("test_compact_notes: all checks passed");
        return 0;
    });
}
