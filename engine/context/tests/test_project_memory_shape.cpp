// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The prompt shape with project memory on (#1642, rule of #1637): the block of notes is chosen when the conversation
// starts and again at a batch event of Lookback, so that the head of the prompt changes only at batches, never between
// them, also when notes are added to the project while the chat runs. Same synthetic Claude Code and pi sessions as
// test_lookback_shape.
#include <cstdio>

#include "context/tests/memory_testkit.h"
#include "context/tests/shape_session.h"

namespace {

using namespace tona::context;
using namespace tona::context::shape_test;
using namespace tona::context::memory_test;

void add_rule(ProjectMemory& pm, const std::string& text) {
    NewEntry e;
    e.kind = MemoryKind::Rule;
    e.by_hand = true;
    e.text = text;
    CHECK(pm.store().add(1, kKeyA, e) == StoreResult::Ok);
}

void test_head_changes_only_at_batches() {
    for (const Agent a : {Agent::Claude, Agent::Pi}) {
        for (const size_t ctx : {size_t{32768}, size_t{92901}}) {
            Scratch s("pm-shape");
            ProjectMemory pm(s.dir / "projects");
            CHECK(pm.store().set_enabled(1, kKeyA, true, {"repo", "/work/repo"}) == StoreResult::Ok);
            add_rule(pm, "Always run the formatter before you commit.");
            Shape sh = shape_for(a, ctx);
            sh.memory = &pm;
            sh.memory_scope.tenant = 1;
            sh.memory_scope.key = kKeyA;
            sh.memory_scope.session = "shape";
            // Notes arrive while the chat runs; they enter the block at the next event, not before
            sh.before_request = [&pm](size_t i) {
                if (i == 7) add_rule(pm, "Never commit generated files in this repository.");
                if (i == 15) add_rule(pm, "Use two spaces for indentation in all new files.");
            };
            const Result with = run(sh);
            Shape plain = shape_for(a, ctx);
            const Result without = run(plain);
            std::printf(
                "%s ctx=%zu requests=%zu batches=%zu compactions=%zu prefix_violations=%zu reused=%.1f%% "
                "(without memory %.1f%%) over_window=%zu\n",
                a == Agent::Claude ? "claude" : "pi", ctx, with.requests, with.batches, with.compactions,
                with.prefix_violations, 100.0 * with.reused_share(), 100.0 * without.reused_share(), with.over_window);
            CHECK(with.requests >= 30);
            CHECK(with.prefix_violations == 0);
            CHECK(with.over_window == 0);
            CHECK(with.broken_pairs == 0 && with.user_dropped == 0);
            CHECK(with.batches >= 1);
            // The block costs a few lines of the prompt, not the reuse of it
            CHECK(with.reused_share() >= without.reused_share() - 0.02);
            CHECK(with.prefix_changes <= with.batches + with.compactions + 1);
        }
    }
}

// Off: the prompts of the session are the same as without the feature, message for message.
void test_off_is_identical() {
    Scratch s("pm-shape-off");
    ProjectMemory pm(s.dir / "projects");
    CHECK(pm.store().set_default(1, false) == StoreResult::Ok);
    Shape sh = shape_for(Agent::Claude, 32768);
    sh.memory = &pm;
    sh.memory_scope.tenant = 1;
    sh.memory_scope.key = kKeyA;
    const Result off = run(sh);
    const Result plain = run(shape_for(Agent::Claude, 32768));
    CHECK(off.sent == plain.sent && off.reused == plain.reused && off.batches == plain.batches);
    CHECK(!pm.store().get(1, kKeyA).has_value());
}

}  // namespace

int main() try {
    test_head_changes_only_at_batches();
    test_off_is_identical();
    std::printf("project memory shape tests passed\n");
    return 0;
} catch (...) {
    return 2;
}
