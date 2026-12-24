// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The wizard and the agent limit of a model: the agents row only where the model runs more than one conversation, and
// the list rate of a row from its own model's limits. Usage: test_tui_agents
#include <cmath>
#include <format>
#include <string>

#include "core/context_plan.h"
#include "core/module.h"
#include "tests/tui_driver.h"

using namespace tona::test;
using namespace tona::test::tui;

namespace {

// A model that runs one conversation drops the agents row and says so on the Options page: Inkling on a Mac runs one
// while its drafter is on (kv_rows.h max_agents_drafter)
void test_agents_row_is_dropped_where_the_engine_runs_one() {
    Session s(mac_pc());
    s.keys("enter o");
    EXPECT(!s.screen().contains("Parallel agents"));
    EXPECT(s.screen().contains("One chat answers at a time"));
    EXPECT(s.wizard().settings().seqs == 1);
}

// The list rate of a row follows that row's own model: Inkling's one-agent limit on a Mac (the ticked default, its
// drafter on) does not lower the agents of the other rows, so Ornith shows the rate it has with the recommended agents
void test_list_rate_of_a_row_uses_the_rows_own_limits() {
    const in::Hardware h = mac_pc();
    const in::Module* m = in::find_module(h);
    EXPECT(m != nullptr);
    if (!m) return;
    in::Settings s = m->recommend(h);
    EXPECT(s.seqs == 1);  // Inkling is the recommended model: one conversation
    s.model = "ornith-1.5-35b-a3b";
    in::resolve_context(m, s);
    const in::Range r = m->estimate(h, s, "ornith-1.5-35b-a3b").decode;
    const std::string want = std::format("~{} tok/s", std::llround((r.lo + r.hi) / 2.0));
    Session ses(h);
    ses.keys("enter");
    EXPECT(ses.wizard().settings().seqs == 1);  // the ticked model is Inkling
    const std::string text = ses.screen();
    const size_t row = text.find("Ornith 1.5 35B");
    EXPECT(row != std::string::npos && text.find(want, row) < text.find('\n', row));
}

}  // namespace

int main() {
    return tona::test::guard("tui_agents", [&] {
        return run("tui_agents", [&] {
            test_agents_row_is_dropped_where_the_engine_runs_one();
            test_list_rate_of_a_row_uses_the_rows_own_limits();
        });
    });
}
