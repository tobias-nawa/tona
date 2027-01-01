// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The wizard and the agent limit of a model: the agents row only where the model runs more than one conversation, and
// the list rate of a row from its own model's limits. Usage: test_tui_agents
#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <string>

#include "core/config.h"
#include "core/context_plan.h"
#include "core/module.h"
#include "core/release/release_steps.h"
#include "tests/tui/tui_driver.h"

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

void test_agents_auto_roundtrip() {
    in::Settings hip;
    hip.backend = "hip", hip.agents_auto = true, hip.seqs = 2;
    const in::ServerLaunch auto_launch =
        in::server_launch(in::unit_spec(hip, in::release_target("/home/u/.local/share/tona")), false);
    for (const auto& [n, v] : auto_launch.env) EXPECT(n != "TONA_SEQS");
    const std::string hip_conf = in::render_release_conf(hip);
    EXPECT(!hip_conf.contains("TONA_SEQS=") && hip_conf.contains("TONA_SEQS_AUTO=1\n"));
    const std::string hip_src = in::render(hip, "/home/u/repo");
    EXPECT(!hip_src.contains("TONA_SEQS=") && hip_src.contains("TONA_SEQS_AUTO='1'\n"));
    const std::vector<std::string> cleared = in::cleared_optional_keys(hip);
    EXPECT(std::find(cleared.begin(), cleared.end(), "TONA_SEQS") != cleared.end());

    in::Settings fixed = hip;
    fixed.agents_auto = false, fixed.seqs = 2;
    const in::ServerLaunch fixed_launch =
        in::server_launch(in::unit_spec(fixed, in::release_target("/home/u/.local/share/tona")), false);
    bool has_seqs = false;
    for (const auto& [n, v] : fixed_launch.env) has_seqs = has_seqs || (n == "TONA_SEQS" && v == "2");
    EXPECT(has_seqs);
    EXPECT(in::render_release_conf(fixed).contains("TONA_SEQS=2\nTONA_SEQS_AUTO=0\n"));
    const auto changes = in::server_changes(hip, fixed, "/home/u/repo");
    EXPECT(changes.size() == 1 && changes[0] == "parallel agents");
}

void test_agents_auto_load_and_stepping() {
    TempDir scratch("agents-auto-load");
    const std::string legacy_fixed = (scratch.path() / "fixed.conf").string();
    std::ofstream(legacy_fixed) << "TONA_SEQS=3\n";
    const in::Settings back_fixed = in::load(legacy_fixed, in::Settings{});
    EXPECT(!back_fixed.agents_auto && back_fixed.seqs == 3);
    const std::string legacy_auto = (scratch.path() / "auto.conf").string();
    std::ofstream(legacy_auto) << "TONA_CTX=65536\n";
    EXPECT(in::load(legacy_auto, in::Settings{}).agents_auto);
    const std::string new_auto = (scratch.path() / "new_auto.conf").string();
    std::ofstream(new_auto) << "TONA_SEQS_AUTO=1\nTONA_SEQS=2\n";
    const in::Settings back_new_auto = in::load(new_auto, in::Settings{});
    EXPECT(back_new_auto.agents_auto && back_new_auto.seqs == 2);

    in::Settings st;
    st.agents_auto = true, st.seqs = 2;
    EXPECT(in::agent_index(st) == 0 && in::agent_labels(2)[0] == "automatic");
    in::step_agents(st, 1, 2, 2);
    EXPECT(!st.agents_auto && st.seqs == 1 && in::agent_index(st) == 1);
    in::step_agents(st, 1, 2, 2);
    EXPECT(!st.agents_auto && st.seqs == 2 && in::agent_index(st) == 2);
    in::step_agents(st, 1, 2, 2);
    EXPECT(st.agents_auto && st.seqs == 2 && in::agent_index(st) == 0);
    in::step_agents(st, -1, 2, 2);
    EXPECT(!st.agents_auto && st.seqs == 2);
}

}  // namespace

int main() {
    return tona::test::guard("tui_agents", [&] {
        return run("tui_agents", [&] {
            test_agents_row_is_dropped_where_the_engine_runs_one();
            test_list_rate_of_a_row_uses_the_rows_own_limits();
            test_agents_auto_roundtrip();
            test_agents_auto_load_and_stepping();
        });
    });
}
