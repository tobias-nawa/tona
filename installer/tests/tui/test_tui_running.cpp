// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A second `tona setup` over an install: the last page says that the server runs and that it keeps its settings until
// a restart, and the hardware page does not call a busy card "ok" next to a VRAM limit the model cannot start with.
// Usage: test_tui_running
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>

#include "core/config.h"
#include "core/policy/use_policy.h"
#include "core/service/port.h"
#include "tests/tui/tui_driver.h"

using namespace tona::test;
using namespace tona::test::tui;

namespace {

struct Run {
    std::string page;
    in::Settings settings;  // what the wizard ended with
};

// One wizard over `conf_text` (a tona.conf of an earlier setup, empty: a first setup): the steps run, Enter on the
// Finish page, the last page of the run; `choose` changes the settings the wizard starts with. A Tona server answers on
// `server_port` (0: none).
Run run_setup(const std::string& conf_text, int server_port, const std::function<void(in::Settings&)>& choose = {}) {
    const TempDir dir("tui-running");
    in::Start st;
    st.h = amd_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.budget);
    st.settings = in::apply_selection(st.recommended, st.selection);
    in::Target t = in::release_target((dir.path() / "root").string());
    t.conf_file = (dir.path() / "tona.conf").string();
    if (!conf_text.empty()) {  // what make_start does with an existing file
        std::ofstream(t.conf_file) << conf_text;
        st.had_conf = true;
        st.conf_models = true;
        st.settings = in::load(t.conf_file, st.settings);
        st.selection = in::selection_from_settings(st.settings, st.match.budget);
    }
    if (choose) choose(st.settings);  // what the person changed on the pages
    in::set_port_probe([=](int p) { return p == server_port ? in::PortState::Ours : in::PortState::Free; });
    auto w = std::make_unique<in::Wizard>(std::move(st), in::Options{}, t);
    use_test_port_probe();
    in::PathEnv env;
    env.home = dir.path().string(), env.shell = "/bin/zsh", env.path = "/usr/bin";
    w->set_path_env(env);
    w->set_step_runner([](const in::Step&, const std::string&, const in::LineFn&) { return 0; });
    // no model asks for terms: the licence page and its fetch stay out of this test
    in::set_policy_source([](const in::CatalogEntry&) { return in::UsePolicy{}; });
    for (const ftxui::Event& e : parse_keys("enter enter")) w->press(e);
    w->wait_installed();
    for (const ftxui::Event& e : parse_keys("enter")) w->press(e);  // the Finish page
    in::set_policy_source({});
    return {w->screen_text(), w->settings()};
}

// A second setup: the file holds what the first one ended with; `choose` changes the settings of the second
std::string second_setup(bool server_runs, const std::function<void(in::Settings&)>& choose) {
    const in::Settings before = run_setup("", 0).settings;
    return run_setup(in::render(before, ""), server_runs ? before.port : 0, choose).page;
}

void test_running_server_keeps_its_settings() {
    const std::string page = second_setup(true, [](in::Settings& now) { now.effort = "high"; });
    EXPECT(page.contains("Server http://127.0.0.1:"));
    EXPECT(!page.contains("server not started yet"));
    EXPECT(!page.contains("start the server"));
    EXPECT(page.contains("thinking effort"));
    EXPECT(page.contains("tona restart"));
}

void test_running_server_without_changes_needs_no_restart() {
    const std::string page = second_setup(true, [](in::Settings&) {});
    EXPECT(page.contains("Server http://127.0.0.1:"));
    EXPECT(!page.contains("server not started yet"));
    EXPECT(!page.contains("tona restart"));
}

void test_no_server_says_not_started() {
    const std::string page = second_setup(false, [](in::Settings& now) { now.effort = "high"; });
    EXPECT(page.contains("server not started yet"));
    EXPECT(page.contains("open the control center"));
    EXPECT(!page.contains("tona restart"));
}

void test_changed_settings_are_named_in_plain_words() {
    in::Settings a, b = a;
    b.port = a.port + 1, b.network = true, b.vram_gb = a.vram_gb + 1, b.vram_limit = true;
    b.languages = {"python"};  // steers setup only: the server does not read it
    const std::vector<std::string> names = in::server_changes(a, b, "");
    EXPECT((names == std::vector<std::string>{"port", "network access", "VRAM limit"}));
    EXPECT(in::server_changes(a, a, "").empty());
}

void test_busy_card_is_not_ok_beside_a_too_small_vram_limit() {
    in::Hardware h = amd_pc();
    h.gpus[0].vram_used = static_cast<int64_t>(16.8e9);  // other programs hold the card
    Session s(h);
    SEE(s, "Your machine");
    SEE(s, "The graphics card is in use by another program");
    NOT_SEE(s, "VRAM limit");
    SEE(s, "0.4 GB free now");
    NOT_SEE(s, "tona leaves it room");
    const std::string text = s.screen();
    const size_t row = text.find("In use ");
    EXPECT(row != std::string::npos && text.substr(row, text.find('\n', row) - row).contains("low"));
    EXPECT(!(row != std::string::npos && text.substr(row, text.find('\n', row) - row).contains(" ok")));
}

}  // namespace

int main() {
    return run("tui_running", [] {
        test_running_server_keeps_its_settings();
        test_running_server_without_changes_needs_no_restart();
        test_no_server_says_not_started();
        test_changed_settings_are_named_in_plain_words();
        test_busy_card_is_not_ok_beside_a_too_small_vram_limit();
        return 0;
    });
}
