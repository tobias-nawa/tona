// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The document reader in a second `tona setup`: a configuration written before the reader was offered chose nothing
// about it, so the reader is ticked; one that records the answer keeps it. And a task that is "coming" still cannot be
// chosen (the data has none today, so the test brings its own).
#include <filesystem>
#include <fstream>
#include <string>

#include "core/config.h"
#include "core/exit_codes.h"
#include "core/flow.h"
#include "core/module.h"
#include "core/release/release_steps.h"
#include "core/service/start.h"
#include "core/steps.h"
#include "offer/offer.h"
#include "tests/tui/tui_driver.h"

using namespace tona::test;
using namespace tona::test::tui;
namespace fs = std::filesystem;

namespace {

constexpr const char* kReader = "mineru-2.5-pro";
constexpr const char* kOld = "TONA_PORT=8662\nTONA_MODEL_ID=ornith-1.5-35b-a3b\nTONA_MODELS='ornith-1.5-35b-a3b'\n";

// The selection `tona setup` starts from over a configuration file with `conf`
in::Selection selection_over(const std::string& name, const std::string& conf, in::Settings* settings = nullptr) {
    const TempDir dir(name);
    set_home(dir.path());
    const in::Hardware h = amd_pc();
    in::Start st;
    st.h = h;
    st.module = in::find_module(h);
    st.match = in::match_hw_class(h);
    st.recommended = st.module->recommend(h);
    in::Target target = in::release_target((dir.path() / "root").string());
    fs::create_directories(fs::path(target.conf_file).parent_path());
    std::ofstream(target.conf_file) << conf;
    in::FlowError err;
    EXPECT(in::start_from_files(st, target, in::Options{}, err));
    if (settings) *settings = st.settings;
    return st.selection;
}

void test_old_configuration_gets_the_reader() {
    EXPECT(in::contains(selection_over("docs-old", kOld).models, kReader));
}

void test_recorded_answer_stays() {
    EXPECT(!in::contains(selection_over("docs-off", std::string(kOld) + "TONA_DOCUMENTS=off\n").models, kReader));
    const std::string on = "TONA_MODELS='ornith-1.5-35b-a3b,mineru-2.5-pro'\nTONA_DOCUMENTS=on\n";
    EXPECT(in::contains(selection_over("docs-on", std::string("TONA_MODEL_ID=ornith-1.5-35b-a3b\n") + on).models,
                        kReader));
}

void test_setup_records_the_answer() {
    in::Settings s;
    s.models = {"ornith-1.5-35b-a3b"};
    EXPECT(in::parse_values(in::render(s, "")).at("TONA_DOCUMENTS") == "off");
    s.models.emplace_back(kReader);
    EXPECT(in::parse_values(in::render(s, "")).at("TONA_DOCUMENTS") == "on");
    EXPECT(in::render_release_conf(s).contains("TONA_DOCUMENTS=on"));
    in::Settings read;
    const TempDir dir("docs-record");
    const std::string path = (dir.path() / "tona.conf").string();
    std::ofstream(path) << in::render(s, "");
    EXPECT(in::load(path, read).documents_known && !in::load(path, in::Settings{}).models.empty());
}

void test_coming_task_cannot_be_chosen() {
    const tona::offer::ScopedTaskFixture fixture({{"coding", {}, {}, true, {}}, {"speech", {}, {}, false, "later"}});
    in::Selection sel;
    const in::HwBudget budget = in::budget_for_class("pc-16gb-vram-64gb-ram");
    EXPECT(!in::toggle_task(sel, "speech", budget) && !in::contains(sel.tasks, "speech"));
    in::FlowError err;
    EXPECT(!in::selection_from_names({{"speech"}, {}, {}}, budget, sel, err) && err.code == in::kExitTaskComing);
    EXPECT(err.text.contains("not available yet"));
}

}  // namespace

int main() {
    return run("documents_setup", [] {
        test_old_configuration_gets_the_reader();
        test_recorded_answer_stays();
        test_setup_records_the_answer();
        test_coming_task_cannot_be_chosen();
        return 0;
    });
}
