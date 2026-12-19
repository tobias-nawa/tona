// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Esc while a switch still loads: the job of the switch is running, so the way back waits for it and then runs, instead
// of the page saying "Something else is running already" and keeping the new model.
#include <filesystem>
#include <thread>

#include "client/app.h"
#include "client/control.h"
#include "client/env.h"
#include "client/tests/client_testkit.h"
#include "client/tests/client_viewkit.h"

namespace tona::client {

struct CenterProbe {
    static UiState& ui(Center& c) { return c.ui_; }
    static void apply(Center& c, const Action& a) { c.apply(a); }
    static void set_busy(Center& c, bool on) { c.busy_ = on; }
    static void background(Center& c, std::function<std::string()> fn) { c.background("job", std::move(fn)); }
    // Every job thread ends; the changes it posted (and what they start) are applied
    static void settle(Center& c) {
        for (int round = 0; round < 3; round++) {
            for (std::thread& t : c.workers_) t.join();
            c.workers_.clear();
            c.drain_posted();
        }
    }
};

}  // namespace tona::client

namespace {

namespace fs = std::filesystem;
using namespace tona::client;
using namespace tona::test;

struct CountingControl : Control {
    int restarts = 0;
    std::string start() override { return ""; }
    std::string stop() override { return ""; }
    std::string restart() override { return restarts++, ""; }
    std::string download(const std::string&, const std::string&, const LineFn&) override { return ""; }
    std::string remove(const std::string&) override { return ""; }
};

void test_esc_during_a_running_switch_goes_back_after_it() {
    TempDir dir("switch-back");
    fs::create_directories(dir.path() / "work");
    Env env = Env::for_checkout(dir.path().string());
    env.port = 8682;
    CenterOptions o;
    o.url = "http://127.0.0.1:8682";
    Center c(env, o, std::make_unique<CountingControl>());
    UiState& ui = CenterProbe::ui(c);
    ModelCard back;
    back.id = "cur-id", back.name = "Old Model";
    ui.offer.cards.push_back(back);
    ui.loaded_id = "other-id", ui.switching_from = "cur-id", ui.switching_to = "other-id";

    CenterProbe::set_busy(c, true);  // the switch to other-id still runs
    CenterProbe::apply(c, {ActionKind::SwitchModel, "cur-id"});
    EXPECT(has(ui.message, "Old Model loads again as soon as this load has ended"));
    EXPECT(!has(ui.message, "Something else is running"));
    EXPECT(ui.switching_from == "cur-id");  // nothing started yet

    // The running job ends: the way back starts by itself
    CenterProbe::set_busy(c, false);
    CenterProbe::background(c, [] { return std::string(); });
    CenterProbe::settle(c);
    EXPECT(ui.switching_from.empty() && ui.switching_to.empty());
    EXPECT(has(ui.message, "cur-id") || has(ui.message, "Old Model"));  // the switch job ran (and named the model)
}

// #1458: the switch job has ended (the server restarted and still loads the new model): Esc starts the way back, and
// the page says that the old model loads again until it is loaded
void test_esc_after_the_switch_job_says_the_old_model_loads_again() {
    TempDir dir("switch-back-idle");
    fs::create_directories(dir.path() / "work");
    Env env = Env::for_checkout(dir.path().string());
    env.port = 8683;
    CenterOptions o;
    o.url = "http://127.0.0.1:8683";
    Center c(env, o, std::make_unique<CountingControl>());
    UiState& ui = CenterProbe::ui(c);
    ModelCard back;
    back.id = "cur-id", back.name = "Old Model";
    ui.offer.cards.push_back(back);
    ui.loaded_id = "other-id", ui.switching_from = "cur-id", ui.switching_to = "other-id";
    ui.tab = Tab::Models, ui.width = 80, ui.height = 24;

    CenterProbe::apply(c, {ActionKind::SwitchModel, "cur-id"});
    EXPECT(has(ui.message, "Old Model is loading again"));
    EXPECT(ui.switching_to == "cur-id" && ui.switching_from.empty());
    const std::string page = plain(render(ui));
    EXPECT(has(page, "Old Model is loading") && !has(page, "Enter switches to"));
}

// The hint of a load in progress fits 80 columns, also with the longest names
void test_the_switch_hint_fits_80_columns() {
    UiState ui;
    ModelCard a, b;
    a.id = "a", a.name = "Moondream Parakeet Ultra", b.id = "b", b.name = "Qwen3.8 Flash Next Coder";
    ui.offer.cards = {a, b};
    ui.tab = Tab::Models, ui.width = 80, ui.height = 24, ui.switching_from = "a", ui.switching_to = "b";
    const Lines lines = render(ui);
    expect_fits(lines, 80, 24);
    EXPECT(has(plain(lines), "Esc"));
}

}  // namespace

int main() {
    return run("client_switch_back", [] {
        test_esc_during_a_running_switch_goes_back_after_it();
        test_esc_after_the_switch_job_says_the_old_model_loads_again();
        test_the_switch_hint_fits_80_columns();
    });
}
