// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Settings page of tona: the values key z proposes (the page must accept them), the status line after a save and
// a restart, and a port change (centre and command line). Nothing listens on a real Tona port: the fake server binds
// to any free port and the port probe is faked.
#include <chrono>
#include <sstream>
#include <thread>

#include "base/io/httplib_include.h"
#include "client/app.h"
#include "client/commands/commands.h"
#include "client/commands/doctor.h"
#include "client/control.h"
#include "client/env.h"
#include "client/settings.h"
#include "client/tests/client_testkit.h"
#include "client/tests/client_viewkit.h"
#include "client/views/text.h"
#include "core/module.h"
#include "core/room.h"
#include "core/service/port.h"
#include "core/sys.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;
namespace in = tona::install;

namespace tona::client {

struct CenterProbe {
    static UiState& ui(Center& c) { return c.ui_; }
    static void apply(Center& c, const Action& a) { c.apply(a); }
    static void wait_idle_and_drain(Center& c) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (c.busy_ && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        c.drain_posted();
    }
    static const std::vector<std::string>& argv(const Center& c) { return c.exec_.argv; }
    static bool quit(const Center& c) { return c.quit_; }
    static Env env(const Center& c) { return c.current_env(); }
    static void set_server_down(Center& c) { c.server_down_ = 1; }
    static void restart_when_idle(Center& c) { c.restart_when_idle(); }
    static void refresh_slow(Center& c) { c.refresh_slow(), c.drain_posted(); }
};

}  // namespace tona::client

namespace {

std::string g_data;
constexpr double kGb = 1e9;
constexpr int kOldPort = 8680, kNewPort = 8681;

struct FakeControl : Control {
    int restarts = 0;
    std::string start() override { return ""; }
    std::string stop() override { return ""; }
    std::string restart() override { return restarts++, ""; }
    std::string download(const std::string&, const std::string&, const LineFn&) override { return ""; }
    std::string remove(const std::string&) override { return ""; }
};

// A 17.1 GB card and 64 GB of RAM; `used` is everything the card reports as taken (desktop, Tona, other programs)
in::Hardware machine(const char* vendor, const char* arch, double used_gb) {
    in::Hardware h;
    h.os = "linux", h.ram_total = static_cast<int64_t>(64 * kGb), h.disk_free = static_cast<int64_t>(500 * kGb);
    in::Gpu g;
    g.vendor = vendor, g.arch = arch, g.vram_total = static_cast<int64_t>(17.1 * kGb);
    g.vram_used = static_cast<int64_t>(used_gb * kGb);
    h.gpus.push_back(g);
    return h;
}

in::Settings current_with(const std::string& priority) {
    in::Settings s;
    s.vram_gb = 14.5, s.use = "desktop", s.priority = priority;
    return s;
}

// The server runs and holds most of the card (own = 13.5 of 14.3 GB used): the proposal equals the one of a stopped
// server (0.8 GB used by the desktop) and the field accepts it
void check_running_server(const char* module_name, const char* vendor, const char* arch) {
    const in::Module* m = in::find_module_named(module_name);
    EXPECT(m != nullptr);
    if (!m) return;
    const SettingSpec* spec = find_setting("vram_gb");
    const in::Settings cur = current_with("balanced");
    const Recommendation running = recommend_settings(machine(vendor, arch, 14.3), *m, cur, 13.5 * kGb);
    const Recommendation stopped = recommend_settings(machine(vendor, arch, 0.8), *m, cur, 0);
    EXPECT(!running.vram_kept && running.settings.vram_gb == stopped.settings.vram_gb);
    EXPECT(running.settings.vram_gb >= spec->min && running.settings.vram_gb <= spec->max);
    // Another program holds the card: only 2.1 GB are free, below the field's minimum. Nothing below it is proposed
    const Recommendation other = recommend_settings(machine(vendor, arch, 14.3), *m, cur, 0);
    EXPECT(other.vram_kept && other.settings.vram_gb == cur.vram_gb && other.vram_free_gb < spec->min);
    // A server that holds only part of it: the rest still counts as taken
    const Recommendation part = recommend_settings(machine(vendor, arch, 14.3), *m, cur, 4 * kGb);
    EXPECT(!part.vram_kept && part.settings.vram_gb < running.settings.vram_gb && part.settings.vram_gb >= spec->min);
}

void test_recommendation_graphics_memory() {
    check_running_server("hip", "AMD", "gfx1200");
    check_running_server("cuda", "NVIDIA", "sm120");
    // Apple: one memory, no sysfs reading to subtract; the proposal is the working set
    in::Hardware mac = machine("Apple", "apple-m1-max", 0);
    mac.os = "macos";
    if (const in::Module* m = in::find_module_named("metal")) {
        const Recommendation r = recommend_settings(mac, *m, current_with("balanced"), 10 * kGb);
        EXPECT(!r.vram_kept && r.settings.vram_gb > 0);
    }
    // No graphics memory (CPU backend): nothing to keep
    const in::Module* cpu = in::find_module_named("cpu");
    EXPECT(cpu != nullptr);
    if (cpu) EXPECT(!recommend_settings(in::Hardware{}, *cpu, current_with("balanced"), 0).vram_kept);
}

void test_recommendation_follows_use_and_priority() {
    const in::Module* m = in::find_module_named("hip");
    EXPECT(m != nullptr);
    if (!m) return;
    const in::Hardware h = machine("AMD", "gfx1200", 0.8);
    double previous = 0;
    for (const char* priority : {"work", "balanced", "tona"}) {
        in::Settings cur = current_with(priority);
        const Recommendation r = recommend_settings(h, *m, cur, 0);
        const double planned = in::room_plan(h, false, in::priority_from_id(priority), r.settings.vram_gb).tona;
        EXPECT(r.settings.ram_gb == planned && r.settings.ram_gb >= previous);
        previous = r.settings.ram_gb;
    }
    in::Settings work = current_with("work"), server = current_with("work");
    server.use = "server";
    EXPECT(recommend_settings(h, *m, work, 0).settings.ram_gb < recommend_settings(h, *m, server, 0).settings.ram_gb);
    // "I work on it" keeps a large share for the user's programs: not 58 of 64 GB
    EXPECT(recommend_settings(h, *m, work, 0).settings.ram_gb < 58);
}

std::string settings_page(const UiState& s) {
    UiState u = s;
    u.tab = Tab::Settings;
    return plain(render(u));
}

void test_status_line_only_after_a_save() {
    UiState s = test_state("status-decode.json", g_data);
    EXPECT(s.settings.saved == SettingsForm::Saved::Not);
    std::string t = settings_page(s);
    EXPECT(!has(t, "Saved") && !has(t, "Restarted"));
    s.settings.saved = SettingsForm::Saved::Saved;
    t = settings_page(s);
    EXPECT(has(t, "Saved. Applies at the next start."));
    s.settings.saved = SettingsForm::Saved::Waiting;
    EXPECT(has(settings_page(s), "Tona restarts when idle"));
    s.settings.saved = SettingsForm::Saved::Applied;
    t = settings_page(s);
    EXPECT(has(t, "Restarted.") && !has(t, "Applies at the next"));
    s.settings.dirty = true;
    EXPECT(has(settings_page(s), "not saved (key s)"));
}

Env checkout_on(const TempDir& dir, int port) {
    fs::create_directories(dir.path() / "work");
    Env env = Env::for_checkout(dir.path().string());
    env.port = port;
    return env;
}

CenterOptions local_opts() {
    CenterOptions o;
    o.url = "http://127.0.0.1:" + std::to_string(kOldPort);
    return o;
}

void test_center_saved_and_applied_states() {
    TempDir dir("settings-saved");
    Center c(checkout_on(dir, kOldPort), local_opts(), std::make_unique<FakeControl>());
    UiState& ui = CenterProbe::ui(c);
    EXPECT(ui.settings.saved == SettingsForm::Saved::Not);
    CenterProbe::apply(c, {ActionKind::SaveConfig, ""});
    EXPECT(ui.settings.saved == SettingsForm::Saved::Saved);
    CenterProbe::apply(c, {ActionKind::RestartServer, ""});
    CenterProbe::wait_idle_and_drain(c);
    EXPECT(ui.settings.saved == SettingsForm::Saved::Applied && !CenterProbe::quit(c));
    EXPECT(CenterProbe::argv(c).empty());  // the port did not change: the centre stays
}

// Key z with values that already are the recommendation: nothing to save, the page does not say "not saved"
void test_recommendation_twice_leaves_nothing_to_save() {
    TempDir dir("settings-z-twice");
    Center c(checkout_on(dir, kOldPort), local_opts(), std::make_unique<FakeControl>());
    UiState& ui = CenterProbe::ui(c);
    // A known card, so the test runs the same on a machine without one (CI)
    in::set_hardware_probe([](const std::string&) { return machine("AMD", "gfx1200", 0.8); });
    CenterProbe::apply(c, {ActionKind::ApplyRecommendation, ""});
    EXPECT(!ui.settings.dirty && ui.modal == Modal::Confirm && ui.ask == Ask::Recommendation);  // asks, changes nothing
    CenterProbe::apply(c, {ActionKind::ApplyRecommendation, "apply"});
    EXPECT(ui.settings.dirty && ui.message != tr("msg_no_recommendation"));
    CenterProbe::apply(c, {ActionKind::SaveConfig, ""});
    CenterProbe::apply(c, {ActionKind::ApplyRecommendation, ""});
    in::set_hardware_probe({});
    EXPECT(!ui.settings.dirty);
    EXPECT(ui.message == tr("msg_recommendation_same"));
}

// #1499: key z shows the five values and asks; Enter fills them in, the page is dirty, nothing is saved
void test_recommendation_is_shown_before_it_is_filled_in() {
    TempDir dir("settings-z-asks");
    Center c(checkout_on(dir, kOldPort), local_opts(), std::make_unique<FakeControl>());
    UiState& ui = CenterProbe::ui(c);
    ui.tab = Tab::Settings;
    in::set_hardware_probe([](const std::string&) { return machine("AMD", "gfx1200", 0.8); });
    const Action asked = handle_key(ui, {KeyCode::Char, 'z'});
    CenterProbe::apply(c, asked);
    EXPECT(ui.modal == Modal::Confirm && ui.ask == Ask::Recommendation && !ui.settings.dirty);
    const std::string dialog = plain(render(ui));
    EXPECT(has(dialog, "Reset settings to automatic?") &&
           has(dialog, "Replaces manual limits on this page with automatic values."));
    EXPECT(has(dialog, "Enter reset") && has(dialog, "Esc cancel"));
    const Action filled = handle_key(ui, {KeyCode::Enter, 0});
    CenterProbe::apply(c, filled);
    EXPECT(ui.modal == Modal::None && ui.settings.dirty);
    in::set_hardware_probe({});
}

// #1499: a key that leaves the page asks while the settings are not saved; Enter saves and then leaves
void test_leaving_unsaved_settings_asks_first() {
    TempDir dir("settings-leave");
    Center c(checkout_on(dir, kOldPort), local_opts(), std::make_unique<FakeControl>());
    UiState& ui = CenterProbe::ui(c);
    ui.tab = Tab::Settings;
    EXPECT(set_value(ui.config, "port", std::to_string(kNewPort)).empty());
    ui.settings.dirty = true;
    CenterProbe::apply(c, handle_key(ui, {KeyCode::Char, '1'}));
    EXPECT(ui.tab == Tab::Settings && ui.modal == Modal::Confirm && ui.ask == Ask::LeaveSettings);
    EXPECT(has(plain(render(ui)), "Unsaved settings") && has(plain(render(ui)), "Save your changes before leaving?"));
    CenterProbe::apply(c, handle_key(ui, {KeyCode::Esc, 0}));  // stay
    EXPECT(ui.tab == Tab::Settings && ui.modal == Modal::None && ui.settings.dirty);
    CenterProbe::apply(c, handle_key(ui, {KeyCode::Char, '1'}));
    CenterProbe::apply(c, handle_key(ui, {KeyCode::Enter, 0}));  // save and leave
    EXPECT(ui.tab == Tab::Start && !ui.settings.dirty && ui.settings.saved == SettingsForm::Saved::Saved);
    EXPECT(get_value(load_config(CenterProbe::env(c)), "port") == std::to_string(kNewPort));
}

void test_center_follows_a_saved_port_after_the_restart() {
    TempDir dir("settings-port");
    Center c(checkout_on(dir, kOldPort), local_opts(), std::make_unique<FakeControl>());
    UiState& ui = CenterProbe::ui(c);
    ui.tab = Tab::Settings;
    EXPECT(set_value(ui.config, "port", std::to_string(kNewPort)).empty());
    ui.settings.dirty = true;
    // Edited but not saved: the restart does not apply it, the centre keeps the port it watches
    CenterProbe::apply(c, {ActionKind::RestartServer, ""});
    CenterProbe::wait_idle_and_drain(c);
    EXPECT(!CenterProbe::quit(c) && CenterProbe::env(c).port == kOldPort);
    CenterProbe::apply(c, {ActionKind::SaveConfig, ""});
    CenterProbe::apply(c, {ActionKind::RestartServer, ""});
    CenterProbe::wait_idle_and_drain(c);
    EXPECT(CenterProbe::quit(c) && CenterProbe::env(c).port == kNewPort);
    const std::vector<std::string>& argv = CenterProbe::argv(c);
    EXPECT(argv.size() == 5 && argv[1] == "--url" && argv[2] == "http://127.0.0.1:" + std::to_string(kNewPort) &&
           argv[3] == "--tab" && argv[4] == "settings");
}

// The port changed on the command line and `tona restart` moved the server: the open centre finds it there
void test_center_follows_a_server_moved_from_the_command_line() {
    TempDir dir("settings-cli-moved");
    const Env env = checkout_on(dir, kOldPort);
    Config cfg = load_config(env);
    EXPECT(set_value(cfg, "port", std::to_string(kNewPort)).empty() && save_config(env, cfg).empty());
    Center c(env, local_opts(), std::make_unique<FakeControl>());
    CenterProbe::ui(c).tab = Tab::Models;
    in::set_port_probe([](int q) { return q == kNewPort ? in::PortState::Ours : in::PortState::Free; });
    CenterProbe::set_server_down(c);
    CenterProbe::refresh_slow(c);
    in::set_port_probe({});
    const std::vector<std::string>& argv = CenterProbe::argv(c);
    EXPECT(CenterProbe::quit(c) && CenterProbe::env(c).port == kNewPort);
    EXPECT(argv.size() == 5 && argv[2] == "http://127.0.0.1:" + std::to_string(kNewPort) && argv[4] == "models");
}

// The same with no server on either port (it is down): the page then checks and offers the saved port, not a mix
void test_center_follows_a_saved_port_while_down() {
    TempDir dir("settings-cli-moved-down");
    const Env env = checkout_on(dir, kOldPort);
    Config cfg = load_config(env);
    EXPECT(set_value(cfg, "port", std::to_string(kNewPort)).empty() && save_config(env, cfg).empty());
    Center c(env, local_opts(), std::make_unique<FakeControl>());
    in::set_port_probe([](int) { return in::PortState::Free; });
    CenterProbe::set_server_down(c);
    CenterProbe::refresh_slow(c);
    in::set_port_probe({});
    EXPECT(CenterProbe::quit(c) && CenterProbe::env(c).port == kNewPort);
}

// The server of before the change answers on the old port; the saved port is free
struct OldServer {
    httplib::Server svr;
    std::thread th;
    int port = 0;
    OldServer() {
        svr.Get("/status", [](const httplib::Request&, httplib::Response& res) {
            res.set_content(read_text(g_data + "/status-decode.json"), "application/json");
        });
        port = svr.bind_to_any_port("127.0.0.1");
        th = std::thread([this] { svr.listen_after_bind(); });
        svr.wait_until_ready();
        in::set_port_probe([p = port](int q) { return q == p ? in::PortState::Ours : in::PortState::Free; });
    }
    ~OldServer() {
        in::set_port_probe({});
        svr.stop();
        if (th.joinable()) th.join();
    }
};

void test_port_change_while_the_server_runs() {
    OldServer old;
    TempDir dir("settings-cli-port");
    Env env = checkout_on(dir, old.port);
    FakeControl control;
    Services svc = system_services(env, control);
    std::ostringstream out, err;
    Io io;
    io.out = &out, io.err = &err;
    EXPECT(run_command({"config", "set", "port", std::to_string(old.port + 1)}, env, svc, io) == kExitOk);
    EXPECT(has(out.str(), "keeps port " + std::to_string(old.port) + " until tona restart") && control.restarts == 0);
    // The next command reads the saved port; the server answers on the old one
    Env next = checkout_on(dir, old.port + 1);
    EXPECT(following_running_server(next).port == old.port);
    Services svc2 = system_services(next, control);
    out.str("");
    EXPECT(run_command({"status"}, next, svc2, io) == kExitOk);
    EXPECT(has(out.str(), "running") && has(out.str(), ":" + std::to_string(old.port)) &&
           has(out.str(), "Saved port " + std::to_string(old.port + 1)));
    // tona api: the endpoints of the server that answers, and the saved port named
    out.str("");
    EXPECT(run_command({"api"}, next, svc2, io) == kExitOk);
    EXPECT(has(out.str(), "http://127.0.0.1:" + std::to_string(old.port) + "/v1") &&
           has(out.str(), "Saved port " + std::to_string(old.port + 1)));
    // doctor: the port line warns and names the restart (the pure checks, the machine is not probed)
    Facts f;
    f.port = old.port + 1, f.port_state = PortState::Free, f.running_port = old.port;
    bool found = false;
    for (const Check& c : run_checks(f))
        if (c.name == "port") found = !c.ok && c.fix == "tona restart" && has(c.detail, "still runs on");
    EXPECT(found);
}

void test_stale_port_note_is_dropped() {
    TempDir dir("settings-stale-port");
    Env env = checkout_on(dir, kNewPort);
    in::set_port_probe([](int) { return in::PortState::Free; });
    remember_running_port(env, kOldPort);
    EXPECT(following_running_server(env).port == kNewPort);
    EXPECT(!fs::exists(env.state_dir + "/running-port"));
    // After the restart a server answers on the saved port: the note is old, whatever answers on the old port
    in::set_port_probe([](int) { return in::PortState::Ours; });
    remember_running_port(env, kOldPort);
    EXPECT(following_running_server(env).port == kNewPort);
    EXPECT(!fs::exists(env.state_dir + "/running-port"));
    // The server of before is busy and does not answer, but it holds its port: the note stays, so `tona status` asks
    // the port that server runs on and does not say "not running"
    in::set_port_probe([](int port) { return port == kOldPort ? in::PortState::Silent : in::PortState::Free; });
    remember_running_port(env, kOldPort);
    EXPECT(following_running_server(env).port == kOldPort);
    EXPECT(fs::exists(env.state_dir + "/running-port"));
    in::set_port_probe({});
    // No server answers on the old port: the first command after the save says nothing about a running server
    FakeControl control;
    Services svc = system_services(env, control);
    std::ostringstream out, err;
    Io io;
    io.out = &out, io.err = &err;
    in::set_port_probe([](int) { return in::PortState::Free; });
    EXPECT(run_command({"config", "set", "port", "8690"}, env, svc, io) == kExitOk && !has(out.str(), "keeps port"));
    in::set_port_probe({});
}

}  // namespace

// #1633: a saved change that needs a restart waits for an idle server, then restarts it; never during a request
void test_saved_change_restarts_when_idle() {
    TempDir dir("settings-idle-restart");
    auto fake = std::make_unique<FakeControl>();
    FakeControl* control = fake.get();
    Center c(checkout_on(dir, kOldPort), local_opts(), std::move(fake));
    UiState& ui = CenterProbe::ui(c);
    ui.server.up = true, ui.server.ready = true;
    EXPECT(set_room(ui.config, Room::Tona).empty());
    ui.settings.dirty = true;
    CenterProbe::apply(c, {ActionKind::SaveConfig, ""});
    EXPECT(ui.settings.saved == SettingsForm::Saved::Waiting);
    EXPECT(tr("set_waiting").contains("restarts when idle"));
    Conversation active;
    active.state = "decode";
    ui.server.running = {active};
    CenterProbe::restart_when_idle(c);
    CenterProbe::wait_idle_and_drain(c);
    EXPECT(control->restarts == 0 && ui.settings.saved == SettingsForm::Saved::Waiting);  // a request runs
    ui.server.running.clear(), ui.server.queue = 2;
    CenterProbe::restart_when_idle(c);
    EXPECT(control->restarts == 0);  // one is queued
    ui.server.queue = 0;
    CenterProbe::restart_when_idle(c);
    CenterProbe::wait_idle_and_drain(c);
    EXPECT(control->restarts == 1 && ui.settings.saved == SettingsForm::Saved::Applied);
    CenterProbe::restart_when_idle(c);
    CenterProbe::wait_idle_and_drain(c);
    EXPECT(control->restarts == 1);  // nothing waits any more
}

void test_saved_change_without_need_does_not_restart() {
    TempDir dir("settings-no-restart");
    auto fake = std::make_unique<FakeControl>();
    FakeControl* control = fake.get();
    Center c(checkout_on(dir, kOldPort), local_opts(), std::move(fake));
    UiState& ui = CenterProbe::ui(c);
    ui.server.up = true, ui.server.ready = true;
    EXPECT(set_value(ui.config, "close", "keep").empty());  // the control center's own choice
    ui.settings.dirty = true;
    CenterProbe::apply(c, {ActionKind::SaveConfig, ""});
    EXPECT(ui.settings.saved == SettingsForm::Saved::Saved);
    CenterProbe::restart_when_idle(c);
    CenterProbe::wait_idle_and_drain(c);
    EXPECT(control->restarts == 0 && ui.settings.saved == SettingsForm::Saved::Saved);
    // A server that is down takes the change at its start
    ui.server.up = false, ui.server.ready = false;
    EXPECT(set_room(ui.config, Room::Work).empty());
    ui.settings.dirty = true;
    CenterProbe::apply(c, {ActionKind::SaveConfig, ""});
    CenterProbe::restart_when_idle(c);
    EXPECT(control->restarts == 0 && ui.settings.saved == SettingsForm::Saved::Saved);
}

int main(int argc, char** argv) {
    return run("client_settings_page", [argc, argv] {
        g_data = argc > 1 ? argv[1] : ".";
        test_recommendation_graphics_memory();
        test_recommendation_follows_use_and_priority();
        test_status_line_only_after_a_save();
        test_center_saved_and_applied_states();
        test_saved_change_restarts_when_idle();
        test_saved_change_without_need_does_not_restart();
        test_recommendation_twice_leaves_nothing_to_save();
        test_recommendation_is_shown_before_it_is_filled_in();
        test_leaving_unsaved_settings_asks_first();
        test_center_follows_a_saved_port_after_the_restart();
        test_center_follows_a_server_moved_from_the_command_line();
        test_center_follows_a_saved_port_while_down();
        test_port_change_while_the_server_runs();
        test_stale_port_note_is_dropped();
    });
}
