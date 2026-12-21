// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The control centre without a terminal: the start on a free port ends in a restart of the program on the new port.
// The server is a fake; nothing listens, so any port above 8670 will do (8662 is never used).
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>
#ifndef _WIN32
#include <unistd.h>
#endif

#include "client/settings.h"
#include "client/tests/center_rig.h"
#include "client/tests/client_viewkit.h"
#include "core/config.h"

namespace {

void test_free_port_restarts_the_program_on_the_new_port() {
    TempDir dir("center-restart");
    Center center(checkout_on(dir), local_opts(), std::make_unique<FakeControl>());
    CenterProbe::start_on(center, kNewPort);
    CenterProbe::wait_idle_and_drain(center);
    EXPECT(CenterProbe::quit(center));
    const std::vector<std::string>& argv = CenterProbe::argv(center);
    EXPECT(argv.size() == 3);
    if (argv.size() != 3) return;
    EXPECT(argv[0] == tona::install::self_exe());
    EXPECT(argv[1] == "--url");
    EXPECT(argv[2] == "http://127.0.0.1:" + std::to_string(kNewPort));
    EXPECT(CenterProbe::env(center).port == kNewPort);
}

std::string conf_port(const Env& env) { return tona::install::read_values(env.conf)["TONA_PORT"]; }

void test_failed_start_does_not_restart() {
    TempDir dir("center-no-restart");
    auto control = std::make_unique<FakeControl>();
    control->start_error = "port busy";
    Center center(checkout_on(dir), local_opts(), std::move(control));
    CenterProbe::start_on(center, kNewPort);
    CenterProbe::wait_idle_and_drain(center);
    EXPECT(!CenterProbe::quit(center));
    EXPECT(CenterProbe::argv(center).empty());
}

// #1506: the server reads the port from tona.conf, so the file holds the new port while it starts; when the start
// fails the old port is back in the file and in the center, and the center keeps watching the old address
void test_failed_start_on_another_port_changes_nothing() {
    TempDir dir("center-port-fails");
    Env env = checkout_on(dir);
    {
        Config c = load_config(env);
        set_value(c, "port", std::to_string(kOldPort));
        EXPECT(save_config(env, c).empty());
    }
    auto control = std::make_unique<FakeControl>();
    control->start_error = "the server did not start";
    std::string port_during_start;
    control->on_start = [&] { port_during_start = conf_port(env); };
    Center center(env, local_opts(), std::move(control));
    CenterProbe::start_on(center, kNewPort);
    CenterProbe::wait_idle_and_drain(center);
    EXPECT(port_during_start == std::to_string(kNewPort));
    EXPECT(conf_port(env) == std::to_string(kOldPort));
    EXPECT(CenterProbe::env(center).port == kOldPort && !CenterProbe::quit(center));
    EXPECT(get_value(CenterProbe::ui(center).config, "port") == std::to_string(kOldPort));
}

// ... and when the new port cannot be written, nothing starts and the config keeps the old port
void test_unwritable_port_does_not_start() {
    TempDir dir("center-port-unwritable");
    Env env = checkout_on(dir);
    // A non-empty folder where tona.conf belongs: no write can replace it, also for root in a container
    fs::remove(env.conf);
    fs::create_directories(fs::path(env.conf) / "keep");
    auto control = std::make_unique<FakeControl>();
    bool started = false;
    control->on_start = [&] { started = true; };
    Center center(env, local_opts(), std::move(control));
    const std::string before = get_value(CenterProbe::ui(center).config, "port");
    CenterProbe::start_on(center, kNewPort);
    CenterProbe::wait_idle_and_drain(center);
    EXPECT(!started && !CenterProbe::ui(center).message.empty());
    EXPECT(get_value(CenterProbe::ui(center).config, "port") == before);
}

// ... and after a good start the new port stays in the file and the center follows it
void test_good_start_on_another_port_keeps_it() {
    TempDir dir("center-port-ok");
    Env env = checkout_on(dir);
    Center center(env, local_opts(), std::make_unique<FakeControl>());
    CenterProbe::start_on(center, kNewPort);
    CenterProbe::wait_idle_and_drain(center);
    EXPECT(conf_port(env) == std::to_string(kNewPort) && CenterProbe::env(center).port == kNewPort);
}

// A synthetic policy for the first catalog entry that the offer data also knows (no card carries a policy yet); the
// address refuses at once, so the live text never arrives
const char* const kPolicyUrl = "https://127.0.0.1:1/policy";

std::string policy_model() {
    for (const tona::offer::ModelCard& m : tona::offer::model_cards())
        if (tona::install::find_entry(m.id)) return m.id;
    return "";
}

struct PolicyOn {
    explicit PolicyOn(const std::string& id) {
        tona::install::set_policy_source([id](const tona::install::CatalogEntry& e) {
            return e.id == id ? tona::install::UsePolicy{"Test policy", kPolicyUrl, "", "2026-01-01"}
                              : tona::install::UsePolicy{};
        });
    }
    ~PolicyOn() { tona::install::set_policy_source({}); }
};

// The centre reads acceptances from the record only; an accepted live text is recorded, then the download starts
void test_policy_accept_records_and_downloads() {
    const std::string id = policy_model();
    EXPECT(!id.empty());
    PolicyOn on(id);
    TempDir dir("center-policy");
    auto control = std::make_unique<FakeControl>();
    FakeControl* fake = control.get();
    Center center(checkout_on(dir), remote(), std::move(control));
    EXPECT(CenterProbe::accepted(center).empty());

    UiState& ui = CenterProbe::ui(center);
    ui.modal = Modal::Policy, ui.ask_arg = id;
    CenterProbe::fetch_policy(center, id);  // the page cannot be reached: the dialog says so
    EXPECT(ui.policy.state == PolicyView::State::Failed);

    CenterProbe::accept_policy(center, id);  // no live text was read: nothing is recorded, nothing downloads
    EXPECT(fake->downloads.empty());
    ui.policy = {PolicyView::State::Ready, "the text", tona::install::policy_hash("the text"), false};
    CenterProbe::accept_policy(center, id);
    EXPECT(fake->downloads.size() == 1 && fake->downloads[0] == id);
    EXPECT(CenterProbe::accepted(center) == std::vector<std::string>{id});
}

// Without an accepted policy neither a start nor a switch to the model goes ahead, and neither asks the network
void test_policy_stops_start_and_switch() {
    const std::string id = policy_model();
    PolicyOn on(id);
    TempDir dir("control-policy");
    const Env env = checkout_on(dir);
    tona::install::Settings settings = load_settings(env);
    settings.model = id;
    EXPECT(save_settings(env, settings).empty());
    const tona::install::CatalogEntry* entry = tona::install::find_entry(id);  // the gate wants the files there
    const std::filesystem::path mdir = tona::install::model_dir(env.models_dir, *entry);
    std::filesystem::create_directories(mdir);
    for (const tona::install::ModelFile& f : entry->files) std::ofstream(mdir / f.name()) << "x";
    const std::string started = system_control(env)->start();
    EXPECT(has(started, "tona accept " + id));
    EXPECT(has(prepare_switch(env, {info(id, "model.gguf", true)}, id), "tona accept " + id));
}

// Constructor tab / effort / API-key loading (from env var and from tona.conf) and tick/refresh helpers
void test_constructor_options_and_refresh() {
    TempDir dir("center-opts");
    const fs::path key_path = dir.path() / "my-key";
    std::ofstream(key_path) << "secret-token-value\r\n";
    Env env = checkout_on(dir);
    std::ofstream(env.conf) << "TONA_API_KEY=1\nTONA_EFFORT=high\nTONA_API_KEY_FILE=" << key_path.string() << "\n";

    CenterOptions o = local_opts();
    o.tab = "models";
    Center c_models(env, o, std::make_unique<FakeControl>());
    EXPECT(CenterProbe::ui(c_models).tab == Tab::Models);
    EXPECT(CenterProbe::ui(c_models).local);
    EXPECT(CenterProbe::ui(c_models).agents.effort == 2);
    EXPECT(CenterProbe::ui(c_models).api_key == "secret-token-value");

    set_env("TONA_API_KEY_FILE", key_path.string().c_str());
    CenterOptions o2 = remote();
    o2.tab = "agents";
    Center c_agents(env, o2, std::make_unique<FakeControl>());
    unset_env("TONA_API_KEY_FILE");
    EXPECT(CenterProbe::ui(c_agents).tab == Tab::Agents && CenterProbe::ui(c_agents).api_key == "secret-token-value");

    CenterOptions o3 = remote();
    o3.tab = "settings";
    Center c_set(env, o3, std::make_unique<FakeControl>());
    EXPECT(CenterProbe::ui(c_set).tab == Tab::Settings && !CenterProbe::ui(c_set).local);
    EXPECT(CenterProbe::ui(c_set).api_key.empty());

    // tick(), refresh_update(), and refresh_loaded() clear switching state once target model is ready
    UiState& ui = CenterProbe::ui(c_set);
    CenterProbe::tick(c_set);
    CenterProbe::refresh_update(c_set);
    ui.catalog = {info("m-a", "a.gguf", true), info("m-b", "b.gguf", true)};
    ui.switching_from = "m-a", ui.switching_to = "m-b";
    ui.server.up = true, ui.server.ready = true, ui.server.model_file = "b.gguf";
    CenterProbe::refresh_loaded(c_set);
    EXPECT(ui.loaded_id == "m-b" && ui.switching_to.empty() && ui.switching_from.empty());
}

// Server and model background actions: Start, Restart, Stop, Download, DownloadRecommended, Remove, Switch, busy guard
void test_server_and_model_actions() {
    TempDir dir("center-actions");
    auto control = std::make_unique<FakeControl>();
    FakeControl* fake = control.get();
    Center c(checkout_on(dir), local_opts(), std::move(control));

    CenterProbe::apply(c, {ActionKind::None, ""});
    CenterProbe::apply(c, {ActionKind::StartServer, ""});
    CenterProbe::wait_idle_and_drain(c);
    CenterProbe::apply(c, {ActionKind::RestartServer, ""});
    CenterProbe::wait_idle_and_drain(c);
    CenterProbe::apply(c, {ActionKind::StopServer, ""});
    CenterProbe::wait_idle_and_drain(c);
    EXPECT(fake->starts == 1 && fake->restarts == 1 && fake->stops == 1);

    // Download, DownloadRecommended, Remove (with error surfaced in ui.message)
    const std::string id = policy_model();
    UiState& ui = CenterProbe::ui(c);
    ModelCard card;
    card.id = id, card.name = "Test";
    ui.offer.cards.push_back(card);
    CenterProbe::apply(c, {ActionKind::DownloadRecommended, ""});
    CenterProbe::wait_idle_and_drain(c);
    fake->remove_error = "cannot delete";
    CenterProbe::apply(c, {ActionKind::Remove, id});
    CenterProbe::wait_idle_and_drain(c);
    EXPECT(fake->downloads.size() == 1 && fake->removes.size() == 1 && has(ui.message, "cannot delete"));

    // Busy guard blocks concurrent background job and SwitchModel
    CenterProbe::set_busy(c, true);
    CenterProbe::background(c, "extra", [] { return std::string(); });
    EXPECT(!ui.message.empty());
    ui.message.clear();
    CenterProbe::apply(c, {ActionKind::SwitchModel, "other-id"});
    EXPECT(!ui.message.empty());
    CenterProbe::set_busy(c, false);

    // SwitchModel: already-loaded guard, normal switch (fails cleanly on missing catalog entry), and cancel switch
    ui.loaded_id = "cur-id";
    CenterProbe::apply(c, {ActionKind::SwitchModel, "cur-id"});
    EXPECT(!ui.message.empty());
    CenterProbe::apply(c, {ActionKind::SwitchModel, "missing-id"});
    CenterProbe::wait_idle_and_drain(c);
    EXPECT(ui.switching_to.empty() && !ui.message.empty());
    ui.switching_from = "cur-id", ui.switching_to = "other-id";
    CenterProbe::apply(c, {ActionKind::SwitchModel, "cur-id"});
    CenterProbe::wait_idle_and_drain(c);
}

// Page actions: ToggleLog, UpdateKey, SaveConfig, ApplyRecommendation, ProjectChanged, LaunchAgent, RunInstaller, Quit
void test_page_and_quit_actions() {
    TempDir dir("center-page");
    Center c(checkout_on(dir), local_opts(), std::make_unique<FakeControl>());
    UiState& ui = CenterProbe::ui(c);

    CenterProbe::apply(c, {ActionKind::ToggleLog, ""});
    EXPECT(CenterProbe::show_log(c));
    CenterProbe::apply(c, {ActionKind::UpdateKey, "r"});
    ui.settings.dirty = true;
    CenterProbe::apply(c, {ActionKind::SaveConfig, ""});
    EXPECT(!ui.settings.dirty);
    CenterProbe::apply(c, {ActionKind::ApplyRecommendation, ""});
    EXPECT(!ui.message.empty() || ui.ask == Ask::Recommendation);  // a message, or the question with the values

    // LaunchAgent: rejects nonexistent project dir, then succeeds on existing dir with lean tools + effort
    ui.agents.project = (dir.path() / "missing-proj").string();
    CenterProbe::apply(c, {ActionKind::LaunchAgent, ""});
    EXPECT(!CenterProbe::quit(c) && !ui.message.empty());
    ui.agents.project = dir.path().string();
    ui.agents.all_tools = false, ui.agents.effort = 0;
    CenterProbe::apply(c, {ActionKind::ProjectChanged, ""});
    CenterProbe::apply(c, {ActionKind::LaunchAgent, ""});
    EXPECT(CenterProbe::quit(c) && CenterProbe::exec(c).chdir == dir.path().string() &&
           CenterProbe::exec(c).argv.size() == 2);

    // RunInstaller and Quit/QuitAndStop with remember="1"
    Center c2(checkout_on(dir), local_opts(), std::make_unique<FakeControl>());
    CenterProbe::apply(c2, {ActionKind::RunInstaller, ""});
    EXPECT(CenterProbe::quit(c2) && CenterProbe::argv(c2).size() == 2 && CenterProbe::argv(c2)[1] == "setup");
    Center c3(checkout_on(dir), local_opts(), std::make_unique<FakeControl>());
    CenterProbe::apply(c3, {ActionKind::QuitAndStop, "1"});
    EXPECT(CenterProbe::quit(c3) && CenterProbe::stop_on_exit(c3));
    Center c4(checkout_on(dir), local_opts(), std::make_unique<FakeControl>());
    CenterProbe::apply(c4, {ActionKind::Quit, "1"});
    EXPECT(CenterProbe::quit(c4) && !CenterProbe::stop_on_exit(c4));
}

// Checkout SystemControl::download must enforce publisher use-policy before invoking tools/get_model.py.
void test_checkout_download_enforces_policy() {
    const std::string id = "nemotron-3-diarization";
    const tona::install::CatalogEntry* entry = tona::install::find_entry(id);
    EXPECT(entry != nullptr);
    if (!entry) return;
    PolicyOn on(id);
    TempDir dir("checkout-download-policy");
    const Env env = checkout_on(dir);
    fs::create_directories(dir.path() / "tools");
    const fs::path marker = dir.path() / "work/get_model_called";
    std::ofstream(dir.path() / "tools/get_model.py")
        << "import pathlib, sys\npathlib.Path(" << nlohmann::json(marker.string()).dump()
        << ").write_text(' '.join(sys.argv[1:]))\n";

    auto ctrl = system_control(env);
    const std::string refused = ctrl->download(id, "", [](const std::string&) {});
    EXPECT(!refused.empty() && has(refused, "use policy"));
    EXPECT(!fs::exists(marker));

    // Also blocks when the drafter carries an unaccepted policy, before fetching the primary entry
    const std::string refused_drafter = ctrl->download("dflash-q8_0", id, [](const std::string&) {});
    EXPECT(!refused_drafter.empty() && has(refused_drafter, "use policy"));
    EXPECT(!fs::exists(marker));

    // Once accepted on disk, offline acceptance holds and checkout download invokes tools/get_model.py
    const tona::install::UsePolicy pol = tona::install::use_policy_of(*entry);
    const tona::install::PolicyText text{true, "accepted terms", tona::install::policy_hash("accepted terms")};
    EXPECT(tona::install::record_acceptance(*entry, pol, text, env.models_dir, "2026-01-01T00:00:00Z").empty());
    const std::string after = ctrl->download(id, "", [](const std::string&) {});
    EXPECT(after.empty());
    EXPECT(fs::exists(marker));
}

#ifndef _WIN32
// Checkout SystemControl::start must pick up a newly saved TONA_PORT from work/tona.conf instead of a stale env_.port.
void test_system_control_start_refreshes_saved_port() {
    TempDir dir("control-start-port");
    const fs::path bin = dir.path() / "bin";
    const fs::path args_out = dir.path() / "work/just-args.txt";
    fs::create_directories(bin);
    const fs::path fake_just = bin / "just";
    std::ofstream(fake_just) << "#!/bin/sh\nprintf '%s\\n' \"$@\" > " << tona::install::quote(args_out.string())
                             << "\n";
    fs::permissions(fake_just, fs::perms::owner_all);

    const Env env = checkout_on(dir);  // env.port == kOldPort (8680)
    auto ctrl = system_control(env);

    tona::install::Settings s = load_settings(env);
    s.port = kNewPort;
    EXPECT(save_settings(env, s).empty());

    const char* old_path = std::getenv("PATH");
    const std::string saved_path = old_path ? old_path : "";
    const char* old_start = std::getenv("TONA_START_CMD");
    const std::string saved_start = old_start ? old_start : "";
    set_env("PATH", (bin.string() + ":" + saved_path).c_str());
    unset_env("TONA_START_CMD");
    const std::string err = ctrl->start();
    set_env("PATH", saved_path.c_str());
    if (old_start) set_env("TONA_START_CMD", saved_start.c_str());

    EXPECT(err.empty());
    const std::string recorded = tona::install::read_file(args_out.string());
    EXPECT(has(recorded, "port=" + std::to_string(kNewPort)) && !has(recorded, "port=" + std::to_string(kOldPort)));
}
#endif

// Starting on a free port while slow_ runs must stay synchronized, and stop_threads() joins slow_ and workers_ promptly
void test_center_stop_threads_and_port_sync() {
    TempDir dir("center-threads");
    Center center(checkout_on(dir), local_opts(), std::make_unique<FakeControl>());
    CenterProbe::set_server_down(center, 1);
    CenterProbe::start_slow(center);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    CenterProbe::start_on(center, kNewPort);
    CenterProbe::wait_idle_and_drain(center);
    EXPECT(CenterProbe::env(center).port == kNewPort);

    const auto t0 = std::chrono::steady_clock::now();
    CenterProbe::stop_threads(center);
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT(!CenterProbe::slow_joinable(center));
    EXPECT(CenterProbe::worker_count(center) == 0);
    EXPECT(elapsed_ms < 2000);  // condition variable wakes slow_ immediately instead of waiting kSlowEvery (5s)
}

// Remote URL monitoring must keep local env.port/api_key untouched and never start, stop, restart, or switch locally
void test_remote_url_blocks_local_server_control() {
    TempDir dir("center-remote-guard");
    const fs::path key_path = dir.path() / "local-key";
    std::ofstream(key_path) << "local-secret\n";
    Env env = checkout_on(dir);  // env.port == kOldPort (8680)
    std::ofstream(env.conf) << "TONA_API_KEY=1\nTONA_API_KEY_FILE=" << key_path.string() << "\n";

    auto control = std::make_unique<FakeControl>();
    FakeControl* fake = control.get();
    Center c(env, remote("http://192.168.1.50:8662"), std::move(control));
    UiState& ui = CenterProbe::ui(c);
    EXPECT(!ui.local && CenterProbe::env(c).port == kOldPort && ui.api_key.empty());

    ui.server.up = true;
    for (char key : {'x', 'r'}) {
        const Action a = handle_key(ui, {KeyCode::Char, key});
        EXPECT(a.kind == ActionKind::None && ui.modal == Modal::None && !ui.message.empty());
        CenterProbe::apply(c, a);
    }
    for (ActionKind kind : {ActionKind::StartServer, ActionKind::StartOnFreePort, ActionKind::RestartServer,
                            ActionKind::StopServer, ActionKind::SwitchModel}) {
        ui.message.clear();
        CenterProbe::apply(c, {kind, "coder-iq1_m"});
        EXPECT(!ui.message.empty());
    }
    CenterProbe::start_on(c, kNewPort);
    CenterProbe::switch_to(c, "coder-iq1_m");
    EXPECT(CenterProbe::env(c).port == kOldPort);

    // Quit via 'q' (even with close="stop") and direct QuitAndStop never set stop_on_exit_ or touch control_
    ui.config.extras["TONA_CLOSE"] = "stop";
    const Action q = handle_key(ui, {KeyCode::Char, 'q'});
    EXPECT(q.kind == ActionKind::Quit && ui.modal == Modal::None);
    CenterProbe::apply(c, {ActionKind::QuitAndStop, "1"});
    EXPECT(CenterProbe::quit(c) && !CenterProbe::stop_on_exit(c));
    EXPECT(fake->starts == 0 && fake->restarts == 0 && fake->stops == 0);
}

#ifndef _WIN32
void test_read_keys_eof_and_input() {
    TempDir dir("center-read-keys");
    Center c(checkout_on(dir), local_opts(), std::make_unique<FakeControl>());
    CenterProbe::ui(c).width = 80, CenterProbe::ui(c).height = 24;
    int fds[2] = {-1, -1};
    EXPECT(::pipe(fds) == 0 && ::write(fds[1], "l", 1) == 1);
    CenterProbe::read_keys_from(c, fds[0]);
    EXPECT(CenterProbe::show_log(c) && !CenterProbe::quit(c));
    EXPECT(::close(fds[1]) == 0);
    CenterProbe::read_keys_from(c, fds[0]);
    EXPECT(CenterProbe::quit(c));
    EXPECT(::close(fds[0]) == 0);
}
#endif

}  // namespace

#ifndef _WIN32
// The Agents page looks at PATH: an agent that is not there is dimmed, Enter on it says so and stays on the page
void test_agents_page_shows_what_is_installed() {
    TempDir dir("center-agents-path");
    const fs::path bin = dir.path() / "bin";
    fs::create_directories(bin);
    for (const char* name : {"claude", "pi"}) {
        std::ofstream(bin / name) << "#!/bin/sh\n";
        fs::permissions(bin / name, fs::perms::owner_all);
    }
    const std::string old_path = std::getenv("PATH");
    ::setenv("PATH", bin.c_str(), 1);
    Center c(checkout_on(dir), local_opts(), std::make_unique<FakeControl>());
    ::setenv("PATH", old_path.c_str(), 1);
    UiState ui = CenterProbe::ui(c);
    EXPECT(ui.agents.installed == (std::array<bool, 4>{true, false, false, true}));

    ui.tab = Tab::Agents, ui.width = 120, ui.height = 40;
    EXPECT(!has(plain(render(ui)), "is not installed"));
    EXPECT(handle_key(ui, {KeyCode::Enter, 0}).kind == ActionKind::LaunchAgent);

    ui.agents.agent = 1;  // Junie
    ui.message.clear();
    const std::string page = plain(render(ui));
    EXPECT(has(page, "Junie is not installed."));
    EXPECT(handle_key(ui, {KeyCode::Enter, 0}).kind == ActionKind::None);
    EXPECT(has(ui.message, "Install it first: https://") && ui.tab == Tab::Agents);
    const std::string screen = plain(render(ui));
    const std::string footer = screen.substr(screen.rfind('\n', screen.size() - 2));
    EXPECT(!has(footer, "Enter") && !has(footer, "take suggestion"));
}
#endif

int main() {
    return run("client_center", [] {
        test_free_port_restarts_the_program_on_the_new_port();
        test_failed_start_does_not_restart();
        test_failed_start_on_another_port_changes_nothing();
        test_good_start_on_another_port_keeps_it();
        test_unwritable_port_does_not_start();
        test_policy_accept_records_and_downloads();
        test_policy_stops_start_and_switch();
        test_constructor_options_and_refresh();
        test_server_and_model_actions();
        test_page_and_quit_actions();
        test_checkout_download_enforces_policy();
#ifndef _WIN32
        test_agents_page_shows_what_is_installed();
        test_system_control_start_refreshes_saved_port();
        test_read_keys_eof_and_input();
#endif
        test_center_stop_threads_and_port_sync();
        test_remote_url_blocks_local_server_control();
    });
}
