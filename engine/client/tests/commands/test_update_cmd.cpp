// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona update`: check, show, ask, install, restart, and the way back, against a fake release server and a fake status
// endpoint (the same kit as the updater tests); plus the pieces of `tona start --foreground` that need no process.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "client/commands/manage_cmd.h"
#include "client/commands/update_cmd.h"
#include "client/foreground.h"
#include "client/tests/client_testkit.h"
#include "core/catalog.h"
#include "core/release/release_steps.h"
#include "update/activate.h"
#include "update/fsutil.h"
#include "update/state.h"
#include "update/tests/update_testkit.h"
#include "update/tests/update_teststatus.h"

namespace fs = std::filesystem;
using namespace tona::test;
namespace {

struct Rig {
    TempDir dir;
    TestServer server;
    FakeStatus status;
    up::UpdateEnv env;
    std::atomic<int> restarts{0};
    std::atomic<bool> next_start_fails{false};
    std::ostringstream out, err;

    explicit Rig(const std::string& name) : dir(name), env(make_env(server, dir.path())) {}

    up::SwitchConfig switch_config() {
        up::SwitchConfig sw;
        sw.status_url = status.url();
        sw.poll_ms = 20;
        sw.ready_seconds = 1;
        sw.idle_seconds = 2;
        sw.restart = [this](std::string&) {
            restarts++;
            // A server that never gets ready, once: the new version that does not start
            status.set(next_start_fails.exchange(false) ? FakeStatus::Mode::Loading : FakeStatus::Mode::Idle);
            return true;
        };
        return sw;
    }
    std::unique_ptr<up::Updater> updater(bool release = true) {
        return std::make_unique<up::Updater>(env, switch_config(), release);
    }
    // The command as `tona update` runs it; `answer` is the user's reply, nullopt: no terminal
    int run(up::Updater& u, const std::vector<std::string>& args, std::optional<bool> answer) {
        out.str(""), err.str("");
        tona::client::Io io;
        io.out = &out, io.err = &err;
        if (answer) io.ask = [&, a = *answer](const std::string& q) { return asked = q, a; };
        return tona::client::run_update(u, args, io, std::chrono::milliseconds(10));
    }
    std::string asked;
    std::string current() const { return up::linked_version(env.layout, "current"); }
};

int count_occurrences(const std::string& text, const std::string& needle) {
    int n = 0;
    for (size_t at = 0; (at = text.find(needle, at)) != std::string::npos; at += needle.size()) n++;
    return n;
}

// #1498: a build without a published release answers 404: a plain sentence, the address on a line of its own
void test_missing_release_is_plain() {
    Rig rig("cmd-update-404");
    const auto u = rig.updater();  // nothing is served: the signature is a 404
    EXPECT(rig.run(*u, {}, true) == tona::client::kExitFailed);
    const std::string err = rig.err.str();
    const std::string first = err.substr(0, err.find('\n') + 1);
    EXPECT(first == "tona: No update information found.\n" && !has(first, "update check:") && !has(first, "HTTP"));
    EXPECT(has(err, "  signature download failed (") && has(err, "HTTP 404") && rig.asked.empty());
}

void test_a_checkout_has_no_update() {
    Rig rig("cmd-update-source");
    rig.server.serve_latest(make_release("0.3.0", 3));
    const auto u = rig.updater(false);
    EXPECT(rig.run(*u, {}, true) == tona::client::kExitFailed && has(rig.err.str(), "git pull"));
    EXPECT(rig.run(*u, {"--bogus"}, true) == tona::client::kExitUsage);
    EXPECT(rig.server.hits("/releases/latest/download/manifest.json") == 0);
}

void test_up_to_date_changes_nothing() {
    Rig rig("cmd-update-current");
    rig.server.serve_latest(make_release("0.3.0", 3));
    tona::update::ensure_private_root(rig.env.layout);
    EXPECT(tona::update::save_state(rig.env.layout, {.seq = 3, .checks_enabled = false}).empty());
    const auto u = rig.updater();
    EXPECT(rig.run(*u, {}, true) == 0 && has(rig.out.str(), "Up to date"));
    EXPECT(rig.asked.empty() && rig.restarts == 0);
}

void test_shows_asks_installs_and_restarts() {
    Rig rig("cmd-update-install");
    rig.server.serve_latest(make_release("0.3.0", 3));
    const auto u = rig.updater();
    // Without a terminal and without --yes: it shows what it found and stops with the exit code for a question
    EXPECT(rig.run(*u, {}, std::nullopt) == tona::client::kExitNeedsConfirm);
    EXPECT(has(rig.out.str(), "Version 0.3.0 is available") && has(rig.out.str(), "MB") &&
           has(rig.out.str(), "Test release 0.3.0"));
    EXPECT(has(rig.err.str(), "--yes") && rig.current().empty() && rig.restarts == 0);
    // The user says no
    EXPECT(rig.run(*u, {}, false) == 0 && has(rig.asked, "Install it and restart the server?"));
    EXPECT(rig.current().empty() && rig.restarts == 0);
    // The user says yes
    EXPECT(rig.run(*u, {}, true) == 0);
    EXPECT(rig.current() == "0.3.0" && rig.restarts == 1);
    EXPECT(count_occurrences(rig.out.str(), "running the new version") == 1 && rig.err.str().empty());
    EXPECT(tona::update::load_state(rig.env.layout).state.seq == 3);
}

void test_yes_needs_no_terminal() {
    Rig rig("cmd-update-yes");
    rig.server.serve_latest(make_release("0.3.0", 3));
    const auto u = rig.updater();
    EXPECT(rig.run(*u, {"--yes"}, std::nullopt) == 0 && rig.current() == "0.3.0" && rig.restarts == 1);
    EXPECT(count_occurrences(rig.out.str(), "running the new version") == 1);
}

// The new version does not start: back to the old one, reported as a failure, and the release is not offered again
void test_failing_release_rolls_back_and_is_not_offered_again() {
    Rig rig("cmd-update-rollback");
    rig.server.serve_latest(make_release("0.3.0", 3));
    {
        const auto first = rig.updater();
        EXPECT(rig.run(*first, {"--yes"}, std::nullopt) == 0 && rig.current() == "0.3.0");
    }
    rig.server.serve_latest(make_release("0.4.0", 4));
    rig.next_start_fails = true;
    const auto u = rig.updater();
    EXPECT(rig.run(*u, {"--yes"}, std::nullopt) == tona::client::kExitFailed);
    EXPECT(count_occurrences(rig.err.str(), "the previous one runs again") == 1 &&
           count_occurrences(rig.out.str(), "the previous one runs again") == 0 && rig.current() == "0.3.0");
    // The sequence of the failed release is kept: 0.4.0 is not offered again
    EXPECT(tona::update::load_state(rig.env.layout).state.seq == 4);
    EXPECT(rig.run(*u, {}, true) == 0 && rig.asked.empty());
    EXPECT(has(rig.out.str(), "Running 0.3.0; 0.4.0 was rolled back") && has(rig.out.str(), "--again"));
    EXPECT(!has(rig.out.str(), "Up to date"));
}

// #1504: after a rollback the state keeps the newer seq; the answer is the truth, --again takes the release on purpose
void test_rolled_back_release_is_named_and_can_be_taken_again() {
    Rig rig("cmd-update-again");
    for (const char* v : {"0.3.0", "0.4.0"}) {
        rig.server.serve_latest(make_release(v, v[2] == '3' ? 3 : 4));
        const auto u = rig.updater();
        EXPECT(rig.run(*u, {"--yes"}, std::nullopt) == 0);
    }
    const auto u = rig.updater();
    EXPECT(rig.run(*u, {"--rollback"}, true) == 0 && rig.current() == "0.3.0");
    // Not offered by itself, not called "Up to date"
    EXPECT(rig.run(*u, {"--yes"}, std::nullopt) == 0 && rig.current() == "0.3.0");
    EXPECT(has(rig.out.str(), "Running 0.3.0; 0.4.0 was rolled back") && !has(rig.out.str(), "Up to date"));
    // A second --rollback does not go forward
    EXPECT(rig.run(*u, {"--rollback"}, true) == tona::client::kExitFailed && rig.current() == "0.3.0");
    EXPECT(has(rig.err.str(), "nothing to roll back to") && has(rig.err.str(), "--again"));
    // On purpose
    EXPECT(rig.run(*u, {"--again"}, false) == 0 && has(rig.asked, "0.4.0") && rig.current() == "0.3.0");
    EXPECT(rig.run(*u, {"--again", "--yes"}, std::nullopt) == 0 && rig.current() == "0.4.0");
    EXPECT(tona::update::load_state(rig.env.layout).state.seq == 4);
    // Nothing is rolled back any more
    EXPECT(rig.run(*u, {}, true) == 0 && has(rig.out.str(), "Up to date"));
    EXPECT(rig.run(*u, {"--again"}, true) == 0 && has(rig.out.str(), "No rolled-back release"));
}

void test_rollback_on_purpose() {
    Rig rig("cmd-update-back");
    for (const char* v : {"0.3.0", "0.4.0"}) {
        rig.server.serve_latest(make_release(v, v[2] == '3' ? 3 : 4));
        const auto u = rig.updater();
        EXPECT(rig.run(*u, {"--yes"}, std::nullopt) == 0);
    }
    EXPECT(rig.current() == "0.4.0");
    const auto u = rig.updater();
    EXPECT(rig.run(*u, {"--rollback"}, false) == 0 && has(rig.asked, "previous version") && rig.current() == "0.4.0");
    EXPECT(rig.run(*u, {"--rollback"}, true) == 0 && rig.current() == "0.3.0");
    EXPECT(count_occurrences(rig.out.str(), "running the previous version") == 1 && rig.err.str().empty());
}

void test_unit_name_from_the_cgroup() {
    using tona::client::own_unit_name;
    EXPECT(own_unit_name("0::/user.slice/user-1000.slice/user@1000.service/app.slice/tona-server.service\n") ==
           "tona-server.service");
    EXPECT(own_unit_name("0::/user.slice/user-1000.slice/session-3.scope\n").empty());  // a terminal, not the unit
    EXPECT(own_unit_name("").empty());
}

// Without a model file nothing starts; a checkout is not a release installation
void test_foreground_plan_refusals() {
    TempDir dir("cmd-foreground");
    set_env("HOME", dir.path().string().c_str());
    const tona::client::Env release = tona::client::Env::for_release((dir.path() / "root").string());
    const tona::client::ForegroundPlan p = tona::client::plan_foreground(release);
    EXPECT(has(p.error, "no model configured") && has(p.error, "tona setup"));
    fs::create_directories(fs::path(release.conf).parent_path());
    tona::install::Settings s;
    s.model = "coder-iq1_m";
    std::ofstream(release.conf) << tona::install::render_release_conf(s);
    const tona::client::ForegroundPlan p_missing = tona::client::plan_foreground(release);
    EXPECT(has(p_missing.error, "model file missing") && has(p_missing.error, "tona setup"));
    const tona::client::ForegroundPlan checkout =
        tona::client::plan_foreground(tona::client::Env::for_checkout(dir.path().string()));
    EXPECT(has(checkout.error, "just start"));
}

// plan_foreground reads TONA_NETWORK and TONA_IDLE_UNLOAD_S from tona.conf and passes --host and --idle-unload
void test_foreground_plan_network_and_idle() {
    TempDir dir("cmd-foreground-net");
    set_env("HOME", dir.path().string().c_str());
    const tona::client::Env release = tona::client::Env::for_release((dir.path() / "root").string());
    const tona::install::CatalogEntry* entry = tona::install::find_entry("coder-iq1_m");
    EXPECT(entry != nullptr);
    const fs::path model = tona::install::model_dir(release.target().models_dir, *entry) / entry->files[0].name();
    fs::create_directories(model.parent_path());
    std::ofstream(model) << "stub";
    fs::create_directories(fs::path(release.conf).parent_path());
    tona::install::Settings s;
    s.model = "coder-iq1_m", s.network = true, s.api_key = false, s.idle_unload = true, s.port = 8777;
    std::ofstream(release.conf) << tona::install::render_release_conf(s);
    const tona::client::ForegroundPlan p = tona::client::plan_foreground(release);
    EXPECT(p.error.empty());
    const auto has_arg = [&](const std::string& a) {
        return std::find(p.launch.argv.begin(), p.launch.argv.end(), a) != p.launch.argv.end();
    };
    EXPECT(has_arg("--host") && has_arg("0.0.0.0") && has_arg("--api-key-file") && has_arg("--idle-unload") &&
           has_arg("300"));
}

void test_version_line_reads_state_platform() {
    TempDir dir("cmd-version-plat");
    const fs::path root = dir.path() / "root";
    fs::create_directories(root);
    EXPECT(
        up::save_state(up::Layout{root}, {.seq = 1, .checks_enabled = false, .platform = "linux-x86_64-cuda"}).empty());
    set_env("TONA_INSTALL_DIR", root.string().c_str());
    const std::string line = tona::client::version_line("/opt/tona/versions/1.0.0/bin/tona");
    EXPECT(has(line, "tona 1.0.0 linux-x86_64-cuda "));
    // Compile-time fallback applies outside /versions/<ver>/ (Homebrew, WinGet, standalone); /versions/ wins when
    // present
    EXPECT(tona::client::version_of_exe("/opt/homebrew/bin/tona", "1.5.0") == "1.5.0");
    EXPECT(tona::client::version_of_exe("/opt/homebrew/bin/tona", "") == "dev");
    EXPECT(tona::client::version_of_exe("/opt/tona/versions/1.4.2/bin/tona", "1.5.0") == "1.4.2");
    EXPECT(tona::client::version_of_exe("/opt/tona/versions/tona", "1.5.0") == "1.5.0");
}

}  // namespace

int main() {
    if (skip_as_root("update_cmd")) return 0;
    return run("update_cmd", [] {
        test_a_checkout_has_no_update();
        test_missing_release_is_plain();
        test_up_to_date_changes_nothing();
        test_shows_asks_installs_and_restarts();
        test_yes_needs_no_terminal();
        test_failing_release_rolls_back_and_is_not_offered_again();
        test_rollback_on_purpose();
        test_rolled_back_release_is_named_and_can_be_taken_again();
        test_unit_name_from_the_cgroup();
        test_foreground_plan_refusals();
        test_foreground_plan_network_and_idle();
        test_version_line_reads_state_platform();
    });
}
