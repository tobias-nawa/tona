// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for cached CLI update notices, `tona licence` (app & third-party output), and state.json round-trip.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

#include "client/commands/commands.h"
#include "client/commands/licence_app.h"
#include "client/commands/update_notice.h"
#include "client/tests/client_testkit.h"
#include "update/activate.h"
#include "update/fsutil.h"
#include "update/manifest.h"
#include "update/state.h"
#include "update/tests/update_testkit.h"
#include "update/tests/update_teststatus.h"
#include "update/updater.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

std::string g_data;

struct FakeControl : Control {
    std::string start() override { return {}; }
    std::string stop() override { return {}; }
    std::string restart() override { return {}; }
    std::string download(const std::string&, const std::string&, const LineFn&) override { return {}; }
    std::string remove(const std::string&) override { return {}; }
};

struct ReleaseRig {
    TempDir dir;
    Env env;
    FakeControl control;
    Services svc;
    std::ostringstream out;
    std::ostringstream err;
    Io io;

    explicit ReleaseRig(const std::string& name, const std::string& installed_ver = "0.4.0") : dir(name) {
        const fs::path root = dir.path() / "tona";
        fs::create_directories(root / "versions" / installed_ver / "bin");
        tona::update::activate_version(tona::update::Layout{root}, installed_ver);
        env = Env::for_release(root.string());
        svc.control = &control;
        svc.status = [] {
            return parse_status(nlohmann::json::parse(read_text(g_data + "/status-idle.json")), true, "");
        };
        svc.catalog = [] { return test_catalog(); };
        svc.offer = [] { return test_offer(); };
        svc.doctor = [](const tona::install::Settings&) { return std::vector<Check>{{"binaries", true, "ok", ""}}; };
        io.out = &out;
        io.err = &err;
        io.running_version = installed_ver;
    }

    void write_state(const tona::update::State& st) const {
        EXPECT(tona::update::save_state(tona::update::Layout{env.root}, st).empty());
    }

    int run(const std::vector<std::string>& args, bool tty) {
        out.str("");
        err.str("");
        io.err_tty = tty;
        return run_command(args, env, svc, io);
    }
};

void test_version_comparison() {
    EXPECT(tona::update::is_valid_version("0.5.0"));
    EXPECT(tona::update::is_valid_version("1.2.3-rc.1"));
    EXPECT(!tona::update::is_valid_version("dev"));
    EXPECT(!tona::update::is_valid_version("../0.5.0"));
    EXPECT(tona::update::is_newer_version("0.5.0", "0.4.0"));
    EXPECT(tona::update::is_newer_version("1.0.0", "0.9.9"));
    EXPECT(tona::update::is_newer_version("0.5.0", "0.5.0-rc.2"));
    EXPECT(tona::update::is_newer_version("0.5.0-rc.2", "0.5.0-rc.1"));
    EXPECT(!tona::update::is_newer_version("0.5.0", "0.5.0"));
    EXPECT(!tona::update::is_newer_version("0.4.0", "0.5.0"));
    EXPECT(!tona::update::is_newer_version("0.5.0-rc.1", "0.5.0"));
    EXPECT(!tona::update::is_newer_version("0.5.0", "dev"));
}

void test_state_json_round_trip() {
    TempDir dir("state-rt");
    const tona::update::Layout layout{dir.path() / "tona"};
    fs::create_directories(layout.root);

    tona::update::State orig;
    orig.seq = 7;
    orig.checks_enabled = true;
    orig.platform = "linux-x86_64-cuda";
    orig.available_version = "0.6.0";
    orig.available_checked_at = 1765214400;
    EXPECT(tona::update::save_state(layout, orig).empty());

    const auto loaded = tona::update::load_state(layout);
    EXPECT(loaded.ok);
    EXPECT(loaded.state.seq == 7 && loaded.state.checks_enabled);
    EXPECT(loaded.state.platform == "linux-x86_64-cuda");
    EXPECT(loaded.state.available_version == "0.6.0");
    EXPECT(loaded.state.available_checked_at == 1765214400);

    // Backwards-compatible legacy 2-key state.json loads cleanly
    {
        std::ofstream(layout.state()) << R"({"seq":4,"checks":true})";
    }
    const auto legacy = tona::update::load_state(layout);
    EXPECT(legacy.ok && legacy.state.seq == 4 && legacy.state.checks_enabled);
    EXPECT(legacy.state.available_version.empty() && legacy.state.available_checked_at == 0);

    // checks_chosen: absent in older files (no answer yet), written only when true, a boolean or the file is refused
    EXPECT(!legacy.state.checks_chosen);
    EXPECT(tona::update::save_state(layout, {.seq = 4, .checks_enabled = false, .checks_chosen = true}).empty());
    const auto chosen = tona::update::load_state(layout);
    EXPECT(chosen.ok && chosen.state.checks_chosen && !chosen.state.checks_enabled);
    {
        std::ofstream(layout.state()) << R"({"seq":4,"checks":true,"checks_chosen":1})";
    }
    EXPECT(!tona::update::load_state(layout).ok);

    // Malformed available_version or unknown keys are rejected
    {
        std::ofstream(layout.state()) << R"({"seq":4,"checks":true,"available_version":"../evil"})";
    }
    EXPECT(!tona::update::load_state(layout).ok);
    {
        std::ofstream(layout.state()) << R"({"seq":4,"checks":true,"bogus":1})";
    }
    EXPECT(!tona::update::load_state(layout).ok);
}

void test_cli_update_notice_emission() {
    ReleaseRig r("cli-notice-emit", "0.4.0");
    r.write_state({4, true, "linux-x86_64-cuda", "0.5.0", 1765214400});
    const std::string expected = "Update available: v0.5.0 - run 'tona update'\n";

    // Emitted on interactive TTY stderr across normal CLI subcommands
    for (const std::vector<std::string>& argv : std::vector<std::vector<std::string>>{
             {"status"}, {"models"}, {"doctor"}, {"api"}, {"config", "list"}, {"licence"}}) {
        EXPECT(r.run(argv, true) == kExitOk);
        EXPECT(r.err.str() == expected);
    }

    // Suppressed when stderr is not a TTY
    EXPECT(r.run({"status"}, false) == kExitOk);
    EXPECT(r.err.str().empty());
    EXPECT(r.run({"models"}, false) == kExitOk);
    EXPECT(r.err.str().empty());
}

void test_cli_update_notice_suppression() {
    ReleaseRig r("cli-notice-suppress", "0.4.0");
    r.write_state({4, true, "linux-x86_64-cuda", "0.5.0", 1765214400});

    // Suppressed on --json, completions, and help even when stderr is a TTY
    for (const std::vector<std::string>& argv : std::vector<std::vector<std::string>>{
             {"status", "--json"},
             {"models", "--json"},
             {"doctor", "--json"},
             {"api", "--json"},
             {"completions", "bash"},
             {"help"},
         }) {
        EXPECT(r.run(argv, true) == kExitOk);
        EXPECT(r.err.str().empty());
    }

    for (const std::vector<std::string>& skip : std::vector<std::vector<std::string>>{
             {"update"},
             {"update", "--check"},
             {"uninstall"},
             {"start", "--foreground"},
             {"start", "--detach"},
             {"app", "url"},
         })
        EXPECT(should_suppress_update_notice(skip, true));

    for (const std::vector<std::string>& allow :
         std::vector<std::vector<std::string>>{{"claude"}, {"ocr", "doc.png"}, {"transcribe", "a.wav"}})
        EXPECT(!should_suppress_update_notice(allow, true));

    // Suppressed when updates are disabled or cached version is not newer
    r.write_state({4, false, "linux-x86_64-cuda", "0.5.0", 1765214400});
    EXPECT(r.run({"status"}, true) == kExitOk);
    EXPECT(r.err.str().empty());
    r.write_state({4, true, "linux-x86_64-cuda", "0.4.0", 1765214400});
    EXPECT(r.run({"status"}, true) == kExitOk);
    EXPECT(r.err.str().empty());
    r.write_state({4, true, "linux-x86_64-cuda", "0.3.9", 1765214400});
    EXPECT(r.run({"status"}, true) == kExitOk);
    EXPECT(r.err.str().empty());
}

void test_licence_app_and_model_output() {
    // 1. Release install with tona-LICENSES.txt under current/bin/
    {
        ReleaseRig r("lic-bin", "0.4.0");
        const fs::path bundled = fs::path(r.env.root) / "current/bin/tona-LICENSES.txt";
        std::ofstream(bundled) << "==== cpp-httplib ====\nMIT third-party text\n";
        for (const auto& argv : std::vector<std::vector<std::string>>{
                 {"licence"}, {"license"}, {"licence", "--app"}, {"licence", "tona"}}) {
            EXPECT(r.run(argv, false) == kExitOk);
            EXPECT(has(r.out.str(), "License: MIT License"));
            EXPECT(has(r.out.str(), "Copyright (c) 2026 Tobias Nawa"));
            EXPECT(has(r.out.str(), "MIT third-party text"));
        }
        // `tona licence <model>` stays unchanged; extra args are a usage error
        EXPECT(r.run({"licence", "coder-iq1_m"}, false) == kExitOk);
        EXPECT(has(r.out.str(), "License: Qwen Community License 1.0"));
        EXPECT(!has(r.out.str(), "MIT third-party text"));
        EXPECT(r.run({"licence", "a", "b"}, false) == kExitUsage);
    }

    // 2. tona-LICENSES.txt next to self_exe takes priority, and lib/ (ROCm layout) is also found
    {
        TempDir dir("lic-exe");
        const fs::path root = dir.path() / "tona";
        fs::create_directories(root / "versions/0.4.0/bin");
        fs::create_directories(root / "versions/0.4.0/lib");
        tona::update::activate_version(tona::update::Layout{root}, "0.4.0");
        std::ofstream(root / "versions/0.4.0/lib/tona-LICENSES.txt") << "ROCM-LIB-LICENSES\n";
        const Env env = Env::for_release(root.string());
        const std::string lib_out = app_licence_text(env, (root / "versions/0.4.0/bin/tona").string());
        EXPECT(has(lib_out, "ROCM-LIB-LICENSES"));

        std::ofstream(root / "versions/0.4.0/bin/tona-LICENSES.txt") << "NEXT-TO-EXE-LICENSES\n";
        const std::string exe_out = app_licence_text(env, (root / "versions/0.4.0/bin/tona").string());
        EXPECT(has(exe_out, "NEXT-TO-EXE-LICENSES"));
    }

    // 3. Checkout fallback: prints <repo>/LICENSE + pointer to docs/contribute/licenses.md
    {
        TempDir dir("lic-checkout");
        fs::create_directories(dir.path() / "docs/contribute");
        std::ofstream(dir.path() / "LICENSE") << "CHECKOUT-MIT-BODY\n";
        std::ofstream(dir.path() / "docs/contribute/licenses.md") << "# Licenses\n";
        const Env env = Env::for_checkout(dir.path().string());
        const std::string out = app_licence_text(env, (dir.path() / "work/build/tona").string());
        EXPECT(has(out, "License: MIT License") && has(out, "CHECKOUT-MIT-BODY"));
        EXPECT(has(out, "licenses.md"));
    }
}

void test_updater_caches_and_clears_available_version() {
    if (skip_as_root("updater_cache_state")) return;
    TempDir dir("updater-cache");
    TestServer server;
    FakeStatus status;
    up::UpdateEnv env = make_env(server, dir.path());
    env.now = 1765214400;
    server.serve_latest(make_release("0.5.0", 5));

    up::SwitchConfig sw;
    sw.status_url = status.url();
    sw.poll_ms = 20;
    sw.ready_seconds = 3;
    sw.idle_seconds = 3;
    sw.restart = [](std::string&) { return true; };

    up::Updater u(env, sw, true);
    u.set_checks(true);
    u.tick();
    const auto wait_idle = [&] {
        for (int i = 0; i < 500 && u.busy(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return !u.busy();
    };
    EXPECT(wait_idle() && u.view().available);
    auto st = up::load_state(env.layout);
    EXPECT(st.ok && st.state.available_version == "0.5.0" && st.state.available_checked_at == 1765214400);

    // Installing clears available_version and available_checked_at
    u.install();
    EXPECT(wait_idle() && !u.view().failed);
    st = up::load_state(env.layout);
    EXPECT(st.ok && st.state.seq == 5 && st.state.available_version.empty() && st.state.available_checked_at == 0);

    // Checking when already up to date keeps cache cleared
    u.check_now();
    EXPECT(wait_idle() && !u.view().available);
    st = up::load_state(env.layout);
    EXPECT(st.ok && st.state.available_version.empty() && st.state.available_checked_at == 0);
}

}  // namespace

int main(int argc, char** argv) {
    g_data = argc > 1 ? argv[1] : ".";
    return run("client_update_notice", [] {
        test_version_comparison();
        test_state_json_round_trip();
        test_cli_update_notice_emission();
        test_cli_update_notice_suppression();
        test_licence_app_and_model_output();
        test_updater_caches_and_clears_available_version();
    });
}
