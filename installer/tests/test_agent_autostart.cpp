// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Release setup tests verifying tona-agent is enabled and started across Linux, macOS, and Windows plans.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "base/stop_event.h"
#include "core/release/release_steps.h"
#include "core/service/autostart.h"
#include "core/sys.h"
#include "testing/test_support.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

#ifndef _WIN32
struct ScopedEnv {
    std::string key;
    std::optional<std::string> prev;
    ScopedEnv(const char* k, const std::string& val) : key(k) {
        if (const char* p = std::getenv(k)) prev = p;
        ::setenv(k, val.c_str(), 1);
    }
    ~ScopedEnv() {
        if (prev)
            ::setenv(key.c_str(), prev->c_str(), 1);
        else
            ::unsetenv(key.c_str());
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};
#endif

void test_agent_binary_present() {
    TempDir dir("agent-bin-present");
    const fs::path root = dir.path() / "root";
    EXPECT(!in::agent_binary_present(root.string()));
    const fs::path bin_dir = root / "current/bin";
    fs::create_directories(bin_dir);
    EXPECT(!in::agent_binary_present(root.string()));
    const fs::path agent_path = bin_dir / in::exe_name("tona-agent");
    std::ofstream(agent_path) << "stub\n";
    EXPECT(in::agent_binary_present(root.string()));
}

#if defined(__linux__)
void test_linux_setup_enables_and_starts_tona_agent() {
    if (!fs::is_directory("/run/systemd/system")) return;
    TempDir dir("linux-agent-setup");
    const fs::path bin = dir.path() / "fakebin";
    const fs::path log = dir.path() / "calls.log";
    const fs::path root = dir.path() / "root";
    const fs::path units = dir.path() / "units";
    fs::create_directories(bin);
    fs::create_directories(root / "current/bin");
    std::ofstream(root / "current/bin/tona-agent") << "#!/bin/sh\n";

    const fs::path sc = bin / "systemctl";
    std::ofstream(sc) << "#!/bin/sh\necho \"$*\" >> " << log << "\n"
                      << "if [ \"$2\" = \"-q\" ] && [ \"$3\" = \"is-enabled\" ]; then exit 1; fi\nexit 0\n";
    fs::permissions(sc, fs::perms::owner_all);
    const char* cur_path = std::getenv("PATH");
    const ScopedEnv path_guard("PATH", bin.string() + (cur_path ? std::string(":") + cur_path : ""));
    const ScopedEnv dbus_guard("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent");

    // Default setup (s.service == false): tona-server not enabled; tona-agent is not the unit step's to enable
    EXPECT(in::install_systemd_unit(root.string(), units.string(), false, {}) == 0);
    std::string calls = in::read_file(log.string());
    EXPECT(fs::exists(units / "tona-server.service") && fs::exists(units / "tona-agent.service"));
    EXPECT(calls.contains("daemon-reload"));
    EXPECT(!calls.contains("enable --now tona-server"));
    EXPECT(!calls.contains("tona-agent"));

    // Explicit --autostart (s.service == true): tona-server enabled and started, tona-agent still left to its row
    fs::remove(log);
    EXPECT(in::install_systemd_unit(root.string(), units.string(), true, {}) == 0);
    calls = in::read_file(log.string());
    EXPECT(calls.contains("daemon-reload"));
    EXPECT(calls.contains("enable --now tona-server"));
    EXPECT(!calls.contains("tona-agent"));
}
#endif

#ifndef _WIN32
void test_macos_release_setup_enables_and_starts_tona_agent() {
    TempDir dir("macos-agent-setup");
    const fs::path home = dir.path() / "home";
    const fs::path bin = dir.path() / "fakebin";
    const fs::path log = dir.path() / "calls.log";
    const fs::path root = dir.path() / "root";
    fs::create_directories(home);
    fs::create_directories(bin);
    fs::create_directories(root / "current/bin");
    std::ofstream(root / "current/bin/tona-agent") << "#!/bin/sh\n";

    const fs::path lc = bin / "launchctl";
    std::ofstream(lc) << "#!/bin/sh\necho \"launchctl $*\" >> " << log << "\nexit 0\n";
    fs::permissions(lc, fs::perms::owner_all);
    const char* cur_path = std::getenv("PATH");
    const ScopedEnv path_guard("PATH", bin.string() + (cur_path ? std::string(":") + cur_path : ""));
    const ScopedEnv home_guard("HOME", home.string());

    in::Target t = in::release_target(root.string());
    t.macos = true;
    t.windows = false;

    const auto find_login_step = [&](const in::Settings& s) {
        for (const in::Step& step : in::plan_release_steps({}, s, t, {}))
            if (step.title.contains("autostart") || step.title.contains("every login")) return step;
        return in::Step{};
    };

    const fs::path server_plist = home / "Library/LaunchAgents/com.tobiasnawa.tona.plist";
    const fs::path agent_plist = home / "Library/LaunchAgents/com.tobiasnawa.tona.agent.plist";

    // Default setup (s.service == false): server LaunchAgent absent, tona-agent LaunchAgent written and bootstrapped.
    in::Settings off;
    off.service = false;
    EXPECT(find_login_step(off).action([](const std::string&) {}) == 0);
    EXPECT(!fs::exists(server_plist) && fs::exists(agent_plist));
    std::string calls = in::read_file(log.string());
    EXPECT(calls.contains("launchctl bootstrap") && calls.contains("com.tobiasnawa.tona.agent.plist"));

    // With --autostart (s.service == true): both LaunchAgents written and bootstrapped.
    fs::remove(log);
    in::Settings on;
    on.service = true;
    EXPECT(find_login_step(on).action([](const std::string&) {}) == 0);
    EXPECT(fs::exists(server_plist) && fs::exists(agent_plist));
    calls = in::read_file(log.string());
    EXPECT(calls.contains("com.tobiasnawa.tona.plist") && calls.contains("com.tobiasnawa.tona.agent.plist"));
}
#endif

void test_windows_release_plan_includes_run_key_step() {
    TempDir dir("win-agent-plan");
    in::Target t = in::release_target((dir.path() / "root").string());
    t.macos = false;
    t.windows = true;
    in::Settings s;
    s.service = false;
    const std::vector<in::Step> steps = in::plan_release_steps({}, s, t, {});
    bool found_run_key = false;
    for (const in::Step& step : steps)
        if (step.cmd.contains("HKCU Run key")) found_run_key = true;
    EXPECT(found_run_key);
}

}  // namespace

#if defined(__APPLE__)
// The launchd agent of the server is a valid property list, and launchd waits at least as long as the server may
// spend saving its conversations at a stop before it ends the process (ExitTimeOut)
void test_launch_agent_waits_for_the_stop_save() {
    TempDir dir("launch-agent-plist");
    const fs::path plist = dir.path() / "server.plist";
    std::ofstream(plist) << in::render_launch_agent((dir.path() / "root").string());
    EXPECT(std::system(("/usr/bin/plutil -lint -s '" + plist.string() + "'").c_str()) == 0);
    std::ifstream in_file(plist);
    const std::string text{std::istreambuf_iterator<char>(in_file), {}};
    const std::string key = "<key>ExitTimeOut</key><integer>";
    const size_t at = text.find(key);
    EXPECT(at != std::string::npos);
    if (at == std::string::npos) return;
    const int exit_s = std::atoi(text.c_str() + at + key.size());
    EXPECT(exit_s == tona::base::kServiceStopTimeoutS);
    EXPECT(exit_s >= tona::base::stop_save_budget_s());
}
#endif

int main() {
    return tona::test::guard("agent_autostart", [] {
        return run("agent_autostart", [] {
            test_agent_binary_present();
#if defined(__linux__)
            test_linux_setup_enables_and_starts_tona_agent();
#endif
#ifndef _WIN32
            test_macos_release_setup_enables_and_starts_tona_agent();
#endif
            test_windows_release_plan_includes_run_key_step();
#if defined(__APPLE__)
            test_launch_agent_waits_for_the_stop_save();
#endif
        });
    });
}
