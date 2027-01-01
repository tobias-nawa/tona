// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona start | stop | restart | autostart with a fake systemctl, launchctl and just on PATH
// that write down their arguments: what a release installation and a checkout run, what is shown, and what fails.
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <cstdlib>

#include "client/commands/manage_cmd.h"
#include "client/commands/service_cmd.h"
#include "client/control.h"
#include "client/foreground.h"
#include "client/tests/client_testkit.h"
#include "core/service/autostart.h"
#include "core/unit.h"
#include "update/config.h"
#include "update/fsutil.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

#ifndef _WIN32
struct Rig {
    TempDir dir;
    fs::path bin, log;
    std::string old_path;
    std::ostringstream out, err;
    QuickStartWatch watch;

    explicit Rig(const std::string& name) : dir(name) {
        bin = dir.path() / "fakebin", log = dir.path() / "calls.log";
        fs::create_directories(bin);
        fake("systemctl", 0), fake("just", 0), fake("launchctl", 0);
        old_path = std::getenv("PATH");
        ::setenv("PATH", (bin.string() + ":" + old_path).c_str(), 1);
        ::unsetenv("TONA_START_CMD");
        ::setenv("HOME", dir.path().c_str(), 1);
    }
    ~Rig() { ::setenv("PATH", old_path.c_str(), 1); }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;

    void fake(const std::string& name, int exit_code) const {
        const fs::path script = bin / name;
        std::ofstream(script) << "#!/bin/sh\necho \"" << name << " $*\" >> " << log << "\necho \"output of " << name
                              << "\"\nexit " << exit_code << "\n";
        fs::permissions(script, fs::perms::owner_all);
    }
    std::string calls() const { return read_text(log.string()); }
    int run(const Env& env, const std::string& action) { return run_service_command(env, action, out); }
};

// The Linux release (systemd unit), also on a Mac host or container, where for_release sets macos or no_systemd
Env linux_release(const Rig& rig) {
    Env env = Env::for_release((rig.dir.path() / "root").string());
    env.macos = false;
    env.no_systemd = false;
    return env;
}

void test_release_starts_and_stops_the_unit() {
    Rig rig("service-release");
    const Env env = linux_release(rig);
    EXPECT(rig.run(env, "start") == 0);
    EXPECT(has(rig.calls(), "systemctl --user start tona-server"));
    EXPECT(has(rig.out.str(), "output of systemctl"));  // what the command prints is relayed
    EXPECT(has(rig.out.str(), "started on port 8662; the model is loading (progress: tona status, log: journalctl"));
    EXPECT(rig.run(env, "stop") == 0);
    EXPECT(has(rig.calls(), "systemctl --user stop tona-server") && has(rig.out.str(), "stopped\n"));
}

void test_release_failures_are_not_reported_as_success() {
    Rig rig("service-release-fail");
    rig.fake("systemctl", 1);
    const Env env = linux_release(rig);
    EXPECT(rig.run(env, "start") == 1 && !has(rig.out.str(), "started on port"));
    EXPECT(rig.run(env, "stop") == 1 && !has(rig.out.str(), "stopped\n"));
}

// A unit of an earlier tona holds the settings itself: the next start writes the one-line form, so that the settings of
// tona.conf (a model switch) take effect
void test_old_unit_is_replaced() {
    Rig rig("service-old-unit");
    const Env env = linux_release(rig);
    const fs::path unit = rig.dir.path() / ".config/systemd/user/tona-server.service";
    fs::create_directories(unit.parent_path());
    std::ofstream(unit) << "[Service]\nExecStart=/x/current/bin/tona-server /x/models/m.gguf --port 8662\n";
    EXPECT(rig.run(env, "start") == 0);
    EXPECT(read_text(unit.string()) == tona::install::render_unit(env.root));
    EXPECT(has(rig.calls(), "systemctl --user daemon-reload") &&
           has(rig.calls(), "systemctl --user start tona-server"));
    rig.fake("systemctl", 0);
    fs::remove(rig.log);  // the calls of the first start are not the question now
    EXPECT(rig.run(env, "restart") == 0 && !has(rig.calls(), "daemon-reload"));  // already in the new form
}

void test_release_restarts_through_systemd() {
    Rig rig("service-release-restart");
    const Env env = linux_release(rig);
    EXPECT(rig.run(env, "restart") == 0 && has(rig.calls(), "systemctl --user restart tona-server"));
    EXPECT(has(rig.calls(), "reset-failed tona-server\nsystemctl --user restart tona-server"));  // the limit first
    rig.fake("systemctl", 1);
    EXPECT(rig.run(env, "restart") == 1);
}

// macOS: the server is `tona start --foreground` run in the background; the pid file ties stop to that process. The
// fake tona is a script that writes its pid and becomes the fake tona-server (a link to sleep, so that `ps` shows the
// name the stop command insists on), as the real one does.
void test_macos_runs_the_foreground_start() {
    Rig rig("service-macos");
    const fs::path root = rig.dir.path() / "root";
    fs::create_directories(root);
    // A link, not a copy: macOS kills a copy of a system program outside /bin at once (SIGKILL), so a copied sleep
    // was never running and the second start saw no server. ps names the process after the link
    fs::create_symlink("/bin/sleep", rig.bin / "tona-server");
    Env env = Env::for_release(root.string());
    env.macos = true;
    env.no_systemd = true;  // also simulates running this test inside a Linux container without systemd
    env.state_dir = (rig.dir.path() / "state").string();
    fs::create_directories(root / "current/bin");
    std::ofstream(root / "current/bin/tona")
        << "#!/bin/sh\n[ \"$1 $2\" = \"start --foreground\" ] || exit 2\necho \"started $TONA_INSTALL_DIR\" >> "
        << rig.log << "\necho $$ > " << env.server_pid() << "\nexec tona-server 30\n";
    fs::permissions(root / "current/bin/tona", fs::perms::owner_all);
    EXPECT(rig.run(env, "start") == 0);
    EXPECT(has(rig.out.str(), "the model is loading (progress: tona status, log: " + env.server_log() + ")"));
    EXPECT(!has(rig.calls(), "systemctl"));
    for (int i = 0; i < 100 && !fs::exists(env.server_pid()); ++i) ::usleep(50000);  // it runs in the background
    EXPECT(fs::exists(env.server_pid()));  // written by the started program itself, as the real one does
    EXPECT(has(rig.calls(), "started " + root.string()));
    rig.out.str("");
    EXPECT(rig.run(env, "start") == 0 && has(rig.out.str(), "already running"));  // no second server
    EXPECT(!has(rig.out.str(), "started on port"));                               // and no claim of one
    EXPECT(rig.run(env, "stop") == 0 && has(rig.out.str(), "stopped\n"));
    EXPECT(!fs::exists(env.server_pid()));
    rig.out.str("");
    EXPECT(rig.run(env, "stop") == 0 && has(rig.out.str(), "not running") && !has(rig.out.str(), "stopped"));
    fs::create_directories(env.state_dir);
    std::ofstream(env.server_pid()) << ::getpid() << "\n";  // a stale file naming some other program
    EXPECT(rig.run(env, "stop") == 0 && !fs::exists(env.server_pid()));
    EXPECT(rig.run(env, "restart") == 0);  // nothing runs: the restart is a start
    for (int i = 0; i < 100 && !fs::exists(env.server_pid()); ++i) ::usleep(50000);
    EXPECT(rig.run(env, "restart") == 0);  // a running one is replaced
    for (int i = 0; i < 100 && !fs::exists(env.server_pid()); ++i) ::usleep(50000);
    EXPECT(fs::exists(env.server_pid()));
    EXPECT(rig.run(env, "stop") == 0);
}

// A program that never writes the pid file: `tona start` says so after 3 s instead of claiming a start
void test_macos_start_without_a_pid_file_says_so() {
    Rig rig("service-macos-nopid");
    const fs::path root = rig.dir.path() / "root";
    fs::create_directories(root / "current/bin");
    std::ofstream(root / "current/bin/tona") << "#!/bin/sh\necho 'tona: no model configured'\nprintf '\\033[0m\\n'\n";
    fs::permissions(root / "current/bin/tona", fs::perms::owner_all);
    Env env = Env::for_release(root.string());
    env.macos = true;
    env.no_systemd = true;  // also simulates running this test inside a Linux container without systemd
    env.state_dir = (rig.dir.path() / "state").string();
    EXPECT(rig.run(env, "start") == 1 && has(rig.out.str(), "did not start") && !has(rig.out.str(), "started on"));
    EXPECT(has(rig.out.str(), "\ntona: no model configured\n") && !has(rig.out.str(), "\033"));
}

int autostart(Rig& rig, const Env& env, const std::string& arg) {
    rig.out.str(""), rig.err.str("");
    return run_autostart_command(env, arg, rig.out, rig.err);
}

void test_autostart_on_linux_enables_the_unit() {
    Rig rig("autostart-linux");
    const Env env = linux_release(rig);
    EXPECT(autostart(rig, env, "on") == 0 && has(rig.calls(), "systemctl --user enable tona-server\n"));
    EXPECT(has(rig.out.str(), "next login"));  // enable without --now: nothing starts before the next login
    EXPECT(autostart(rig, env, "status") == 0 && has(rig.out.str(), "on: "));
    EXPECT(autostart(rig, env, "off") == 0 && has(rig.calls(), "systemctl --user disable tona-server"));
    rig.fake("systemctl", 1);  // is-enabled says no; a failing enable is an error
    EXPECT(autostart(rig, env, "status") == 0 && has(rig.out.str(), "off: "));
    EXPECT(autostart(rig, env, "on") == 1 && has(rig.err.str(), "enable tona-server failed"));
    EXPECT(autostart(rig, env, "maybe") == 2 && has(rig.err.str(), "on|off|status"));
    EXPECT(autostart(rig, Env::for_checkout(rig.dir.path().string()), "on") == 2);
    EXPECT(!has(rig.calls(), "launchctl"));
}

// macOS: a LaunchAgent that runs `tona start` at login; launchctl is the fake on PATH, HOME is the rig's directory
void test_autostart_on_macos_writes_the_launch_agent() {
    Rig rig("autostart-macos");
    Env env = Env::for_release((rig.dir.path() / "a&b").string());
    env.macos = true;
    const fs::path plist = rig.dir.path() / "Library/LaunchAgents/com.tobiasnawa.tona.plist";
    EXPECT(autostart(rig, env, "off") == 0 && rig.calls().empty());  // nothing written, nothing unloaded
    EXPECT(autostart(rig, env, "on") == 0 && fs::exists(plist));
    EXPECT(!has(rig.calls(), "bootstrap"));  // as on Linux: the next login starts it
    const std::string text = read_text(plist.string());
    EXPECT(has(text, "<string>" + rig.dir.path().string() +
                         "/a&amp;b/current/bin/tona</string><string>start</string><string>--foreground</string>"));
    EXPECT(has(text, "<key>RunAtLoad</key><true/>") && !has(text, "AbandonProcessGroup") && !has(text, "KeepAlive"));
    EXPECT(has(text, "<key>ProcessType</key><string>Utility</string>"));
    EXPECT(has(text, "<key>StandardOutPath</key><string>" + tona::update::state_dir() + "/server.log</string>") &&
           has(text, "<key>StandardErrorPath</key><string>" + tona::update::state_dir() + "/server.log</string>") &&
           !has(text, "autostart.log"));
#if defined(__APPLE__)
    EXPECT(std::system(("plutil -lint -s '" + plist.string() + "'").c_str()) == 0);
#endif
    EXPECT(autostart(rig, env, "status") == 0 && has(rig.out.str(), "on: "));
    EXPECT(autostart(rig, env, "off") == 0 && !fs::exists(plist));
    EXPECT(!has(rig.calls(), "launchctl bootout"));  // leaves running server alone until tona stop
    EXPECT(!has(rig.calls(), "disable"));
    EXPECT(autostart(rig, env, "status") == 0 && has(rig.out.str(), "off: "));
    // tona setup with "At login": written and loaded at once; explicit now=true off boots out the LaunchAgent
    EXPECT(tona::install::set_autostart(true, env.root, true, true, [](const std::string&) {}).empty());
    EXPECT(has(rig.calls(), "launchctl bootstrap gui/") && has(rig.calls(), plist.string()));
    EXPECT(tona::install::set_autostart(true, env.root, false, true, [](const std::string&) {}).empty());
    EXPECT(has(rig.calls(), "launchctl bootout gui/") && has(rig.calls(), "/com.tobiasnawa.tona"));
    rig.fake("launchctl", 5);
    EXPECT(!tona::install::set_autostart(true, env.root, true, true, [](const std::string&) {}).empty());
    EXPECT(!has(rig.calls(), "systemctl"));
    // tona-agent LaunchAgent autostart on macOS and systemd unit on Linux (#288, #289)
    rig.fake("launchctl", 0);
    EXPECT(tona::install::set_agent_autostart(true, env.root, true, false, [](const std::string&) {}).empty());
    EXPECT(tona::install::agent_autostart_on(true));
    EXPECT(tona::install::set_agent_autostart(true, env.root, false, false, [](const std::string&) {}).empty());
    EXPECT(!has(rig.calls(), "/com.tobiasnawa.tona.agent") && !tona::install::agent_autostart_on(true));
    EXPECT(tona::install::set_agent_autostart(true, env.root, true, false, [](const std::string&) {}).empty());
    EXPECT(tona::install::set_agent_autostart(true, env.root, false, true, [](const std::string&) {}).empty());
    EXPECT(has(rig.calls(), "/com.tobiasnawa.tona.agent") && !tona::install::agent_autostart_on(true));
    EXPECT(tona::install::set_agent_autostart(false, env.root, true, false, [](const std::string&) {}).empty());
    EXPECT(has(rig.calls(), "systemctl --user enable tona-agent"));
    EXPECT(tona::install::agent_autostart_on(false));
    EXPECT(tona::install::set_agent_autostart(false, env.root, false, false, [](const std::string&) {}).empty());
    EXPECT(has(rig.calls(), "systemctl --user disable tona-agent\n"));
    EXPECT(tona::install::set_agent_autostart(false, env.root, false, true, [](const std::string&) {}).empty());
    EXPECT(has(rig.calls(), "systemctl --user disable --now tona-agent\n"));
}

void test_autostart_macos_bootstrap_retry_and_user_fallback() {
    Rig rig("autostart-macos-retry");
    Env env = Env::for_release((rig.dir.path() / "root").string());
    env.macos = true;
    // Fail gui/ bootstrap with status 5 (headless SSH), succeed on user/ domain fallback.
    const fs::path script = rig.bin / "launchctl";
    std::ofstream(script) << "#!/bin/sh\n"
                          << "echo \"launchctl $*\" >> " << rig.log << "\n"
                          << "if [ \"$1\" = bootstrap ]; then\n"
                          << "  case \"$2\" in gui/*) exit 5 ;; user/*) exit 0 ;; esac\n"
                          << "fi\nexit 0\n";
    fs::permissions(script, fs::perms::owner_all);
    EXPECT(tona::install::set_autostart(true, env.root, true, true, [](const std::string&) {}).empty());
    EXPECT(has(rig.calls(), "launchctl bootstrap user/"));
}

void test_checkout_goes_through_just() {
    Rig rig("service-checkout");
    fs::create_directories(rig.dir.path() / "repo/work");
    Env env = Env::for_checkout((rig.dir.path() / "repo").string());
    env.port = 8123;
    const std::string justfile = (rig.dir.path() / "repo/justfile").string();
    EXPECT(rig.run(env, "start") == 0 && has(rig.calls(), "just -f " + justfile + " port=8123 start"));
    EXPECT(rig.run(env, "stop") == 0 && has(rig.calls(), "port=8123 stop"));
    EXPECT(rig.run(env, "restart") == 0 && has(rig.calls(), "port=8123 stop") && has(rig.calls(), "port=8123 start"));
    EXPECT(has(rig.out.str(), "output of just"));
    rig.fake("just", 3);
    EXPECT(rig.run(env, "stop") == 1);

    ::setenv("TONA_START_CMD", "echo custom start", 1);  // the user's own start command wins
    EXPECT(rig.run(env, "start") == 0 && has(rig.out.str(), "custom start"));
    ::unsetenv("TONA_START_CMD");
}
#endif

void test_layout_and_names() {
    TempDir dir("service-layout");
    const Env lone = Env::for_release((dir.path() / "nowhere").string());
    EXPECT(has(layout_error(lone), "neither a checkout nor a release installation"));
    fs::create_directories(dir.path() / "installed/versions/0.0.1");
    EXPECT(has(layout_error(Env::for_release((dir.path() / "installed").string())), "no version is installed"));
#ifdef _WIN32
    tona::update::set_symlink_atomic("versions/0.0.1", (dir.path() / "installed/current").string());
#else
    fs::create_directory_symlink("versions/0.0.1", dir.path() / "installed/current");
#endif
    EXPECT(layout_error(Env::for_release((dir.path() / "installed").string())).empty());
    EXPECT(layout_error(Env::for_checkout(dir.path().string())).empty());  // a checkout needs no versions/
    for (const char* w : {"start", "stop", "restart"}) EXPECT(is_service_command(w));
    EXPECT(!is_service_command("claude") && !is_service_command("") && !is_service_command("install-service"));

    // OS service hardening defaults (Issue #570): systemd OOMScoreAdjust, IOWeight, MemoryHigh, and passive OpenMP
    const std::string unit = tona::install::render_unit("/home/u/.local/share/tona");
    EXPECT(has(unit, "\nOOMScoreAdjust=300\n") && has(unit, "\nIOWeight=50\n"));
    EXPECT(tona::install::memory_max_bytes(60.0) == 60000000000LL);
    EXPECT(tona::install::memory_high_bytes(60.0) == 54000000000LL);
    EXPECT(memory_property_args(60.0) == "MemoryHigh=54000000000 MemoryMax=60000000000 MemorySwapMax=0");

    tona::install::UnitSpec spec;
    spec.root = "/home/u/.local/share/tona";
    spec.model_file = "/home/u/.local/share/tona/models/m.gguf";
    auto has_env = [](const tona::install::ServerLaunch& l, const char* k, const char* v) {
        for (const auto& [name, val] : l.env)
            if (name == k && val == v) return true;
        return false;
    };
    for (const auto& [mac, win] : std::vector<std::pair<bool, bool>>{{false, false}, {true, false}, {false, true}}) {
        const auto launch = tona::install::server_launch(spec, mac, win);
        EXPECT(has_env(launch, "OMP_WAIT_POLICY", "passive") && has_env(launch, "KMP_BLOCKTIME", "0"));
    }
}

void test_agent_unit_and_plist() {
    // Always-on tona-agent unit and macOS LaunchAgent (#288, #289)
    const std::string agent_unit = tona::install::render_agent_unit("/home/u/.local/share/tona");
    EXPECT(has(agent_unit, "ExecStart=/home/u/.local/share/tona/current/bin/tona-agent\n"));
    EXPECT(has(agent_unit, "\nMemoryMax=128M\n"));
    EXPECT(has(agent_unit, "\nOOMScoreAdjust=300\n"));
    EXPECT(has(agent_unit, "\nIOWeight=50\n"));
    const std::string agent_plist = tona::install::render_agent_launch_agent("/home/u/.local/share/tona");
    EXPECT(has(agent_plist, "<string>com.tobiasnawa.tona.agent</string>"));
    EXPECT(has(agent_plist, "/current/bin/tona-agent</string>"));
    EXPECT(has(agent_plist, "<key>KeepAlive</key><true/>"));
    EXPECT(has(agent_plist, "<key>ProcessType</key><string>Utility</string>"));
}

void test_uninstall_aborts_when_stop_fails_with_live_server() {
    TempDir dir("service-uninstall-live");
    const fs::path root = dir.path() / "root";
    fs::create_directories(root / "versions/0.0.1");
    Env env = Env::for_release(root.string());
    env.state_dir = (dir.path() / "state").string();
    env.conf = (dir.path() / "cfg/tona.conf").string();
    env.port = 1;  // nothing listens on port 1; liveness comes from server.pid
    fs::create_directories(env.state_dir);
#ifdef _WIN32
    std::ofstream(env.server_pid()) << _getpid() << "\n";
#else
    std::ofstream(env.server_pid()) << ::getpid() << "\n";
#endif
    struct FailingStop : Control {
        std::string start() override { return ""; }
        std::string stop() override { return "permission denied"; }
        std::string restart() override { return ""; }
        std::string download(const std::string&, const std::string&, const LineFn&) override { return ""; }
        std::string remove(const std::string&) override { return ""; }
    } ctl;
    std::ostringstream out, err;
    Io io{&out, &err, nullptr};
    EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitFailed);
    EXPECT(has(err.str(), "cannot stop the running server") && fs::exists(root / "versions/0.0.1") &&
           fs::exists(env.server_pid()));
}

#ifndef _WIN32
struct StoppedCtl : Control {
    std::string start() override { return ""; }
    std::string stop() override { return ""; }
    std::string restart() override { return ""; }
    std::string download(const std::string&, const std::string&, const LineFn&) override { return ""; }
    std::string remove(const std::string&) override { return ""; }
};

void test_uninstall_removes_tona_and_tona_app_links() {
    StoppedCtl ctl;
    {
        Rig r("service-uninstall-links");
        const fs::path root = r.dir.path() / "root", bin = r.dir.path() / ".local/bin";
        fs::create_directories(root / "versions/0.0.1/bin"), fs::create_directories(bin);
        for (const char* name : {"tona", "tona-app", "tona-agent"})
            fs::create_symlink((root / "current/bin" / name).string(), bin / name);
        Env env = Env::for_release(root.string());
        env.macos = true, env.port = 1;
        env.state_dir = (r.dir.path() / "state").string(), env.conf = (r.dir.path() / "cfg/tona.conf").string();
        Io io{&r.out, &r.err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
        EXPECT(!fs::is_symlink(bin / "tona") && !fs::is_symlink(bin / "tona-app") &&
               !fs::is_symlink(bin / "tona-agent"));
    }
    // Symlink pointing outside the installation root must be preserved
    {
        Rig r("service-uninstall-links-external");
        const fs::path root = r.dir.path() / "root", bin = r.dir.path() / ".local/bin";
        const fs::path external = r.dir.path() / "other/tona-agent";
        fs::create_directories(root / "versions/0.0.1/bin"), fs::create_directories(bin);
        fs::create_symlink((root / "current/bin/tona").string(), bin / "tona");
        fs::create_symlink(external.string(), bin / "tona-agent");
        Env env = Env::for_release(root.string());
        env.macos = true, env.port = 1;
        env.state_dir = (r.dir.path() / "state").string(), env.conf = (r.dir.path() / "cfg/tona.conf").string();
        Io io{&r.out, &r.err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
        EXPECT(!fs::is_symlink(bin / "tona") && fs::is_symlink(bin / "tona-agent") &&
               fs::read_symlink(bin / "tona-agent") == external);
    }
}

void test_linux_no_systemd_falls_back_to_background() {
    Rig rig("service-linux-nosystemd");
    const fs::path root = rig.dir.path() / "root";
    Env env = linux_release(rig);
    env.no_systemd = true;
    env.state_dir = (rig.dir.path() / "state").string();
    EXPECT(env.background());
    EXPECT(env.start_command().ends_with(" start --detach") && !has(env.start_command(), "systemctl"));
    EXPECT(env.stop_command().ends_with(" stop --detach") && !has(env.stop_command(), "systemctl"));
    EXPECT(env.refresh_unit().empty());

    fs::create_directories(root / "current/bin");
    std::ofstream(root / "current/bin/tona")
        << "#!/bin/sh\nmkdir -p " << env.state_dir << "\n"
        << R"(if [ "$1 $2" = "start --detach" ]; then echo $$ > )" << env.server_pid() << "; exit 0; fi\n"
        << R"(if [ "$1 $2" = "stop --detach" ]; then rm -f )" << env.server_pid() << "; exit 0; fi\nexit 2\n";
    fs::permissions(root / "current/bin/tona", fs::perms::owner_all);
    EXPECT(rig.run(env, "start") == 0 && fs::exists(env.server_pid()));
    EXPECT(has(rig.out.str(), env.server_log()) && !has(rig.calls(), "systemctl"));
    EXPECT(rig.run(env, "restart") == 0 && fs::exists(env.server_pid()) && !has(rig.calls(), "systemctl"));
    EXPECT(rig.run(env, "stop") == 0 && !fs::exists(env.server_pid()) && !has(rig.calls(), "systemctl"));
}

void test_uninstall_cleans_up_tona_agent() {
    StoppedCtl ctl;

    // Linux with systemd: disables tona-agent and removes both systemd unit files
    {
        Rig r("service-uninstall-agent-linux");
        const fs::path root = r.dir.path() / "root", units = r.dir.path() / ".config/systemd/user";
        fs::create_directories(root / "versions/0.0.1/bin"), fs::create_directories(units);
        std::ofstream(units / "tona-server.service") << "[Unit]\n";
        std::ofstream(units / "tona-agent.service") << "[Unit]\n";
        Env env = linux_release(r);
        env.state_dir = (r.dir.path() / "state").string(), env.conf = (r.dir.path() / "cfg/tona.conf").string();
        env.port = 1;
        Io io{&r.out, &r.err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
        EXPECT(!fs::exists(units / "tona-server.service") && !fs::exists(units / "tona-agent.service"));
        EXPECT(has(r.calls(), "systemctl --user disable --now tona-agent"));
        EXPECT(has(r.calls(), "systemctl --user daemon-reload"));
    }
    // Linux without systemd: still removes both unit files without calling systemctl
    {
        Rig r("service-uninstall-agent-nosystemd");
        const fs::path root = r.dir.path() / "root", units = r.dir.path() / ".config/systemd/user";
        fs::create_directories(root / "versions/0.0.1/bin"), fs::create_directories(units);
        std::ofstream(units / "tona-server.service") << "[Unit]\n";
        std::ofstream(units / "tona-agent.service") << "[Unit]\n";
        Env env = linux_release(r);
        env.no_systemd = true;
        env.state_dir = (r.dir.path() / "state").string(), env.conf = (r.dir.path() / "cfg/tona.conf").string();
        env.port = 1;
        Io io{&r.out, &r.err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
        EXPECT(!fs::exists(units / "tona-server.service") && !fs::exists(units / "tona-agent.service"));
        EXPECT(!has(r.calls(), "systemctl"));
    }
    // macOS: unloads and removes the tona-agent LaunchAgent plist
    {
        Rig r("service-uninstall-agent-macos");
        const fs::path root = r.dir.path() / "root", agents = r.dir.path() / "Library/LaunchAgents";
        fs::create_directories(root / "versions/0.0.1/bin"), fs::create_directories(agents);
        std::ofstream(agents / "com.tobiasnawa.tona.plist") << "<plist/>\n";
        std::ofstream(agents / "com.tobiasnawa.tona.agent.plist") << "<plist/>\n";
        Env env = Env::for_release(root.string());
        env.macos = true, env.no_systemd = false;
        env.state_dir = (r.dir.path() / "state").string(), env.conf = (r.dir.path() / "cfg/tona.conf").string();
        env.port = 1;
        Io io{&r.out, &r.err, nullptr};
        EXPECT(run_uninstall(env, ctl, {"--yes"}, io) == kExitOk);
        EXPECT(!fs::exists(agents / "com.tobiasnawa.tona.plist") &&
               !fs::exists(agents / "com.tobiasnawa.tona.agent.plist"));
        EXPECT(has(r.calls(), "/com.tobiasnawa.tona\n") || has(r.calls(), "/com.tobiasnawa.tona "));
        EXPECT(has(r.calls(), "launchctl bootout gui/") && has(r.calls(), "/com.tobiasnawa.tona.agent"));
    }
}
#endif

}  // namespace

int main() {
    return run("service_cmd", [] {
#ifndef _WIN32
        test_release_starts_and_stops_the_unit();
        test_release_failures_are_not_reported_as_success();
        test_old_unit_is_replaced();
        test_release_restarts_through_systemd();
        test_macos_runs_the_foreground_start();
        test_macos_start_without_a_pid_file_says_so();
        test_autostart_on_linux_enables_the_unit();
        test_autostart_on_macos_writes_the_launch_agent();
        test_autostart_macos_bootstrap_retry_and_user_fallback();
        test_checkout_goes_through_just();
        test_uninstall_removes_tona_and_tona_app_links();
        test_linux_no_systemd_falls_back_to_background();
        test_uninstall_cleans_up_tona_agent();
#endif
        test_layout_and_names();
        test_agent_unit_and_plist();
        test_uninstall_aborts_when_stop_fails_with_live_server();
    });
}
