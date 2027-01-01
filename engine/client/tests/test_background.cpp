// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The server as a background process of the user (client/background.h, the Windows way): start, a second start, stop,
// a pid file that names another program, and the process helpers it stands on (installer/core/sys.h). The fake tona is
// a script that becomes a copy of a fake server of ours (tests/fake_server.cpp) named tona-server, so the process
// carries the name the stop insists on.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#ifndef _WIN32
#include <unistd.h>
#endif

#include "client/background.h"
#include "client/commands/service_cmd.h"
#include "client/control.h"
#include "client/tests/client_testkit.h"
#include "core/service/port.h"
#include "core/sys.h"
#include "update/script_service.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;
namespace ins = tona::install;

namespace {

#ifndef _WIN32
// The program that stands for the server, the first argument of the test
const char* g_fake_server = nullptr;

// The fake servers either stay up or end within a few milliseconds, so the start needs no full second to tell
struct QuickSurviveWait {
    int saved = background_start_wait_ms();
    QuickSurviveWait() { background_start_wait_ms() = 250; }
    ~QuickSurviveWait() { background_start_wait_ms() = saved; }
    QuickSurviveWait(const QuickSurviveWait&) = delete;
    QuickSurviveWait& operator=(const QuickSurviveWait&) = delete;
};

struct Rig {
    TempDir dir{"background"};
    QuickStartWatch watch;
    QuickSurviveWait survive;
    Env env;
    std::ostringstream out;

    Rig() {
        ins::set_port_probe(
            [](int) { return ins::PortState::Free; });  // port 8662 may hold a real server of the developer
        const fs::path root = dir.path() / "root";
        fs::create_directories(root / "current/bin");
        // a copy, not a link: macOS reports the file of the executable, Linux the name it was started under
        fs::copy_file(g_fake_server, root / "current/bin/tona-server");
        std::ofstream(root / "current/bin/tona") << "#!/bin/sh\n[ \"$1 $2\" = \"start --foreground\" ] || exit 2\n"
                                                    "echo $$ > "
                                                 << (dir.path() / "state/server.pid").string() << "\nexec "
                                                 << (root / "current/bin/tona-server").string() << " 30\n";
        fs::permissions(root / "current/bin/tona", fs::perms::owner_all);
        env = Env::for_release(root.string());
        env.macos = false;
        env.windows = true;  // the background process, as the design says for a platform without a service manager
        env.state_dir = (dir.path() / "state").string();
        fs::create_directories(env.state_dir);
    }
    ~Rig() { ins::set_port_probe({}); }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;
    std::string said() {
        const std::string s = out.str();
        out.str("");
        return s;
    }
};

void wait_for_exit(uint32_t pid) {
    for (int i = 0; i < 100 && ins::process_alive(pid); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
}

void test_start_stop() {
    Rig rig;
    EXPECT(start_background(rig.env, rig.out) == 0 && rig.said().empty());
    const uint32_t pid = static_cast<uint32_t>(std::stoul(ins::trim(ins::read_file(rig.env.server_pid()))));
    EXPECT(pid > 1 && ins::process_alive(pid) && is_our_process_name(ins::process_name(pid)));
    EXPECT(start_background(rig.env, rig.out) == 0 && rig.said() == "already running\n");  // no second server
    EXPECT(stop_background(rig.env, rig.out) == 0 && rig.said().empty());
    wait_for_exit(pid);
    EXPECT(!ins::process_alive(pid) && !fs::exists(rig.env.server_pid()));
    EXPECT(stop_background(rig.env, rig.out) == 0 && rig.said() == "not running\n");
}

// A server that is ending stops answering before its port closes: the wait of `tona stop` goes on while the port
// accepts connections without an answer, so the next `tona start` does not meet a dying server
void test_stop_waits_while_the_port_is_silent() {
    Rig rig;
    EXPECT(start_background(rig.env, rig.out) == 0 && rig.said().empty());
    std::atomic<int> probes{0};
    ins::set_port_probe([&](int) { return ++probes < 4 ? ins::PortState::Silent : ins::PortState::Free; });
    EXPECT(stop_background(rig.env, rig.out) == 0);
    EXPECT(probes >= 4);
}

void test_foreign_pid_is_never_ended() {
    Rig rig;
    const uint32_t other = ins::spawn_detached({"/bin/sleep", "30"}, {}, (rig.dir.path() / "sleep.log").string());
    EXPECT(other > 1);
    std::ofstream(rig.env.server_pid()) << other << "\n";
    EXPECT(stop_background(rig.env, rig.out) == 0 && rig.said() == "not running\n");
    EXPECT(ins::process_alive(other) && !fs::exists(rig.env.server_pid()));  // left alone, stale file removed
    EXPECT(ins::terminate_process(other, 5000));
    std::ofstream(rig.env.server_pid()) << "not a number\n";
    EXPECT(stop_background(rig.env, rig.out) == 0 && rig.said() == "not running\n");
}

void test_start_that_fails() {
    Rig rig;
    fs::remove(rig.env.launcher());
    EXPECT(start_background(rig.env, rig.out) == 1 && rig.said().contains("did not start"));
}

// #1458: a start that ends at once says why, not only where the log is
void test_start_that_fails_names_the_reason() {
    Rig rig;
    std::ofstream(rig.env.launcher()) << "#!/bin/sh\necho $$ > " << rig.env.server_pid()
                                      << "\necho 'Error: cannot listen on 127.0.0.1:9' >&2\nexit 1\n";
    EXPECT(start_background(rig.env, rig.out) == 1);
    const std::string said = rig.said();
    EXPECT(said.contains("did not start") && said.contains("Error: cannot listen on 127.0.0.1:9"));
}

// Issue #966: Windows release start/stop bypass cmd.exe via start_background/stop_background in CLI and Control.
void test_windows_release_service_and_control() {
    Rig rig;
    ::unsetenv("TONA_START_CMD");
    EXPECT(run_service_command(rig.env, "start", rig.out) == 0 && rig.said().contains("started on port"));
    EXPECT(run_service_command(rig.env, "start", rig.out) == 0 && rig.said() == "already running\n");
    EXPECT(run_service_command(rig.env, "stop", rig.out) == 0 && rig.said().contains("stopped"));
    EXPECT(run_service_command(rig.env, "stop", rig.out) == 0 && rig.said().contains("not running"));

    auto ctl = system_control(rig.env);
    EXPECT(ctl->start().empty());
    EXPECT(ctl->stop().empty());
    fs::remove(rig.env.launcher());
    EXPECT(run_service_command(rig.env, "start", rig.out) == 1 && rig.said().contains("did not start"));
    EXPECT(ctl->start().contains("start failed:"));
}

// Issue #966: macOS start command must verify PID identity (tona/tona-server) and remove stale server.pid first.
void test_macos_start_stale_pid_identity_and_cleanup() {
    TempDir dir("macos-start-stale-pid");
    QuickSurviveWait survive;
    QuickStartWatch watch;
    const fs::path root = dir.path() / "root";
    const fs::path bin = dir.path() / "fakebin";
    fs::create_directories(root / "current/bin");
    fs::create_directories(bin);
    fs::copy_file(g_fake_server, bin / "tona-server");
    Env env = Env::for_release(root.string());
    env.macos = true, env.no_systemd = true;
    env.state_dir = (dir.path() / "state").string();
    fs::create_directories(env.state_dir);

    // 1. Stale server.pid pointing to our own test process (not tona/tona-server): start must replace it and launch
    std::ofstream(root / "current/bin/tona")
        << "#!/bin/sh\n[ \"$1 $2\" = \"start --foreground\" ] || exit 2\n"
        << "echo $$ > " << env.server_pid() << "\nexec " << (bin / "tona-server").string() << " 30\n";
    fs::permissions(root / "current/bin/tona", fs::perms::owner_all);
    std::ofstream(env.server_pid()) << ::getpid() << "\n";
    std::ostringstream out;
    EXPECT(run_service_command(env, "start", out) == 0);
    EXPECT(!out.str().contains("already running") && out.str().contains("started on port"));
    EXPECT(ins::trim(ins::read_file(env.server_pid())) != std::to_string(::getpid()));
    out.str("");
    EXPECT(run_service_command(env, "stop", out) == 0 && !fs::exists(env.server_pid()));

    // 2. Stale server.pid when tona exits without writing a new PID: stale file is removed, so start reports failure
    std::ofstream(root / "current/bin/tona") << "#!/bin/sh\nexit 0\n";
    fs::permissions(root / "current/bin/tona", fs::perms::owner_all);
    std::ofstream(env.server_pid()) << ::getpid() << "\n";
    out.str("");
    EXPECT(run_service_command(env, "start", out) == 1 && out.str().contains("did not start"));
    EXPECT(!fs::exists(env.server_pid()));
}
// The supervisor waits to start a crashed server again (server.restarting): the process of the pid file is alive, the
// server is not. A start is then the start it would make, not "already running"; the updater sees the server as gone.
void test_start_while_the_supervisor_waits() {
    Rig rig;
    EXPECT(start_background(rig.env, rig.out) == 0 && rig.said().empty());
    const uint32_t first = static_cast<uint32_t>(std::stoul(ins::trim(ins::read_file(rig.env.server_pid()))));
    tona::update::ScriptService service;
    service.pid_file = rig.env.server_pid();
    EXPECT(tona::update::script_service_alive(service) && !server_restarting(rig.env));
    std::ofstream(rig.env.server_restarting()) << "the server ended; it is started again\n";
    EXPECT(server_restarting(rig.env) && !tona::update::script_service_alive(service));
    EXPECT(start_background(rig.env, rig.out) == 0 && rig.said().empty());  // not "already running"
    const uint32_t second = static_cast<uint32_t>(std::stoul(ins::trim(ins::read_file(rig.env.server_pid()))));
    wait_for_exit(first);
    EXPECT(second != first && !ins::process_alive(first) && ins::process_alive(second));
    EXPECT(!server_restarting(rig.env) && tona::update::script_service_alive(service));
    EXPECT(stop_background(rig.env, rig.out) == 0);
}

void test_macos_start_while_the_supervisor_waits() {
    TempDir dir("macos-start-restarting");
    QuickSurviveWait survive;
    QuickStartWatch watch;
    const fs::path root = dir.path() / "root";
    fs::create_directories(root / "current/bin");
    fs::copy_file(g_fake_server, root / "current/bin/tona-server");
    Env env = Env::for_release(root.string());
    env.macos = true, env.no_systemd = true;
    env.state_dir = (dir.path() / "state").string();
    fs::create_directories(env.state_dir);
    std::ofstream(root / "current/bin/tona")
        << "#!/bin/sh\n[ \"$1 $2\" = \"start --foreground\" ] || exit 2\n"
        << "echo $$ > " << env.server_pid() << "\nexec " << (root / "current/bin/tona-server").string() << " 30\n";
    fs::permissions(root / "current/bin/tona", fs::perms::owner_all);
    std::ostringstream out;
    EXPECT(run_service_command(env, "start", out) == 0);
    const std::string first = ins::trim(ins::read_file(env.server_pid()));
    out.str("");
    EXPECT(run_service_command(env, "start", out) == 0 && out.str() == "already running\n");
    std::ofstream(env.server_restarting()) << "the server ended; it is started again\n";
    out.str("");
    EXPECT(run_service_command(env, "start", out) == 0 && !out.str().contains("already running"));
    EXPECT(ins::trim(ins::read_file(env.server_pid())) != first && !fs::exists(env.server_restarting()));
    wait_for_exit(static_cast<uint32_t>(std::stoul(first)));
    EXPECT(!ins::process_alive(static_cast<uint32_t>(std::stoul(first))));
    out.str("");
    EXPECT(run_service_command(env, "stop", out) == 0);
}
#endif

void test_names() {
    for (const char* n : {"tona", "tona.exe", "tona-server", "tona-server.exe"}) EXPECT(is_our_process_name(n));
    for (const char* n : {"", "sleep", "tona-server.exe.bak", "explorer.exe"}) EXPECT(!is_our_process_name(n));
}

}  // namespace

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
#ifndef _WIN32
    if (argc < 2) return std::fprintf(stderr, "usage: test_background FAKE_SERVER\n"), 2;
    g_fake_server = argv[1];
#endif
    return run("background", [] {
#ifndef _WIN32
        test_start_stop();
        test_stop_waits_while_the_port_is_silent();
        test_foreign_pid_is_never_ended();
        test_start_that_fails();
        test_start_that_fails_names_the_reason();
        test_windows_release_service_and_control();
        test_macos_start_stale_pid_identity_and_cleanup();
        test_start_while_the_supervisor_waits();
        test_macos_start_while_the_supervisor_waits();
#endif
        test_names();
    });
}
