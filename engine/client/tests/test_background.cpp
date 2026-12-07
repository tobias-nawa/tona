// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The server as a background process of the user (client/background.h, the Windows way): start, a second start, stop,
// a pid file that names another program, and the process helpers it stands on (installer/core/sys.h). The fake tona is
// a script that becomes a copy of a fake server of ours (tests/fake_server.cpp) named tona-server, so the process
// carries the name the stop insists on.
#include <chrono>
#include <cstdio>
#include <thread>

#include "client/background.h"
#include "client/tests/client_testkit.h"
#include "core/port.h"
#include "core/sys.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;
namespace ins = tona::install;

namespace {

#ifndef _WIN32
// The program that stands for the server, the first argument of the test
const char* g_fake_server = nullptr;

struct Rig {
    TempDir dir{"background"};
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
        test_foreign_pid_is_never_ended();
        test_start_that_fails();
#endif
        test_names();
    });
}
