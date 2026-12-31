// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What `tona start` and `tona restart` say after the start command ran: the watch for the first sign of the server
// (it answers, or its process or unit is gone, or the wait is over). The answers of the server are the test's.
#ifndef _WIN32
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "base/json_safe.h"
#include "client/background.h"
#include "client/commands/service_cmd.h"
#include "client/tests/client_testkit.h"
#include "core/sys.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

struct Rig {
    TempDir dir;
    QuickStartWatch watch;
    std::string old_path;
    std::ostringstream out;

    explicit Rig(const std::string& name) : dir(name) {
        const fs::path bin = dir.path() / "fakebin";
        fs::create_directories(bin);
        std::ofstream(bin / "systemctl") << "#!/bin/sh\nexit 0\n";
        fs::permissions(bin / "systemctl", fs::perms::owner_all);
        old_path = std::getenv("PATH");
        ::setenv("PATH", (bin.string() + ":" + old_path).c_str(), 1);
        ::unsetenv("TONA_START_CMD");
        ::setenv("HOME", dir.path().c_str(), 1);
    }
    ~Rig() { ::setenv("PATH", old_path.c_str(), 1); }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;

    int run(const Env& env, const std::string& action) { return run_service_command(env, action, out); }
    fs::path root() const { return dir.path() / "root"; }

    // The Linux release with a systemd unit (a fake systemctl answers)
    Env unit_env() const {
        Env env = Env::for_release(root().string());
        env.macos = false, env.no_systemd = false;
        return env;
    }
    // The background server of macOS (a pid file and a log file); `tona_script` is the program it runs
    Env background_env(const std::string& tona_script) const {
        Env env = Env::for_release(root().string());
        env.macos = true, env.no_systemd = true;
        env.state_dir = (dir.path() / "state").string();
        fs::create_directories(root() / "current/bin"), fs::create_directories(env.state_dir);
        std::ofstream(root() / "current/bin/tona") << tona_script;
        fs::permissions(root() / "current/bin/tona", fs::perms::owner_all);
        return env;
    }
};

ServerView answer(const char* state_json) { return parse_status(tona::safe_json_parse(state_json), true, ""); }

// The server process ends during the start: the failure text has the error line of the log, the exit code is 1
void test_start_that_ends_is_reported_as_failed() {
    Rig rig("start-watch-ended");
    const Env env =
        rig.background_env("#!/bin/sh\necho $$ > " + (rig.dir.path() / "state/server.pid").string() +
                           "\necho 'Error: /home/u/models/m.gguf: file ends in the middle of the header'\nexit 1\n");
    start_watch().ended = nullptr;  // the real question: is the process of the pid file alive
    start_watch().wait = std::chrono::milliseconds(3000);
    EXPECT(rig.run(env, "start") == 1);
    const std::string text = rig.out.str();
    EXPECT(
        has(text, "the server did not start\nError: /home/u/models/m.gguf: file ends in the middle of the header\n"));
    EXPECT(has(text, "log: " + env.server_log()) && !has(text, "started on port"));
}

// The pid file is empty for a moment while the server writes it (truncate, then write): that moment is not "the process
// is gone". The failure still carries the error line, which the server writes only after the pid file is whole
void test_start_that_ends_after_a_half_written_pid_file_reports_the_error() {
    Rig rig("start-watch-half-pid");
    const std::string pid_file = (rig.dir.path() / "state/server.pid").string();
    const Env env = rig.background_env("#!/bin/sh\n: > " + pid_file + "\nsleep 1\necho $$ > " + pid_file +
                                       "\necho 'Error: file ends in the middle of the header'\nexit 1\n");
    start_watch().ended = nullptr;
    start_watch().wait = std::chrono::milliseconds(5000);
    EXPECT(rig.run(env, "start") == 1);
    EXPECT(has(rig.out.str(), "the server did not start\nError: file ends in the middle of the header\n"));
}

// The server answers with its load error before it ends (it lingers a few seconds so that tona can read it)
void test_start_with_a_load_error_is_failed() {
    Rig rig("start-watch-load-error");
    const Env env = rig.background_env("#!/bin/sh\necho $$ > " + (rig.dir.path() / "state/server.pid").string() + "\n");
    std::ofstream(env.server_log()) << "Error: file ends in the middle of the header\n";
    start_watch().status = [](const Env&) {
        return parse_status(tona::safe_json_parse(R"({"error": "file ends in the middle of the header"})"), true, "");
    };
    EXPECT(rig.run(env, "start") == 1 && has(rig.out.str(), "the server did not start\n"));
    EXPECT(has(rig.out.str(), "Error: file ends in the middle of the header") &&
           !has(rig.out.str(), "started on port"));
}

// The server answers "loading" first and reports its load error two questions later: the start failed. A first
// answer alone must not end the watch, because a file that cannot be read fails right after the server listens
void test_start_that_fails_while_loading_is_failed() {
    Rig rig("start-watch-fails-loading");
    const Env env = rig.unit_env();
    static int asked;
    asked = 0;
    start_watch().status = [](const Env&) {
        return answer(++asked < 3 ? R"({"ready": false, "state": "loading"})"
                                  : R"({"error": "file ends in the middle of the header"})");
    };
    EXPECT(rig.run(env, "start") == 1 && has(rig.out.str(), "the server did not start\n"));
    EXPECT(has(rig.out.str(), "file ends in the middle of the header") && !has(rig.out.str(), "started on port"));
}

// The server answers: loaded, the plain line; loading, the line says so
void test_start_that_answers_is_reported_as_started() {
    Rig rig("start-watch-answers");
    const Env env = rig.unit_env();
    start_watch().status = [](const Env&) { return answer(R"({"ready": true, "state": "loaded"})"); };
    EXPECT(rig.run(env, "start") == 0 && has(rig.out.str(), "started on port 8662\n"));
    EXPECT(!has(rig.out.str(), "loading"));
    rig.out.str("");
    start_watch().status = [](const Env&) { return answer(R"({"ready": false, "state": "loading"})"); };
    EXPECT(rig.run(env, "start") == 0 && has(rig.out.str(), "started on port 8662; the model is loading"));
    rig.out.str("");
    EXPECT(rig.run(env, "restart") == 0 && has(rig.out.str(), "started on port 8662; the model is loading"));
}

// Alive and not answering when the wait is over: good, the model loads; the wait is bounded, not the model's load time
void test_start_that_does_not_answer_yet_is_loading() {
    Rig rig("start-watch-silent");
    const Env env = rig.unit_env();
    int asked = 0;
    start_watch().status = [&asked](const Env&) { return ++asked, parse_status({}, false, ""); };
    start_watch().wait = std::chrono::milliseconds(200), start_watch().step = std::chrono::milliseconds(10);
    EXPECT(rig.run(env, "start") == 0 && has(rig.out.str(), "started on port 8662; the model is loading (progress"));
    EXPECT(asked >= 2 && asked <= 30);  // asked every step until the wait was over
}

}  // namespace

namespace {
const char* g_fake_server = nullptr;  // tests/fake_server.cpp, from the command line
}  // namespace

// A live server that rewrites its pid file (truncate, then write the pid) is never seen as gone, however often and
// however exactly the watch looks: the empty moment and the written moment must come from one read
void test_a_pid_file_that_is_rewritten_never_looks_gone() {
    Rig rig("start-watch-rewrite");
    // The stand-in server is a real program named like ours (a copy of tests/fake_server.cpp): the name of a process
    // that runs a script is the interpreter's on macOS, and a copy of a system binary is ended at its start there
    const Env env = rig.background_env("");
    fs::remove(env.launcher());
    std::error_code ec;
    fs::copy_file(g_fake_server, env.launcher(), fs::copy_options::overwrite_existing, ec);
    EXPECT(!ec);
    if (ec) return;
    fs::permissions(env.launcher(), fs::perms::owner_all);
    const uint32_t pid = tona::install::spawn_detached({env.launcher(), "30"}, {}, env.server_log());
    EXPECT(pid != 0);
    if (!pid) return;
    // Until the new process has run exec it still has the name of this test
    for (int i = 0; i < 500 && !is_our_process_name(tona::install::process_name(pid)); i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::atomic<bool> stop = false;
    std::thread writer([&] {
        while (!stop) {
            std::ofstream(env.server_pid()).close();  // truncated, empty
            std::ofstream(env.server_pid()) << pid << "\n";
        }
    });
    int gone = 0;
    std::string first_gone;  // what the pid file and the process looked like the first time it read Gone
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(700);
    while (std::chrono::steady_clock::now() < until)
        if (server_pid_state(env, std::chrono::milliseconds(5000)) == PidState::Gone && gone++ == 0)
            first_gone = "pid file '" + tona::install::read_file(env.server_pid()) + "', process name '" +
                         tona::install::process_name(pid) + "', alive " +
                         std::to_string(tona::install::process_alive(pid));
    stop = true;
    writer.join();
    tona::install::terminate_process(pid, 2000);
    if (gone != 0) std::fprintf(stderr, "read Gone %d times; first: %s\n", gone, first_gone.c_str());
    EXPECT(gone == 0);
}

int main(int argc, char** argv) {
    if (argc < 2) return std::fprintf(stderr, "usage: test_start_watch FAKE_SERVER\n"), 2;
    g_fake_server = argv[1];
    return run("start_watch", [] {
        test_a_pid_file_that_is_rewritten_never_looks_gone();
        test_start_that_ends_is_reported_as_failed();
        test_start_that_ends_after_a_half_written_pid_file_reports_the_error();
        test_start_with_a_load_error_is_failed();
        test_start_that_answers_is_reported_as_started();
        test_start_that_does_not_answer_yet_is_loading();
        test_start_that_fails_while_loading_is_failed();
    });
}
#else
int main() { return 0; }
#endif
