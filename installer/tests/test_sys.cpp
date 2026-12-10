// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for detached process spawning (installer/core/sys.h): env overrides, stdio redirection, and closed fd 0.
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#include "core/sys.h"
#include "testing/test_support.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

bool wait_for_nonempty(const fs::path& p, int timeout_ms = 5000) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < end) {
        std::error_code ec;
        if (fs::exists(p, ec) && !ec && fs::file_size(p, ec) > 0 && !ec) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return false;
}

#ifndef _WIN32
void test_spawn_detached_env_and_stdio() {
    TempDir tmp("sys-spawn-detached");
    const fs::path script = tmp.path() / "worker.sh";
    const fs::path log = tmp.path() / "logs" / "child.log";
    const fs::path done = tmp.path() / "done.txt";
    {
        std::ofstream out(script);
        out << "#!/bin/sh\n"
            << "printf 'out:%s:%s\\n' \"$TONA_TEST_VAR\" \"$TONA_OVERRIDE\"\n"
            << "printf 'err:ok\\n' >&2\n"
            << "printf 'done\\n' > \"" << done.string() << "\"\n";
    }
    fs::permissions(script, fs::perms::owner_all);

    set_env("TONA_OVERRIDE", "parent-value");
    const uint32_t pid = in::spawn_detached(
        {script.string()}, {{"TONA_TEST_VAR", "hello-env"}, {"TONA_OVERRIDE", "child-override"}}, log.string());
    unset_env("TONA_OVERRIDE");
    EXPECT(pid > 0);
    EXPECT(wait_for_nonempty(done));
    const std::string logged = in::read_file(log.string());
    EXPECT(logged.contains("out:hello-env:child-override\n"));
    EXPECT(logged.contains("err:ok\n"));
    // Reap detached child if it is still our direct child
    for (int i = 0; i < 100 && in::process_alive(pid); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    EXPECT(!in::process_alive(pid));
}

// Verify open() landing directly on fd 0 still clears FD_CLOEXEC and redirects stdout/stderr cleanly.
void test_spawn_detached_when_stdin_closed() {
    TempDir tmp("sys-spawn-closed-stdin");
    const fs::path script = tmp.path() / "worker.sh";
    const fs::path log = tmp.path() / "child.log";
    const fs::path done = tmp.path() / "done.txt";
    {
        std::ofstream out(script);
        out << "#!/bin/sh\n"
            << "if read -r _line; then echo 'unexpected-data'; else echo 'eof-stdin'; fi\n"
            << "echo \"env=$TONA_CLOSED_FD0\" >&2\n"
            << "echo ok > \"" << done.string() << "\"\n";
    }
    fs::permissions(script, fs::perms::owner_all);

    const int saved_stdin = ::dup(STDIN_FILENO);
    EXPECT(saved_stdin >= 0);
    ::close(STDIN_FILENO);
    const uint32_t pid = in::spawn_detached({script.string()}, {{"TONA_CLOSED_FD0", "yes"}}, log.string());
    ::dup2(saved_stdin, STDIN_FILENO);
    ::close(saved_stdin);

    EXPECT(pid > 0);
    EXPECT(wait_for_nonempty(done));
    const std::string logged = in::read_file(log.string());
    EXPECT(logged.contains("eof-stdin\n"));
    EXPECT(logged.contains("env=yes\n"));
    for (int i = 0; i < 100 && in::process_alive(pid); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    EXPECT(!in::process_alive(pid));
}
#endif

}  // namespace

int main() {
    return tona::test::guard("sys", [&] {
        return run("sys", [&] {
#ifndef _WIN32
            test_spawn_detached_env_and_stdio();
            test_spawn_detached_when_stdin_closed();
#endif
        });
    });
}
