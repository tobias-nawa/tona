// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for detached process spawning (installer/core/sys.h): env overrides, stdio redirection, and closed fd 0.
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#include "base/io/httplib_include.h"
#include "core/port.h"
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

void test_probe_port_authenticated() {
    // Authenticated /status only (no /health): Busy without explicit key; 1-arg probe_port must never send API keys
    {
        std::atomic<int> leaked_auth{0};
        httplib::Server svr;
        svr.Get("/status", [&](const httplib::Request& req, httplib::Response& res) {
            if (req.get_header_value("Authorization") != "Bearer secret-key") {
                res.status = 401;
                res.set_content(R"({"error":"unauthorized"})", "application/json");
                return;
            }
            leaked_auth++;
            res.set_content(R"({"ready":true})", "application/json");
        });
        const int port = svr.bind_to_any_port("127.0.0.1");
        EXPECT(port > 0);
        std::thread t([&] { svr.listen_after_bind(); });
        svr.wait_until_ready();

        TempDir tmp("port-auth-key");
        const fs::path key_file = tmp.path() / "api-key";
        std::ofstream(key_file) << "secret-key\n";
        set_env("TONA_API_KEY_FILE", key_file.string().c_str());
        EXPECT(in::probe_port(port) == in::PortState::Busy);
        EXPECT(leaked_auth.load() == 0);
        unset_env("TONA_API_KEY_FILE");

        EXPECT(in::probe_port(port, "") == in::PortState::Busy);
        EXPECT(in::probe_port(port, "secret-key") == in::PortState::Ours);
        EXPECT(leaked_auth.load() == 1);

        svr.stop();
        t.join();
    }
}

void test_probe_port_health_and_foreign() {
    // Non-Tona server returning 200 on /status must be Busy and must never receive an Authorization header
    {
        std::atomic<int> saw_auth{0};
        httplib::Server svr;
        svr.Get("/health", [&](const httplib::Request& req, httplib::Response& res) {
            if (req.has_header("Authorization")) saw_auth++;
            res.status = 404;
        });
        svr.Get("/status", [&](const httplib::Request& req, httplib::Response& res) {
            if (req.has_header("Authorization")) saw_auth++;
            res.set_content(R"({"status":"ok"})", "application/json");
        });
        const int port = svr.bind_to_any_port("127.0.0.1");
        std::thread t([&] { svr.listen_after_bind(); });
        svr.wait_until_ready();
        EXPECT(in::probe_port(port) == in::PortState::Busy && saw_auth.load() == 0);
        EXPECT(in::probe_port(port, "secret-key") == in::PortState::Busy);
        svr.stop();
        t.join();
    }
    // Unauthenticated /health recognizes tona-server without sending Authorization and rejects generic {"status":"ok"}
    {
        std::atomic<int> saw_auth{0};
        httplib::Server svr;
        svr.Get("/status", [](const httplib::Request&, httplib::Response& res) { res.status = 401; });
        svr.Get("/health", [&](const httplib::Request& req, httplib::Response& res) {
            if (req.has_header("Authorization")) saw_auth++;
            res.set_content(R"({"status":"ok","state":"loaded","model":"coder","n_ctx":65536})", "application/json");
        });
        const int port = svr.bind_to_any_port("127.0.0.1");
        std::thread t([&] { svr.listen_after_bind(); });
        svr.wait_until_ready();
        EXPECT(in::probe_port(port) == in::PortState::Ours && saw_auth.load() == 0);
        EXPECT(in::probe_port(port, "secret-key") == in::PortState::Ours && saw_auth.load() == 0);
        svr.stop();
        t.join();
    }
    {
        httplib::Server svr;
        svr.Get("/status", [](const httplib::Request&, httplib::Response& res) { res.status = 401; });
        svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
            res.set_content(R"({"status":"ok"})", "application/json");
        });
        const int port = svr.bind_to_any_port("127.0.0.1");
        std::thread t([&] { svr.listen_after_bind(); });
        svr.wait_until_ready();
        EXPECT(in::probe_port(port, "") == in::PortState::Busy);
        svr.stop();
        t.join();
    }
}

void test_format_cmd_detached_cmdline() {
    const std::string script =
        R"(ping -n 4 127.0.0.1 >NUL & rmdir /s /q "C:\Users\Jane Doe\AppData\Local\tona\versions" & rmdir "C:\Users\Jane Doe\AppData\Local\tona")";
    const std::string raw = in::format_cmd_detached_cmdline(script);
    EXPECT(raw == std::string("cmd.exe /D /S /C \"") + script + "\"");
    // cmd.exe /S /C strips only outer quotes and treats \" literally, so embedded path quotes must stay unescaped
    EXPECT(!raw.contains("\\\""));
    EXPECT(raw.contains(R"(rmdir /s /q "C:\Users\Jane Doe\AppData\Local\tona\versions")"));
    EXPECT(in::join_win_cmdline({"cmd.exe", "/S", "/C", script}).contains("\\\""));

    // format_cmd_run_cmdline wraps quoted paths safely for install::run() without doubling outer quotes
    const std::string start_cmd =
        in::quote_cmd_arg(R"(C:\Users\Jane Doe\AppData\Local\tona\current\bin\tona.exe)") + " start --detach";
    EXPECT(in::format_cmd_run_cmdline(start_cmd) ==
           R"(cmd.exe /D /S /C ""C:\Users\Jane Doe\AppData\Local\tona\current\bin\tona.exe" start --detach")");
    EXPECT(in::quote_cmd_arg("a\"b\r\nc") == "\"abc\"");
#ifndef _WIN32
    // Direct run_process bypasses the shell: spaces, $, and % stay literal
    const in::RunResult pr = in::run_process({"/bin/sh", "-c", "printf '%s' \"$1\"", "_", "a b %PATH% $HOME"});
    EXPECT(pr.status == 0 && pr.out == "a b %PATH% $HOME");
#else
    TempDir tmp("sys-cmd-detached");
    const fs::path marker_dir = tmp.path() / "dir with spaces";
    fs::create_directories(marker_dir);
    const fs::path marker = marker_dir / "done.txt";
    const std::string win_script = "echo ok > \"" + in::native_path(marker.string()) + "\"";
    EXPECT(in::spawn_cmd_detached(win_script) > 0);
    EXPECT(wait_for_nonempty(marker));
#endif
}

}  // namespace

int main() {
    return tona::test::guard("sys", [&] {
        return run("sys", [&] {
#ifndef _WIN32
            test_spawn_detached_env_and_stdio();
            test_spawn_detached_when_stdin_closed();
#endif
            test_probe_port_authenticated();
            test_probe_port_health_and_foreign();
            test_format_cmd_detached_cmdline();
        });
    });
}
