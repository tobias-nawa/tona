// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for detached process spawning (installer/core/sys.h): env overrides, stdio redirection, and closed fd 0.
#ifndef _WIN32
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "base/io/httplib_include.h"
#include "core/service/port.h"
#include "core/sys.h"
#include "port_guard.h"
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

    unset_env("TONA_TEST_VAR");
    set_env("TONA_OVERRIDE", "parent-value");
    const uint32_t pid = in::spawn_detached(
        {script.string()}, {{"TONA_TEST_VAR", "hello-env"}, {"TONA_OVERRIDE", "child-override"}}, log.string());
    // Child-only env overrides must never leak into or overwrite the parent process environment.
    EXPECT(std::getenv("TONA_TEST_VAR") == nullptr);
    const char* parent_override = std::getenv("TONA_OVERRIDE");
    EXPECT(parent_override != nullptr && std::string(parent_override) == "parent-value");
    unset_env("TONA_OVERRIDE");
    EXPECT(pid > 0);
    EXPECT(wait_for_nonempty(done));
    const std::string logged = in::read_file(log.string());
    EXPECT(logged.contains("out:hello-env:child-override\n"));
    EXPECT(logged.contains("err:ok\n"));
    // Reap detached child if it is still our direct child
    for (int i = 0; i < 500 && in::process_alive(pid); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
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
    for (int i = 0; i < 500 && in::process_alive(pid); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    EXPECT(!in::process_alive(pid));
}
#else
void test_spawn_detached_env_isolation_win32() {
    TempDir tmp("sys-spawn-detached-win");
    const fs::path log = tmp.path() / "logs" / "child.log";
    unset_env("TONA_TEST_VAR");
    set_env("TONA_OVERRIDE", "parent-value");
    const uint32_t pid =
        in::spawn_detached({"cmd.exe", "/D", "/C", "echo out:%TONA_TEST_VAR%:%TONA_OVERRIDE%"},
                           {{"TONA_TEST_VAR", "hello-env"}, {"TONA_OVERRIDE", "child-override"}}, log.string());
    EXPECT(std::getenv("TONA_TEST_VAR") == nullptr);
    const char* parent_override = std::getenv("TONA_OVERRIDE");
    EXPECT(parent_override != nullptr && std::string(parent_override) == "parent-value");
    unset_env("TONA_OVERRIDE");
    EXPECT(pid > 0);
    EXPECT(wait_for_nonempty(log));
    for (int i = 0; i < 500 && in::process_alive(pid); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const std::string logged = in::read_file(log.string());
    EXPECT(logged.contains("out:hello-env:child-override"));
}
#endif

std::vector<std::u16string> split_u16_env_block(const std::vector<char16_t>& block) {
    std::vector<std::u16string> out;
    size_t i = 0;
    while (i < block.size() && block[i] != u'\0') {
        const size_t start = i;
        while (i < block.size() && block[i] != u'\0') i++;
        out.emplace_back(block.data() + start, i - start);
        if (i < block.size()) i++;
    }
    return out;
}

void test_win_utf16_env_block() {
    // Empty base and overrides must still produce a valid double-NUL-terminated block.
    const std::vector<char16_t> empty = in::build_win_utf16_env_block({}, {});
    EXPECT(empty.size() == 2 && empty[0] == u'\0' && empty[1] == u'\0');

    // Empty base with overrides produces sorted entries plus double-NUL terminator.
    const std::vector<char16_t> only_overrides =
        in::build_win_utf16_env_block({}, {{u"TONA_PORT", u"8662"}, {u"ALPHA", u"1"}});
    EXPECT(only_overrides.size() >= 2 && only_overrides[only_overrides.size() - 1] == u'\0' &&
           only_overrides[only_overrides.size() - 2] == u'\0');
    const std::vector<std::u16string> ov_items = split_u16_env_block(only_overrides);
    EXPECT(ov_items == std::vector<std::u16string>({u"ALPHA=1", u"TONA_PORT=8662"}));

    // ASCII case-insensitive override replaces old casing, preserves hidden =C: drive entries, and drops bad keys.
    const std::u16string nul_val(u"a\0b", 3);
    const std::vector<char16_t> merged = in::build_win_utf16_env_block(
        {u"=C:=C:\\work", u"Path=C:\\old", u"KEEP=1", u"=bad"},
        {{u"PATH", u"C:\\new"}, {u"extra", u"val"}, {u"", u"empty-key"}, {u"A=B", u"eq-key"}, {u"NUL", nul_val}});
    EXPECT(merged.size() >= 2 && merged[merged.size() - 1] == u'\0' && merged[merged.size() - 2] == u'\0');
    const std::vector<std::u16string> items = split_u16_env_block(merged);
    EXPECT(items.size() == 4);
    EXPECT(std::find(items.begin(), items.end(), u"=C:=C:\\work") != items.end());
    EXPECT(std::find(items.begin(), items.end(), u"PATH=C:\\new") != items.end());
    EXPECT(std::find(items.begin(), items.end(), u"Path=C:\\old") == items.end());
    EXPECT(std::find(items.begin(), items.end(), u"KEEP=1") != items.end());
    EXPECT(std::find(items.begin(), items.end(), u"extra=val") != items.end());
}

void test_probe_port_authenticated() {
    // Authenticated /status only (no /health): never send Authorization, even when api_key is passed
    {
        std::atomic<int> leaked_auth{0};
        httplib::Server svr;
        svr.Get("/status", [&](const httplib::Request& req, httplib::Response& res) {
            if (req.has_header("Authorization")) leaked_auth++;
            res.status = 401;
            res.set_content(R"({"error":"unauthorized"})", "application/json");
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
        EXPECT(in::probe_port(port, "secret-key") == in::PortState::Busy);
        EXPECT(leaked_auth.load() == 0);

        svr.stop();
        t.join();
    }
    // Loopback /status fallback (404 /health, unauthenticated /status): recognized as Ours without Authorization
    {
        std::atomic<int> saw_auth{0};
        httplib::Server svr;
        svr.Get("/status", [&](const httplib::Request& req, httplib::Response& res) {
            if (req.has_header("Authorization")) saw_auth++;
            res.set_content(R"({"ready":true})", "application/json");
        });
        const int port = svr.bind_to_any_port("127.0.0.1");
        EXPECT(port > 0);
        std::thread t([&] { svr.listen_after_bind(); });
        svr.wait_until_ready();

        EXPECT(in::probe_port(port) == in::PortState::Ours && saw_auth.load() == 0);
        EXPECT(in::probe_port(port, "secret-key") == in::PortState::Ours && saw_auth.load() == 0);

        svr.stop();
        t.join();
    }
}

void test_probe_port_health_and_foreign() {
    // Non-Tona server returning 404/405 on /health and 200 on /status must be Busy and never receive Authorization
    for (const int health_status : {404, 405}) {
        std::atomic<int> saw_auth{0};
        httplib::Server svr;
        svr.Get("/health", [&, health_status](const httplib::Request& req, httplib::Response& res) {
            if (req.has_header("Authorization")) saw_auth++;
            res.status = health_status;
        });
        svr.Get("/status", [&](const httplib::Request& req, httplib::Response& res) {
            if (req.has_header("Authorization")) saw_auth++;
            res.set_content(R"({"status":"ok"})", "application/json");
        });
        const int port = svr.bind_to_any_port("127.0.0.1");
        std::thread t([&] { svr.listen_after_bind(); });
        svr.wait_until_ready();
        EXPECT(in::probe_port(port) == in::PortState::Busy && saw_auth.load() == 0);
        EXPECT(in::probe_port(port, "secret-key") == in::PortState::Busy && saw_auth.load() == 0);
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

void test_probe_port_rejects_deep_and_oversized_json() {
    const std::string deep = std::string(2000, '[') + std::string(2000, ']');
    const std::string oversized = std::string(R"({"ready":true,"pad":")") + std::string(size_t(2) << 20, 'a') + R"("})";
    std::string health_body;
    std::string status_body;
    int health_code = 404;

    httplib::Server svr;
    svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        res.status = health_code;
        res.set_content(health_body, "application/json");
    });
    svr.Get("/status",
            [&](const httplib::Request&, httplib::Response& res) { res.set_content(status_body, "application/json"); });
    const int port = svr.bind_to_any_port("127.0.0.1");
    EXPECT(port > 0);
    std::thread t([&] { svr.listen_after_bind(); });
    svr.wait_until_ready();

    // Deeply nested and oversized /status responses (with 404 /health) are rejected safely as Busy
    health_code = 404;
    status_body = deep;
    EXPECT(in::probe_port(port) == in::PortState::Busy);
    status_body = oversized;
    EXPECT(in::probe_port(port) == in::PortState::Busy);

    // Deeply nested and oversized /health responses are rejected safely as Busy
    health_code = 200;
    health_body = deep;
    EXPECT(in::probe_port(port) == in::PortState::Busy);
    health_body = oversized;
    EXPECT(in::probe_port(port) == in::PortState::Busy);

    svr.stop();
    t.join();
}

#ifndef _WIN32
int loopback_socket() { return ::socket(AF_INET, SOCK_STREAM, 0); }

sockaddr_in loopback_addr(int port) {
    sockaddr_in a{};
    a.sin_family = AF_INET, a.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    return a;
}

// Listener on an ephemeral loopback port; returns the fd and sets port (-1 when the platform refuses).
int open_listener(int& port) {
    const int fd = loopback_socket();
    if (fd < 0) return -1;
    sockaddr_in a = loopback_addr(0);
    socklen_t len = sizeof a;
    if (::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || ::listen(fd, 4) != 0 ||
        ::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len) != 0) {
        ::close(fd);
        return -1;
    }
    port = ntohs(a.sin_port);
    return fd;
}

// A port whose server closed first leaves TIME_WAIT sockets behind; with no listener it is Free (#1388).
void test_probe_port_time_wait_is_free() {
    int port = 0;
    const int lfd = open_listener(port);
    if (lfd < 0) return;  // platform cannot create the state: skip
    const int cfd = loopback_socket();
    if (cfd < 0) {
        ::close(lfd);
        return;
    }
    const sockaddr_in a = loopback_addr(port);
    const bool connected = ::connect(cfd, reinterpret_cast<const sockaddr*>(&a), sizeof a) == 0;
    const int sfd = connected ? ::accept(lfd, nullptr, nullptr) : -1;
    if (sfd >= 0) ::close(sfd);  // the side that closes first enters TIME_WAIT
    ::close(cfd);
    ::close(lfd);
    if (sfd >= 0) EXPECT(in::probe_port(port) == in::PortState::Free);
}

// A listener that is not Tona (accepts, never answers) is Silent: taken, but it may only be slow.
void test_probe_port_plain_listener_is_busy() {
    int port = 0;
    const int lfd = open_listener(port);
    if (lfd < 0) return;
    EXPECT(in::probe_port(port) == in::PortState::Silent);
    ::close(lfd);
}
#endif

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
    // Explicit System32\cmd.exe path is preserved verbatim (and quoted when it contains spaces)
    EXPECT(
        in::format_cmd_run_cmdline(start_cmd, R"(C:\Windows\System32\cmd.exe)") ==
        R"(C:\Windows\System32\cmd.exe /D /S /C ""C:\Users\Jane Doe\AppData\Local\tona\current\bin\tona.exe" start --detach")");
    EXPECT(in::format_cmd_detached_cmdline(script, R"(C:\Win Dir\System32\cmd.exe)") ==
           std::string(R"("C:\Win Dir\System32\cmd.exe" /D /S /C ")") + script + "\"");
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

// One style of separators per system: the path the Windows setup shows never mixes "\\" and "/"
void test_display_path() {
    EXPECT(in::display_path("C:/Users/me/AppData/Local/tona/models", R"(C:\Users\me)", true) ==
           R"(~\AppData\Local\tona\models)");
    EXPECT(in::display_path(R"(C:\Users\me\AppData\Local\tona/models)", R"(C:\Users\me)", true) ==
           R"(~\AppData\Local\tona\models)");
    EXPECT(in::display_path(R"(D:\models/big)", R"(C:\Users\me)", true) == R"(D:\models\big)");
    EXPECT(in::display_path("/home/me/.local/bin", "/home/me", false) == "~/.local/bin");
    EXPECT(in::display_path("/home/me2/x", "/home/me", false) == "/home/me2/x");  // a sibling is not inside home
    EXPECT(in::display_path("/home/me", "/home/me", false) == "~");
    EXPECT(in::display_path("/data/a\\b", "", false) == "/data/a\\b");  // a backslash is a name character there
    EXPECT(in::with_separators("a/b\\c", true) == R"(a\b\c)");
}

int main() {
    return tona::test::guard("sys", [&] {
        return run("sys", [&] {
            use_real_port_probe();  // these tests open their own listeners on ephemeral ports
#ifndef _WIN32
            test_spawn_detached_env_and_stdio();
            test_spawn_detached_when_stdin_closed();
#else
            test_spawn_detached_env_isolation_win32();
#endif
            test_win_utf16_env_block();
            test_probe_port_authenticated();
            test_probe_port_health_and_foreign();
            test_probe_port_rejects_deep_and_oversized_json();
#ifndef _WIN32
            test_probe_port_time_wait_is_free();
            test_probe_port_plain_listener_is_busy();
#endif
            test_format_cmd_detached_cmdline();
            test_display_path();
        });
    });
}
