// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for `tona app` IPv6 loopback URLs, --host launch routing, and stdout QR/LAN forwarding.
#ifndef _WIN32
#include <unistd.h>
#endif

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "client/commands/app_cmd.h"
#include "client/tests/client_testkit.h"
#include "client/window/window.h"
#include "testing/test_support.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

void touch_file(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << content;
}

std::string read_file_from_start(std::FILE* f) {
    std::fflush(f);
    if (std::fseek(f, 0, SEEK_SET) != 0) return {};
    std::string out;
    char buf[256];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    return out;
}

void test_ipv6_loopback_urls() {
    using namespace window;

    EXPECT(is_allowed_loopback_url("http://[::1]:8667"));
    EXPECT(is_allowed_loopback_url("http://[::1]:8667/"));
    EXPECT(is_allowed_loopback_url("http://[::1]:8667/#token=v6sample"));
    EXPECT(is_allowed_loopback_url("https://[::1]:8667"));
    EXPECT(is_allowed_loopback_url("https://[::1]:8667/#token=v6tls"));
    EXPECT(is_allowed_loopback_url("http://[::1]:1/?mode=chat"));
    EXPECT(is_allowed_loopback_url("https://[::1]:65535/notes"));

    EXPECT(!is_allowed_loopback_url("http://[::1]"));
    EXPECT(!is_allowed_loopback_url("http://[::1]:0/"));
    EXPECT(!is_allowed_loopback_url("http://[::1]:65536/"));
    EXPECT(!is_allowed_loopback_url("http://[::1]:8667@evil.example/"));
    EXPECT(!is_allowed_loopback_url("http://[::2]:8667/"));
    EXPECT(!is_allowed_loopback_url("http://[2001:db8::1]:8667/"));

    const std::string_view origin = "http://[::1]:8667/#token=secret";
    EXPECT(is_same_loopback_origin("http://[::1]:8667/chat", origin));
    EXPECT(!is_same_loopback_origin("https://[::1]:8667/chat", origin));
    EXPECT(!is_same_loopback_origin("http://127.0.0.1:8667/chat", origin));
    EXPECT(!is_same_loopback_origin("http://[::1]:8668/chat", origin));
    EXPECT(classify_navigation("http://[::1]:8667/settings", origin) == NavAction::Allow);
    EXPECT(classify_navigation("http://127.0.0.1:8667/", origin) == NavAction::OpenExternal);

    const auto ok_http = parse_sign_in_line("Sign in: http://[::1]:8667/#token=v6ok\r\n");
    EXPECT(ok_http.has_value() && *ok_http == "http://[::1]:8667/#token=v6ok");
    const auto ok_https = parse_sign_in_line("Sign in: https://[::1]:8667/#token=v6tls\n");
    EXPECT(ok_https.has_value() && *ok_https == "https://[::1]:8667/#token=v6tls");
}

void test_host_flag_launch_mode() {
    using namespace window;
    const DisplayEnv x11{.is_linux = true, .has_display = true};
    const DisplayEnv desktop{.is_linux = false};

    // Loopback and unspecified hosts stay in native mode
    for (const char* local : {"127.0.0.1", "127.0.0.2", "127.255.255.254", "::1", "[::1]", "localhost", "LOCALHOST",
                              "0.0.0.0", "::", "[::]", "", " 127.0.0.1\t"}) {
        EXPECT(select_launch_mode({"--host", local}, x11) == LaunchMode::Native);
        EXPECT(select_launch_mode({"-host", local}, desktop) == LaunchMode::Native);
        EXPECT(select_launch_mode({std::string("--host=") + local}, x11) == LaunchMode::Native);
        EXPECT(select_launch_mode({std::string("-host=") + local}, desktop) == LaunchMode::Native);
    }

    // Dangling --host without a value does not crash or route to browser
    EXPECT(select_launch_mode({"--host"}, x11) == LaunchMode::Native);

    // Non-loopback and malformed hosts route to Browser so tona-app handles them instead of failing loopback check
    for (const char* remote : {"192.168.1.50", "10.0.0.5", "2001:db8::1", "example.com", "127.0.0.1.evil.com",
                               "127.256.0.1", "127.0.0", "127.0.0.1000", "127.a.0.1", "127.0.0.1x"}) {
        EXPECT(select_launch_mode({"--host", remote}, x11) == LaunchMode::Browser);
        EXPECT(select_launch_mode({"-host", remote}, desktop) == LaunchMode::Browser);
        EXPECT(select_launch_mode({std::string("--host=") + remote}, x11) == LaunchMode::Browser);
        EXPECT(select_launch_mode({std::string("-host=") + remote}, desktop) == LaunchMode::Browser);
    }

    // Precedence matches --tls-cert: help/version -> Passthrough, server-only/no-open -> Headless, last --host wins
    EXPECT(select_launch_mode({"--host", "192.168.1.50", "--server-only"}, x11) == LaunchMode::Headless);
    EXPECT(select_launch_mode({"--host=192.168.1.50", "--no-open"}, x11) == LaunchMode::Headless);
    EXPECT(select_launch_mode({"--host", "192.168.1.50", "--help"}, x11) == LaunchMode::Passthrough);
    EXPECT(select_launch_mode({"--host", "192.168.1.50", "--host", "127.0.0.1"}, x11) == LaunchMode::Native);
    EXPECT(select_launch_mode({"--host=127.0.0.1", "--host=192.168.1.50"}, x11) == LaunchMode::Browser);
}

void test_forward_and_drain_helpers() {
    std::FILE* out = std::tmpfile();
    EXPECT(out != nullptr);
    EXPECT(!detail::forward_non_signin_line("", out));
    EXPECT(!detail::forward_non_signin_line("Phone / LAN: http://192.168.1.50:8667\n", nullptr));
    EXPECT(!detail::forward_non_signin_line("Sign in: http://127.0.0.1:8667/#token=secret\n", out));
    EXPECT(detail::forward_non_signin_line("Phone / LAN: http://192.168.1.50:8667/#token=pair1\n", out));
    EXPECT(detail::forward_non_signin_line("\xe2\x96\x80\xe2\x96\x84\xe2\x96\x88 \n", out));
    const std::string direct = read_file_from_start(out);
    std::fclose(out);
    EXPECT(has(direct, "Phone / LAN: http://192.168.1.50:8667/#token=pair1\n"));
    EXPECT(has(direct, "\xe2\x96\x80\xe2\x96\x84\xe2\x96\x88 \n"));
    EXPECT(!has(direct, "secret") && !has(direct, "Sign in:"));

    // drain_stream_lines forwards long lines and EOF tail while never leaking a long Sign in: line
    detail::drain_stream_lines(nullptr, nullptr);
    std::FILE* in = std::tmpfile();
    std::FILE* drained = std::tmpfile();
    EXPECT(in != nullptr && drained != nullptr);
    const std::string long_secret_line = "Sign in: http://127.0.0.1:8667/#token=" + std::string(1400, 'S') + "\n";
    const std::string long_qr_line = std::string(1200, '#') + "\n";
    const std::string input = "Phone / LAN: http://192.168.1.50:8667/#token=pair2\n" + long_secret_line + long_qr_line +
                              "Single-use pairing link (no newline)";
    std::fwrite(input.data(), 1, input.size(), in);
    EXPECT(std::fseek(in, 0, SEEK_SET) == 0);
    detail::drain_stream_lines(in, drained);
    const std::string got = read_file_from_start(drained);
    std::fclose(in);
    std::fclose(drained);

    EXPECT(has(got, "Phone / LAN: http://192.168.1.50:8667/#token=pair2\n"));
    EXPECT(has(got, long_qr_line));
    EXPECT(has(got, "Single-use pairing link (no newline)"));
    EXPECT(!has(got, "Sign in:") && !has(got, "SSSS"));
}

#ifndef _WIN32
class StdoutCapture {
public:
    explicit StdoutCapture(fs::path file) : file_(std::move(file)) {
        std::fflush(stdout);
        saved_fd_ = ::dup(::fileno(stdout));
        if (FILE* tmp = std::fopen(file_.string().c_str(), "wb")) {
            ::dup2(::fileno(tmp), ::fileno(stdout));
            std::fclose(tmp);
        }
    }

    ~StdoutCapture() { finish(); }

    StdoutCapture(const StdoutCapture&) = delete;
    StdoutCapture& operator=(const StdoutCapture&) = delete;

    std::string finish() {
        if (saved_fd_ >= 0) {
            std::fflush(stdout);
            ::dup2(saved_fd_, ::fileno(stdout));
            ::close(saved_fd_);
            saved_fd_ = -1;
        }
        return read_text(file_.string());
    }

private:
    fs::path file_;
    int saved_fd_ = -1;
};

void test_native_lan_qr_forwarding_and_host_routing() {
    TempDir dir("app-cli-lan-host");
    const fs::path bin_dir = dir.path() / "bin";
    const fs::path self_exe = bin_dir / "tona";
    const fs::path app_exe = bin_dir / "tona-app";
    const fs::path args_log = dir.path() / "args.log";
    const Env env = Env::for_release(dir.path().string());

    // 1. Native mode with --lan --qr forwards Phone / LAN and QR block while keeping master Sign in: out of stdout
    touch_file(app_exe,
               "#!/bin/sh\n"
               "echo 'tona-app on 0.0.0.0:8668 (http://192.168.1.50:8668), engine http://127.0.0.1:8662'\n"
               "echo 'Sign in: http://127.0.0.1:8668/#token=mastersecret'\n"
               "echo 'Phone / LAN: http://192.168.1.50:8668/#token=paironce'\n"
               "printf '\\342\\226\\200\\342\\226\\204\\342\\226\\210\\n'\n"
               "echo 'Single-use pairing link (expires in 5 min).'\n"
               "echo 'Sign in: http://127.0.0.1:8668/#token=secondsecret'\n"
               "exit 0\n");
    fs::permissions(app_exe, fs::perms::owner_all);

    std::string seen_url;
    AppRuntime rt;
    rt.display = window::DisplayEnv{.is_linux = true, .has_display = true};
    const fs::path stdout_log = dir.path() / "stdout.log";
    rt.open_window = [&](const window::Spec& spec, std::string&) {
        seen_url = spec.url;
        // A closed window ends tona-app. The window stays open until the lines after "Sign in:" are forwarded, at
        // most 5 s: closing at once would end the script before it prints them on a slow machine.
        for (int i = 0; i < 500 && !has(read_text(stdout_log.string()), "Single-use pairing link"); i++)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return window::Result::Closed;
    };
    std::ostringstream err;
    StdoutCapture cap(stdout_log);
    EXPECT(run_app_command_with(env, {"--lan", "--qr"}, err, self_exe, rt) == 0);
    const std::string out = cap.finish();
    EXPECT(seen_url == "http://127.0.0.1:8668/#token=mastersecret");
    EXPECT(has(out, "tona-app on 0.0.0.0:8668"));
    EXPECT(has(out, "Phone / LAN: http://192.168.1.50:8668/#token=paironce\n"));
    EXPECT(has(out, "\xe2\x96\x80\xe2\x96\x84\xe2\x96\x88\n"));
    EXPECT(has(out, "Single-use pairing link"));
    EXPECT(!has(out, "mastersecret") && !has(out, "secondsecret") && !has(out, "Sign in:"));

    // 2. Native mode accepts IPv6 loopback --host ::1
    touch_file(app_exe, "#!/bin/sh\necho 'Sign in: http://[::1]:8668/#token=v6token'\nexit 0\n");
    fs::permissions(app_exe, fs::perms::owner_all);
    seen_url.clear();
    EXPECT(run_app_command_with(env, {"--host", "::1"}, err, self_exe, rt) == 0);
    EXPECT(seen_url == "http://[::1]:8668/#token=v6token");

    // 3. Non-loopback --host routes to Browser mode instead of invoking open_window
    touch_file(app_exe, "#!/bin/sh\necho \"$*\" > \"" + args_log.string() + "\"\n");
    fs::permissions(app_exe, fs::perms::owner_all);
    bool window_called = false;
    rt.open_window = [&](const window::Spec&, std::string&) {
        window_called = true;
        return window::Result::Closed;
    };
    EXPECT(run_app_command_with(env, {"--host", "192.168.1.50"}, err, self_exe, rt) == 0);
    EXPECT(!window_called);
    EXPECT(read_text(args_log.string()) == "--open --host 192.168.1.50\n");
}
#endif

}  // namespace

int main() {
    return run("client_app_cli", [] {
        test_ipv6_loopback_urls();
        test_host_flag_launch_mode();
        test_forward_and_drain_helpers();
#ifndef _WIN32
        test_native_lan_qr_forwarding_and_host_routing();
#endif
    });
}
