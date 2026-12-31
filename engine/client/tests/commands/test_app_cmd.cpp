// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for `tona app`: binary discovery, argument forwarding, native window lifecycle, and browser fallback.
#ifndef _WIN32
#include <csignal>
#endif

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "client/commands/app_cmd.h"
#include "client/commands/browser_open.h"
#include "client/tests/client_testkit.h"
#include "core/sys.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

void touch_file(const fs::path& p, const std::string& content = "stub") {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << content;
}

void test_find_app_binary() {
    const std::string app_name = tona::install::exe_name("tona-app");
    TempDir dir("app-cmd-find");

    // 1. Sibling next to self_exe wins over release and checkout paths
    const fs::path flat = dir.path() / "flat";
    const fs::path self_flat = flat / tona::install::exe_name("tona");
    const fs::path sibling_app = flat / app_name;
    touch_file(self_flat);
    touch_file(sibling_app);
    const Env empty_release = Env::for_release((dir.path() / "missing-root").string());
    const auto found_sibling = find_app_binary(empty_release, self_flat);
    EXPECT(found_sibling.has_value() && *found_sibling == sibling_app);

    // 2. Release install: <root>/current/bin/tona-app when self_exe has no sibling
    const fs::path rel_root = dir.path() / "release";
    const fs::path rel_app = rel_root / "current" / "bin" / app_name;
    touch_file(rel_app);
    const fs::path lone_self = dir.path() / "elsewhere" / tona::install::exe_name("tona");
    const Env rel_env = Env::for_release(rel_root.string());
    const auto found_rel = find_app_binary(rel_env, lone_self);
    EXPECT(found_rel.has_value() && *found_rel == rel_app);

    // 3. Checkout: <repo>/work/build/app/tona-app
    const fs::path repo = dir.path() / "checkout";
    const fs::path built_app = repo / "work" / "build" / "app" / app_name;
    touch_file(built_app);
    const Env co_env = Env::for_checkout(repo.string());
    const auto found_co = find_app_binary(co_env, lone_self);
    EXPECT(found_co.has_value() && *found_co == built_app);

    // 4. Directory with the same name is ignored; missing binary returns nullopt
    const fs::path dir_only = dir.path() / "dir-only";
    fs::create_directories(dir_only / app_name);
    const Env missing_rel = Env::for_release((dir.path() / "none-rel").string());
    const Env missing_co = Env::for_checkout((dir.path() / "none-co").string());
    EXPECT(!find_app_binary(missing_rel, dir_only / "tona").has_value());
    EXPECT(!find_app_binary(missing_co, lone_self).has_value());
    EXPECT(!find_app_binary(Env{}, {}).has_value());
}

void test_build_app_args() {
    EXPECT((build_app_args({}) == std::vector<std::string>{"--open"}));
    EXPECT((build_app_args({"--port", "8668"}) == std::vector<std::string>{"--open", "--port", "8668"}));
    EXPECT((build_app_args({"--browser", "--port", "8668"}) == std::vector<std::string>{"--open", "--port", "8668"}));
    EXPECT((build_app_args({"-browser"}) == std::vector<std::string>{"--open"}));
    EXPECT(build_app_args({"--no-open"}).empty());
    EXPECT((build_app_args({"--no-open", "--port", "8668"}) == std::vector<std::string>{"--port", "8668"}));
    EXPECT((build_app_args({"--port", "8668", "-no-open"}) == std::vector<std::string>{"--port", "8668"}));
    EXPECT((build_app_args({"--server-only", "--lan"}) == std::vector<std::string>{"--server-only", "--lan"}));
    EXPECT((build_app_args({"--server-only", "--lan", "--port", "8668"}, window::LaunchMode::Headless) ==
            std::vector<std::string>{"--server-only", "--lan", "--port", "8668"}));
    EXPECT((build_app_args({"--open"}) == std::vector<std::string>{"--open"}));
    EXPECT((build_app_args({"-open", "--port", "8668"}) == std::vector<std::string>{"-open", "--port", "8668"}));
    EXPECT((build_app_args({"--open=false"}) == std::vector<std::string>{"--open=false"}));
    EXPECT((build_app_args({"-open=true"}) == std::vector<std::string>{"-open=true"}));
    EXPECT((build_app_args({"url"}) == std::vector<std::string>{"url"}));
    EXPECT((build_app_args({"url", "--port", "8668"}) == std::vector<std::string>{"url", "--port", "8668"}));
    EXPECT((build_app_args({"--help"}) == std::vector<std::string>{"--help"}));
    EXPECT((build_app_args({"-h"}) == std::vector<std::string>{"-h"}));
    EXPECT((build_app_args({"-help"}) == std::vector<std::string>{"-help"}));
    EXPECT((build_app_args({"--port", "8668", "--help"}) == std::vector<std::string>{"--port", "8668", "--help"}));

    EXPECT((build_app_args({}, window::LaunchMode::Native) == std::vector<std::string>{"--print-url"}));
    EXPECT((build_app_args({"--port", "8668"}, window::LaunchMode::Native) ==
            std::vector<std::string>{"--print-url", "--port", "8668"}));
    EXPECT((build_app_args({"--print-url", "--port", "8668"}, window::LaunchMode::Native) ==
            std::vector<std::string>{"--print-url", "--port", "8668"}));

    // Non-default engine URL is forwarded unless the user explicitly specified --engine / -engine
    const std::string custom = "http://127.0.0.1:8665";
    EXPECT((build_app_args({}, window::LaunchMode::Browser, custom) ==
            std::vector<std::string>{"--open", "--engine", custom}));
    EXPECT((build_app_args({"--port", "8668"}, window::LaunchMode::Native, custom) ==
            std::vector<std::string>{"--print-url", "--engine", custom, "--port", "8668"}));
    EXPECT((build_app_args({"--no-open"}, window::LaunchMode::Headless, custom) ==
            std::vector<std::string>{"--engine", custom}));
    EXPECT((build_app_args({"--engine", "http://127.0.0.1:9000"}, window::LaunchMode::Browser, custom) ==
            std::vector<std::string>{"--open", "--engine", "http://127.0.0.1:9000"}));
    EXPECT((build_app_args({"--engine=http://127.0.0.1:9000"}, window::LaunchMode::Browser, custom) ==
            std::vector<std::string>{"--open", "--engine=http://127.0.0.1:9000"}));
    EXPECT((build_app_args({"-engine", "http://127.0.0.1:9000"}, window::LaunchMode::Native, custom) ==
            std::vector<std::string>{"--print-url", "-engine", "http://127.0.0.1:9000"}));
    EXPECT((build_app_args({"url"}, window::LaunchMode::UrlOnly, custom) == std::vector<std::string>{"url"}));
    EXPECT((build_app_args({"backup", "verify", "a.zip"}, window::LaunchMode::Passthrough, custom) ==
            std::vector<std::string>{"backup", "verify", "a.zip"}));
}

void test_run_app_command_missing() {
    TempDir dir("app-cmd-missing");
    const fs::path fake_self = dir.path() / "bin" / tona::install::exe_name("tona");

    std::ostringstream rel_err;
    const Env rel = Env::for_release((dir.path() / "no-release").string());
    EXPECT(run_app_command(rel, {}, rel_err, fake_self) == 1);
    EXPECT(has(rel_err.str(), "tona-app not found next to tona") && has(rel_err.str(), "tona update"));

    std::ostringstream co_err;
    const Env co = Env::for_checkout((dir.path() / "no-checkout").string());
    EXPECT(run_app_command(co, {}, co_err, fake_self) == 1);
    EXPECT(has(co_err.str(), "tona-app is not built yet") && has(co_err.str(), "just app"));
}

#ifndef _WIN32
void test_run_app_command_posix_exec() {
    TempDir dir("app-cmd-exec");
    const fs::path bin_dir = dir.path() / "bin";
    const fs::path self_exe = bin_dir / "tona";
    const fs::path app_exe = bin_dir / "tona-app";
    const fs::path log_file = dir.path() / "args.log";
    touch_file(app_exe, "#!/bin/sh\necho \"$*\" > \"" + log_file.string() + "\"\nexit \"${FAKE_EXIT:-0}\"\n");
    fs::permissions(app_exe, fs::perms::owner_all);

    const Env env = Env::for_release(dir.path().string());
    AppRuntime headless;
    headless.display = window::DisplayEnv{.is_linux = true};
    std::ostringstream err;

    EXPECT(run_app_command_with(env, {"--port", "8668"}, err, self_exe, headless) == 0);
    EXPECT(read_text(log_file.string()) == "--open --port 8668\n");

    EXPECT(run_app_command_with(env, {"--browser", "--port", "8668"}, err, self_exe,
                                AppRuntime{.display = window::DisplayEnv{.is_linux = true, .has_display = true}}) == 0);
    EXPECT(read_text(log_file.string()) == "--open --port 8668\n");

    EXPECT(run_app_command_with(env, {"--no-open", "--port", "8668"}, err, self_exe, headless) == 0);
    EXPECT(read_text(log_file.string()) == "--port 8668\n");

    EXPECT(run_app_command_with(env, {"--server-only", "--lan"}, err, self_exe,
                                AppRuntime{.display = window::DisplayEnv{.is_linux = true, .has_display = true}}) == 0);
    EXPECT(read_text(log_file.string()) == "--server-only --lan\n");

    EXPECT(run_app_command_with(env, {"url"}, err, self_exe, headless) == 0);
    EXPECT(read_text(log_file.string()) == "url\n");

    EXPECT(run_app_command_with(env, {"backup", "verify", "a.zip"}, err, self_exe, headless) == 0);
    EXPECT(read_text(log_file.string()) == "backup verify a.zip\n");

    // Non-default env.port forwards --engine <env.url()> unless already passed
    Env custom_port_env = env;
    custom_port_env.port = 8665;
    EXPECT(run_app_command_with(custom_port_env, {"--port", "8668"}, err, self_exe, headless) == 0);
    EXPECT(read_text(log_file.string()) == "--open --engine http://127.0.0.1:8665 --port 8668\n");
    EXPECT(run_app_command_with(custom_port_env, {"--engine", "http://127.0.0.1:9000"}, err, self_exe, headless) == 0);
    EXPECT(read_text(log_file.string()) == "--open --engine http://127.0.0.1:9000\n");

    // Propagates non-zero exit code from tona-app
    touch_file(app_exe, "#!/bin/sh\nexit 42\n");
    fs::permissions(app_exe, fs::perms::owner_all);
    EXPECT(run_app_command_with(env, {}, err, self_exe, headless) == 42);
}

void test_run_app_command_native_lifecycle() {
    TempDir dir("app-cmd-native");
    const fs::path bin_dir = dir.path() / "bin";
    const fs::path self_exe = bin_dir / "tona";
    const fs::path app_exe = bin_dir / "tona-app";
    const fs::path log_file = dir.path() / "args.log";
    const fs::path term_file = dir.path() / "term.log";
    // Short sleeps: a shell may take a signal that arrives just before `wait` only when the wait ends
    touch_file(app_exe,
               "#!/bin/sh\n"
               "trap 'echo term > \"" +
                   term_file.string() +
                   "\"; exit 0' TERM\n"
                   "echo \"$*\" > \"" +
                   log_file.string() +
                   "\"\n"
                   "echo 'tona-app on http://127.0.0.1:8668, engine http://127.0.0.1:8662'\n"
                   "echo 'Sign in: http://127.0.0.1:8668/#token=deadbeef'\n"
                   "while :; do sleep 0.05 >/dev/null 2>&1; done\n");
    fs::permissions(app_exe, fs::perms::owner_all);

    const Env env = Env::for_release(dir.path().string());
    std::string seen_url;
    AppRuntime rt;
    rt.display = window::DisplayEnv{.is_linux = true, .has_display = true};
    rt.open_window = [&](const window::Spec& spec, std::string&) {
        seen_url = spec.url;
        return window::Result::Closed;
    };

    std::ostringstream err;
    EXPECT(run_app_command_with(env, {"--port", "8668"}, err, self_exe, rt) == 0);
    EXPECT(seen_url == "http://127.0.0.1:8668/#token=deadbeef");
    EXPECT(read_text(log_file.string()) == "--print-url --port 8668\n");
    EXPECT(read_text(term_file.string()) == "term\n");

    // Window Unavailable falls back to browser opener and waits for child exit
    touch_file(app_exe,
               "#!/bin/sh\n"
               "echo 'Sign in: http://127.0.0.1:8668/#token=cafebabe'\n"
               "exit 0\n");
    fs::permissions(app_exe, fs::perms::owner_all);
    std::string browser_url;
    rt.open_window = [](const window::Spec&, std::string& reason) {
        reason = "WebKitGTK missing";
        return window::Result::Unavailable;
    };
    rt.open_browser = [&](const std::string& u) {
        browser_url = u;
        return true;
    };
    err.str("");
    EXPECT(run_app_command_with(env, {}, err, self_exe, rt) == 0);
    EXPECT(browser_url == "http://127.0.0.1:8668/#token=cafebabe");
    EXPECT(has(err.str(), "native window unavailable") && has(err.str(), "opening in browser"));

    // Window Failed reports error and returns 1
    rt.open_window = [](const window::Spec&, std::string& reason) {
        reason = "window init failed";
        return window::Result::Failed;
    };
    err.str("");
    EXPECT(run_app_command_with(env, {}, err, self_exe, rt) == 1);
    EXPECT(has(err.str(), "native window failed"));

    // Refuses non-loopback sign-in URL
    touch_file(app_exe, "#!/bin/sh\necho 'Sign in: https://evil.example/#token=bad'\nexec sleep 10\n");
    fs::permissions(app_exe, fs::perms::owner_all);
    err.str("");
    EXPECT(run_app_command_with(env, {}, err, self_exe, rt) == 1);
    EXPECT(has(err.str(), "refused non-loopback"));

    // Child exiting before printing a URL propagates its exit code
    touch_file(app_exe, "#!/bin/sh\nexit 42\n");
    fs::permissions(app_exe, fs::perms::owner_all);
    EXPECT(run_app_command_with(env, {}, err, self_exe, rt) == 42);
}

void test_run_app_command_native_https_loopback() {
    TempDir dir("app-cmd-https");
    const fs::path bin_dir = dir.path() / "bin";
    const fs::path self_exe = bin_dir / "tona";
    const fs::path app_exe = bin_dir / "tona-app";
    touch_file(app_exe, "#!/bin/sh\necho 'Sign in: https://127.0.0.1:8668/#token=tlsok'\nexec sleep 10\n");
    fs::permissions(app_exe, fs::perms::owner_all);
    const Env env = Env::for_release(dir.path().string());
    std::string seen_url;
    AppRuntime rt;
    rt.display = window::DisplayEnv{.is_linux = true, .has_display = true};
    rt.open_window = [&](const window::Spec& spec, std::string&) {
        seen_url = spec.url;
        return window::Result::Closed;
    };
    std::ostringstream err;
    EXPECT(run_app_command_with(env, {}, err, self_exe, rt) == 0 && seen_url == "https://127.0.0.1:8668/#token=tlsok");
}

void test_run_app_command_sigkill_and_exception_cleanup() {
    TempDir dir("app-cmd-cleanup");
    const fs::path bin_dir = dir.path() / "bin";
    const fs::path self_exe = bin_dir / "tona";
    const fs::path app_exe = bin_dir / "tona-app";
    const fs::path pid_file = dir.path() / "child.pid";
    touch_file(app_exe,
               "#!/bin/sh\n"
               "trap '' TERM\n"
               "echo $$ > \"" +
                   pid_file.string() +
                   "\"\n"
                   "echo 'Sign in: http://127.0.0.1:8668/#token=deadbeef'\n"
                   "exec sleep 30\n");
    fs::permissions(app_exe, fs::perms::owner_all);

    const Env env = Env::for_release(dir.path().string());
    AppRuntime rt;
    rt.display = window::DisplayEnv{.is_linux = true, .has_display = true};
    rt.stop_timeout_ms = 150;
    rt.open_window = [](const window::Spec&, std::string&) { return window::Result::Closed; };
    std::ostringstream err;
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT(run_app_command_with(env, {}, err, self_exe, rt) == 0);
    EXPECT(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3));
    const int wedged_pid = std::stoi(read_text(pid_file.string()));
    EXPECT(wedged_pid > 0 && ::kill(wedged_pid, 0) != 0);

    // Exception from open_window terminates the child and joins the drain thread instead of calling std::terminate()
    fs::remove(pid_file);
    rt.open_window = [](const window::Spec&, std::string&) -> window::Result {
        throw std::runtime_error("simulated window throw");
    };
    bool caught = false;
    try {
        static_cast<void>(run_app_command_with(env, {}, err, self_exe, rt));
    } catch (const std::runtime_error& ex) {
        caught = std::string(ex.what()).contains("simulated window throw");
    }
    EXPECT(caught);
    const int thrown_pid = std::stoi(read_text(pid_file.string()));
    EXPECT(thrown_pid > 0 && ::kill(thrown_pid, 0) != 0);
}
#endif

void test_browser_command_wsl_and_sanitization() {
    const std::string url = "http://127.0.0.1:8667/#token=deadbeef";

    // Native Linux uses xdg-open (both explicit path and bare fallback)
    BrowserEnv linux_env;
    EXPECT((select_browser_command(url, linux_env) == std::vector<std::string>{"xdg-open", url}));
    linux_env.xdg_open = "/usr/bin/xdg-open";
    EXPECT((select_browser_command(url, linux_env) == std::vector<std::string>{"/usr/bin/xdg-open", url}));

    // macOS uses open
    BrowserEnv mac_env;
    mac_env.is_macos = true;
    EXPECT((select_browser_command(url, mac_env) == std::vector<std::string>{"open", url}));

    // WSL2 with DISPLAY and xdg-open keeps xdg-open
    BrowserEnv wsl_disp;
    wsl_disp.is_wsl = true;
    wsl_disp.has_display = true;
    wsl_disp.xdg_open = "/usr/bin/xdg-open";
    wsl_disp.wslview = "/usr/bin/wslview";
    wsl_disp.cmd_exe = "/mnt/c/Windows/System32/cmd.exe";
    EXPECT((select_browser_command(url, wsl_disp) == std::vector<std::string>{"/usr/bin/xdg-open", url}));

    // WSL2 headless prefers wslview over cmd.exe
    BrowserEnv wsl_headless = wsl_disp;
    wsl_headless.has_display = false;
    EXPECT((select_browser_command(url, wsl_headless) == std::vector<std::string>{"/usr/bin/wslview", url}));

    // WSL2 without xdg-open or wslview falls back to cmd.exe /c start "" <url>
    BrowserEnv wsl_cmd;
    wsl_cmd.is_wsl = true;
    wsl_cmd.cmd_exe = "/mnt/c/Windows/System32/cmd.exe";
    EXPECT((select_browser_command(url, wsl_cmd) ==
            std::vector<std::string>{"/mnt/c/Windows/System32/cmd.exe", "/c", "start", "", url}));

    // WSL2 headless falls back to xdg-open if neither wslview nor cmd.exe exists, and empty if nothing exists
    BrowserEnv wsl_xdg_only;
    wsl_xdg_only.is_wsl = true;
    wsl_xdg_only.xdg_open = "/usr/bin/xdg-open";
    EXPECT((select_browser_command(url, wsl_xdg_only) == std::vector<std::string>{"/usr/bin/xdg-open", url}));
    BrowserEnv wsl_none;
    wsl_none.is_wsl = true;
    EXPECT(select_browser_command(url, wsl_none).empty());

    // Rejects cmd.exe shell injection characters and non-loopback URLs
    for (const char* bad : {
             "http://127.0.0.1:8667/?a=1&calc.exe",
             "http://127.0.0.1:8667/|whoami",
             "http://127.0.0.1:8667/%PATH%",
             "http://127.0.0.1:8667/^&calc",
             "http://127.0.0.1:8667/\"&calc",
             "http://127.0.0.1:8667/;id",
             "https://evil.example/#token=1",
         }) {
        EXPECT(!is_safe_cmd_exe_url(bad));
        EXPECT(select_browser_command(bad, wsl_cmd).empty());
    }
}

#if defined(__linux__)
class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const std::optional<std::string>& value) : name_(name) {
        if (const char* cur = std::getenv(name)) old_ = std::string(cur);
        if (value)
            ::setenv(name_, value->c_str(), 1);
        else
            ::unsetenv(name_);
    }
    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
    ~ScopedEnvVar() {
        if (old_)
            ::setenv(name_, old_->c_str(), 1);
        else
            ::unsetenv(name_);
    }

private:
    const char* name_;
    std::optional<std::string> old_;
};

bool wait_for_file(const fs::path& p) {
    for (int i = 0; i < 50; i++) {
        if (fs::exists(p) && fs::file_size(p) > 0) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return fs::exists(p);
}

void test_open_url_in_browser_posix_linux() {
    TempDir dir("browser-open-posix");
    const fs::path fake_bin = dir.path() / "bin";
    const fs::path xdg_log = dir.path() / "xdg.log";
    const fs::path cmd_log = dir.path() / "cmd.log";
    const fs::path fake_xdg = fake_bin / "xdg-open";
    const fs::path fake_cmd = fake_bin / "cmd.exe";
    touch_file(fake_xdg, "#!/bin/sh\necho \"$*\" > \"" + xdg_log.string() + "\"\n");
    touch_file(fake_cmd, "#!/bin/sh\necho \"$*\" > \"" + cmd_log.string() + "\"\n");
    fs::permissions(fake_xdg, fs::perms::owner_all);
    fs::permissions(fake_cmd, fs::perms::owner_all);

    const std::string url = "http://127.0.0.1:8667/#token=feedface";
    // Rejects non-loopback URLs without spawning a child
    {
        const ScopedEnvVar path_guard("PATH", fake_bin.string());
        const ScopedEnvVar wsl_guard("WSL_DISTRO_NAME", std::nullopt);
        const ScopedEnvVar disp_guard("DISPLAY", std::nullopt);
        const ScopedEnvVar wayland_guard("WAYLAND_DISPLAY", std::nullopt);
        EXPECT(!open_url_in_browser_posix("https://evil.example/#token=bad"));
    }
    // WSL2 with DISPLAY=1 and fake xdg-open (plus cmd.exe absent from PATH so find_cmd_exe fallback runs)
    {
        const fs::path xdg_only_bin = dir.path() / "xdg-only";
        const fs::path xdg_only = xdg_only_bin / "xdg-open";
        touch_file(xdg_only, "#!/bin/sh\necho \"$*\" > \"" + xdg_log.string() + "\"\n");
        fs::permissions(xdg_only, fs::perms::owner_all);
        const ScopedEnvVar path_guard("PATH", xdg_only_bin.string());
        const ScopedEnvVar wsl_guard("WSL_DISTRO_NAME", std::string("Ubuntu"));
        const ScopedEnvVar disp_guard("DISPLAY", std::string(":0"));
        const ScopedEnvVar wayland_guard("WAYLAND_DISPLAY", std::nullopt);
        EXPECT(open_url_in_browser_posix(url));
        EXPECT(wait_for_file(xdg_log));
        EXPECT(read_text(xdg_log.string()) == url + "\n");
    }
    // WSL2 headless without wslview invokes fake cmd.exe /c start "" <url>
    {
        const ScopedEnvVar path_guard("PATH", fake_bin.string());
        const ScopedEnvVar wsl_guard("WSL_DISTRO_NAME", std::string("Ubuntu"));
        const ScopedEnvVar disp_guard("DISPLAY", std::nullopt);
        const ScopedEnvVar wayland_guard("WAYLAND_DISPLAY", std::nullopt);
        EXPECT(open_url_in_browser_posix(url));
        EXPECT(wait_for_file(cmd_log));
        EXPECT(read_text(cmd_log.string()) == "/c start  " + url + "\n");
    }
}
#endif

}  // namespace

int main() {
    return run("app_cmd", [] {
        test_find_app_binary();
        test_build_app_args();
        test_run_app_command_missing();
        test_browser_command_wsl_and_sanitization();
#ifndef _WIN32
        test_run_app_command_posix_exec();
        test_run_app_command_native_lifecycle();
        test_run_app_command_native_https_loopback();
        test_run_app_command_sigkill_and_exception_cleanup();
#endif
#if defined(__linux__)
        test_open_url_in_browser_posix_linux();
#endif
    });
}
