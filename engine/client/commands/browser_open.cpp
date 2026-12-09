// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/browser_open.h"

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <cstdlib>

#include "client/window/window.h"
#include "core/parse.h"
#include "core/sys.h"

namespace tona::client {

namespace {

bool is_cmd_safe_char(char c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) return true;
    return std::string_view(":/?#.=_~+-").contains(c);
}

#ifndef _WIN32
#ifndef __APPLE__
bool env_non_empty(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

std::string find_cmd_exe() {
    if (const auto p = install::which("cmd.exe")) return *p;
    constexpr const char* kWinCmd = "/mnt/c/Windows/System32/cmd.exe";
    if (::access(kWinCmd, X_OK) == 0) return kWinCmd;
    return {};
}
#endif

BrowserEnv probe_browser_env() {
    BrowserEnv env;
#ifdef __APPLE__
    env.is_macos = true;
#else
    env.is_wsl = env_non_empty("WSL_DISTRO_NAME") || install::parse::is_wsl_kernel(install::read_file("/proc/version"));
    env.has_display = env_non_empty("DISPLAY") || env_non_empty("WAYLAND_DISPLAY");
    env.xdg_open = install::which("xdg-open").value_or("");
    if (env.is_wsl) {
        env.wslview = install::which("wslview").value_or("");
        env.cmd_exe = find_cmd_exe();
    }
#endif
    return env;
}
#endif

}  // namespace

bool is_safe_cmd_exe_url(std::string_view url) {
    if (!window::is_allowed_loopback_url(url)) return false;
    for (const char c : url)
        if (!is_cmd_safe_char(c)) return false;
    return true;
}

std::vector<std::string> select_browser_command(const std::string& url, const BrowserEnv& env) {
    if (!window::is_allowed_loopback_url(url)) return {};
    if (env.is_macos) return {"open", url};
    if (!env.is_wsl) return {env.xdg_open.empty() ? "xdg-open" : env.xdg_open, url};
    if (env.has_display && !env.xdg_open.empty()) return {env.xdg_open, url};
    if (!env.wslview.empty()) return {env.wslview, url};
    if (!env.cmd_exe.empty()) {
        if (!is_safe_cmd_exe_url(url)) return {};
        return {env.cmd_exe, "/c", "start", "", url};
    }
    if (!env.xdg_open.empty()) return {env.xdg_open, url};
    return {};
}

bool open_url_in_browser_posix(const std::string& url) {
#ifdef _WIN32
    (void)url;
    return false;
#else
    const std::vector<std::string> cmd = select_browser_command(url, probe_browser_env());
    if (cmd.empty()) return false;
    std::vector<char*> argv;
    argv.reserve(cmd.size() + 1);
    for (const std::string& a : cmd) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    const pid_t child = ::fork();
    if (child < 0) return false;
    if (child == 0) {
        // Double-fork so the desktop opener is reparented to init and never blocks or leaves a zombie.
        const pid_t grand = ::fork();
        if (grand == 0) {
            ::execvp(argv[0], argv.data());
            ::_exit(127);
        }
        ::_exit(grand < 0 ? 1 : 0);
    }
    int status = 0;
    while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
}

}  // namespace tona::client
