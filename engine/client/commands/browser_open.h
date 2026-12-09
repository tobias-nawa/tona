// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Browser opener command selection for `tona app` on POSIX systems, including WSL2 fallback (wslview / cmd.exe).
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace tona::client {

struct BrowserEnv {
    bool is_macos = false;
    bool is_wsl = false;
    bool has_display = false;
    std::string xdg_open;
    std::string wslview;
    std::string cmd_exe;
};

// Strict allowlist before passing a URL to `cmd.exe /c start "" <url>` (zero cmd.exe metacharacters).
bool is_safe_cmd_exe_url(std::string_view url);

// Select argv for launching a loopback URL in a browser, or empty if no safe opener is available.
std::vector<std::string> select_browser_command(const std::string& url, const BrowserEnv& env);

// Probes the current OS/WSL2 environment and spawns the browser opener without waiting for it.
bool open_url_in_browser_posix(const std::string& url);

}  // namespace tona::client
