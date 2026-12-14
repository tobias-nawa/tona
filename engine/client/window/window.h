// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Native OS WebView window wrapper for `tona app` (WebKitGTK on Linux, WKWebView on macOS, WebView2 on Windows).
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tona::client::window {

inline constexpr int kMinWindowWidth = 320;
inline constexpr int kMinWindowHeight = 400;
inline constexpr int kMaxWindowWidth = 3840;
inline constexpr int kMaxWindowHeight = 2160;
inline constexpr int kDefaultWidth = 1200;
inline constexpr int kDefaultHeight = 800;
inline constexpr int kDefaultMinWidth = 420;
inline constexpr int kDefaultMinHeight = 560;

struct Spec {
    std::string url;
    std::string title = "tona";
    int width = kDefaultWidth;
    int height = kDefaultHeight;
    int min_width = kDefaultMinWidth;
    int min_height = kDefaultMinHeight;
};

enum class Result { Closed, Unavailable, Failed };

enum class LaunchMode { Native, Browser, Headless, UrlOnly, Passthrough };

enum class NavAction { Allow, OpenExternal, Block };

struct DisplayEnv {
    bool is_linux = false;
    bool has_display = false;
    bool has_wayland = false;
    bool no_window_env = false;
};

// Strictly allow loopback HTTP(S) URLs: http(s)://127.0.0.1:<port>/..., localhost:<port>/..., or [::1]:<port>/...
// Rejects non-loopback hosts, userinfo, other schemes, control characters, and invalid ports.
bool is_allowed_loopback_url(std::string_view url);

// True only when both URLs are valid loopback HTTP URLs with the exact same scheme, host, and port.
bool is_same_loopback_origin(std::string_view url, std::string_view allowed_origin);

// Classify a WebView navigation target against the pinned loopback origin.
// Allows exact same loopback origin and about:blank, routes external http(s) to the browser, and blocks all else.
NavAction classify_navigation(std::string_view url, std::string_view allowed_origin);

// Clamp dimensions to safe bounds (ensuring min <= initial size) and normalize empty titles to "tona".
Spec clamp_spec(Spec spec);

// Probe the current process environment (DISPLAY, WAYLAND_DISPLAY, TONA_APP_NO_WINDOW).
DisplayEnv current_display_env();

// True when this environment can attempt a native window.
bool can_open_native(const DisplayEnv& env);

// Choose how `tona app [args...]` launches `tona-app`.
LaunchMode select_launch_mode(const std::vector<std::string>& args, const DisplayEnv& env);

// Extract a validated loopback sign-in URL from a `Sign in: <url>` line printed by `tona-app`.
std::optional<std::string> parse_sign_in_line(std::string_view line);

// Open `spec.url` in a native OS WebView window and block until it closes.
Result open_native(const Spec& spec, std::string& reason);

}  // namespace tona::client::window
