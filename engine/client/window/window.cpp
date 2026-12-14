// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Platform-independent helpers for the native `tona app` window: URL allowlist, sizing, and launch mode.
#include "client/window/window.h"

#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace tona::client::window {

namespace {

bool has_control_or_space(std::string_view s) {
    for (const char c : s) {
        const auto uc = static_cast<unsigned char>(c);
        if (uc <= 0x20 || uc == 0x7f) return true;
    }
    return false;
}

bool parse_port(std::string_view tail, size_t& digits_end) {
    size_t i = 0;
    int value = 0;
    while (i < tail.size() && tail[i] >= '0' && tail[i] <= '9') {
        if (i >= 5) return false;
        value = value * 10 + (tail[i] - '0');
        i++;
    }
    if (i == 0 || value < 1 || value > 65535) return false;
    digits_end = i;
    return true;
}

bool env_non_empty(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

bool env_truthy(const char* name) {
    const char* v = std::getenv(name);
    if (v == nullptr) return false;
    const std::string_view sv(v);
    return sv == "1" || sv == "true" || sv == "TRUE" || sv == "yes" || sv == "YES";
}

bool is_help_flag(std::string_view arg) { return arg == "--help" || arg == "-h" || arg == "-help"; }

bool is_version_flag(std::string_view arg) { return arg == "--version" || arg == "-version"; }

bool is_no_open_flag(std::string_view arg) {
    return arg == "--no-open" || arg == "-no-open" || arg == "--open=false" || arg == "-open=false";
}

bool is_server_only_flag(std::string_view arg) {
    return arg == "--server-only" || arg == "-server-only" || arg == "--server-only=true" || arg == "-server-only=true";
}

bool is_browser_flag(std::string_view arg) {
    return arg == "--browser" || arg == "-browser" || arg == "--open" || arg == "-open" || arg.starts_with("--open=") ||
           arg.starts_with("-open=");
}

bool is_tls_cert_flag(std::string_view arg) {
    return arg == "--tls-cert" || arg == "-tls-cert" || arg.starts_with("--tls-cert=") || arg.starts_with("-tls-cert=");
}

bool starts_with_icase(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); i++) {
        char a = s[i];
        char b = prefix[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a + ('a' - 'A'));
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b + ('a' - 'A'));
        if (a != b) return false;
    }
    return true;
}

bool is_http_or_https_url(std::string_view url) {
    if (url.empty() || has_control_or_space(url)) return false;
    std::string_view rest;
    if (starts_with_icase(url, "https://")) {
        rest = url.substr(8);
    } else if (starts_with_icase(url, "http://")) {
        rest = url.substr(7);
    } else {
        return false;
    }
    return !rest.empty() && rest.front() != '/' && rest.front() != '?' && rest.front() != '#';
}

std::string_view loopback_origin(std::string_view url) {
    if (url.empty() || has_control_or_space(url)) return {};
    constexpr std::string_view kPrefixes[] = {
        "http://127.0.0.1:",  "http://localhost:",  "http://[::1]:",
        "https://127.0.0.1:", "https://localhost:", "https://[::1]:",
    };
    size_t prefix_len = 0;
    for (const std::string_view prefix : kPrefixes) {
        if (url.starts_with(prefix)) {
            prefix_len = prefix.size();
            break;
        }
    }
    if (prefix_len == 0) return {};
    const std::string_view tail = url.substr(prefix_len);
    size_t port_end = 0;
    if (!parse_port(tail, port_end)) return {};
    if (port_end != tail.size()) {
        const char next = tail[port_end];
        if (next != '/' && next != '?' && next != '#') return {};
    }
    return url.substr(0, prefix_len + port_end);
}

}  // namespace

bool is_allowed_loopback_url(std::string_view url) { return !loopback_origin(url).empty(); }

bool is_same_loopback_origin(std::string_view url, std::string_view allowed_origin) {
    const std::string_view a = loopback_origin(url);
    const std::string_view b = loopback_origin(allowed_origin);
    return !a.empty() && a == b;
}

NavAction classify_navigation(std::string_view url, std::string_view allowed_origin) {
    if (url == "about:blank" || is_same_loopback_origin(url, allowed_origin)) return NavAction::Allow;
    if (is_http_or_https_url(url)) return NavAction::OpenExternal;
    return NavAction::Block;
}

Spec clamp_spec(Spec spec) {
    if (spec.title.empty()) spec.title = "tona";
    spec.min_width = std::clamp(spec.min_width, kMinWindowWidth, kMaxWindowWidth);
    spec.min_height = std::clamp(spec.min_height, kMinWindowHeight, kMaxWindowHeight);
    spec.width = std::clamp(spec.width, spec.min_width, kMaxWindowWidth);
    spec.height = std::clamp(spec.height, spec.min_height, kMaxWindowHeight);
    return spec;
}

DisplayEnv current_display_env() {
    DisplayEnv env;
#if defined(__linux__)
    env.is_linux = true;
#endif
    env.has_display = env_non_empty("DISPLAY");
    env.has_wayland = env_non_empty("WAYLAND_DISPLAY");
    env.no_window_env = env_truthy("TONA_APP_NO_WINDOW");
    return env;
}

bool can_open_native(const DisplayEnv& env) {
    if (env.no_window_env) return false;
    if (env.is_linux) return env.has_display || env.has_wayland;
    return true;
}

namespace {

bool parse_ipv4_octet(std::string_view s, size_t& pos) {
    int val = 0;
    size_t digits = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        if (++digits > 3) return false;
        val = val * 10 + (s[pos++] - '0');
    }
    return digits > 0 && val <= 255;
}

bool is_ipv4_loopback(std::string_view host) {
    if (!host.starts_with("127.")) return false;
    size_t pos = 4;
    for (int octet = 1; octet < 4; ++octet) {
        if (!parse_ipv4_octet(host, pos)) return false;
        if (octet < 3) {
            if (pos >= host.size() || host[pos] != '.') return false;
            ++pos;
        }
    }
    return pos == host.size();
}

std::string_view trim_ascii_spaces(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

bool is_local_bind_host(std::string_view host) {
    host = trim_ascii_spaces(host);
    if (host.empty()) return true;
    constexpr std::string_view kExactLocal[] = {"::1", "[::1]", "0.0.0.0", "::", "[::]"};
    for (const std::string_view local : kExactLocal) {
        if (host == local) return true;
    }
    if (host.size() == 9 && starts_with_icase(host, "localhost")) return true;
    return is_ipv4_loopback(host);
}

bool extract_host_flag(const std::vector<std::string>& args, size_t& i, std::string_view& host_out) {
    const std::string_view arg = args[i];
    if (arg == "--host" || arg == "-host") {
        if (i + 1 < args.size()) {
            host_out = args[++i];
            return true;
        }
        return false;
    }
    if (arg.starts_with("--host=")) {
        host_out = arg.substr(7);
        return true;
    }
    if (arg.starts_with("-host=")) {
        host_out = arg.substr(6);
        return true;
    }
    return false;
}

struct LaunchFlags {
    bool passthrough = false;
    bool force_headless = false;
    bool want_headless = false;
    bool want_browser = false;
    bool has_tls_cert = false;
    bool has_non_loopback_host = false;
};

LaunchFlags scan_launch_flags(const std::vector<std::string>& args) {
    LaunchFlags f;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string_view arg = args[i];
        if (is_help_flag(arg) || is_version_flag(arg)) {
            f.passthrough = true;
            return f;
        }
        std::string_view host;
        if (extract_host_flag(args, i, host)) {
            f.has_non_loopback_host = !is_local_bind_host(host);
        } else if (is_server_only_flag(arg)) {
            f.force_headless = true;
        } else if (is_no_open_flag(arg)) {
            f.want_headless = true, f.want_browser = false;
        } else if (is_browser_flag(arg)) {
            f.want_browser = true, f.want_headless = false;
        } else if (is_tls_cert_flag(arg)) {
            f.has_tls_cert = true;
        }
    }
    return f;
}

}  // namespace

LaunchMode select_launch_mode(const std::vector<std::string>& args, const DisplayEnv& env) {
    if (!args.empty() && args[0] == "url") return LaunchMode::UrlOnly;
    if (!args.empty() && args[0] == "backup") return LaunchMode::Passthrough;
    const LaunchFlags f = scan_launch_flags(args);
    if (f.passthrough) return LaunchMode::Passthrough;
    if (f.force_headless || f.want_headless) return LaunchMode::Headless;
    if (f.want_browser || f.has_tls_cert || f.has_non_loopback_host) return LaunchMode::Browser;
    return can_open_native(env) ? LaunchMode::Native : LaunchMode::Browser;
}

std::optional<std::string> parse_sign_in_line(std::string_view line) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
        line.remove_suffix(1);
    }
    constexpr std::string_view kPrefix = "Sign in:";
    if (!line.starts_with(kPrefix)) return std::nullopt;
    std::string_view url = line.substr(kPrefix.size());
    while (!url.empty() && (url.front() == ' ' || url.front() == '\t')) url.remove_prefix(1);
    if (!is_allowed_loopback_url(url)) return std::nullopt;
    return std::string(url);
}

}  // namespace tona::client::window
