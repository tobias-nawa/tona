// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "update/config.h"

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <cstdlib>
#include <cstring>
#include <filesystem>

#include "base/env.h"
#include "update/url.h"

namespace fs = std::filesystem;

namespace tona::update {

namespace {

bool ascii_iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[i]);
        const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca - 'A' + 'a') : ca;
        const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb - 'A' + 'a') : cb;
        if (la != lb) return false;
    }
    return true;
}

bool valid_install_root(const fs::path& root) {
    if (root.empty() || root == root.root_path()) return false;
    const fs::path leaf = root.filename();
    return leaf != "." && leaf != "..";
}

}  // namespace

std::string self_exe() {
    std::error_code ec;
#if defined(_WIN32)
    char buf[32768];
    const DWORD n = GetModuleFileNameA(nullptr, buf, sizeof buf);
    if (n == 0 || n >= sizeof buf) return {};
    const fs::path real = fs::canonical(std::string(buf, n), ec);
#elif defined(__APPLE__)
    uint32_t n = 0;
    _NSGetExecutablePath(nullptr, &n);
    std::string p(n, '\0');
    if (_NSGetExecutablePath(p.data(), &n) != 0) return {};
    p.resize(std::strlen(p.c_str()));
    const fs::path real = fs::canonical(p, ec);
#else
    const fs::path real = fs::read_symlink("/proc/self/exe", ec);
#endif
    return ec ? std::string() : real.string();
}

std::optional<fs::path> install_root_from_exe(const fs::path& exe_path) {
    if (exe_path.empty()) return std::nullopt;
    const fs::path norm = exe_path.lexically_normal();
    const fs::path exe_name = norm.filename();
    if (exe_name.empty() || exe_name == "." || exe_name == "..") return std::nullopt;

    const fs::path bin_dir = norm.parent_path();
    if (!ascii_iequals(bin_dir.filename().string(), "bin")) return std::nullopt;

    const fs::path parent = bin_dir.parent_path();
    const std::string parent_name = parent.filename().string();
    if (parent_name.empty() || parent_name == "." || parent_name == "..") return std::nullopt;

    fs::path grand = parent.parent_path();
    if (ascii_iequals(grand.filename().string(), "versions")) {
        fs::path root = grand.parent_path();
        if (valid_install_root(root)) return root;
        return std::nullopt;
    }
    if (ascii_iequals(parent_name, "current") && valid_install_root(grand)) return grand;
    return std::nullopt;
}

std::optional<UpdateBase> parse_base(std::string_view text) {
    const auto url = parse_url(text);
    if (!url || text.contains('?') || text.ends_with('/')) return std::nullopt;
    const bool loopback = url->scheme == "http" && url->host == "127.0.0.1" && text.starts_with("http://127.0.0.1:");
    if (url->scheme != "https" && !loopback) return std::nullopt;
    return UpdateBase{std::string(text), loopback, {}};
}

std::optional<UpdateBase> resolve_base(std::string& error) {
    if (const char* env = tona::env::text("TONA_UPDATE_BASE")) {
        auto base = parse_base(env);
        if (!base) error = "TONA_UPDATE_BASE must be https://host/path or http://127.0.0.1:port/path";
        return base;
    }
    return parse_base("https://github.com/" + std::string(kReleaseRepo) + "/releases");
}

std::string install_root_for(const fs::path& exe_path) {
    if (const char* dir = tona::env::text("TONA_INSTALL_DIR")) return dir;
    if (const auto from_exe = install_root_from_exe(exe_path)) return from_exe->string();
#ifdef _WIN32
    // %LOCALAPPDATA%\tona: a Windows user has neither XDG variables nor ~/.local (HOME is set in a Unix shell only)
    if (const char* app = tona::env::text("LOCALAPPDATA")) return std::string(app) + "/tona";
#endif
    if (const char* data = tona::env::text("XDG_DATA_HOME")) return std::string(data) + "/tona";
    const char* home = tona::env::text("HOME");
    return home ? std::string(home) + "/.local/share/tona" : std::string();
}

std::string install_root() { return install_root_for(self_exe()); }

std::string state_dir() {
#ifdef _WIN32
    if (const char* app = tona::env::text("LOCALAPPDATA")) return std::string(app) + "/tona/state";
#endif
    if (const char* state = tona::env::text("XDG_STATE_HOME")) return std::string(state) + "/tona";
    const char* home = tona::env::text("HOME");
    return home ? std::string(home) + "/.local/state/tona" : std::string();
}

}  // namespace tona::update
