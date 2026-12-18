// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "update/state.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>

#include "third_party/nlohmann/json.hpp"
#include "update/crypto.h"
#include "update/fsutil.h"
#include "update/manifest.h"

namespace tona::update {

namespace {

constexpr size_t kMaxStateBytes = 4096;

StateResult bad(const std::string& why) {
    StateResult r;
    r.error = "state.json: " + why + " (fix or delete it)";
    return r;
}

bool is_allowed_state_key(const std::string& key) {
    return key == "seq" || key == "checks" || key == "checks_chosen" || key == "platform" ||
           key == "available_version" || key == "available_checked_at";
}

bool parse_optional_fields(const nlohmann::json& j, State& out, std::string& why) {
    if (j.contains("checks_chosen")) {
        if (!j["checks_chosen"].is_boolean()) return why = "unexpected content", false;
        out.checks_chosen = j["checks_chosen"].get<bool>();
    }
    if (j.contains("platform")) {
        if (!j["platform"].is_string()) return why = "unexpected content", false;
        const std::string plat = j["platform"].get<std::string>();
        if (!plat.empty() && !is_known_platform(plat)) return why = "unexpected platform", false;
        out.platform = plat;
    }
    if (j.contains("available_version")) {
        if (!j["available_version"].is_string()) return why = "unexpected content", false;
        const std::string ver = j["available_version"].get<std::string>();
        if (!ver.empty() && !is_valid_version(ver)) return why = "unexpected available_version", false;
        out.available_version = ver;
    }
    if (j.contains("available_checked_at")) {
        if (!j["available_checked_at"].is_number_unsigned()) return why = "unexpected content", false;
        out.available_checked_at = j["available_checked_at"].get<uint64_t>();
    }
    return true;
}

#ifdef _WIN32
// Distinguishes first run (install root does not exist yet) from a non-directory parent on Windows.
bool classify_missing_parent(const std::filesystem::path& path, bool& missing, std::string& why) {
    const auto parent = path.parent_path();
    if (parent.empty()) return false;
    const DWORD attr = GetFileAttributesW(parent.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES) {
        const DWORD perr = GetLastError();
        if (perr == ERROR_FILE_NOT_FOUND || perr == ERROR_PATH_NOT_FOUND) {
            missing = true;
            return true;
        }
        return false;
    }
    if ((attr & FILE_ATTRIBUTE_DIRECTORY) == 0) why = "install root is not a directory";
    return false;
}

bool read_state_file(const std::filesystem::path& path, std::string& out, bool& missing, std::string& why) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND) {
            missing = true;
            return true;
        }
        if (err == ERROR_PATH_NOT_FOUND && classify_missing_parent(path, missing, why)) return true;
        if (why.empty()) why = "cannot open: error " + std::to_string(err);
        return false;
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if (GetFileInformationByHandle(h, &info) == 0 ||
        (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0) {
        CloseHandle(h);
        why = "not a regular file";
        return false;
    }
    out.clear();
    char buf[1024];
    while (out.size() <= kMaxStateBytes) {
        const DWORD want = static_cast<DWORD>(std::min(sizeof buf, kMaxStateBytes + 1 - out.size()));
        DWORD got = 0;
        if (!ReadFile(h, buf, want, &got, nullptr)) {
            const DWORD err = GetLastError();
            CloseHandle(h);
            why = "read error: error " + std::to_string(err);
            return false;
        }
        if (got == 0) break;
        out.append(buf, got);
    }
    CloseHandle(h);
    if (out.size() > kMaxStateBytes) {
        why = "too large";
        return false;
    }
    return true;
}
#else
bool read_state_file(const std::filesystem::path& path, std::string& out, bool& missing, std::string& why) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        if (errno == ENOENT) {
            missing = true;
            return true;
        }
        why = std::string("cannot open: ") + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        why = "not a regular file";
        return false;
    }
    out.clear();
    char buf[1024];
    while (out.size() <= kMaxStateBytes) {
        const size_t want = std::min(sizeof buf, kMaxStateBytes + 1 - out.size());
        const ssize_t n = ::read(fd, buf, want);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) {
            const int saved = errno;
            ::close(fd);
            why = std::string("read error: ") + std::strerror(saved);
            return false;
        }
        if (n == 0) break;
        out.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    if (out.size() > kMaxStateBytes) {
        why = "too large";
        return false;
    }
    return true;
}
#endif

}  // namespace

StateResult load_state(const Layout& layout) {
    StateResult r;
    std::string text;
    bool missing = false;
    std::string why;
    if (!read_state_file(layout.state(), text, missing, why)) return bad(why);
    if (missing) {
        r.ok = true;  // first run
        return r;
    }
    const auto j = nlohmann::json::parse(text, nullptr, false);
    if (!j.is_object() || !j.contains("seq") || !j.contains("checks") || !j["seq"].is_number_unsigned() ||
        !j["checks"].is_boolean())
        return bad("unexpected content");
    for (const auto& [k, _] : j.items())
        if (!is_allowed_state_key(k)) return bad("unexpected content");
    if (!parse_optional_fields(j, r.state, why)) return bad(why);
    r.state.seq = j["seq"].get<uint64_t>();
    r.state.checks_enabled = j["checks"].get<bool>();
    r.ok = true;
    return r;
}

std::string save_state(const Layout& layout, const State& state) {
    try {
        nlohmann::json j = {{"seq", state.seq}, {"checks", state.checks_enabled}};
        if (state.checks_chosen) j["checks_chosen"] = true;
        if (!state.platform.empty()) j["platform"] = state.platform;
        if (!state.available_version.empty()) j["available_version"] = state.available_version;
        if (state.available_checked_at > 0) j["available_checked_at"] = state.available_checked_at;
        const Dir root = Dir::open(layout.root.string());
        uint8_t rnd[6];
        random_bytes(rnd, sizeof rnd);
        const std::string tmp = "state.json.tmp-" + to_hex(rnd, sizeof rnd);
        {
            FileWriter w(root, tmp);
            const std::string body = j.dump() + "\n";
            if (!w.write(body.data(), body.size())) throw FsError("cannot write state.json");
            w.finish(0600);
        }
        if (!root.rename_child(tmp, "state.json")) {
            root.unlink_child(tmp);
            throw FsError("cannot replace state.json");
        }
        fsync_dir(root);
        return "";
    } catch (const std::exception& e) {
        return e.what();
    }
}

}  // namespace tona::update
