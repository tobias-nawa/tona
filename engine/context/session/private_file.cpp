// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/session/private_file.h"

#include <algorithm>
#include <atomic>
#include <cstdint>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif

namespace tona::context {

namespace fs = std::filesystem;

namespace {

#ifdef _WIN32
bool write_all_win32(HANDLE h, const std::string& payload) {
    size_t written = 0;
    while (written < payload.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(payload.size() - written, 0x7fffffffU));
        DWORD n = 0;
        if (!WriteFile(h, payload.data() + written, chunk, &n, nullptr) || n == 0) return false;
        written += n;
    }
    return FlushFileBuffers(h) != 0;
}
#else
bool write_and_sync_posix(int fd, const std::string& payload) {
    size_t written = 0;
    while (written < payload.size()) {
        const ssize_t n = ::write(fd, payload.data() + written, payload.size() - written);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        written += static_cast<size_t>(n);
    }
    while (::fsync(fd) != 0) {
        if (errno != EINTR) return false;
    }
    return true;
}
#endif

#ifdef _WIN32
bool write_unique_tmp(const fs::path& target, const std::string& payload, fs::path& tmp) {
    static std::atomic<uint64_t> seq{0};
    const std::string base = target.string() + ".tmp." + std::to_string(GetCurrentProcessId()) + ".";
    for (int attempt = 0; attempt < 16; ++attempt) {
        tmp = base + std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
        HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                               FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            if (GetLastError() == ERROR_FILE_EXISTS) continue;
            return false;
        }
        bool ok = write_all_win32(h, payload);
        if (!CloseHandle(h)) ok = false;
        if (!ok) DeleteFileW(tmp.c_str());
        return ok;
    }
    return false;
}
#else
bool write_unique_tmp(const fs::path& target, const std::string& payload, fs::path& tmp) {
    std::string tmpl = target.string() + ".tmp.XXXXXX";
    const int fd = ::mkstemp(tmpl.data());
    if (fd < 0) return false;
    tmp = tmpl;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);
    (void)::fchmod(fd, static_cast<mode_t>(0600));
    bool ok = write_and_sync_posix(fd, payload);
    if (::close(fd) != 0) ok = false;
    if (!ok) (void)::unlink(tmp.c_str());
    return ok;
}
#endif

}  // namespace

bool write_private_atomic(const fs::path& target, const std::string& payload) {
    fs::path tmp;
    if (!write_unique_tmp(target, payload, tmp)) return false;
    std::error_code ec;
    fs::rename(tmp, target, ec);
#ifdef _WIN32
    if (ec) {
        fs::remove(target, ec);
        ec.clear();
        fs::rename(tmp, target, ec);
    }
#endif
    if (ec) {
        std::error_code rm_ec;
        fs::remove(tmp, rm_ec);
        return false;
    }
    return true;
}

bool make_private_dir(const fs::path& dir) {
    std::error_code ec;
#ifdef _WIN32
    fs::create_directories(dir, ec);
    return !ec;
#else
    const fs::path parent = dir.parent_path();
    if (!parent.empty()) {
        fs::create_directories(parent, ec);
        if (ec) return false;
    }
    // Create the leaf directory atomically with mode 0700 to avoid a 0755 -> 0700 permission race window.
    if (::mkdir(dir.c_str(), static_cast<mode_t>(0700)) == 0) return true;
    if (errno != EEXIST) return false;
    struct stat st{};
    if (::lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    return ::chmod(dir.c_str(), static_cast<mode_t>(0700)) == 0;
#endif
}

}  // namespace tona::context
