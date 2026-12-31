// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Writes a file in one step: a temporary file next to it, flushed to the disk, then renamed over the target.
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

#include "core/config.h"
#include "core/release/release_steps.h"
#include "core/win/owner_only.h"

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#endif

namespace fs = std::filesystem;

namespace tona::install {

namespace {
// The system's own words (permission denied, read-only file system, no space) tell the user what to change.
std::string failure(const fs::path& p, const char* what, int err) {
    return p.string() + ": " + what + (err != 0 ? std::string(": ") + std::strerror(err) : std::string());
}

#ifndef _WIN32
// 0 when every byte is written and flushed, else the errno of the first failure
int write_all_synced(int fd, const std::string& text) {
    size_t written = 0;
    while (written < text.size()) {
        const ssize_t n = ::write(fd, text.data() + written, text.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        written += static_cast<size_t>(n);
    }
    return ::fsync(fd) == 0 ? 0 : errno;
}
#endif
}  // namespace

std::string write_atomic(const fs::path& path, const std::string& text, unsigned mode) {
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    if (ec) return path.parent_path().string() + ": " + ec.message();
    const fs::path tmp = unique_tmp_path(path.string());
#ifdef _WIN32
    fs::remove(tmp, ec);
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return failure(tmp, "cannot create", errno);
        // A secret (mode without group and others) gets its owner-only ACL before it holds the first byte
        if ((mode & 077) == 0) {
            f.flush();
            if (const std::string err = make_owner_only(tmp.string()); !err.empty()) {
                f.close();
                fs::remove(tmp, ec);
                return err;
            }
        }
        f.write(text.data(), static_cast<std::streamsize>(text.size()));
        f.flush();
        if (!f) {
            f.close();
            fs::remove(tmp, ec);
            return failure(tmp, "cannot write", errno);
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        std::error_code rm_ec;
        fs::remove(tmp, rm_ec);
        return path.string() + ": " + ec.message();
    }
    return "";
#else
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, static_cast<mode_t>(mode));
    if (fd < 0) return failure(tmp, "cannot create", errno);
    const int write_errno = write_all_synced(fd, text);
    ::close(fd);
    if (write_errno != 0) {
        ::unlink(tmp.c_str());
        return failure(tmp, "cannot write", write_errno);
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        ::unlink(tmp.c_str());
        return path.string() + ": " + ec.message();
    }
    return "";
#endif
}

}  // namespace tona::install
