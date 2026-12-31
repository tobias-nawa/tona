// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Write-only file handle that never follows links (used by the checkpoint writers)
#pragma once

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <string>

namespace tona::server {

// A new file that is ours alone: any old file or link under the name is removed first, and the open refuses to
// create it through a link (O_EXCL, O_NOFOLLOW on POSIX; CREATE_NEW on Windows), so a link planted in a writable
// directory cannot make us truncate or overwrite another file. Written through the handle of that one open.
class NewFile {
public:
    explicit NewFile(const std::string& path) {
#ifdef _WIN32
        DeleteFileA(path.c_str());
        h_ = CreateFileA(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        ok_ = h_ != INVALID_HANDLE_VALUE;
#else
        ::unlink(path.c_str());
        fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        ok_ = fd_ >= 0;
#ifdef __APPLE__
        if (ok_) (void)::fcntl(fd_, F_NOCACHE, 1);
#endif
#endif
    }
    ~NewFile() {
#ifdef _WIN32
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
#else
        if (fd_ >= 0) {
#ifdef __linux__
            if (ok_) (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
            ::close(fd_);
        }
#endif
    }
    NewFile(const NewFile&) = delete;
    NewFile& operator=(const NewFile&) = delete;

    void put(const void* p, size_t bytes) {
        const char* c = static_cast<const char*>(p);
        const size_t total = bytes;
        while (ok_ && bytes > 0) {
#ifdef _WIN32
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(bytes, 0x7fffffffu));
            DWORD n = 0;
            if (!WriteFile(h_, c, chunk, &n, nullptr) || n == 0)
                ok_ = false;
            else
                c += n, bytes -= n;
#else
            const ssize_t n = ::write(fd_, c, bytes);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0)
                ok_ = false;
            else
                c += n, bytes -= static_cast<size_t>(n);
#endif
        }
        if (ok_) written_ += total;
    }
    // Gives back the page cache of what was written so far (Linux; macOS opens with F_NOCACHE): starts the write-back
    // of the part since the last call and drops the part before it, so a long file does not push the model's pages out
    void release() {
#ifdef __linux__
        if (!ok_ || written_ == synced_) return;
        (void)::sync_file_range(fd_, static_cast<off_t>(synced_), static_cast<off_t>(written_ - synced_),
                                SYNC_FILE_RANGE_WRITE);
        (void)::posix_fadvise(fd_, static_cast<off_t>(dropped_), static_cast<off_t>(synced_ - dropped_),
                              POSIX_FADV_DONTNEED);
        dropped_ = synced_, synced_ = written_;
#endif
    }
    bool ok() const { return ok_; }

private:
#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    bool ok_ = false;
    size_t written_ = 0;
    [[maybe_unused]] size_t synced_ = 0, dropped_ = 0;  // release()
};

}  // namespace tona::server
