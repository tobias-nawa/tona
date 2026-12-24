// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A read-only view of a whole file for the load of a checkpoint (issue #1644): the rows of the KV are read from the
// mapping a piece at a time instead of being copied into RAM first. Header-only so that every target that reads
// checkpoint files has it. will_need asks for a read ahead; drop gives the page cache of a range back. Windows maps the
// file the same way, has no such hints, and cannot replace the file while it is mapped: the owner ends the view right
// after the restore.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tona::server {

class FileView {
public:
    explicit FileView(const std::string& path) {
#ifdef _WIN32
        HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f == INVALID_HANDLE_VALUE) throw std::runtime_error(path + ": cannot open");
        LARGE_INTEGER n{};
        const bool ok = GetFileSizeEx(f, &n) && n.QuadPart > 0;
        HANDLE m = ok ? CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
        CloseHandle(f);
        if (!m) throw std::runtime_error(path + ": cannot map");
        data_ = static_cast<const uint8_t*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0));
        CloseHandle(m);
        size_ = static_cast<size_t>(n.QuadPart);
#else
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error(path + ": cannot open");
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            throw std::runtime_error(path + ": cannot map");
        }
        void* p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        data_ = p == MAP_FAILED ? nullptr : static_cast<const uint8_t*>(p);
        size_ = static_cast<size_t>(st.st_size);
#endif
        if (!data_) throw std::runtime_error(path + ": cannot map");
    }
    FileView(const FileView&) = delete;
    FileView& operator=(const FileView&) = delete;
    ~FileView() {
#ifdef _WIN32
        UnmapViewOfFile(data_);
#else
        ::munmap(const_cast<uint8_t*>(data_), size_);
#endif
    }

    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }

    void will_need(const uint8_t* ptr, size_t n) const {
#ifndef _WIN32
        range(ptr, n, true, [](void* a, size_t len) { ::madvise(a, len, MADV_WILLNEED); });
#else
        (void)ptr, (void)n;
#endif
    }
    void drop(const uint8_t* ptr, size_t n) const {
#ifndef _WIN32
        range(ptr, n, false, [](void* a, size_t len) { ::madvise(a, len, MADV_DONTNEED); });
#else
        (void)ptr, (void)n;
#endif
    }

private:
#ifndef _WIN32
    // whole pages only, so that the neighbors of the range are not touched (a read ahead rounds outward)
    template <class F>
    void range(const uint8_t* ptr, size_t n, bool outward, F&& f) const {
        const uintptr_t pg = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE)), b = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t a = outward ? b & ~(pg - 1) : (b + pg - 1) & ~(pg - 1);
        const uintptr_t e = outward ? (b + n + pg - 1) & ~(pg - 1) : (b + n) & ~(pg - 1);
        if (e > a) f(reinterpret_cast<void*>(a), static_cast<size_t>(e - a));
    }
#endif
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
};

}  // namespace tona::server
