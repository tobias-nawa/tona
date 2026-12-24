// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A file of a given size that takes no disk space, for tests that put a model of its pinned size (20 GB and more) on
// disk. Linux and macOS file systems make the hole sparse on their own; NTFS reserves the clusters on resize_file
// unless the file is marked sparse first (FSCTL_SET_SPARSE, learn.microsoft.com "Sparse Files").
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#endif

namespace tona::test {

inline void make_sized_file(const std::filesystem::path& path, uint64_t size) {
    std::ofstream(path, std::ios::binary).close();
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        DWORD bytes = 0;
        DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &bytes, nullptr);
        CloseHandle(h);
    }
#endif
    std::filesystem::resize_file(path, size);
}

}  // namespace tona::test
