// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "base/host_mem.h"

#if defined(__APPLE__)
#include "base/mem_macos.h"
#elif defined(_WIN32)
#include "base/mem_win32.h"
#else
#include <cstdio>
#include <cstdlib>
#include <cstring>
#endif

namespace tona::base {

#if !defined(__APPLE__) && !defined(_WIN32)
namespace {

uint64_t read_meminfo_kib(const char* want_key) {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    const size_t klen = std::strlen(want_key);
    char line[256];
    uint64_t kib = 0;
    while (std::fgets(line, sizeof line, f)) {
        if (std::strncmp(line, want_key, klen) == 0) {
            const long long v = std::strtoll(line + klen, nullptr, 10);
            if (v > 0) kib = static_cast<uint64_t>(v);
            break;
        }
    }
    std::fclose(f);
    return kib;
}

}  // namespace
#endif

uint64_t total_ram_bytes() {
#if defined(__APPLE__)
    const double bytes = tona::backend::macos::total_bytes();
    return bytes > 0.0 ? static_cast<uint64_t>(bytes) : 0;
#elif defined(_WIN32)
    const double bytes = tona::backend::win32::total_bytes();
    return bytes > 0.0 ? static_cast<uint64_t>(bytes) : 0;
#else
    return read_meminfo_kib("MemTotal:") * 1024ULL;
#endif
}

uint64_t available_ram_bytes() {
#if defined(__APPLE__)
    const double bytes = tona::backend::macos::available_bytes();
    return bytes > 0.0 ? static_cast<uint64_t>(bytes) : 0;
#elif defined(_WIN32)
    const double bytes = tona::backend::win32::available_bytes();
    return bytes > 0.0 ? static_cast<uint64_t>(bytes) : 0;
#else
    return read_meminfo_kib("MemAvailable:") * 1024ULL;
#endif
}

uint64_t held_ram_bytes() {
#if defined(__APPLE__)
    const long long bytes = tona::backend::macos::held_bytes();
    return bytes > 0 ? static_cast<uint64_t>(bytes) : 0;
#elif defined(_WIN32)
    const long long bytes = tona::backend::win32::held_bytes();
    return bytes > 0 ? static_cast<uint64_t>(bytes) : 0;
#else
    long long anon = 0;
    long long shmem = 0;
    if (FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f)) {
            if (std::strncmp(line, "RssAnon:", 8) == 0) anon = std::strtoll(line + 8, nullptr, 10);
            if (std::strncmp(line, "RssShmem:", 9) == 0) shmem = std::strtoll(line + 9, nullptr, 10);
        }
        std::fclose(f);
    }
    const long long total_kib = anon + shmem;
    return total_kib > 0 ? static_cast<uint64_t>(total_kib) * 1024ULL : 0;
#endif
}

}  // namespace tona::base
