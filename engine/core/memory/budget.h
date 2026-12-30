// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Memory limits of the engine, the same for all backends. TONA_RAM_GB: how much RAM the engine may hold (pinned
// experts, KV in RAM, sequence buffers, stashed sequences; not the page cache of the model file, which the kernel
// releases when needed). TONA_VRAM_GB: how much VRAM it may use (instead of "everything except TONA_VRAM_RESERVE_MB").
// Without a value the previous behavior applies. Finer switches (TONA_PIN_GB, TONA_PROMPT_RAM_GB) take precedence.
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "base/env.h"
#if defined(__APPLE__)
#include "base/mem_macos.h"
#elif defined(_WIN32)
#include "base/mem_win32.h"
#endif

namespace tona::backend {

// Value of an environment variable in GB, < 0: not set
inline double env_gb(const char* name) { return env::number(name, -1.0); }

inline double ram_limit_gb() {
    static const double v = env_gb("TONA_RAM_GB");
    return v;
}

inline double vram_limit_gb() {
    static const double v = env_gb("TONA_VRAM_GB");
    return v;
}

// With TONA_RAM_GB the experts are pinned all or not at all: all of them if they fit the limit together with
// CACHE_MIN_GB of page cache (PLE rows, reloading), otherwise none. Pinning partially was the worst choice at tight
// limits: pins and page cache evict each other, page faults wait for the cgroup to free memory, passes abort
// (20 GB: 15.6 GB pinned gave 2 aborts, nothing pinned gave 43.7 tok/s decode;
// research/measurements/2026-10-27-ram-limit.md). It ran well with >= 4.3 GB next to pins and fixed RAM and badly
// below 3.5 GB: pinning all 25.2 GB starts at a limit of ~31.6 GB.
// Headroom for the rest of the process and the minimum for stashed sequences:
constexpr double RAM_SLACK_GB = 0.5, PROMPT_MIN_GB = 1.0, CACHE_MIN_GB = 3.0;
// Page cache kept next to partial pins (the tiers of backend/expert_tiers.h, the Metal arena): 1.5 GB, decided by the
// floor sweep 3.0 / 1.5 / 0.5 GB (0.5 gave 2 to 7 % more decode at the cost of the user's room;
// research/measurements/2026-11-15-expert-tiers.md)
constexpr double TIERED_CACHE_MIN_GB = 1.5;

// RAM the process already holds (anonymous and shared, e.g. pinned buffers), in bytes
inline long long ram_held_bytes();
// Total physical RAM of the machine in bytes (0 if unreadable)
inline double total_ram_bytes();

// Continuous prompt-stash RAM budget for a given host RAM, optional TONA_RAM_GB (< 0: unset), and process held RAM
// (all in decimal GB). Without TONA_RAM_GB, scales at 20% of host RAM clamped to [0.5, 12.0] GB (4.0 GB fallback if
// unreadable). With TONA_RAM_GB, caps at min(left, limit / 4) and returns 0.0 when left < PROMPT_MIN_GB so tight
// TONA_RAM_GB limits are never exceeded.
inline double prompt_ram_gb_for(double total_gb, double limit_gb, double held_gb) {
    constexpr double kMaxPromptGb = 12.0;
    constexpr double kMinUnsetGb = 0.5;
    constexpr double kFallbackUnsetGb = 4.0;
    constexpr double kHostRamFraction = 0.20;
    if (limit_gb < 0.0) {
        if (total_gb <= 0.0) return kFallbackUnsetGb;
        return std::clamp(total_gb * kHostRamFraction, kMinUnsetGb, kMaxPromptGb);
    }
    const double left = limit_gb - RAM_SLACK_GB - std::max(0.0, held_gb);
    if (left < PROMPT_MIN_GB) return 0.0;
    return std::clamp(std::min(left, limit_gb / 4.0), PROMPT_MIN_GB, kMaxPromptGb);
}

// RAM for stashed sequences: TONA_PROMPT_RAM_GB, otherwise derived continuously from total_ram_bytes() (or TONA_RAM_GB
// headroom after backend load). Call only after the backend has been created.
inline double prompt_ram_gb() {
    if (const double v = env_gb("TONA_PROMPT_RAM_GB"); v >= 0) return v;
    return prompt_ram_gb_for(total_ram_bytes() / 1e9, ram_limit_gb(), static_cast<double>(ram_held_bytes()) / 1e9);
}

// Part of it to keep free already when pinning the experts: TONA_PROMPT_RAM_GB or the minimum
inline double prompt_reserve_gb() {
    const double v = env_gb("TONA_PROMPT_RAM_GB");
    return v >= 0 ? v : PROMPT_MIN_GB;
}

inline long long ram_held_bytes() {
#if defined(__APPLE__)
    return macos::held_bytes();
#elif defined(_WIN32)
    return win32::held_bytes();
#else
    long long anon = 0, shmem = 0;
    if (FILE* f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f)) {
            if (std::strncmp(line, "RssAnon:", 8) == 0) anon = std::strtoll(line + 8, nullptr, 10);
            if (std::strncmp(line, "RssShmem:", 9) == 0) shmem = std::strtoll(line + 9, nullptr, 10);
        }
        std::fclose(f);
    }
    return (anon + shmem) * 1024;
#endif
}

// Value of "key value" in a /proc or cgroup stat text, -1 if the key is missing
inline long long stat_value(const std::string& text, const char* key) {
    const std::string k = std::string(key) + " ";
    for (size_t at = 0; (at = text.find(k, at)) != std::string::npos; at += k.size())
        if (at == 0 || text[at - 1] == '\n') return std::strtoll(text.c_str() + at + k.size(), nullptr, 10);
    return -1;
}

inline std::string read_text(const std::string& path) {
    std::string out;
    if (FILE* f = std::fopen(path.c_str(), "r")) {
        char buf[4096];
        size_t n = 0;
        do {  // a short read is the end or an error: no read after it
            n = std::fread(buf, 1, sizeof buf, f);
            out.append(buf, n);
        } while (n == sizeof buf);
        std::fclose(f);
    }
    return out;
}

// Room left in one cgroup (v2) below its memory.max, counting only what the kernel cannot take back (anonymous,
// shared and kernel memory; page cache is reclaimable). < 0: no limit set
inline double cgroup_headroom_bytes(const std::string& dir) {
    const std::string max = read_text(dir + "/memory.max");
    if (max.empty() || max[0] == 'm') return -1;  // "max": unlimited
    const std::string st = read_text(dir + "/memory.stat");
    long long used = 0;
    for (const char* k : {"anon", "shmem", "kernel"}) used += std::max(0LL, stat_value(st, k));
    return (double)std::strtoll(max.c_str(), nullptr, 10) - (double)used;
}

// The smallest memory.max (bytes) of the cgroups (v2) from the one of `self_cgroup` (the text of /proc/self/cgroup,
// line "0::<path>") up to the root below `root`; < 0: no limit set or no v2 hierarchy. A v1 hierarchy (no "0::" line)
// is not read, as cgroup_headroom_bytes does not read it
inline double cgroup_limit_bytes(const std::string& root, const std::string& self_cgroup) {
    const size_t at = self_cgroup.find("0::");
    if (at == std::string::npos) return -1;
    std::string path = self_cgroup.substr(at + 3, self_cgroup.find('\n', at) - at - 3);
    double limit = -1;
    while (!path.empty()) {
        const std::string max = read_text(root + path + "/memory.max");
        if (!max.empty() && max[0] != 'm') {
            const double v = static_cast<double>(std::strtoll(max.c_str(), nullptr, 10));
            if (v > 0 && (limit < 0 || v < limit)) limit = v;
        }
        const size_t slash = path.rfind('/');
        if (slash == std::string::npos) break;
        path.resize(slash);
    }
    return limit;
}

// The RAM cap in GB the planners work with: TONA_RAM_GB (< 0 or 0: none) but never more than the memory.max of the
// cgroup the process runs in (a container of 32 GB with a setting of 40 GB: the kernel kills at 32). Without a setting
// there is no cap; the room of the cgroup then comes with free_ram_bytes(). Equal values (the installed service sets
// MemoryMax to the setting) change nothing.
inline double ram_cap_gb_of(double setting_gb, double cgroup_bytes) {
    if (setting_gb <= 0.0 || cgroup_bytes <= 0.0) return setting_gb;
    return std::min(setting_gb, cgroup_bytes / 1e9);
}

// RAM of the machine that can still be taken without the OOM killer (/proc/meminfo MemAvailable), without the cgroup
inline double machine_free_ram_bytes() {
    // Tests only: a fixed value in place of the machine's, to reproduce a full 32 GB machine
    if (const double test = env_gb("TONA_TEST_FREE_RAM_GB"); test >= 0) return test * 1e9;
#if defined(__APPLE__)
    return macos::available_bytes();  // no cgroups on macOS
#elif defined(_WIN32)
    return win32::available_bytes();
#else
    return std::max(0LL, stat_value(read_text("/proc/meminfo"), "MemAvailable:")) * 1024.0;
#endif
}

// RAM that can still be taken without the OOM killer: the smallest room of the machine and of every cgroup from ours up
// to the root (systemd-run -p MemoryMax=... sets the limit on a scope)
inline double free_ram_bytes() {
    double room = machine_free_ram_bytes();
#if !defined(__APPLE__) && !defined(_WIN32)
    if (env_gb("TONA_TEST_FREE_RAM_GB") >= 0) return room;
    std::string path = read_text("/proc/self/cgroup");
    const size_t at = path.find("0::");
    if (at == std::string::npos) return room;
    path = path.substr(at + 3, path.find('\n', at) - at - 3);
    while (!path.empty()) {
        const double h = cgroup_headroom_bytes("/sys/fs/cgroup" + path);
        if (h >= 0) room = std::min(room, h);
        const size_t slash = path.rfind('/');
        if (slash == std::string::npos) break;
        path.resize(slash);
    }
#endif
    return room;
}

inline double ram_cap_gb() {
#if defined(__APPLE__) || defined(_WIN32)
    return ram_limit_gb();
#else
    static const double v =
        ram_cap_gb_of(ram_limit_gb(), cgroup_limit_bytes("/sys/fs/cgroup", read_text("/proc/self/cgroup")));
    return v;
#endif
}

// The free RAM the pinned experts are planned against (host_pin_budget). With TONA_RAM_GB the cap is the limit of the
// service (MemoryMax) and holds Tona's own terms, so the free side counts the machine only: the room of that cgroup
// would take R off the cap a second time.
inline double free_ram_for_plan_bytes() { return ram_limit_gb() > 0.0 ? machine_free_ram_bytes() : free_ram_bytes(); }

// Total physical RAM of the machine in bytes (0 if unreadable)
inline double total_ram_bytes() {
#if defined(__APPLE__)
    return macos::total_bytes();
#elif defined(_WIN32)
    return win32::total_bytes();
#else
    return std::max(0LL, stat_value(read_text("/proc/meminfo"), "MemTotal:")) * 1024.0;
#endif
}

}  // namespace tona::backend
