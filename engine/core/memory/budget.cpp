// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/memory/budget.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "base/env.h"
#include "base/host_mem.h"

namespace tona::backend {

double env_gb(const char* name) { return env::number(name, -1.0); }

double ram_limit_gb() {
    static const double v = env_gb("TONA_RAM_GB");
    return v;
}

double vram_limit_gb() {
    static const double v = env_gb("TONA_VRAM_GB");
    return v;
}

double prompt_ram_gb() {
    if (const double v = env_gb("TONA_PROMPT_RAM_GB"); v >= 0) return v;
    return prompt_ram_gb_for(total_ram_bytes() / 1e9, ram_limit_gb(), static_cast<double>(ram_held_bytes()) / 1e9);
}

double prompt_reserve_gb() {
    const double v = env_gb("TONA_PROMPT_RAM_GB");
    return v >= 0 ? v : PROMPT_MIN_GB;
}

long long ram_held_bytes() { return static_cast<long long>(base::held_ram_bytes()); }

long long stat_value(const std::string& text, const char* key) {
    const std::string k = std::string(key) + " ";
    for (size_t at = 0; (at = text.find(k, at)) != std::string::npos; at += k.size())
        if (at == 0 || text[at - 1] == '\n') return std::strtoll(text.c_str() + at + k.size(), nullptr, 10);
    return -1;
}

std::string read_text(const std::string& path) {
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

double cgroup_headroom_bytes(const std::string& dir) {
    const std::string max = read_text(dir + "/memory.max");
    if (max.empty() || max[0] == 'm') return -1;  // "max": unlimited
    const std::string st = read_text(dir + "/memory.stat");
    long long used = 0;
    for (const char* k : {"anon", "shmem", "kernel"}) used += std::max(0LL, stat_value(st, k));
    return static_cast<double>(std::strtoll(max.c_str(), nullptr, 10)) - static_cast<double>(used);
}

double cgroup_limit_bytes(const std::string& root, const std::string& self_cgroup) {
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

double machine_free_ram_bytes() {
    // Tests only: a fixed value in place of the machine's, to reproduce a full 32 GB machine
    if (const double test = env_gb("TONA_TEST_FREE_RAM_GB"); test >= 0) return test * 1e9;
    return static_cast<double>(base::available_ram_bytes());
}

double free_ram_bytes() {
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

double ram_cap_gb() {
#if defined(__APPLE__) || defined(_WIN32)
    return ram_limit_gb();
#else
    static const double v =
        ram_cap_gb_of(ram_limit_gb(), cgroup_limit_bytes("/sys/fs/cgroup", read_text("/proc/self/cgroup")));
    return v;
#endif
}

double free_ram_for_plan_bytes() { return ram_limit_gb() > 0.0 ? machine_free_ram_bytes() : free_ram_bytes(); }

double total_ram_bytes() { return static_cast<double>(base::total_ram_bytes()); }

}  // namespace tona::backend
