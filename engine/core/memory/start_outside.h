// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The device memory a load takes beyond the buffers the engine allocates itself (kernel modules and driver
// bookkeeping; the load-step lines show it), measured at the end of a load and stored per model file, card, driver and
// engine version and number of conversations. The next start subtracts it from the free memory it plans with, so the
// plan counts it before the load and the memory left at the end of the load is the reserve. Host code for every
// backend: each one brings a MemoryProbe (the device memory in use now: cudaMemGetInfo, the HIP card counter) and its
// driver version; CUDA and HIP use it, the Mac measures its trial builds directly (backends/metal/auto_ctx.h). The file
// holds a model file name, card, driver and engine version: nothing private. Two processes that finish a load at the
// same time each write a whole file and rename it over the old one (atomic): the last one wins, a reader never sees
// half a file. It sits in the install folder's user data, so `tona uninstall` removes it with the folder.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include "base/env.h"
#include "base/lookback_paths.h"

namespace tona::backend {

struct OutsideKey {
    std::string model_file;  // file name of the model's first part
    uint64_t model_bytes = 0;
    std::string card;  // architecture name
    uint64_t card_total_mib = 0;
    int driver = 0;
    std::string engine;  // build version
    int seqs = 1;
    std::string text() const {
        std::ostringstream o;
        o << model_file << '|' << model_bytes << '|' << card << '|' << card_total_mib << '|' << driver << '|' << engine
          << '|' << seqs;
        return o.str();
    }
};

// One file in the user's data directory beside the Lookback cache; TONA_START_CALIB_DIR names another folder (tests,
// measurement harnesses). Empty (nothing read, nothing written) under TONA_DETERMINISTIC=1, like the Lookback
// sessions: a deterministic run must not depend on an earlier start. Also empty when the environment names no user
// data directory.
inline std::filesystem::path outside_store_dir() {
    if (const char* d = tona::env::text("TONA_START_CALIB_DIR")) return std::filesystem::path(d);
    if (tona::env::flag("TONA_DETERMINISTIC")) return {};
    const std::filesystem::path lb = tona::base::lookback_cache_dir();
    return lb.empty() ? lb : lb.parent_path() / "start-calibration";
}

struct OutsideEntry {
    std::string key;
    uint64_t last = 0, before = 0;  // the last two measurements in bytes
};

// Entries kept: one per model, card and settings, so a few dozen; the oldest are dropped
constexpr size_t kOutsideMaxEntries = 64;

// Reads the store; a missing, unreadable or broken file is an empty store, a broken line is skipped
inline std::vector<OutsideEntry> outside_load(const std::filesystem::path& dir) {
    std::vector<OutsideEntry> v;
    std::ifstream in(dir / "outside-vram.txt");
    for (std::string line; std::getline(in, line);) {
        const size_t a = line.rfind('\t'), b = a == std::string::npos ? a : line.rfind('\t', a - 1);
        if (a == std::string::npos || b == std::string::npos) continue;
        char* e1 = nullptr;
        char* e2 = nullptr;
        const unsigned long long x = std::strtoull(line.c_str() + b + 1, &e1, 10);
        const unsigned long long y = std::strtoull(line.c_str() + a + 1, &e2, 10);
        if (e1 == line.c_str() + b + 1 || e2 == line.c_str() + a + 1 || *e2 != '\0') continue;
        v.push_back({line.substr(0, b), x, y});
    }
    return v;
}

// What the next start subtracts: the smaller of the last two measurements (another program that started during one
// load cannot be in both), 0 for an unknown key, and 0 when it is above `limit` (an implausible value is ignored)
inline uint64_t outside_read(const std::filesystem::path& dir, const OutsideKey& k, uint64_t limit) {
    if (dir.empty()) return 0;
    for (const OutsideEntry& e : outside_load(dir)) {
        if (e.key != k.text()) continue;
        const uint64_t v = e.before == 0 ? e.last : std::min(e.last, e.before);
        return v > limit ? 0 : v;
    }
    return 0;
}

// Stores a measurement; false (and nothing stored) for an empty directory, a value above `limit` or a failed write.
// Never throws: a start must not fail on its calibration file.
inline bool outside_record(const std::filesystem::path& dir, const OutsideKey& k, uint64_t measured, uint64_t limit) {
    if (dir.empty() || measured > limit) return false;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::vector<OutsideEntry> v = outside_load(dir);
    OutsideEntry fresh{k.text(), measured, 0};
    for (size_t i = 0; i < v.size(); ++i)
        if (v[i].key == fresh.key) {
            fresh.before = v[i].last;
            v.erase(v.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    v.push_back(fresh);
    if (v.size() > kOutsideMaxEntries) v.erase(v.begin(), v.end() - static_cast<std::ptrdiff_t>(kOutsideMaxEntries));
    // a name of its own per writer: two processes never write the same temporary file
    const std::filesystem::path tmp =
        dir / ("outside-vram." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tmp");
    {
        std::ofstream out(tmp, std::ios::trunc);
        for (const OutsideEntry& e : v) out << e.key << '\t' << e.last << '\t' << e.before << '\n';
        if (!out) return false;
    }
    std::filesystem::rename(tmp, dir / "outside-vram.txt", ec);
    return !ec;
}

// What a plan takes off for a stored measure: never more than `setup_counted`, the bytes the setup counted for the same
// load before any start had measured it. A stored value above it is not used, so a second start never gives less than
// the setup showed.
inline uint64_t outside_counted(uint64_t stored, uint64_t setup_counted) { return std::min(stored, setup_counted); }

// The bytes the load took outside the engine's buffers: what the card lost minus what the engine allocated; 0 when
// the card lost less (another program freed memory meanwhile)
inline uint64_t outside_measured(size_t free_before, size_t free_after, size_t allocated) {
    const size_t lost = free_before > free_after ? free_before - free_after : 0;
    return lost > allocated ? lost - allocated : 0;
}

// How far the end of a load is below the reserve, as a reader means it: the reserve less what is already allocated
// out of it (the Nemotron drafter's share, planned by raising the reserve), so the line appears only when it is true
inline uint64_t outside_below_reserve(size_t end_free, size_t reserve, size_t in_reserve) {
    const size_t base = reserve > in_reserve ? reserve - in_reserve : 0;
    return end_free < base ? base - end_free : 0;
}

// The hook of a backend: the free and total device memory now, as the plan reads it
struct DeviceMemory {
    size_t free = 0;
    size_t total = 0;
};
using MemoryProbe = DeviceMemory (*)();

// What one load took outside the engine's buffers: the probe before the load and after it, and the bytes the engine
// allocated itself in between
class LoadMeter {
public:
    explicit LoadMeter(MemoryProbe probe) : probe_(probe), before_(probe()) {}
    size_t free_before() const { return before_.free; }
    uint64_t finish(size_t allocated) const { return outside_measured(before_.free, probe_().free, allocated); }

private:
    MemoryProbe probe_;
    DeviceMemory before_;
};

}  // namespace tona::backend
