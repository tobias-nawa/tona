// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Cross-platform OS memory-pressure monitor and hysteresis tracker for proactive cache eviction and idle unload.
#pragma once

#include <cstring>
#include <memory>
#include <string_view>

namespace tona::mem_pressure {

enum class Level { Normal, Tight, Critical };

const char* level_name(Level level);

// Linux /proc/pressure/memory 10-second averages (percentage of stalled time, 0..100).
struct PsiMemory {
    double some_avg10 = 0.0;
    double full_avg10 = 0.0;
    bool valid = false;
};

struct Sample {
    Level level = Level::Normal;
    PsiMemory psi;
    double free_bytes = 0.0;
    double reserve_bytes = 0.0;
    bool os_warn = false;
    bool os_critical = false;
};

// Parses Linux /proc/pressure/memory text ("some avg10=..." / "full avg10=...").
PsiMemory parse_psi_memory(std::string_view text);

// Fractions of the stash reserve below which free RAM is critical / tight (also the basis of the unload decision)
inline constexpr double kCriticalFreeFraction = 0.25;
inline constexpr double kTightFreeFraction = 0.50;

// Classifies memory pressure from Linux PSI, OS pressure notifications, and free RAM relative to the reserve.
// Critical: os_critical, PSI some avg10 > 50% or full avg10 > 10%, or free RAM < 25% of reserve.
// Tight: os_warn, PSI some avg10 > 20%, or free RAM < 50% of reserve.
Level evaluate_level(const PsiMemory& psi, double free_bytes, double reserve_bytes, bool os_warn, bool os_critical);

// What an idle unload must give back to be worth its reload (the next request reloads the model: 1.3 s with the file in
// the page cache, 9 to 11 s without). The shortage is how far the free RAM lies below the critical threshold; when the
// level is critical by PSI or an OS notice while the free RAM is above it, the shortage is the threshold itself, so the
// unload has to free at least as much as the threshold is worth. Without a known reserve there is no basis: it counts.
inline double unload_needed_bytes(double free_bytes, double reserve_bytes) {
    const double critical = reserve_bytes * kCriticalFreeFraction;
    return free_bytes < critical ? critical - free_bytes : critical;
}

// `freed_bytes`: host RAM the unload gives back (Info::host_bytes_freed_by_unload); stashed prompts are not counted,
// the tracker evicts them before.
inline bool unload_helps(double freed_bytes, double free_bytes, double reserve_bytes) {
    return reserve_bytes <= 0.0 || freed_bytes >= unload_needed_bytes(free_bytes, reserve_bytes);
}

// Pressure hook defaults on unless opted out (TONA_MEM_PRESSURE=0) or running under TONA_DETERMINISTIC=1.
inline bool hook_enabled(const char* env_val, bool deterministic) {
    if (env_val && *env_val) return std::strcmp(env_val, "0") != 0;
    return !deterministic;
}

// Samples live OS memory-pressure notifications (Linux PSI, macOS dispatch memory-pressure source, Windows
// LowMemoryResourceNotification) and combines them with free RAM vs. reserve.
class OsMonitor {
public:
    OsMonitor();
    ~OsMonitor();
    OsMonitor(const OsMonitor&) = delete;
    OsMonitor& operator=(const OsMonitor&) = delete;

    Sample sample(double free_bytes, double reserve_bytes) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct TrackerConfig {
    // Consecutive Critical samples while idle before requesting an automatic model unload (at 1 Hz: 5 s).
    int critical_unload_ticks = 5;
    bool enabled = true;
};

struct Action {
    bool evict_stash = false;
    bool request_unload = false;
};

// Hysteresis state machine driven at ~1 Hz by Engine::loop().
// - Tight or Critical: evicts RAM prompt checkpoints whenever any are stashed.
// - Sustained Critical while idle (>= critical_unload_ticks): requests an asynchronous model unload once.
class Tracker {
public:
    explicit Tracker(TrackerConfig cfg = {}) : cfg_(cfg) {}

    Action update(Level level, bool idle, bool has_stash);
    void reset_idle();

    int critical_streak() const { return critical_streak_; }
    bool unload_requested() const { return unload_requested_; }

private:
    TrackerConfig cfg_;
    int critical_streak_ = 0;
    bool unload_requested_ = false;
};

}  // namespace tona::mem_pressure
