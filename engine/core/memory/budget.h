// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Memory limits of the engine, the same for all backends. TONA_RAM_GB: how much RAM the engine may hold (pinned
// experts, KV in RAM, sequence buffers, stashed sequences; not the page cache of the model file, which the kernel
// releases when needed). TONA_VRAM_GB: how much VRAM it may use (instead of "everything except TONA_VRAM_RESERVE_MB").
// Without a value the previous behavior applies. Finer switches (TONA_PIN_GB, TONA_PROMPT_RAM_GB) take precedence.
#pragma once

#include <algorithm>
#include <string>

namespace tona::backend {

// Value of an environment variable in GB, < 0: not set
double env_gb(const char* name);
double ram_limit_gb();
double vram_limit_gb();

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
long long ram_held_bytes();
// Total physical RAM of the machine in bytes (0 if unreadable)
double total_ram_bytes();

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
double prompt_ram_gb();

// Part of it to keep free already when pinning the experts: TONA_PROMPT_RAM_GB or the minimum
double prompt_reserve_gb();

// Value of "key value" in a /proc or cgroup stat text, -1 if the key is missing
long long stat_value(const std::string& text, const char* key);
std::string read_text(const std::string& path);

// Room left in one cgroup (v2) below its memory.max, counting only what the kernel cannot take back (anonymous,
// shared and kernel memory; page cache is reclaimable). < 0: no limit set
double cgroup_headroom_bytes(const std::string& dir);

// The smallest memory.max (bytes) of the cgroups (v2) from the one of `self_cgroup` (the text of /proc/self/cgroup,
// line "0::<path>") up to the root below `root`; < 0: no limit set or no v2 hierarchy.
double cgroup_limit_bytes(const std::string& root, const std::string& self_cgroup);

// The RAM cap in GB the planners work with: TONA_RAM_GB (< 0 or 0: none) but never more than the memory.max of the
// cgroup the process runs in.
inline double ram_cap_gb_of(double setting_gb, double cgroup_bytes) {
    if (setting_gb <= 0.0 || cgroup_bytes <= 0.0) return setting_gb;
    return std::min(setting_gb, cgroup_bytes / 1e9);
}

// RAM of the machine that can still be taken without the OOM killer, without the cgroup
double machine_free_ram_bytes();

// RAM that can still be taken without the OOM killer: the smallest room of the machine and of every cgroup from ours up
// to the root (systemd-run -p MemoryMax=... sets the limit on a scope)
double free_ram_bytes();

double ram_cap_gb();

// The free RAM the pinned experts are planned against (host_pin_budget). With TONA_RAM_GB the cap is the limit of the
// service (MemoryMax) and holds Tona's own terms, so the free side counts the machine only.
double free_ram_for_plan_bytes();

}  // namespace tona::backend
