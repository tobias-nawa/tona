// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How much host RAM a model that cannot give pinned memory back (Inkling reads its host experts in place) may take at
// its start. The governor keeps R (effective_ram_reserve_gb of the user's priority) free for the other programs on the
// models that can give back; a model that cannot must leave at least as much. Where R does not fit but the floor
// does, the start goes ahead with a warning; below the floor it is refused. The floor is the one the CUDA backends
// keep for every model (cuda_host_headroom_bytes), capped at R so that a small machine has one limit only.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "core/memory/budget.h"
#include "core/memory/priority.h"

namespace tona::backend {

inline constexpr double kHostFloorGb = 4.5;  // research/measurements/2026-10-27-ram-limit.md (CUDA host headroom)

// Host RAM kept unpinned for page cache, prompt stashing, and desktop apps: scales continuously with machine RAM and
// TONA_PRIORITY (stash_reserve_gb_for) above the 4.5 GB floor (research/measurements/2026-10-27-ram-limit.md); 0 bytes
// of RAM (unknown) give the floor. `test_gb`: test_stash_reserve_gb(), read once by a caller that asks many times.
inline double host_headroom_bytes(double total_ram_bytes, Priority prio, double test_gb) {
    if (total_ram_bytes <= 0.0) return kHostFloorGb * 1e9;
    const double res_gb = stash_reserve_gb_for(prio, total_ram_bytes / 1e9, test_gb);
    return std::max(kHostFloorGb * 1e9, res_gb > 0.0 ? std::floor(res_gb * 1e9) : 0.0);
}

// What Tona holds in RAM besides the pinned experts, under the TONA_RAM_GB cap (MemoryMax of the service): slack of the
// process, the stash of saved conversations and the page cache next to the pins (PLE rows, reloading). The page cache
// floor is 3 GB when all experts are pinned (a limit of ~31.6 GB for 25.2 GB pinned ran well, below it faults wait for
// the cgroup; research/measurements/2026-10-27-ram-limit.md) and 1.5 GB for a partial pin, where the tiers keep the
// rest in the page cache anyway (research/measurements/2026-11-15-expert-tiers.md).
inline double host_own_bytes(bool partial_pin) {
    return (RAM_SLACK_GB + PROMPT_MIN_GB + (partial_pin ? TIERED_CACHE_MIN_GB : CACHE_MIN_GB)) * 1e9;
}

// Bytes the pinned experts (and the cold KV cells) may take: the free RAM less what must stay free for other programs
// (`leave`), and, with a cap (> 0), the cap less what Tona holds besides them (`own`). Both promises at once: R stays
// free, and Tona's total stays under the cap. Never falls when the free RAM or the cap grows.
inline double host_pin_budget(double free_bytes, double cap_bytes, double leave, double own) {
    double room = free_bytes - leave;
    if (cap_bytes > 0.0) room = std::min(room, cap_bytes - own);
    return std::max(0.0, room);
}

struct HostRoom {
    int64_t leave_reserve = 1;  // bytes the host experts may take while R stays free (at least 1: 0 means unchecked)
    int64_t leave_floor = 1;    // bytes they may take while only the floor stays free
};

// `cap_bytes` is the TONA_RAM_GB cap (0: none). Inkling reads its host experts in place, so all of them are pinned.
inline HostRoom host_room(double free_bytes, double cap_bytes, double total_ram_bytes, Priority prio) {
    const double total_gb = total_ram_bytes / 1e9;
    const double reserve = effective_ram_reserve_gb(prio, total_gb) * 1e9;
    const double floor = std::min(reserve, kHostFloorGb * 1e9);
    const double own = host_own_bytes(false);
    const auto room = [&](double leave) {
        return static_cast<int64_t>(std::max(1.0, host_pin_budget(free_bytes, cap_bytes, leave, own)));
    };
    return {room(reserve), room(floor)};
}

// The room from the free RAM of the moment, for this machine, the user's priority and TONA_RAM_GB
inline HostRoom host_room_now(double free_ram_bytes) {
    const double cap_gb = ram_cap_gb();
    return host_room(free_ram_bytes, cap_gb > 0.0 ? cap_gb * 1e9 : 0.0, total_ram_bytes(), priority());
}

// The one warning line of a start that leaves the floor but not the reserve
inline void warn_host_short(const char* who, int64_t short_bytes) {
    if (short_bytes > 0)
        std::fprintf(stderr, "%s: starting with %.1f GB less free RAM than the reserve for other programs\n", who,
                     static_cast<double>(short_bytes) / 1e9);
}

}  // namespace tona::backend
