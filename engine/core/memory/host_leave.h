// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// How much host RAM a model that cannot give pinned memory back (Inkling reads its host experts in place) may take at
// its start. The governor keeps R (effective_ram_reserve_gb of the user's priority) free for the other programs on the
// models that can give back; a model that cannot must leave at least as much. Where R does not fit but the floor
// does, the start goes ahead with a warning; below the floor it is refused. The floor is the one the CUDA backends
// keep for every model (cuda_host_headroom_bytes), capped at R so that a small machine has one limit only.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "core/memory/priority.h"

namespace tona::backend {

inline constexpr double kHostFloorGb = 4.5;  // research/measurements/2026-10-27-ram-limit.md (CUDA host headroom)

struct HostRoom {
    int64_t leave_reserve = 1;  // bytes the host experts may take while R stays free (at least 1: 0 means unchecked)
    int64_t leave_floor = 1;    // bytes they may take while only the floor stays free
};

inline HostRoom host_room(double free_ram_bytes, double total_ram_bytes, Priority prio) {
    const double total_gb = total_ram_bytes / 1e9;
    const double reserve = effective_ram_reserve_gb(prio, total_gb) * 1e9;
    const double floor = std::min(reserve, kHostFloorGb * 1e9);
    const auto room = [&](double leave) { return static_cast<int64_t>(std::max(1.0, free_ram_bytes - leave)); };
    return {room(reserve), room(floor)};
}

// The room from the free RAM of the moment, capped by TONA_RAM_GB, for this machine and the user's priority
inline HostRoom host_room_now(double free_ram_bytes) {
    const double cap_gb = ram_limit_gb();
    return host_room(cap_gb > 0.0 ? std::min(free_ram_bytes, cap_gb * 1e9) : free_ram_bytes, total_ram_bytes(),
                     priority());
}

// The one warning line of a start that leaves the floor but not the reserve
inline void warn_host_short(const char* who, int64_t short_bytes) {
    if (short_bytes > 0)
        std::fprintf(stderr, "%s: starting with %.1f GB less free RAM than the reserve for other programs\n", who,
                     static_cast<double>(short_bytes) / 1e9);
}

}  // namespace tona::backend
