// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The host RAM that Inkling's experts may take on this machine, as the engine leaves it (core/memory/host_leave.h):
// the RAM the engine may use less the reserve of the user's priority, and the floor below which it refuses to start.
#pragma once

#include <optional>
#include <string>

#include "core/memory/host_leave.h"
#include "core/plan.h"

namespace tona::install {

inline backend::HostRoom host_room_of(const Settings& s) {
    constexpr double GB = 1e9;
    const double total = s.ram_total_gb > 0 ? s.ram_total_gb : s.ram_gb;
    return backend::host_room(s.ram_gb * GB, total * GB, backend::priority_of(s.priority));
}

// A note (a warning) when the engine would start Inkling on this machine only with its warning line, or not at all,
// because of the free RAM; names the free RAM that is missing. Empty when the RAM is no reason.
std::optional<Note> host_ram_note(const std::string& backend, const Settings& s);

}  // namespace tona::install
