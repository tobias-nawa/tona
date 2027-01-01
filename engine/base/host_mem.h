// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Cross-platform host RAM queries (Linux /proc, macOS Mach, Windows GlobalMemoryStatusEx).
#pragma once

#include <cstdint>

namespace tona::base {

// Total physical host RAM in bytes, or 0 if the platform query fails.
uint64_t total_ram_bytes();

// Available host RAM that can be taken without swapping or OOM, in bytes, or 0 if unreadable.
uint64_t available_ram_bytes();

// Anonymous and shared RAM currently held by this process, in bytes.
uint64_t held_ram_bytes();

}  // namespace tona::base
