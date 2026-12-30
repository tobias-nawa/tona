// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Whether the expert slots and the cache of a card share one pool of pages that move (core/memory/page_pool.h), or the
// plan of today holds. The start asks the driver (the virtual memory attribute); the setup cannot, so it passes what it
// knows and gets the same answer or a more careful one: it never shows more than the start gives.
#pragma once

namespace tona::backend {

// `attribute`: the driver reports virtual memory management (CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED);
// the setup passes true where it knows the card class has it. Windows stays on the plan of today until a run on a
// Windows card has shown that pages move there (the V2 probe ran on Linux only).
inline constexpr bool kPagesMoveOnWindows = false;
constexpr bool pages_move(bool attribute, bool windows) { return attribute && (!windows || kPagesMoveOnWindows); }

}  // namespace tona::backend
