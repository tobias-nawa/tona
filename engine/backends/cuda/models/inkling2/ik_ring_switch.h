// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The switch of the device ring of the host experts, read by the plan (which then reserves its bytes), the pass choice
// (which then prices the copies) and the forward pass (which then runs it), so the three always agree.
#pragma once

#include "base/env.h"

namespace tona::cuda {

// The ring is on unless TONA_IK_HOST_RING=0: it cuts the prefill of a 4K-token prompt with experts in host RAM from
// about 23.5 to 5.5 s (16 GB card, 8 GiB held; about 12.4 to 4.5 s at 4 GiB held) and gives the same reply bits in
// normal mode (int8, int4, drafter; it never runs in deterministic mode). The times were measured beside other load:
// the quiet block replaces them. A test asserts the default, because a default that turns off silently costs the whole
// gain.
inline constexpr bool kIkHostRingDefault = true;

inline bool ik_host_ring_enabled() {
    static const bool on = env::integer("TONA_IK_HOST_RING", kIkHostRingDefault ? 1 : 0) != 0;
    return on;
}

}  // namespace tona::cuda
