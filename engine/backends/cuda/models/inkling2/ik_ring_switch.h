// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The switch of the device ring of the host experts, read by the plan (which then reserves its bytes) and by the
// forward pass (which then runs it), so the two always agree.
#pragma once

#include "base/env.h"

namespace tona::cuda {

// TONA_IK_HOST_RING=1 turns the ring on. Off by default while the reply with the ring is not bit-equal to the one
// without it; a plan without the ring gives its memory to experts and context.
inline bool ik_host_ring_enabled() {
    static const bool on = env::integer("TONA_IK_HOST_RING", 0) != 0;
    return on;
}

}  // namespace tona::cuda
