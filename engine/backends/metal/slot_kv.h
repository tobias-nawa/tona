// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// K and V planes of a conversation that grow in steps (core/memory/kv_dynamic.h) on the Mac, for the models whose
// cache is one plane per attention layer (Ornith, Bolt). The plan holds one conversation at the full context; every
// conversation starts with the first step and grows between passes while the GPU memory beside other programs holds
// the step, so a second conversation commits its rows only once it starts, and takes turns with the first when they no
// longer fit (Backend::kv_blocker, the park path of the server). Objective-C++ only (included by .mm).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "backends/metal/device.h"
#include "backends/metal/pool_check.h"
#include "base/env.h"
#include "core/memory/kv_dynamic.h"

namespace tona::metal {

inline int64_t slot_kv_step_init() { return env::integer("TONA_KV_STEP_INIT", backend::kDefaultKvStepInit); }

// The first step of a conversation's planes
inline int64_t slot_kv_first(int64_t max_ctx) { return backend::kv_step_init(max_ctx, slot_kv_step_init()); }

// A buffer of `bytes` holding the first `keep` bytes of b, which is released first: the extra peak is one plane. A
// plane already that large was grown by an earlier call that failed at a later plane.
inline void slot_kv_regrow(Device& dev, Buf& b, uint64_t bytes, uint64_t keep) {
    const uint64_t floats = (bytes + 3) / 4;
    if (b.b && b.b.length >= floats * 4) return;
    Buf next = dev.floats(floats);  // zeroed
    if (keep > 0 && b.b) std::memcpy(next.b.contents, b.b.contents, std::min<uint64_t>(keep, b.b.length));
    dev.release(b);
    b = next;
}

// Whether `grow` more bytes fit into what a start may hold beside other programs (pool_check.h usable_bytes): on
// unified memory an allocation over it does not fail, it makes every pass several times slower
inline bool slot_kv_fits(Device& dev, int64_t mapped, uint64_t grow) {
    const int64_t usable = usable_bytes((int64_t)dev.dev().recommendedMaxWorkingSetSize, dev.others_in_use());
    return mapped + (int64_t)dev.allocated() + (int64_t)grow <= usable;
}

}  // namespace tona::metal
