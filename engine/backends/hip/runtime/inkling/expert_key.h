// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which expert pick profile belongs to the loaded Inkling file (core/experts/pick_order.h).
#pragma once

#include <cstdio>
#include <string>

#include "core/experts/inkling_mini_profile.h"
#include "core/experts/pick_order.h"
#include "models/inkling/inkling2_loop.h"

namespace tona::inkling {

// The expert tensors of this model file: a profile counted on one quantization is not used for another
inline backend::ExpertProfileKey expert_profile_key(const Inkling2LoopModel& m) {
    const TensorInfo* t = m.layers().empty() ? nullptr : m.layers()[0].moe.gate_exps;
    return {m.hp().n_layer, m.hp().n_expert, t ? t->type : 0u, t ? (uint32_t)t->dims[0] : 0u,
            t ? (uint32_t)t->dims[1] : 0u};
}

// One line on stderr when a profile is not used
inline void log_expert_profile(const std::string& msg) { std::fprintf(stderr, "inkling experts: %s\n", msg.c_str()); }

// The order of the experts of this model file: the user's profile, the shipped one, else the index order
inline backend::PickOrder expert_pick_order(const Inkling2LoopModel& m) {
    return backend::default_pick_order(expert_profile_key(m), backend::inkling_mini_profile(), log_expert_profile);
}

}  // namespace tona::inkling
