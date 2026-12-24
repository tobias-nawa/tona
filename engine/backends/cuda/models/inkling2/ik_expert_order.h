// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Which experts of each layer stay in VRAM: the order of core/experts/pick_order.h for the loaded model file.
#pragma once

#include <cstdio>
#include <string>

#include "core/experts/inkling_mini_profile.h"
#include "core/experts/pick_order.h"
#include "models/inkling/inkling2_loop.h"

namespace tona::cuda {

// The user's profile (TONA_EXPERT_PROFILE, "none": index order), else the shipped one when it belongs to this model
// file (layers, experts, quantization and shape of the expert tensors), else the index order
inline backend::PickOrder ik_expert_order(const Inkling2LoopModel& m) {
    const TensorInfo* t = m.layers().empty() ? nullptr : m.layers()[0].moe.gate_exps;
    const backend::ExpertProfileKey key{m.hp().n_layer, m.hp().n_expert, t ? t->type : 0u,
                                        t ? (uint32_t)t->dims[0] : 0u, t ? (uint32_t)t->dims[1] : 0u};
    return backend::default_pick_order(key, backend::inkling_mini_profile(), [](const std::string& msg) {
        std::fprintf(stderr, "inkling experts: %s\n", msg.c_str());
    });
}

}  // namespace tona::cuda
