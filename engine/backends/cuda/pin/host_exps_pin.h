// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The pinned copy of one layer's experts and its give-back: what the CUDA models share under the pinned tier
// (host_exps_tier.h). Unpinned, the layer is read from the model file through the page cache, byte for byte the same.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/offload/expert_seed.h"
#include "backends/cuda/pin/host_exps_tier.h"
#include "backends/cuda/weights.h"
#include "core/experts/expert_tiers.h"
#include "models/blocks.h"

namespace tona::cuda {

inline size_t layer_exps_bytes(const MoeWeights& src) {
    return src.gate_exps->bytes + src.up_exps->bytes + src.down_exps->bytes;
}

// Copies the layer's experts into pinned memory and points the host tier at the copy
inline void pin_layer_exps(const MoeWeights& src, HostLayerExps& dst) {
    dst.pin_gate.alloc(src.gate_exps->bytes);
    dst.pin_up.alloc(src.up_exps->bytes);
    dst.pin_down.alloc(src.down_exps->bytes);
    std::memcpy(dst.pin_gate.as<uint8_t>(), src.gate_exps->data, src.gate_exps->bytes);
    std::memcpy(dst.pin_up.as<uint8_t>(), src.up_exps->data, src.up_exps->bytes);
    std::memcpy(dst.pin_down.as<uint8_t>(), src.down_exps->data, src.down_exps->bytes);
    dst.gate = dst.pin_gate.as<uint8_t>();
    dst.up = dst.pin_up.as<uint8_t>();
    dst.down = dst.pin_down.as<uint8_t>();
}

// Points the host tier at the model file first, then frees the pinned copy: no task may name the memory that goes
inline void unpin_layer_exps(const MoeWeights& src, HostLayerExps& dst) {
    dst.gate = src.gate_exps->data;
    dst.up = src.up_exps->data;
    dst.down = src.down_exps->data;
    dst.pin_gate.reset();
    dst.pin_up.reset();
    dst.pin_down.reset();
}

// The layers of the model as pieces of the tier (the bytes of a layer's experts and its picks in the profile) and which
// of them are pinned at the start: the most used that fit `budget`
// `budget` 0: nothing is pinned (the experts are resident, or there is no RAM for them)
template <class MoeOf>
PinSet choose_pins(uint32_t n_layer, MoeOf&& moe_of, const ExpertSeed& seed, size_t budget) {
    PinSet set;
    if (budget == 0) {
        set.held.assign(n_layer, false);
        return set;
    }
    set.pieces.resize(n_layer);
    for (uint32_t l = 0; l < n_layer; ++l)
        set.pieces[l] = {static_cast<int64_t>(layer_exps_bytes(moe_of(l))), seed.layer_use(l)};
    // As on HIP (core/experts/expert_tiers.h): a part is pinned only with a profile to rank by, and when at least 70 %
    // of the experts fit; otherwise all or none
    int64_t all = 0;
    for (const backend::PinPiece& p : set.pieces) all += p.bytes;
    const bool part_ok =
        seed.active() && backend::partial_pin_worthwhile(static_cast<int64_t>(budget), static_cast<size_t>(all));
    set.held = backend::pin_start_set(set.pieces, static_cast<int64_t>(budget));
    if (static_cast<int64_t>(budget) < all && !part_ok) set.held.assign(n_layer, false);
    return set;
}

// Hands the tier its pieces and the two hooks. The model object must stay where it is: the hooks name its layers.
template <class MoeOf, class ExpsOf>
void start_host_tier(HostExpsTier& tier, PinSet set, const ExpertSeed& seed, MoeOf moe_of, ExpsOf exps_of,
                     int64_t free_after_start) {
    HostExpsTier::Hooks hooks;
    hooks.release = [moe_of, exps_of](uint32_t l) { unpin_layer_exps(moe_of(l), exps_of(l)); };
    hooks.reload = [moe_of, exps_of](uint32_t l) {
        try {
            pin_layer_exps(moe_of(l), exps_of(l));
        } catch (const std::exception&) {
            unpin_layer_exps(moe_of(l), exps_of(l));  // no pinned memory to be had: the layer stays given back
            return false;
        }
        return true;
    };
    tier.start(std::move(set.pieces), std::move(set.held), seed.active(), std::move(hooks), free_after_start);
}

}  // namespace tona::cuda
