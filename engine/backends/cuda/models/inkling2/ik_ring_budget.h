// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the CUDA budget of Inkling takes from measurements: the price of experts in host RAM and the host-expert ring
// (bytes and copy time from the experts each layer has in VRAM).
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/host_read.h"
#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "models/inkling/host_read_price.h"
#include "models/inkling/host_ring_plan.h"
#include "models/inkling/inkling2_loop.h"
#include "models/inkling/vram_constants.h"

namespace tona::cuda {

// The decode speed lost with a placement of experts (models/inkling/host_read_price.h): the picks that miss in each
// layer over its visits, at the rate the card reads mapped host memory (measured at the start) times the share a decode
// pass reaches, against the time of a token with every expert resident. A rate that could not be measured counts as
// almost nothing, so no expert is moved for context.
inline std::function<double(const std::vector<int>&)> ik_decode_loss(const Inkling2Hparams& h, const IkVramBudget& b,
                                                                     const DeviceInfo& dev) {
    inkling::HostReadShape s;
    s.n_layer = b.n_layer, s.loop_start = b.loop_start, s.loop_end = b.loop_end, s.loop_count = b.loop_count;
    s.n_expert = b.n_expert, s.n_used = (int)h.n_used, s.dense_bytes = b.dense_weights;
    s.layer_expert_bytes = b.layer_expert_bytes;
    const double measured = host_read_bytes_per_s();
    constexpr double kUnmeasured = 1e6;  // bytes per second: a price so high that the rule keeps every expert
    return inkling::make_decode_loss(std::move(s), dev.bw_gbps * 1e9,
                                     (measured > 0.0 ? measured : kUnmeasured) * inkling::kDecodeBandwidthShare,
                                     b.cold_share);
}

// The device ring of the host experts as the plan counts it (host_ring_plan.h): bytes and copy time from the experts
// each layer has in VRAM, the link measured at the start
inline void ik_set_ring(const Inkling2LoopModel& m, IkVramBudget& b, int pass) {
    inkling::RingShape s;
    s.n_layer = b.n_layer, s.loop_start = b.loop_start, s.loop_end = b.loop_end, s.loop_count = b.loop_count;
    s.n_expert = b.n_expert, s.pass_compute_seconds = inkling::cuda_pass_compute_seconds(pass);
    for (const Inkling2Layer& L : m.layers()) {
        const int64_t g = L.moe.gate_exps ? (int64_t)L.moe.gate_exps->bytes : 0;
        const int64_t d = L.moe.down_exps ? (int64_t)L.moe.down_exps->bytes : 0;
        s.layer_bytes.push_back(g + d), s.tensor_bytes.push_back(std::max(g, d));
    }
    const double link = host_copy_bytes_per_s();
    b.ring_bytes = [s, link](const std::vector<int>& slots, double shared) {
        return inkling::ring_need(s, slots, link, shared).bytes;
    };
    b.ring_parts = [s, link](const std::vector<int>& slots, double shared) {
        return inkling::ring_need(s, slots, link, shared).parts;
    };
    b.ring_copy_seconds = [s, link](const std::vector<int>& slots, double shared) {
        return inkling::ring_need(s, slots, link, shared).copy_seconds;
    };
}

}  // namespace tona::cuda
