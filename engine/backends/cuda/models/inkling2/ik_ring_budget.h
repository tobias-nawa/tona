// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the CUDA budget of Inkling takes from measurements: the price of experts in host RAM and the host-expert ring
// (bytes and copy time from the experts each layer has in VRAM).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <utility>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/host_read.h"
#include "backends/cuda/host_rows_switch.h"
#include "backends/cuda/models/inkling2/ik_host_path.h"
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
    return inkling::make_decode_loss(
        std::move(s), dev.bw_gbps * 1e9,
        (measured > 0.0 ? measured : inkling::kUnmeasuredHostRate) * inkling::decode_host_share(host_rows_enabled()),
        b.cold_share);
}

// The experts that wait in host RAM as the plan counts them (ik_host_path.h): the shape of the model's expert tensors,
// the link and the direct read rate measured at the start
inline void ik_set_ring(const Inkling2LoopModel& m, IkVramBudget& b, int pass) {
    inkling::RingShape s;
    s.n_layer = b.n_layer, s.loop_start = b.loop_start, s.loop_end = b.loop_end, s.loop_count = b.loop_count;
    s.n_expert = b.n_expert, s.pass_compute_seconds = inkling::cuda_pass_compute_seconds(pass);
    s.wide_graphs = inkling::cuda_wide_graph_count(pass);
    for (const Inkling2Layer& L : m.layers()) {
        const int64_t g = L.moe.gate_exps ? (int64_t)L.moe.gate_exps->bytes : 0;
        const int64_t d = L.moe.down_exps ? (int64_t)L.moe.down_exps->bytes : 0;
        s.layer_bytes.push_back(g + d), s.tensor_bytes.push_back(std::max(g, d));
    }
    ik_set_host_path(s, b, host_copy_bytes_per_s(), host_read_bytes_per_s());
}

// What the plan decided and the rates it was made with, to compare with the setup's plan (TONA_CUDA_ALLOC_CHECK)
inline void ik_log_plan(const IkVramPlan& p, int pass, const DeviceInfo& dev) {
    const auto& v = p.vram_experts_by_layer;
    const int lo = v.empty() ? p.vram_experts_per_layer : *std::min_element(v.begin(), v.end());
    const int hi = v.empty() ? p.vram_experts_per_layer : *std::max_element(v.begin(), v.end());
    std::fprintf(
        stderr,
        "cuda inkling2: plan: pass %d, experts per layer %d to %d, ring parts %d, host copy %.2f GB/s, host read "
        "%.2f GB/s, device %.0f GB/s\n",
        pass, lo, hi, p.ring_parts, host_copy_bytes_per_s() / 1e9, host_read_bytes_per_s() / 1e9, dev.bw_gbps);
}

}  // namespace tona::cuda
