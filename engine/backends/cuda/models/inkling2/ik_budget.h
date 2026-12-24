// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The VRAM budget of Inkling on a CUDA card (what the plan of ik_vram_plan.h is given) from the model, the card and the
// host RAM now.
#pragma once

#include <algorithm>
#include <cstdint>

#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/models/inkling2/ik_expert_order.h"
#include "backends/cuda/models/inkling2/ik_geometry.h"
#include "backends/cuda/models/inkling2/ik_mem_stages.h"
#include "backends/cuda/models/inkling2/ik_ring_budget.h"
#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "backends/cuda/plan.h"
#include "core/memory/host_leave.h"
#include "models/inkling/vram_constants.h"
#include "models/inkling/vram_geometry.h"

namespace tona::cuda {

inline IkVramBudget ik_make_budget(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, int pass,
                                   bool has_drafter = false) {
    const Inkling2Hparams& h = m.hp();
    double host_ram = backend::free_ram_bytes();
    size_t usable = effective_free_vram(dev.free_vram, dev.total_vram, static_cast<size_t>(std::max(0.0, host_ram)),
                                        dev.integrated);
    const size_t reserve = cuda_startup_reserve_bytes(usable, dev.total_vram, dev.has_watchdog, dev.integrated);
    const double cap_gb = backend::vram_limit_gb();
    if (cap_gb > 0.0) usable = std::min(usable, (size_t)(cap_gb * 1e9));
    const size_t total_w = ik_weight_bytes(m);
    const size_t exp_w = ik_expert_weight_bytes(m);
    IkVramBudget b{};
    b.free_vram = (int64_t)usable;
    b.reserve = (int64_t)reserve;
    b.total_vram = (int64_t)dev.total_vram;
    b.held_by_others = dev.integrated ? -1 : b.total_vram - (int64_t)dev.free_vram;
    b.dense_weights = (int64_t)(total_w - exp_w);
    b.expert_weights = (int64_t)exp_w;
    b.state_and_work = inkling::cuda_fixed_bytes(ik_buffer_shape(h), pass, has_drafter ? inkling::kDsparkTargets : 0,
                                                 has_drafter, ik_dense_rounding_bytes(m));
    b.drafter_vram = has_drafter ? inkling::kCudaDrafterWeightBytes + inkling::kCudaDrafterExtraBytes : 0;
    b.kv_per_pos = (int64_t)ik_kv_row_bytes(h) + (has_drafter ? (int64_t)ik_drafter_kv_row_bytes(h) : 0);
    b.wanted_ctx = wanted;
    b.native_ctx = (int64_t)h.native_context;
    b.n_expert = (int)h.n_expert;
    b.n_layer = (int)h.n_layer;
    b.loop_start = (int)h.loop_start;
    b.loop_end = (int)h.loop_end;
    b.loop_count = (int)h.loop_count;
    b.layer_expert_bytes.reserve(h.n_layer);
    for (const Inkling2Layer& L : m.layers()) {
        int64_t lb = 0;
        if (L.moe.gate_exps) lb += (int64_t)L.moe.gate_exps->bytes;
        if (L.moe.down_exps) lb += (int64_t)L.moe.down_exps->bytes;
        b.layer_expert_bytes.push_back(lb);
    }
    b.cold_share = ik_expert_order(m).cold_share;
    b.auto_ctx = env::integer("TONA_CTX_AUTO", 0) != 0;
    if (dense_fp8_enabled())
        b.dense_fp8_bytes = inkling::cuda_fp8_bytes(ik_buffer_shape(h), pass),
        b.fp8_prefill_gain = inkling::kCudaFp8PrefillGain;
    b.decode_loss = ik_decode_loss(h, b, dev);
    ik_set_ring(m, b, pass);  // the ring or the direct reads, by one switch (ik_host_path.h)
    b.can_map_host = dev.can_map_host;
    const backend::HostRoom room = backend::host_room_now(host_ram);
    b.free_host_ram = room.leave_reserve, b.floor_host_ram = room.leave_floor;
    return b;
}

inline IkVramPlan ik_make_plan(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, int pass,
                               bool has_drafter = false) {
    return plan_ik_vram(ik_make_budget(m, dev, wanted, pass, has_drafter));
}

}  // namespace tona::cuda
