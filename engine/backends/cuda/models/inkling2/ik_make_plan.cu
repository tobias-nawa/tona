// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The VRAM budget and plan of the Inkling CUDA backend, the choice of the prefill chunk, and the choice of the drafter.
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "backends/cuda/cuda.h"
#include "backends/cuda/device.h"
#include "backends/cuda/gemm/dense_gemm.h"
#include "backends/cuda/models/inkling2/ik_expert_order.h"
#include "backends/cuda/models/inkling2/ik_geometry.h"
#include "backends/cuda/models/inkling2/ik_host_path.h"
#include "backends/cuda/models/inkling2/ik_make_plan.h"
#include "backends/cuda/models/inkling2/ik_ring_budget.h"
#include "backends/cuda/plan.h"
#include "core/memory/budget.h"
#include "models/inkling/host_read_price.h"
#include "models/inkling/kv_format.h"
#include "models/inkling/pass_choice.h"
#include "models/inkling/vram_constants.h"
#include "models/inkling/vram_geometry.h"

namespace tona::cuda {

IkVramBudget ik_make_budget(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, int pass,
                            bool has_drafter) {
    const Inkling2Hparams& h = m.hp();
    double host_ram = backend::free_ram_bytes();
    const size_t free_ram_b = static_cast<size_t>(std::max(0.0, host_ram));
    size_t usable = effective_free_vram(dev.free_vram, dev.total_vram, free_ram_b, dev.integrated);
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
    if (const double ram_cap = backend::ram_limit_gb(); ram_cap > 0.0) host_ram = std::min(host_ram, ram_cap * 1e9);
    b.free_host_ram = inkling::free_host_bytes_after_headroom(host_ram);
    return b;
}

IkVramPlan ik_make_plan(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, int pass, bool has_drafter) {
    return plan_ik_vram(ik_make_budget(m, dev, wanted, pass, has_drafter));
}

bool ik_enable_drafter(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, bool requested) {
    if (!requested || env::flag("TONA_CUDA_FORCE_DRAFTER")) return requested;
    const IkVramBudget bw = ik_make_budget(m, dev, wanted, kIkMaxPass, true);
    const IkVramBudget bn = ik_make_budget(m, dev, wanted, kIkMaxPass, false);
    try {
        const IkVramPlan pn = plan_ik_vram(bn);
        const IkVramPlan pw = plan_ik_vram(bw);
        if (!ik_should_skip_drafter(bw, pw, pn)) return true;
        std::fprintf(stderr,
                     "inkling offload: skipping DSpark on tight VRAM (would drop loop-core experts from %d/%d to "
                     "%d/%d; set TONA_CUDA_FORCE_DRAFTER=1 to force)\n",
                     ik_loop_core_min_slots(bn, pn), bw.n_expert, ik_loop_core_min_slots(bw, pw), bw.n_expert);
        return false;
    } catch (const std::runtime_error&) {
        try {
            (void)plan_ik_vram(bn);
            std::fprintf(stderr, "inkling offload: skipping DSpark on tight VRAM (dense + drafter exceeds budget)\n");
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    }
}

// The prefill chunk (the widest pass): 1,024 or 512, by the comparison of time in models/inkling/pass_choice.h (the
// faster prefill of the wide pass against the decode lost on the experts its buffers push to host RAM). Never above
// 1,024: 2,048 gave 12 % less prefill at 17K and 2 % more at 58K, and costs 816 MiB (ABBA 2026-12-23).
int ik_choose_pass(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, bool has_drafter) {
    const int forced = (int)env::integer("TONA_PREFILL_CHUNK", 0);
    if (forced) return std::clamp(forced, 128, kIkWidestPass);
    if (dev.has_watchdog && dev.total_vram <= (9ULL << 30)) return kIkMaxPass;
    // the placement each pass leaves, and what it costs in decode speed
    auto placed = [&](int pass) {
        try {
            return ik_make_plan(m, dev, wanted, pass, has_drafter).vram_experts_by_layer;
        } catch (const std::runtime_error&) {
            return std::vector<int>{};  // the card does not start with this pass
        }
    };
    const std::vector<int> narrow = placed(kIkMaxPass), wide = placed(kIkDefaultPass);
    if (wide.empty()) return kIkMaxPass;
    if (narrow.empty()) return kIkDefaultPass;
    const IkVramBudget priced = ik_make_budget(m, dev, wanted, kIkDefaultPass, has_drafter);
    const tona::inkling::PassRates rates = ik_pass_rates(priced, narrow, wide);
    return tona::inkling::pass_tradeoff(priced.decode_loss(narrow), priced.decode_loss(wide), rates).wide_pays
               ? kIkDefaultPass
               : kIkMaxPass;
}

}  // namespace tona::cuda
