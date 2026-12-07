// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host VRAM budget planner for CUDA Inkling-2-Mini (inkling2_loop): decides context length and how many routed
// experts per layer reside in VRAM vs zero-copy mapped host RAM. Keeps the 100 % VRAM fast path on 16+ GB GPUs.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tona::cuda {

struct IkVramBudget {
    int64_t free_vram = 0;
    int64_t reserve = 0;
    int64_t dense_weights = 0;
    int64_t expert_weights = 0;
    int64_t state_and_work = 0;
    int64_t drafter_vram = 0;
    int64_t kv_per_pos = 0;
    int64_t wanted_ctx = 0;
    int64_t native_ctx = 0;
    int n_expert = 0;
    int n_layer = 0;
    int loop_start = 0;
    int loop_end = 0;
    int loop_count = 1;
    std::vector<int64_t> layer_expert_bytes;  // optional per-layer bytes (mixed-bpw GGUF); empty = uniform
    int64_t free_host_ram = 0;                // 0 = unchecked
    bool can_map_host = true;
};

struct IkVramPlan {
    int64_t max_ctx = 0;
    int vram_experts_per_layer = 0;
    int64_t vram_expert_bytes = 0;
    int64_t host_expert_bytes = 0;
    std::vector<int> vram_experts_by_layer;  // empty: uniform vram_experts_per_layer
};

inline int64_t fill_ik_group_bytes(const std::vector<int>& layers, const std::vector<int64_t>& ebytes, int n_expert,
                                   int64_t budget, std::vector<int>& out) {
    int64_t group_step = 0;
    for (const int l : layers) group_step += ebytes[(size_t)l];
    if (layers.empty() || group_step <= 0 || budget <= 0) return 0;
    const int base = (int)std::min<int64_t>(n_expert, budget / group_step);
    int64_t used = 0;
    for (const int l : layers) {
        out[(size_t)l] = base;
        used += (int64_t)base * ebytes[(size_t)l];
    }
    if (base >= n_expert) return used;
    for (const int l : layers) {
        if (out[(size_t)l] < n_expert && used + ebytes[(size_t)l] <= budget) {
            ++out[(size_t)l];
            used += ebytes[(size_t)l];
        }
    }
    return used;
}

// Fill looped core layers [loop_start, loop_end) to n_expert first, then outer layers, using exact per-layer expert
// byte sizes so mixed-precision quantizations (e.g. IQ3_S core / IQ1_S prelude) never exceed exp_room.
inline int64_t fill_ik_layer_slots(const IkVramBudget& b, int64_t exp_room, std::vector<int>& out) {
    out.assign((size_t)b.n_layer, 0);
    std::vector<int64_t> ebytes((size_t)b.n_layer, 0);
    if ((int)b.layer_expert_bytes.size() == b.n_layer) {
        for (int l = 0; l < b.n_layer; ++l) ebytes[(size_t)l] = b.layer_expert_bytes[(size_t)l] / b.n_expert;
    } else {
        const int64_t per = b.expert_weights / ((int64_t)b.n_layer * b.n_expert);
        ebytes.assign((size_t)b.n_layer, per);
    }
    const bool looped = b.loop_count > 1 && b.loop_start >= 0 && b.loop_end > b.loop_start && b.loop_end <= b.n_layer;
    std::vector<int> core, outer;
    for (int l = 0; l < b.n_layer; ++l) {
        if (!looped || (l >= b.loop_start && l < b.loop_end))
            core.push_back(l);
        else
            outer.push_back(l);
    }
    int64_t used = fill_ik_group_bytes(core, ebytes, b.n_expert, exp_room, out);
    used += fill_ik_group_bytes(outer, ebytes, b.n_expert, exp_room - used, out);
    return used;
}

inline int64_t fit_full_vram_ctx(const IkVramBudget& b, int64_t room, int64_t native, int64_t min_ctx, int64_t min_kv) {
    const int64_t full_room = room - b.expert_weights;
    if (full_room < min_kv) return 0;
    const int64_t fit = b.kv_per_pos > 0 ? full_room / b.kv_per_pos : native;
    const int64_t ctx = std::min({b.wanted_ctx > 0 ? b.wanted_ctx : fit, fit, native});
    if (ctx < min_ctx) return 0;
    if (b.wanted_ctx > 0 && ctx < std::min(b.wanted_ctx, native)) return 0;
    return ctx;
}

inline void check_ik_host_offload(const IkVramBudget& b, int64_t host_bytes) {
    if (host_bytes <= 0) return;
    if (!b.can_map_host)
        throw std::runtime_error("CUDA inkling2_loop: GPU does not support mapped host memory for expert offload");
    if (b.free_host_ram > 0 && host_bytes > b.free_host_ram)
        throw std::runtime_error("CUDA inkling2_loop: offloaded experts need " + std::to_string(host_bytes >> 20) +
                                 " MiB of host RAM, only " + std::to_string(b.free_host_ram >> 20) +
                                 " MiB are available");
}

inline IkVramPlan plan_ik_vram(const IkVramBudget& b) {
    constexpr int64_t kMinCtx = 2048;
    const int64_t usable = b.free_vram - b.reserve;
    const int64_t base = b.dense_weights + b.state_and_work + b.drafter_vram;
    const int64_t room = usable - base;
    if (room <= 0)
        throw std::runtime_error("CUDA inkling2_loop: dense weights and state need " +
                                 std::to_string((base + b.reserve) >> 20) + " MiB of VRAM, " +
                                 std::to_string(b.free_vram >> 20) + " MiB are usable");
    const int64_t native = b.native_ctx > 0 ? b.native_ctx : kMinCtx;
    const int64_t min_kv = b.kv_per_pos > 0 ? kMinCtx * b.kv_per_pos : 0;
    if (room < min_kv)
        throw std::runtime_error("CUDA inkling2_loop: after dense weights the VRAM cannot hold " +
                                 std::to_string(kMinCtx) + " tokens of KV cache");

    // 100 % VRAM fast path: when all experts + requested (or >= 2048) KV fit in VRAM, offload nothing.
    const int64_t full_ctx = fit_full_vram_ctx(b, room, native, kMinCtx, min_kv);
    if (full_ctx > 0) {
        std::vector<int> by_layer;
        if (b.n_layer > 0) by_layer.assign((size_t)b.n_layer, b.n_expert);
        return {full_ctx, b.n_expert, b.expert_weights, 0, std::move(by_layer)};
    }

    // MoE host-RAM offload path: cap KV at <= 25 % of post-base VRAM (floor 2048) so experts keep max VRAM slots.
    int64_t ctx = b.wanted_ctx > 0 ? std::min(b.wanted_ctx, native) : std::min<int64_t>(8192, native);
    if (b.kv_per_pos > 0) ctx = std::min(ctx, std::max(kMinCtx, (room / 4) / b.kv_per_pos));
    ctx = std::max(kMinCtx, ctx);
    const int64_t exp_room = std::max<int64_t>(0, room - ctx * b.kv_per_pos);
    int vram_exp = b.n_expert;
    int64_t vram_bytes = b.expert_weights;
    std::vector<int> by_layer;
    if (b.expert_weights > 0 && b.n_expert > 0) {
        if (b.n_layer > 0) {
            vram_bytes = fill_ik_layer_slots(b, exp_room, by_layer);
            int64_t sum_slots = 0;
            for (const int s : by_layer) sum_slots += s;
            vram_exp = (int)(sum_slots / b.n_layer);
        } else {
            vram_exp = (int)std::clamp<int64_t>((exp_room * b.n_expert) / b.expert_weights, 0, b.n_expert);
            vram_bytes = (b.expert_weights * vram_exp) / b.n_expert;
        }
    }
    const int64_t host_bytes = b.expert_weights - vram_bytes;
    check_ik_host_offload(b, host_bytes);
    return {ctx, vram_exp, vram_bytes, host_bytes, std::move(by_layer)};
}

// Per-call token stride of IkCudaBackend::prefill(). Under TONA_DETERMINISTIC=1 without NLL, stay in narrow passes
// (<= max_narrow = 8) so prefill matches single-token decode arithmetic bit-for-bit across cached vs fresh turns.
inline int ik_prefill_step_chunk(int chunk, bool want_nll, bool deterministic, int max_narrow = 8) {
    if (want_nll) return 128;
    if (deterministic) return max_narrow;
    return chunk;
}

// Minimum VRAM expert slots across looped core layers [loop_start, loop_end), or vram_experts_per_layer if unlooped.
inline int ik_loop_core_min_slots(const IkVramBudget& b, const IkVramPlan& p) {
    if (p.vram_experts_by_layer.empty() || b.loop_count <= 1 || b.loop_start < 0 || b.loop_end <= b.loop_start ||
        b.loop_end > (int)p.vram_experts_by_layer.size())
        return p.vram_experts_per_layer;
    int m = b.n_expert;
    for (int l = b.loop_start; l < b.loop_end; ++l) m = std::min(m, p.vram_experts_by_layer[(size_t)l]);
    return m;
}

// True when reserving VRAM for the optional DSpark drafter evicts looped core experts from VRAM. Looped core layers
// execute loop_count (4x) per token, so spilling core experts to host RAM costs more PCIe latency than DSpark recovers
// on 8 GB GPUs (research/measurements/2026-12-07-cuda-final-sweep-rtx4060ti.md).
inline bool ik_should_skip_drafter(const IkVramBudget& b, const IkVramPlan& with_dr, const IkVramPlan& without_dr) {
    if (b.drafter_vram <= 0 || b.n_expert <= 0 || b.loop_count <= 1) return false;
    const int c_with = ik_loop_core_min_slots(b, with_dr);
    const int c_without = ik_loop_core_min_slots(b, without_dr);
    return c_with < b.n_expert && c_with < c_without;
}

}  // namespace tona::cuda
