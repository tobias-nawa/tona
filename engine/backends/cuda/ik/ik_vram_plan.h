// Pure host VRAM budget planner for CUDA Inkling-2-Mini (inkling2_loop): decides context length and how many routed
// experts per layer reside in VRAM vs zero-copy mapped host RAM. Keeps the 100 % VRAM fast path on 16+ GB GPUs.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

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
    int64_t free_host_ram = 0;  // 0 = unchecked
    bool can_map_host = true;
};

struct IkVramPlan {
    int64_t max_ctx = 0;
    int vram_experts_per_layer = 0;
    int64_t vram_expert_bytes = 0;
    int64_t host_expert_bytes = 0;
};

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
    if (full_ctx > 0) return {full_ctx, b.n_expert, b.expert_weights, 0};

    // MoE host-RAM offload path: cap KV at <= 25 % of post-base VRAM (floor 2048) so experts keep max VRAM slots.
    int64_t ctx = b.wanted_ctx > 0 ? std::min(b.wanted_ctx, native) : std::min<int64_t>(8192, native);
    if (b.kv_per_pos > 0) ctx = std::min(ctx, std::max(kMinCtx, (room / 4) / b.kv_per_pos));
    ctx = std::max(kMinCtx, ctx);
    const int64_t exp_room = std::max<int64_t>(0, room - ctx * b.kv_per_pos);
    int vram_exp = b.n_expert;
    if (b.expert_weights > 0 && b.n_expert > 0)
        vram_exp = (int)std::clamp<int64_t>((exp_room * b.n_expert) / b.expert_weights, 0, b.n_expert);
    const int64_t vram_bytes = b.n_expert > 0 ? (b.expert_weights * vram_exp) / b.n_expert : 0;
    const int64_t host_bytes = b.expert_weights - vram_bytes;
    check_ik_host_offload(b, host_bytes);
    return {ctx, vram_exp, vram_bytes, host_bytes};
}

}  // namespace tona::cuda
