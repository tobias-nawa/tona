// Pure VRAM and MoE host-RAM expert offload planner for Inkling-2-Mini (HIP backend):
// - Preserves the 100 % VRAM fast path whenever all routed experts + dense weights + DSpark + KV + reserve fit.
// - On tighter GPUs (8 GB / 12 GB VRAM), keeps dense weights + DSpark + KV in VRAM and fills looped core layers
//   [loop_start..loop_end) to 100 % VRAM first (visited 3x/token = 75 % of MoE expert traffic; ik_llama.cpp #3077),
//   then distributes remaining VRAM expert slots evenly across prelude and coda layers.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <vector>

namespace tona::gpu::inkling {

struct VramBudget {
    int64_t free_vram = 0;           // free VRAM bytes (already capped by TONA_VRAM_GB if set)
    int64_t reserve = 0;             // desktop/safety reserve bytes
    int64_t non_expert_weights = 0;  // dense weights, norms, controllers, routers, output head
    int64_t expert_weights = 0;      // total routed MoE expert weights across all physical layers
    int64_t fixed_buffers = 0;       // chunk work buffers, local KV rings, conv states
    int64_t drafter_bytes = 0;       // optional DSpark drafter VRAM (0 when no drafter)
    int64_t bytes_per_pos = 0;       // global KV cache bytes per context position
    int64_t wanted_ctx = 0;          // requested context length
    int n_expert = 0;                // routed experts per physical layer (128 for Inkling-2-Mini)
    int64_t free_host_ram = 0;       // available host RAM bytes for offloaded experts (0 = unchecked)
    int n_layer = 24;                // total physical MoE layers
    int loop_start = 6;              // first looped core layer (inclusive)
    int loop_end = 18;               // last looped core layer (exclusive)
};

struct VramPlan {
    int64_t max_ctx = 0;
    int vram_experts_per_layer = 0;  // average across layers; == n_expert on 100 % VRAM fast path
    std::vector<int> vram_experts;   // per physical layer (0..n_expert)
    int n_expert = 0;
    size_t vram_expert_bytes = 0;
    size_t host_expert_bytes = 0;
    bool offload() const {
        if (!vram_experts.empty()) {
            return std::any_of(vram_experts.begin(), vram_experts.end(), [&](int v) { return v < n_expert; });
        }
        return vram_experts_per_layer < n_expert;
    }
};

inline void check_host_ram(size_t host_bytes, int64_t free_host_ram) {
    if (host_bytes == 0 || free_host_ram <= 0) return;
    if ((int64_t)host_bytes > free_host_ram) {
        throw std::runtime_error(
            std::format("Inkling: offloaded experts need {:.1f} GiB of host RAM, only {:.1f} GiB are available",
                        host_bytes / 1073741824.0, free_host_ram / 1073741824.0));
    }
}

// Distribute fit_slots individual expert slots across L physical layers: looped core [core_start..core_end) fills to E
// first (3x traffic per token), then remaining slots split evenly across prelude and coda layers.
inline std::vector<int> allocate_core_first(int L, int E, int core_start, int core_end, int64_t fit_slots) {
    std::vector<int> out((size_t)L, 0);
    const int cs = std::clamp(core_start, 0, L);
    const int ce = std::clamp(core_end, cs, L);
    const int n_core = ce - cs;
    const int n_outer = L - n_core;
    const int64_t core_slots = std::min<int64_t>(fit_slots, (int64_t)n_core * E);
    if (n_core > 0 && core_slots > 0) {
        const int base = (int)(core_slots / n_core);
        const int rem = (int)(core_slots % n_core);
        for (int i = 0; i < n_core; i++)
            out[static_cast<size_t>(cs) + static_cast<size_t>(i)] = base + (i < rem ? 1 : 0);
    }
    const int64_t outer_slots = fit_slots - core_slots;
    if (n_outer > 0 && outer_slots > 0) {
        const int base = (int)(outer_slots / n_outer);
        const int rem = (int)(outer_slots % n_outer);
        int k = 0;
        for (int il = 0; il < L; il++) {
            if (il >= cs && il < ce) continue;
            out[(size_t)il] = base + (k < rem ? 1 : 0);
            k++;
        }
    }
    return out;
}

inline VramPlan plan_vram(const VramBudget& b) {
    const int L = std::max(1, b.n_layer);
    const int64_t min_ctx = std::min<int64_t>(b.wanted_ctx, 256);
    const int64_t usable = b.free_vram - b.reserve;
    const int64_t base_no_exp = b.non_expert_weights + b.fixed_buffers + b.drafter_bytes;
    const int64_t avail_full = usable - base_no_exp - b.expert_weights;
    const int64_t fit_full = b.bytes_per_pos > 0 ? avail_full / b.bytes_per_pos : b.wanted_ctx;
    const int64_t full_min = std::min<int64_t>(b.wanted_ctx, 2048);

    // Fast path: all routed experts + wanted (or >= 2048) context fit in VRAM without offload
    if (fit_full >= std::max<int64_t>(min_ctx, full_min)) {
        VramPlan p;
        p.max_ctx = std::min(b.wanted_ctx, fit_full);
        p.vram_experts_per_layer = b.n_expert;
        p.vram_experts.assign((size_t)L, b.n_expert);
        p.n_expert = b.n_expert;
        p.vram_expert_bytes = (size_t)std::max<int64_t>(0, b.expert_weights);
        p.host_expert_bytes = 0;
        return p;
    }

    // Offload path: dense weights + fixed buffers + drafter + minimum KV must fit in VRAM
    const int64_t avail_offload = usable - base_no_exp;
    const int64_t fit_max = b.bytes_per_pos > 0 ? avail_offload / b.bytes_per_pos : b.wanted_ctx;
    if (fit_max < min_ctx || b.n_expert <= 0 || b.expert_weights <= 0) {
        throw std::runtime_error(
            std::format("Inkling: {:.1f} GiB of VRAM free, not enough for the dense weights and state",
                        b.free_vram / 1073741824.0));
    }

    // Reserve KV cache for wanted_ctx (capped to at most 25 % of post-base VRAM when wanted_ctx > 4096 so experts keep
    // at least 75 % of the remaining VRAM on 8-12 GB cards).
    int64_t ctx = std::min(b.wanted_ctx, fit_max);
    if (b.bytes_per_pos > 0 && ctx > 4096) {
        const int64_t kv_cap = std::max<int64_t>(4096, (avail_offload / 4) / b.bytes_per_pos);
        ctx = std::min(ctx, kv_cap);
    }
    const int64_t kv_bytes = ctx * b.bytes_per_pos;
    const int64_t exp_avail = std::max<int64_t>(0, avail_offload - kv_bytes);
    const int64_t total_slots = (int64_t)L * b.n_expert;
    const int64_t bytes_per_one = (b.expert_weights + total_slots - 1) / total_slots;
    const int64_t fit_slots =
        bytes_per_one > 0 ? std::clamp<int64_t>(exp_avail / bytes_per_one, 0, total_slots) : total_slots;

    VramPlan p;
    p.max_ctx = ctx;
    p.vram_experts = allocate_core_first(L, b.n_expert, b.loop_start, b.loop_end, fit_slots);
    p.vram_experts_per_layer = (int)(fit_slots / L);
    p.n_expert = b.n_expert;
    const auto q = static_cast<uint64_t>(b.expert_weights / total_slots);
    const auto r = static_cast<uint64_t>(b.expert_weights % total_slots);
    const auto ufit = static_cast<uint64_t>(fit_slots);
    p.vram_expert_bytes = static_cast<size_t>(q * ufit + (r * ufit) / static_cast<uint64_t>(total_slots));
    p.host_expert_bytes = (size_t)b.expert_weights - p.vram_expert_bytes;
    check_host_ram(p.host_expert_bytes, b.free_host_ram);
    return p;
}

}  // namespace tona::gpu::inkling
