// Pure host-side planning helpers for the CUDA backend (VRAM budget, layout sizing, watchdog wait cap, arch naming).
// Has no CUDA runtime headers so it compiles and is unit-tested under ctest -L unit even with -DTONA_BACKEND_CUDA=OFF.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>

#include "model/model_base.h"
#include "model/qwen35moe.h"

namespace tona::cuda {

constexpr size_t kVramReserveBytes = 512ull * 1024 * 1024;  // headroom for driver, graphs, and scratch
constexpr int64_t kDefaultWaitMs = 100;                     // 20x below 2 s Windows WDDM TDR

inline std::string format_arch_name(int major, int minor) { return "cuda-sm" + std::to_string(major * 10 + minor); }

inline std::set<uint32_t> supported_weight_types() {
    // F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, BF16, Q2_0
    return {0, 1, 8, 12, 13, 14, 16, 18, 20, 21, 22, 23, 30, 42};
}

// Clamp TONA_CUDA_WAIT_MS to safe bounds; watchdog GPUs cannot exceed 500 ms per wait.
inline int64_t clamp_wait_ms(int64_t requested_ms, bool has_watchdog) {
    const int64_t lo = 10;
    const int64_t hi = has_watchdog ? 500 : 10000;
    return std::clamp(requested_ms, lo, hi);
}

struct SeqLayout {
    uint32_t n_dn = 0;
    uint32_t n_attn = 0;
    size_t dn_state_one = 0;  // bytes of one DeltaNet layer state [v_heads, S, S] f32
    size_t dn_conv_one = 0;   // bytes of one DeltaNet layer conv window [K-1, ch] f32
    size_t recurrent = 0;     // all DeltaNet layers (state + conv) once
    size_t kv_half_one = 0;   // bytes of one position of K (or V) in one attention layer (F16)
    size_t kv_row() const { return static_cast<size_t>(n_attn) * 2 * kv_half_one; }
};

inline SeqLayout compute_seq_layout(const Qwen35Hparams& h) {
    SeqLayout l;
    for (uint32_t i = 0; i < h.n_layer; ++i) {
        if (h.is_attn(i)) {
            ++l.n_attn;
        } else {
            ++l.n_dn;
        }
    }
    const DeltaNetDims dn = h.deltanet();
    const size_t ch = 2 * static_cast<size_t>(dn.k_dim()) + dn.v_dim();
    l.dn_state_one = static_cast<size_t>(h.dn_v_heads) * h.dn_head_dim * h.dn_head_dim * sizeof(float);
    l.dn_conv_one = static_cast<size_t>(h.dn_conv > 1 ? h.dn_conv - 1 : 0) * ch * sizeof(float);
    l.recurrent = static_cast<size_t>(l.n_dn) * (l.dn_state_one + l.dn_conv_one);
    l.kv_half_one = static_cast<size_t>(h.n_head_kv) * h.head_dim * sizeof(uint16_t);
    return l;
}

struct VramPlan {
    size_t weights_bytes = 0;
    size_t state_bytes = 0;
    size_t kv_bytes = 0;
    size_t scratch_bytes = 0;
    size_t total_bytes = 0;
    size_t usable_bytes = 0;
    bool fits = false;
};

inline VramPlan plan_resident_vram(const WeightPlan& wp, const SeqLayout& sl, int64_t max_ctx, int seqs,
                                   size_t free_vram, size_t reserve = kVramReserveBytes) {
    VramPlan p;
    p.weights_bytes = wp.embedding + wp.dense + wp.experts;
    const size_t n_slots = static_cast<size_t>(std::max(1, seqs));
    // Three recurrent copies per slot: live, rollback backup, and save_state snapshot.
    p.state_bytes = n_slots * 3 * sl.recurrent;
    p.kv_bytes = n_slots * static_cast<size_t>(std::max<int64_t>(1, max_ctx)) * sl.kv_row();
    p.scratch_bytes = 128ull * 1024 * 1024;
    p.total_bytes = p.weights_bytes + p.state_bytes + p.kv_bytes + p.scratch_bytes;
    p.usable_bytes = (free_vram > reserve) ? (free_vram - reserve) : 0;
    p.fits = p.total_bytes <= p.usable_bytes;
    return p;
}

}  // namespace tona::cuda
