// Pure host-side planning helpers for the CUDA backend (VRAM budget, offload slot arena, LRU cache, watchdog).
// Has no CUDA runtime headers so it compiles and is unit-tested under ctest -L unit even with -DTONA_BACKEND_CUDA=OFF.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "model/model_base.h"
#include "model/qwen35moe.h"

namespace tona::cuda {

constexpr size_t kVramReserveBytes = 512ull * 1024 * 1024;          // headless reserve for driver, graphs, scratch
constexpr size_t kVramDisplayReserveBytes = 1024ull * 1024 * 1024;  // display GPU reserve
constexpr int64_t kDefaultWaitMs = 100;                             // 20x below 2 s Windows WDDM TDR
constexpr double kStallWindowSec = 60.0;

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
    p.state_bytes = n_slots * 3 * sl.recurrent;
    p.kv_bytes = n_slots * static_cast<size_t>(std::max<int64_t>(1, max_ctx)) * sl.kv_row();
    p.scratch_bytes = 128ull * 1024 * 1024;
    p.total_bytes = p.weights_bytes + p.state_bytes + p.kv_bytes + p.scratch_bytes;
    p.usable_bytes = (free_vram > reserve) ? (free_vram - reserve) : 0;
    p.fits = p.total_bytes <= p.usable_bytes;
    return p;
}

struct OffloadLimits {
    int64_t max_ctx = 4096;
    int seqs = 1;
    size_t free_vram = 0;
    size_t reserve_vram = kVramReserveBytes;
    size_t vram_cap_bytes = 0;  // 0 = no explicit TONA_VRAM_GB cap
    size_t free_ram_bytes = 0;
    size_t ram_cap_bytes = 0;  // 0 = no explicit TONA_RAM_GB cap
    int forced_slots = -1;     // >= 0 overrides computed slots_per_layer
    bool enable_mtp = true;
    int requested_prefill_chunk = 0;  // 0 = auto, < 0 = disable chunked prefill
};

struct OffloadPlan {
    size_t fixed_vram_bytes = 0;
    size_t usable_vram_bytes = 0;
    size_t expert_vram_bytes = 0;
    size_t mtp_vram_bytes = 0;
    size_t prefill_scratch_bytes = 0;
    size_t pinned_ram_bytes = 0;
    int slots_per_layer = 0;
    int n_expert = 0;
    int prefill_chunk = 0;
    bool dense_fits = false;
    bool resident = false;
    bool pin_experts = false;
    bool mtp_enabled = false;
};

// Estimate VRAM needed for embedded MTP head (layer weights, truncated LM head, MTP KV, scratch).
inline size_t estimate_mtp_vram(const WeightPlan& wp, const Qwen35Hparams& h, const SeqLayout& sl, int seqs,
                                int64_t max_ctx) {
    if (h.n_mtp == 0 || wp.mtp == 0) return 0;
    constexpr size_t kTruncRows = 41500 + 8192;  // MtpList::Wide + default TONA_MTP_DYN
    const size_t head_rb = (h.vocab > 0) ? (wp.dense_lm_head / h.vocab) : 0;
    const size_t trunc_head = std::min(static_cast<size_t>(h.vocab), kTruncRows) * head_rb;
    const size_t mtp_kv = static_cast<size_t>(std::max(1, seqs)) * static_cast<size_t>(std::max<int64_t>(1, max_ctx)) *
                          2 * sl.kv_half_one;
    const size_t mtp_scratch = 16ull * 1024 * 1024;
    return wp.mtp + trunc_head + mtp_kv + mtp_scratch;
}

// Choose chunked Tensor-Core prefill size (0 disables chunked prefill).
inline int choose_prefill_chunk(int64_t max_ctx, size_t usable_vram, int requested) {
    if (requested < 0) return 0;
    const int64_t ctx_cap = std::max<int64_t>(64, std::min<int64_t>(2048, max_ctx));
    if (requested > 0) return static_cast<int>(std::clamp<int64_t>(requested, 64, ctx_cap));
    const int64_t auto_sz = (usable_vram >= 12ull * 1024 * 1024 * 1024) ? 2048 : 512;
    return static_cast<int>(std::min<int64_t>(auto_sz, ctx_cap));
}

inline size_t estimate_prefill_scratch(int chunk) {
    if (chunk <= 0) return 0;
    if (chunk >= 2048) return 448ull * 1024 * 1024;
    if (chunk >= 1024) return 256ull * 1024 * 1024;
    return 160ull * 1024 * 1024;
}

// Calibrated RTX 5060 Ti 16 GB (sm_120) speculative cost table (ms) for Generator width selection.
inline backend::PassCosts cuda_pass_costs_qwen35(bool offload) {
    backend::PassCosts c{};
    if (offload) {
        // Measured Ornith-1.5-35B-Q4_K_M widths 1, 2, 4, 8 (9.04, 12.13, 16.57, 23.11 ms) + linear interp.
        const double p[backend::BMAX + 1] = {0.0, 9.04, 12.13, 14.35, 16.57, 18.20, 19.84, 21.48, 23.11};
        for (int i = 0; i <= backend::BMAX; ++i) {
            c.pass[i] = p[i];
            c.multi[i] = p[i];
        }
        c.fill = 1.2;
        c.step = 0.85;
    } else {
        // Measured resident Qwen3.5-35B-A3B widths 1, 2, 4, 8 (7.21, 9.07, 11.99, 17.08 ms).
        const double p[backend::BMAX + 1] = {0.0, 7.21, 9.07, 10.53, 11.99, 13.26, 14.54, 15.81, 17.08};
        for (int i = 0; i <= backend::BMAX; ++i) {
            c.pass[i] = p[i];
            c.multi[i] = p[i];
        }
        c.fill = 1.0;
        c.step = 0.75;
    }
    return c;
}

inline OffloadPlan plan_offload_vram(const WeightPlan& wp, const Qwen35Hparams& h, const SeqLayout& sl,
                                     const OffloadLimits& lim) {
    OffloadPlan p;
    p.n_expert = static_cast<int>(h.n_expert);
    const size_t n_seq = static_cast<size_t>(std::max(1, lim.seqs));
    const size_t state_b = n_seq * 3 * sl.recurrent;
    const size_t kv_b = n_seq * static_cast<size_t>(std::max<int64_t>(1, lim.max_ctx)) * sl.kv_row();
    const size_t scratch_b = 128ull * 1024 * 1024;
    size_t usable = (lim.free_vram > lim.reserve_vram) ? (lim.free_vram - lim.reserve_vram) : 0;
    if (lim.vram_cap_bytes > 0) usable = std::min(usable, lim.vram_cap_bytes);
    p.usable_vram_bytes = usable;

    p.prefill_chunk = choose_prefill_chunk(lim.max_ctx, usable, lim.requested_prefill_chunk);
    p.prefill_scratch_bytes = estimate_prefill_scratch(p.prefill_chunk);
    const size_t mtp_b = lim.enable_mtp ? estimate_mtp_vram(wp, h, sl, lim.seqs, lim.max_ctx) : 0;
    const size_t base_fixed = wp.embedding + wp.dense + state_b + kv_b + scratch_b + p.prefill_scratch_bytes;
    if (mtp_b > 0 && base_fixed + mtp_b <= usable) {
        p.mtp_enabled = true;
        p.mtp_vram_bytes = mtp_b;
    }
    p.fixed_vram_bytes = base_fixed + p.mtp_vram_bytes;
    p.dense_fits = p.fixed_vram_bytes <= usable;
    if (!p.dense_fits) return p;

    const size_t rem = usable - p.fixed_vram_bytes;
    const size_t per_slot_all_layers = static_cast<size_t>(h.n_layer) * wp.expert_bytes;
    int slots = (per_slot_all_layers > 0) ? static_cast<int>(std::min<size_t>(h.n_expert, rem / per_slot_all_layers))
                                          : static_cast<int>(h.n_expert);
    if (lim.forced_slots >= 0) slots = std::clamp(lim.forced_slots, 0, static_cast<int>(h.n_expert));
    p.slots_per_layer = slots;
    p.expert_vram_bytes = static_cast<size_t>(slots) * per_slot_all_layers;
    p.resident = (slots >= static_cast<int>(h.n_expert));

    if (!p.resident && wp.experts > 0) {
        // Reserve 4.5 GB host RAM (page cache + prompt stash + slack, matching engine/backend/budget.h).
        constexpr size_t kHostHeadroom = 4500ull * 1000 * 1000;
        size_t avail_ram = lim.free_ram_bytes;
        if (lim.ram_cap_bytes > 0) avail_ram = std::min(avail_ram, lim.ram_cap_bytes);
        if (avail_ram > kHostHeadroom && wp.experts <= avail_ram - kHostHeadroom) {
            p.pin_experts = true;
            p.pinned_ram_bytes = wp.experts;
        }
    }
    return p;
}

// Per-layer fixed-capacity LRU slot cache mapping expert IDs [0..n_expert) to VRAM slots [0..n_slots).
class LruCache {
public:
    LruCache() = default;
    LruCache(int n_expert, int n_slots) { reset(n_expert, n_slots); }

    void reset(int n_expert, int n_slots) {
        n_expert_ = n_expert;
        n_slots_ = std::clamp(n_slots, 0, n_expert);
        exp_to_slot_.assign(n_expert_, -1);
        slot_to_exp_.assign(n_slots_, -1);
        slot_stamp_.assign(n_slots_, 0);
        stamp_ = 0;
        for (int s = 0; s < n_slots_; ++s) {
            exp_to_slot_[s] = s;
            slot_to_exp_[s] = s;
            slot_stamp_[s] = ++stamp_;
        }
    }

    int lookup(int exp_id) const { return (exp_id >= 0 && exp_id < n_expert_) ? exp_to_slot_[exp_id] : -1; }

    void touch_slot(int slot) {
        if (slot >= 0 && slot < n_slots_) slot_stamp_[slot] = ++stamp_;
    }

    // Pick least-recently-used slot whose current expert is not marked pinned in pinned_exp[0..n_expert).
    int pick_victim(const std::vector<uint8_t>& pinned_exp) const {
        int best = -1;
        uint64_t best_stamp = UINT64_MAX;
        for (int s = 0; s < n_slots_; ++s) {
            const int e = slot_to_exp_[s];
            if (e >= 0 && e < static_cast<int>(pinned_exp.size()) && pinned_exp[e]) continue;
            if (slot_stamp_[s] < best_stamp) {
                best_stamp = slot_stamp_[s];
                best = s;
            }
        }
        return best;
    }

    void install(int slot, int exp_id) {
        if (slot < 0 || slot >= n_slots_ || exp_id < 0 || exp_id >= n_expert_) return;
        const int old = slot_to_exp_[slot];
        if (old >= 0 && old < n_expert_) exp_to_slot_[old] = -1;
        slot_to_exp_[slot] = exp_id;
        exp_to_slot_[exp_id] = slot;
        slot_stamp_[slot] = ++stamp_;
    }

    int n_slots() const { return n_slots_; }
    int slot_expert(int slot) const { return slot_to_exp_[slot]; }

private:
    int n_expert_ = 0;
    int n_slots_ = 0;
    std::vector<int> exp_to_slot_;
    std::vector<int> slot_to_exp_;
    std::vector<uint64_t> slot_stamp_;
    uint64_t stamp_ = 0;
};

// Track GPU timeout aborts: two timeouts within kStallWindowSec (60 s) signal fatal stall (EXIT_GPU_STALLED).
struct WatchdogTracker {
    bool has_prev = false;
    double prev_sec = 0.0;

    bool record_timeout(double now_sec) {
        if (has_prev && (now_sec - prev_sec) <= kStallWindowSec) return true;
        has_prev = true;
        prev_sec = now_sec;
        return false;
    }
};

}  // namespace tona::cuda
