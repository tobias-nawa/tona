// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host-side planning helpers for the CUDA backend (VRAM budget, offload slot arena, LRU cache, watchdog).
// Has no CUDA runtime headers so it compiles and is unit-tested under ctest -L unit even with -DTONA_BACKEND_CUDA=OFF.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "backends/cuda/diag/watchdog_tracker.h"
#include "backends/cuda/lru_cache.h"
#include "backends/cuda/prefill/kv_cold_stage.h"
#include "backends/cuda/prefill_scratch.h"
#include "core/backend_types.h"
#include "core/memory/host_leave.h"
#include "core/memory/seq_kv_terms.h"
#include "core/memory/vram_reserve.h"
#include "models/kv_int8.h"
#include "models/model_base.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::cuda {

constexpr size_t kVramReserveBytes = 768ull * 1024 * 1024;          // headless reserve for CUDA graphs
constexpr size_t kVramDisplayReserveBytes = 1024ull * 1024 * 1024;  // display GPU reserve
constexpr size_t kDecodeScratchBytes = 32ull * 1024 * 1024;         // Runner Scratch + OffloadEngine (~20 MiB actual)
constexpr int64_t kDefaultWaitMs = 100;                             // 20x below 2 s Windows WDDM TDR

inline std::string format_arch_name(int major, int minor) { return "cuda-sm" + std::to_string(major * 10 + minor); }

// On integrated Unified Memory GPUs (e.g. GB10, cudaDevAttrIntegrated=1), cudaMemGetInfo reports Linux MemFree and
// excludes reclaimable page cache while cudaMalloc reclaims it on demand
// (research/measurements/2026-11-29-cuda-phase0-dgx-spark-gb10.md). free_ram already takes min(MemAvailable, cgroup
// headroom), so clamping to cuda_total prevents false offload and OOMs.
inline size_t effective_free_vram(size_t cuda_free, size_t cuda_total, size_t free_ram, bool integrated) {
    if (integrated && free_ram > 0) return std::min(cuda_total, free_ram);
    return cuda_free;
}

inline std::set<uint32_t> supported_weight_types() {
    // F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, BF16,
    // NVFP4, Q2_0
    return {0, 1, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 40, 42};
}

// Clamp TONA_CUDA_WAIT_MS to safe bounds; watchdog GPUs cannot exceed 500 ms per wait.
inline int64_t clamp_wait_ms(int64_t requested_ms, bool has_watchdog) {
    const int64_t lo = 10;
    const int64_t hi = has_watchdog ? 500 : 10000;
    return std::clamp(requested_ms, lo, hi);
}

// Layers between WDDM stream flushes during dense prefill: continuous from wait_ms (100 ms default -> 8 layers).
inline int wddm_flush_layers(int64_t wait_ms) { return static_cast<int>(std::clamp<int64_t>(wait_ms / 12, 1, 8)); }

struct SeqLayout {
    uint32_t n_dn = 0;
    uint32_t n_attn = 0;
    size_t dn_state_one = 0;     // bytes of one DeltaNet layer state [v_heads, S, S] f32
    size_t dn_conv_one = 0;      // bytes of one DeltaNet layer conv window [K-1, ch] f32
    size_t recurrent = 0;        // all DeltaNet layers (state + conv) once
    size_t kv_half_one = 0;      // bytes of one position of K (or V) in one attention layer (F16)
    int kv_row8 = 0;             // bytes of one int8 row (models/kv_int8.h) of one layer; 0: F16 tensors
    int64_t kv_hot = INT64_MAX;  // cells of every attention layer in VRAM, the rest in pinned RAM (kv_plan.h)
    // Bytes of one position in the K tensor and in the V tensor of one layer (int8: K holds the whole row, V nothing)
    size_t kv_k_one() const { return kv_row8 > 0 ? static_cast<size_t>(kv_row8) : kv_half_one; }
    size_t kv_v_one() const { return kv_row8 > 0 ? 0 : kv_half_one; }
    size_t kv_row() const { return static_cast<size_t>(n_attn) * (kv_k_one() + kv_v_one()); }
};

inline SeqLayout compute_seq_layout(const Qwen35Hparams& h, bool kv_int8 = false) {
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
    if (kv_int8 && h.head_dim % tona::kv8::kGroup == 0)
        l.kv_row8 = static_cast<int>(tona::kv8::row_bytes(static_cast<int>(h.n_head_kv), static_cast<int>(h.head_dim)));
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

// VRAM left free when slots are sized automatically (TONA_VRAM_RESERVE_MB). A headless card (no display watchdog)
// keeps kVramReserveBytes: after a run of every pass width the CUDA graphs hold ~100 MiB. With 512 MiB the 16 GB card
// had 2 MiB left and a kernel load failed (`tona-check --widths 42 --prefill 42`; 640 MiB passed,
// research/measurements/2026-11-29-cuda-5060ti-bolt-dflash.md)
constexpr int64_t cuda_default_reserve_mb(bool has_watchdog) {
    return has_watchdog ? 1024 : static_cast<int64_t>(kVramReserveBytes >> 20);
}

// Compute startup VRAM reserve from device telemetry: grows above the configured floor when desktop VRAM use is
// observed, passes through at the floor on unified/integrated GPUs (GB10), TONA_DETERMINISTIC=1, or
// TONA_VRAM_RESERVE_ADAPTIVE=0.
inline backend::VramReserveSnapshot cuda_startup_reserve(size_t free_vram, size_t total_vram, bool has_watchdog,
                                                         bool integrated) {
    const int64_t def_mb = cuda_default_reserve_mb(has_watchdog);
    backend::VramReserveConfig cfg =
        backend::VramReserveConfig::from_env(backend::priority(), static_cast<int64_t>(total_vram), integrated, def_mb);
    cfg.floor_bytes = std::max<int64_t>(128ll << 20, cfg.floor_bytes);
    backend::AdaptiveVramReserve tracker(cfg);
    tracker.observe({cfg.total_vram_bytes, static_cast<int64_t>(free_vram), 0, 0.0});
    return tracker.snapshot();
}

inline size_t cuda_startup_reserve_bytes(size_t free_vram, size_t total_vram, bool has_watchdog, bool integrated) {
    return static_cast<size_t>(
        cuda_startup_reserve(free_vram, total_vram, has_watchdog, integrated).effective_reserve_bytes);
}

struct OffloadLimits {
    int64_t max_ctx = 4096;
    int64_t kv_hot = INT64_MAX;  // cells of every attention layer that sit in VRAM; more than max_ctx: all of them
    int seqs = 1;
    size_t free_vram = 0;
    size_t reserve_vram = kVramReserveBytes;
    size_t vram_cap_bytes = 0;  // 0 = no explicit TONA_VRAM_GB cap
    size_t free_ram_bytes = 0;
    size_t total_ram_bytes = 0;  // 0 = unknown (falls back to 4.5 GB minimum host headroom)
    size_t ram_cap_bytes = 0;    // 0 = no explicit TONA_RAM_GB cap
    backend::Priority priority = backend::Priority::Balanced;
    int forced_slots = -1;  // >= 0 overrides computed slots_per_layer
    bool enable_mtp = true;
    bool has_watchdog = false;                       // Windows WDDM / display GPU timeout active
    int requested_prefill_chunk = 0;                 // 0 = auto, < 0 = disable chunked prefill
    bool can_map_host = true;                        // zero-copy pinned host tok_embd when offloaded
    int sweep_override = 0;                          // chunks per sweep, 0 = by the VRAM budget
    int ring_depth = -1;                             // expert prefetch ring: < 0 = auto, 0 = off, > 0 = forced depth
    int64_t seq_step = backend::kDefaultKvStepInit;  // cells each further conversation reserves (second_chat.h)

    backend::SeqCount count() const { return {seqs, seq_step}; }
};

struct OffloadPlan {
    size_t fixed_vram_bytes = 0;
    size_t usable_vram_bytes = 0;
    size_t expert_vram_bytes = 0;
    size_t mtp_vram_bytes = 0;
    size_t prefill_scratch_bytes = 0;
    size_t prefill_pool_bytes = 0;
    size_t pinned_ram_bytes = 0;
    size_t pin_expert_bytes = 0;  // expert bytes the pinned tier may hold at the start (pieces: less than all of them)
    size_t kv_pinned_bytes = 0;   // the cold cells of the KV cache (kv_plan.h), not in pinned_ram_bytes
    int64_t kv_hot = INT64_MAX;
    int64_t max_ctx = 0;  // the context the plan holds: the request, less what the RAM allows (kv_plan.h)
    int slots_per_layer = 0;
    std::string profile_path;  // expert profile (--profile); empty: TONA_EXPERT_PROFILE
    int n_expert = 0;
    int prefill_chunk = 0;
    int borrow_layers = 0;       // tail layers whose expert VRAM prefill borrows: the pool and the early-copy banks
    int borrow_pool_layers = 0;  // of those, the layers the pool alone covers
    // Bytes a loan (Backend::lend_scratch) may ask for; layers beyond the prefill part hold them
    size_t lend_bytes = 0;
    int64_t stage_cells = 0;  // cold KV cells the prefill stages in VRAM (kv_cold_stage.h), inside the prefill pool
    size_t stage_wanted_bytes = 0;  // what the staging would take where the loan is too small for it (it is then off)
    int ring_depth = 0;  // prefetch ring of the Coder prefill: buffers and experts in each (inside the prefill pool)
    int ring_experts = 0;
    int sweep_chunks = 1;  // chunks the prefill runs layer by layer (their residual streams stay in VRAM)
    bool dense_fits = false;
    bool resident = false;
    bool pin_experts = false;
    bool host_embd = false;
    bool borrow_prefill_scratch = false;
    bool mtp_enabled = false;
    // Expert bytes the pinned tier holds at the start; 0 when the experts are resident or not pinned
    size_t tier_pin_bytes() const { return resident || !pin_experts ? 0 : pin_expert_bytes; }
};

// Estimate VRAM needed for embedded MTP head (layer weights, truncated LM head, MTP KV, scratch).
inline size_t estimate_mtp_vram(const WeightPlan& wp, const Qwen35Hparams& h, const SeqLayout& sl,
                                backend::SeqCount seqs, int64_t max_ctx) {
    if (h.n_mtp == 0 || wp.mtp == 0) return 0;
    constexpr size_t kTruncRows = 41500 + 8192;  // MtpList::Wide + default TONA_MTP_DYN
    const size_t head_rb = (h.vocab > 0) ? (wp.dense_lm_head / h.vocab) : 0;
    const size_t trunc_head = std::min(static_cast<size_t>(h.vocab), kTruncRows) * head_rb;
    const size_t mtp_kv = static_cast<size_t>(std::max<int64_t>(1, backend::counted_cells(seqs, max_ctx))) *
                          (sl.kv_k_one() + sl.kv_v_one());
    const size_t growth = kv_head_growth_peak_bytes(max_ctx, sl.kv_k_one());  // plane by plane (grow_kv_pair)
    return wp.mtp + trunc_head + mtp_kv + growth + (size_t{16} << 20);        // scratch of the head
}

// Choose chunked Tensor-Core prefill size (0 disables chunked prefill). Under a display watchdog (WDDM 2 s TDR),
// auto chunks are capped to <= 1024 (<= 512 on <= 8 GB GPUs) while explicit overrides remain honored.
inline int choose_prefill_chunk(int64_t max_ctx, size_t usable_vram, int requested, bool has_watchdog = false) {
    if (requested < 0) return 0;
    const int64_t cap = std::max<int64_t>(64, std::min<int64_t>(4096, max_ctx));
    if (requested > 0) return static_cast<int>(std::clamp<int64_t>(requested, 64, cap));
    // 9 GiB usable covers 12 GB GPUs (12,282 MiB physical minus reserve) while keeping 8 GB GPUs at 512.
    const bool small_vram = usable_vram < 9ull * 1024 * 1024 * 1024;
    const int64_t auto_sz = small_vram ? 512 : (has_watchdog ? 1024 : 2048);
    return static_cast<int>(std::min<int64_t>(auto_sz, cap));
}

// Aliased prefill workspace pool bytes (base live buffers + max(DeltaNet, Attention, MoE) phase union).
inline size_t estimate_prefill_pool_bytes(const Qwen35Hparams& h, int chunk, size_t expert_bytes) {
    if (chunk <= 0) return 0;
    auto a256 = [](size_t v) { return (v + 255) & ~size_t{255}; };
    const size_t T = static_cast<size_t>(chunk);
    const size_t d = h.d;
    const size_t kd = static_cast<size_t>(h.dn_k_heads) * h.dn_head_dim;
    const size_t vd = static_cast<size_t>(h.dn_v_heads) * h.dn_head_dim;
    const size_t ch = 2 * kd + vd;
    const size_t aq = static_cast<size_t>(h.n_head) * h.head_dim;
    const size_t akv = static_cast<size_t>(h.n_head_kv) * h.head_dim;
    const size_t max_in = std::max({2 * d, vd, aq, static_cast<size_t>(h.expert_ff), static_cast<size_t>(h.shexp_ff)});
    const size_t max_w = qwen35_prefill_max_w_elems(h);
    const size_t base = a256(T * sizeof(int32_t)) + a256(64) + a256(sizeof(int)) + a256(T * d * sizeof(float)) +
                        a256(T * d * 2) + a256(max_w * 2) + a256(T * max_in * 2);
    const size_t ph_dn = a256(T * ch * 4) + a256(T * ch * 4) + a256(T * vd * 4) + a256(T * 2 * h.dn_v_heads * 4);
    const size_t ph_at =
        a256(T * 2 * aq * 4) + a256(T * aq * 4) + a256(T * aq * 4) + a256(T * akv * 4) + a256(T * akv * 4);
    const size_t max_nu = T * h.n_expert_used;
    const size_t moe_out = std::max({d, static_cast<size_t>(h.expert_ff), static_cast<size_t>(h.shexp_ff)});
    const size_t stage_b = size_t{2} * 8 * (a256(expert_bytes) + 768);
    const size_t ph_moe = a256(T * d * 4) + a256(T * d * 4) + a256(T * d * 8) +
                          a256(std::max(T * moe_out * 4, size_t{32} * 4096 * 4)) + a256(T * moe_out * 4) +
                          a256(T * h.n_expert * 4) + 4 * a256(max_nu * 4) + a256(stage_b);
    return base + std::max({ph_dn, ph_at, ph_moe}) + (4ull * 1024 * 1024);
}

inline size_t estimate_prefill_scratch(int chunk) {
    if (chunk <= 0) return 0;
    if (chunk >= 2048) return 288ull * 1024 * 1024;
    if (chunk >= 1024) return 192ull * 1024 * 1024;
    return 128ull * 1024 * 1024;
}

// Calibrated NVIDIA speculative cost table (ms) for Generator width selection, scaled by memory bandwidth vs 448 GB/s.
inline backend::PassCosts cuda_pass_costs_qwen35(bool offload, double bw_gbps = 448.0) {
    backend::PassCosts c{};
    c.dflash_gate = true;
    const double scale = std::clamp(448.0 / std::max(100.0, bw_gbps), 0.45, 2.0);
    if (offload) {
        // Measured Ornith-1.5-35B-Q4_K_M widths 1, 2, 4, 8 (9.04, 12.13, 16.57, 23.11 ms) + linear interp.
        const double p[backend::BMAX + 1] = {0.0, 9.04, 12.13, 14.35, 16.57, 18.20, 19.84, 21.48, 23.11};
        for (int i = 0; i <= backend::BMAX; ++i) {
            c.pass[i] = p[i] * scale;
            c.multi[i] = p[i] * scale;
        }
        c.fill = 1.2 * scale;
        c.step = 0.85 * scale;
    } else {
        // Measured resident Qwen3.5-35B-A3B widths 1, 2, 4, 8 (7.21, 9.07, 11.99, 17.08 ms at 448 GB/s).
        const double p[backend::BMAX + 1] = {0.0, 7.21, 9.07, 10.53, 11.99, 13.26, 14.54, 15.81, 17.08};
        for (int i = 0; i <= backend::BMAX; ++i) {
            c.pass[i] = p[i] * scale;
            c.multi[i] = p[i] * scale;
        }
        c.fill = 1.0 * scale;
        c.step = 0.75 * scale;
    }
    return c;
}

// Host RAM kept unpinned for page cache, prompt stashing, and desktop apps: scales continuously with machine RAM and
// TONA_PRIORITY (stash_reserve_gb_for) above the 4.5 GB floor (research/measurements/2026-10-27-ram-limit.md).
inline size_t cuda_host_headroom_bytes(size_t total_ram_bytes, backend::Priority prio) {
    constexpr auto kMinHeadroom = static_cast<size_t>(backend::kHostFloorGb * 1e9);  // the floor Inkling's start shares
    if (total_ram_bytes == 0) return kMinHeadroom;
    const double res_gb = backend::stash_reserve_gb_for(prio, static_cast<double>(total_ram_bytes) / 1e9);
    return std::max(kMinHeadroom, res_gb > 0.0 ? static_cast<size_t>(res_gb * 1e9) : size_t{0});
}

// Host RAM the pinned experts (or cold KV cells) may take (backend::host_pin_budget); `partial_pin`: the smaller floor
inline size_t cuda_host_room_bytes(const OffloadLimits& lim, bool partial_pin) {
    const double headroom = static_cast<double>(cuda_host_headroom_bytes(lim.total_ram_bytes, lim.priority));
    return static_cast<size_t>(backend::host_pin_budget(static_cast<double>(lim.free_ram_bytes),
                                                        static_cast<double>(lim.ram_cap_bytes), headroom,
                                                        backend::host_own_bytes(partial_pin)));
}

// `pieces`: the model pins its experts layer by layer (HostExpsTier), so the tier starts with as many layers as the RAM
// budget holds instead of none; the other models pin all experts or none
inline void plan_host_tier(const WeightPlan& wp, const OffloadLimits& lim, OffloadPlan& p, bool pieces = false) {
    if (p.resident || wp.experts == 0) return;
    const size_t full_room = cuda_host_room_bytes(lim, false);
    const size_t budget = wp.experts <= full_room || !pieces ? full_room : cuda_host_room_bytes(lim, true);
    if (budget == 0) return;
    if (wp.experts <= budget) {
        p.pin_experts = true;
        p.pin_expert_bytes = wp.experts;
        p.pinned_ram_bytes = wp.experts;
        if (lim.can_map_host && wp.embedding > 0 && wp.experts + wp.embedding <= budget) {
            p.host_embd = true;
            p.pinned_ram_bytes += wp.embedding;
        }
    } else if (pieces) {
        p.pin_experts = true;
        p.pin_expert_bytes = budget;
        p.pinned_ram_bytes = budget;
    }
}

inline int compute_vram_slots(size_t usable, size_t fixed, size_t per_slot, int n_expert, int forced_slots) {
    const size_t rem = (usable > fixed) ? (usable - fixed) : 0;
    int s = (per_slot > 0) ? static_cast<int>(std::min<size_t>(n_expert, rem / per_slot)) : n_expert;
    return (forced_slots >= 0) ? std::clamp(forced_slots, 0, n_expert) : s;
}

inline bool try_plan_resident(const WeightPlan& wp, size_t state_kv, size_t static_pf, size_t mtp_b,
                              const OffloadLimits& lim, OffloadPlan& p) {
    if (lim.forced_slots >= 0) return false;
    auto finish = [&](size_t fixed) {
        p.mtp_enabled = (mtp_b > 0);
        p.mtp_vram_bytes = mtp_b;
        p.prefill_scratch_bytes = static_pf;
        p.fixed_vram_bytes = fixed + mtp_b;
        p.dense_fits = p.resident = true;
        p.slots_per_layer = p.n_expert;
        p.expert_vram_bytes = wp.experts;
        return true;
    };
    const size_t base = wp.embedding + wp.dense + state_kv + kDecodeScratchBytes + static_pf;
    if (base + mtp_b + wp.experts <= p.usable_vram_bytes) return finish(base);
    // When a drafter or prefill pool barely pushes all-resident weights over VRAM, map tok_embd in zero-copy host RAM
    // so all experts and dedicated prefill scratch stay resident without borrowing tail expert VRAM.
    const bool map_emb = lim.can_map_host && wp.embedding > 0 && wp.embedding <= cuda_host_room_bytes(lim, false);
    const size_t base_he = wp.dense + state_kv + kDecodeScratchBytes + static_pf;
    if (map_emb && base_he + mtp_b + wp.experts <= p.usable_vram_bytes) {
        p.host_embd = true;
        p.pinned_ram_bytes = wp.embedding;
        return finish(base_he);
    }
    return false;
}

inline void try_borrow_prefill_pool(const WeightPlan& wp, const Qwen35Hparams& h, const OffloadLimits& lim, int slots,
                                    OffloadPlan& p) {
    const size_t one_layer = static_cast<size_t>(slots) * wp.expert_bytes;
    const int max_borrow = std::max(1, static_cast<int>(h.n_layer / 4));
    if (p.prefill_pool_bytes == 0 || slots >= p.n_expert || slots < 16 || one_layer == 0) return;
    if (lim.requested_prefill_chunk != 0) {
        const int bl = static_cast<int>((p.prefill_pool_bytes + one_layer - 1) / one_layer);
        if (bl <= max_borrow) {
            p.borrow_prefill_scratch = true;
            p.borrow_layers = bl;
        }
        return;
    }
    // Auto mode: pick the largest chunk whose aliased pool fits inside borrowable tail expert VRAM so 8 GB GPUs
    // get 2048-token prefill sweeps without losing any decode expert slots.
    const int64_t cap = std::max<int64_t>(64, std::min<int64_t>(4096, lim.max_ctx));
    const int wd_cap = lim.has_watchdog ? (p.usable_vram_bytes < 9ull * 1024 * 1024 * 1024 ? 512 : 1024) : 2048;
    for (const int cand : {2048, 1024, 512}) {
        if (cand > wd_cap) continue;
        const int ch = static_cast<int>(std::min<int64_t>(cand, cap));
        const size_t pool = estimate_prefill_pool_bytes(h, ch, wp.expert_bytes);
        const int bl = static_cast<int>((pool + one_layer - 1) / one_layer);
        if (bl <= max_borrow) {
            p.prefill_chunk = ch;
            p.prefill_pool_bytes = pool;
            p.borrow_prefill_scratch = true;
            p.borrow_layers = bl;
            return;
        }
    }
}

// Bytes of one streamed expert in a prefill staging bank: its three matrices at 256 B alignment, plus the slack
// PrefillEngine::alloc_buffers adds for the three offsets
inline size_t early_bank_stride(size_t expert_bytes) { return ((expert_bytes + 255) & ~size_t{255}) + 768; }

// Two banks of the experts one ordinary layer streams (n_expert - slots) come after the pool in the borrowed tail:
// the copy of layer L+1 fills one while layer L runs from the other. The tail layers are borrowed only while a prefill
// runs, so no expert slot and no context is given up; the borrow stops at max_borrow layers, and the engine sizes the
// banks from what the arena holds.
inline void add_early_bank_layers(const WeightPlan& wp, const Qwen35Hparams& h, int slots, OffloadPlan& p) {
    p.borrow_pool_layers = p.borrow_layers;
    const size_t one_layer = static_cast<size_t>(slots) * wp.expert_bytes;
    const size_t misses = static_cast<size_t>(std::max(0, p.n_expert - slots));
    if (one_layer == 0 || misses == 0) return;
    const int max_borrow = std::max(1, static_cast<int>(h.n_layer / 4));
    const size_t need = p.prefill_pool_bytes + 2 * misses * early_bank_stride(wp.expert_bytes);
    p.borrow_layers = std::min(max_borrow, static_cast<int>((need + one_layer - 1) / one_layer));
    p.borrow_layers = std::max(p.borrow_layers, p.borrow_pool_layers);
}

inline void resolve_borrow_and_slots(const WeightPlan& wp, const Qwen35Hparams& h, size_t base_fixed,
                                     const OffloadLimits& lim, OffloadPlan& p) {
    const size_t per_slot = static_cast<size_t>(h.n_layer) * wp.expert_bytes;
    int slots = compute_vram_slots(p.usable_vram_bytes, p.fixed_vram_bytes, per_slot, p.n_expert, lim.forced_slots);
    // Borrowing overwrites tail expert VRAM during chunked prefill and relies on the offload engine to evict and
    // refill those slots; never borrow when all experts are resident (offload_ is absent).
    try_borrow_prefill_pool(wp, h, lim, slots, p);
    // The cold KV scratch (prefill/kv_cold_stage.h) is one more term of the pool the loan holds, else off
    const bool stage_in =
        p.stage_wanted_bytes > 0 && p.borrow_prefill_scratch &&
        loan_takes_stage(p.stage_wanted_bytes, static_cast<size_t>(slots) * wp.expert_bytes,
                         std::max(1, static_cast<int>(h.n_layer / 4)), p.prefill_pool_bytes, p.borrow_layers);
    p.stage_wanted_bytes = stage_in ? 0 : p.stage_wanted_bytes;
    p.stage_cells = stage_in ? p.stage_cells : 0;
    if (p.borrow_prefill_scratch) add_early_bank_layers(wp, h, slots, p);
    if (p.prefill_pool_bytes > 0 && !p.borrow_prefill_scratch) {
        p.prefill_scratch_bytes = p.prefill_pool_bytes;
        p.fixed_vram_bytes = base_fixed + p.prefill_pool_bytes + p.mtp_vram_bytes;
        p.dense_fits = p.fixed_vram_bytes <= p.usable_vram_bytes;
        if (!p.dense_fits) return;
        slots = compute_vram_slots(p.usable_vram_bytes, p.fixed_vram_bytes, per_slot, p.n_expert, lim.forced_slots);
    }
    p.slots_per_layer = slots;
    p.expert_vram_bytes = static_cast<size_t>(slots) * per_slot;
    p.resident = (slots >= p.n_expert);
}

// Bytes the arena of the borrowed tail layers holds at least (Weights::alloc_borrow_arena adds the 256-byte alignment
// of each matrix): the room a lender has for the image encoder; 0 where prefill borrows nothing
inline size_t borrow_arena_min_bytes(const OffloadPlan& p, size_t expert_bytes) {
    if (!p.borrow_prefill_scratch || p.resident || p.borrow_layers <= 0 || p.slots_per_layer <= 0) return 0;
    return static_cast<size_t>(p.borrow_layers) * static_cast<size_t>(p.slots_per_layer) * expert_bytes;
}

// Bytes the lendable block can reach: the slots of all layers, since layers behind the prefill part join it on request
// (cache_rule/lend_block.h). The prefill part keeps what the plan chose; no other limit holds, because nothing of a
// layer in the block is lost but its cached experts, and those refill by misses. 0 where prefill borrows nothing.
inline size_t lend_arena_max_bytes(const OffloadPlan& p, size_t expert_bytes, size_t n_layer) {
    if (!p.borrow_prefill_scratch || p.resident || p.borrow_layers <= 0 || p.slots_per_layer <= 0) return 0;
    return n_layer * static_cast<size_t>(p.slots_per_layer) * expert_bytes;
}

inline OffloadPlan plan_offload_vram(const WeightPlan& wp, const Qwen35Hparams& h, const SeqLayout& sl,
                                     const OffloadLimits& lim) {
    OffloadPlan p;
    p.n_expert = static_cast<int>(h.n_expert);
    const int64_t vram_cells = std::min(lim.max_ctx, lim.kv_hot);
    const size_t state_first = 3 * sl.recurrent + static_cast<size_t>(std::max<int64_t>(1, vram_cells)) * sl.kv_row();
    const size_t extra_kv = static_cast<size_t>(lim.count().extra()) * 3 * sl.recurrent +
                            static_cast<size_t>(backend::counted_cells(lim.count(), std::max<int64_t>(1, vram_cells)) -
                                                std::max<int64_t>(1, vram_cells)) *
                                sl.kv_row();
    const size_t state_kv = state_first + extra_kv;
    p.kv_hot = lim.kv_hot;
    p.max_ctx = lim.max_ctx;
    size_t usable = (lim.free_vram > lim.reserve_vram) ? (lim.free_vram - lim.reserve_vram) : 0;
    if (lim.vram_cap_bytes > 0) usable = std::min(usable, lim.vram_cap_bytes);
    p.usable_vram_bytes = usable;

    p.stage_cells = cold_stage_cells(lim.max_ctx, lim.kv_hot);
    p.stage_wanted_bytes = static_cast<size_t>(p.stage_cells) * (sl.kv_k_one() + sl.kv_v_one());
    p.prefill_chunk = choose_prefill_chunk(lim.max_ctx, usable, lim.requested_prefill_chunk, lim.has_watchdog);
    p.prefill_pool_bytes = estimate_prefill_pool_bytes(h, p.prefill_chunk, wp.expert_bytes);
    const size_t static_pf = (p.prefill_chunk > 0) ? p.prefill_pool_bytes : 0;
    const size_t mtp_b = lim.enable_mtp ? estimate_mtp_vram(wp, h, sl, lim.count(), lim.max_ctx) : 0;
    if (try_plan_resident(wp, state_kv, static_pf, mtp_b, lim, p)) return p;

    plan_host_tier(wp, lim, p, true);
    const size_t emb_vram = p.host_embd ? 0 : wp.embedding;
    // The first conversation decides alone whether the MTP head fits; the others' bytes are reserved after it, as far
    // as they fit (core/memory/seq_kv_terms.h), so a second conversation never takes the head or the start away
    const size_t first_fixed = emb_vram + wp.dense + state_first + kDecodeScratchBytes;
    const size_t mtp_first = lim.enable_mtp ? estimate_mtp_vram(wp, h, sl, 1, lim.max_ctx) : 0;
    if (mtp_first > 0 && first_fixed + mtp_first <= usable) {
        p.mtp_enabled = true;
        p.mtp_vram_bytes = mtp_first;
    }
    const size_t extra = extra_kv + (p.mtp_enabled ? mtp_b - mtp_first : 0);
    const size_t base_fixed = first_fixed + backend::reserved_extra(first_fixed + p.mtp_vram_bytes, extra, usable);
    p.prefill_scratch_bytes = 0;
    p.fixed_vram_bytes = base_fixed + p.mtp_vram_bytes;
    p.dense_fits = p.fixed_vram_bytes <= usable;
    if (!p.dense_fits) return p;

    resolve_borrow_and_slots(wp, h, base_fixed, lim, p);
    return p;
}

}  // namespace tona::cuda
