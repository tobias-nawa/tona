// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host-side VRAM/RAM planning for nemotron_h_moe (Bolt 74B: Mamba-2 + GQA + uneven Latent MoE) on CUDA.
// No CUDA runtime headers so it compiles and is unit-tested under ctest -L unit even with -DTONA_BACKEND_CUDA=OFF.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "backends/cuda/kv/kv_plane_widths.h"
#include "backends/cuda/plan.h"
#include "models/kv_int8.h"
#include "models/nemotron_h/nemotron_h_moe.h"

namespace tona::cuda {

struct NhSeqLayout {
    uint32_t n_mamba = 0;
    uint32_t n_attn = 0;
    uint32_t n_moe = 0;
    size_t ssm_one = 0;             // [ssm_inner * ssm_state] f32
    size_t conv_one = 0;            // [(ssm_conv - 1) * conv_dim] f32
    size_t recurrent = 0;           // contiguous live/backup/saved blob
    std::vector<uint32_t> attn_kv;  // n_kv per attention layer
    int64_t kv_hot = INT64_MAX;     // cells of every attention layer in VRAM, the rest in pinned RAM (kv_plan.h)
    // Bytes of one position in the K and the V tensor of each attention layer: F16 K and V of its n_kv heads, or with
    // int8 rows (models/kv_int8.h) the whole row in K and nothing in V; kv_row8[i] is the int8 row bytes (0: F16)
    std::vector<size_t> kv_k_cell, kv_v_cell;
    std::vector<int> kv_row8;
    size_t kv_row_bytes = 0;  // sum over attention layers of kv_k_cell + kv_v_cell
    bool kv_int8() const { return !kv_row8.empty() && kv_row8[0] > 0; }
};

inline NhSeqLayout compute_nh_seq_layout(const NemotronHparams& h, const std::vector<NemotronLayer>& layers,
                                         bool kv_int8 = false) {
    NhSeqLayout l;
    const Mamba2Dims m = h.mamba2();
    l.ssm_one = static_cast<size_t>(m.inner) * m.state * sizeof(float);
    l.conv_one = static_cast<size_t>(m.conv > 1 ? m.conv - 1 : 0) * m.conv_dim() * sizeof(float);
    for (const NemotronLayer& ly : layers) {
        if (ly.kind == BoltBlockKind::Mamba2) {
            ++l.n_mamba;
        } else if (ly.kind == BoltBlockKind::Attention) {
            ++l.n_attn;
            l.attn_kv.push_back(ly.n_kv);
            const size_t half = static_cast<size_t>(ly.n_kv) * h.head_dim * sizeof(uint16_t);
            const bool i8 = kv_int8 && h.head_dim % tona::kv8::kGroup == 0;
            const int row8 =
                i8 ? static_cast<int>(tona::kv8::row_bytes(static_cast<int>(ly.n_kv), static_cast<int>(h.head_dim)))
                   : 0;
            l.kv_row8.push_back(row8);
            l.kv_k_cell.push_back(i8 ? static_cast<size_t>(row8) : half);
            l.kv_v_cell.push_back(i8 ? 0 : half);
            l.kv_row_bytes += l.kv_k_cell.back() + l.kv_v_cell.back();
        } else {
            ++l.n_moe;
        }
    }
    l.recurrent = static_cast<size_t>(l.n_mamba) * (l.ssm_one + l.conv_one);
    return l;
}

struct NhMoeLayerPlan {
    uint32_t block = 0;
    uint32_t n_expert = 0;
    uint32_t n_used = 0;
    uint32_t expert_ff = 0;
    size_t one_exp_bytes = 0;  // up + down bytes for one expert (256-aligned)
    int slots = 0;
};

struct NhOffloadPlan {
    OffloadPlan base;
    std::vector<NhMoeLayerPlan> moe;
    size_t max_exp_bytes = 0;
    uint32_t max_expert_ff = 0;
    uint32_t max_n_used = 0;
};

constexpr uint32_t kNhMaxExperts = 512;    // nh_ops.h nh_router_topk_token 256 threads * 2 items/thread
constexpr uint32_t kNhMaxExpertUsed = 32;  // nh_ops.h nh_router_topk_token warp 0 lane == k (32 lanes)
constexpr uint32_t kNhMinSsmConv = 2;      // mamba2.h km1 = k_size - 1 >= 1
constexpr uint32_t kNhMaxSsmConv = 9;      // mamba2.h k_mamba_conv_silu float hist[8], save_state next_h[8]

inline void nh_check_mamba_shapes(const NemotronHparams& h) {
    if (h.ssm_conv < kNhMinSsmConv || h.ssm_conv > kNhMaxSsmConv)
        throw std::runtime_error("CUDA nemotron_h_moe: ssm_conv must be in [2, 9]");
    if (h.ssm_heads == 0 || h.ssm_groups == 0 || h.ssm_inner == 0 || h.ssm_state == 0)
        throw std::runtime_error("CUDA nemotron_h_moe: zero Mamba-2 dimension");
    if ((h.ssm_heads % h.ssm_groups) != 0 || (h.ssm_inner % h.ssm_heads) != 0 || (h.ssm_inner % h.ssm_groups) != 0)
        throw std::runtime_error("CUDA nemotron_h_moe: invalid Mamba-2 head/group divisibility");
}

inline void nh_check_attn_shapes(const NemotronHparams& h, const NhSeqLayout& layout) {
    if (layout.n_attn == 0) return;
    if (h.n_head == 0 || h.head_dim == 0) throw std::runtime_error("CUDA nemotron_h_moe: zero attention dimension");
    for (uint32_t nkv : layout.attn_kv) {
        if (nkv == 0 || (h.n_head % nkv) != 0)
            throw std::runtime_error("CUDA nemotron_h_moe: invalid attention KV head count");
    }
}

inline void nh_check_moe_shapes(const NemotronHparams& h, const NhOffloadPlan& plan) {
    if (h.n_expert_max > kNhMaxExperts)
        throw std::runtime_error("CUDA nemotron_h_moe: n_expert_max > 512 is not supported");
    if (plan.max_n_used > kNhMaxExpertUsed)
        throw std::runtime_error("CUDA nemotron_h_moe: max_n_used > 32 is not supported");
    for (const NhMoeLayerPlan& mp : plan.moe) {
        if (mp.n_expert == 0 || mp.n_expert > kNhMaxExperts)
            throw std::runtime_error("CUDA nemotron_h_moe: layer n_expert must be in [1, 512]");
        if (mp.n_used == 0 || mp.n_used > kNhMaxExpertUsed || mp.n_used > mp.n_expert)
            throw std::runtime_error("CUDA nemotron_h_moe: layer n_used must be in [1, min(32, n_expert)]");
    }
}

inline void nh_check_shapes(const NemotronHparams& h, const NhOffloadPlan& plan, const NhSeqLayout& layout) {
    if (h.n_layer == 0 || h.d == 0)
        throw std::runtime_error("CUDA nemotron_h_moe: n_layer and hidden dim must be positive");
    nh_check_mamba_shapes(h);
    nh_check_attn_shapes(h, layout);
    nh_check_moe_shapes(h, plan);
}

// 256-byte cache-line and GPU coalesced expert record alignment (shared by nh_weights_pool.cu, nh_cache.h,
// nh_backend.cu).
inline constexpr size_t kNhRecordAlign = 256;
inline size_t nh_align256(size_t v) { return (v + kNhRecordAlign - 1) & ~(kNhRecordAlign - 1); }

// Worst-case FP16 element count for Nemotron-H MoE prefill w_f16 dequantization scratch.
// Covers Mamba-2 in/out, GQA Q/K/V/O, router, latent projections, shared/routed experts, and 4096-row LM head NLL.
inline size_t nh_prefill_max_w_elems(const NemotronHparams& h, uint32_t max_eff, uint32_t max_nkv) {
    constexpr const char* kCtx = "CUDA nemotron_h prefill";
    const size_t d = static_cast<size_t>(h.d);
    const size_t lat = h.latent ? static_cast<size_t>(h.latent) : d;
    const Mamba2Dims m = h.mamba2();
    const size_t in_dim = m.in_proj_dim();
    const size_t aq = checked_mul_size(static_cast<size_t>(h.n_head), static_cast<size_t>(h.head_dim), kCtx);
    const size_t akv = checked_mul_size(static_cast<size_t>(max_nkv), static_cast<size_t>(h.head_dim), kCtx);
    const size_t max_d_rows =
        std::max({in_dim, static_cast<size_t>(m.inner), aq, akv, lat, static_cast<size_t>(h.shexp_ff),
                  static_cast<size_t>(h.n_expert_max), size_t{4096}});
    const size_t max_elems =
        std::max(checked_mul_size(max_d_rows, d, kCtx), checked_mul_size(static_cast<size_t>(max_eff), lat, kCtx));
    return checked_f16_elems(max_elems, kCtx);
}

inline size_t estimate_nh_prefill_pool_bytes(const NemotronHparams& h, int chunk, size_t max_exp_bytes,
                                             uint32_t max_eff, uint32_t max_n_used, uint32_t max_nkv) {
    if (chunk <= 0) return 0;
    const size_t T = static_cast<size_t>(chunk);
    const size_t d = h.d;
    const size_t lat = h.latent ? h.latent : d;
    const Mamba2Dims m = h.mamba2();
    const size_t in_dim = m.in_proj_dim();
    const size_t conv_dim = m.conv_dim();
    const size_t aq = static_cast<size_t>(h.n_head) * h.head_dim;
    const size_t akv = static_cast<size_t>(max_nkv) * h.head_dim;
    const size_t max_in = std::max(
        {d, static_cast<size_t>(m.inner), aq, static_cast<size_t>(h.shexp_ff), static_cast<size_t>(max_eff), lat});
    const size_t max_w = nh_prefill_max_w_elems(h, max_eff, max_nkv);
    const size_t base = nh_align256(T * sizeof(int32_t)) + nh_align256(64) + nh_align256(sizeof(int)) +
                        nh_align256(T * d * 4) + nh_align256(T * d * 4) + nh_align256(T * d * 2) +
                        nh_align256(max_w * 2) + nh_align256(T * max_in * 2);
    const size_t ph_mamba =
        nh_align256(T * in_dim * 4) + nh_align256(T * conv_dim * 4) + nh_align256(T * static_cast<size_t>(m.inner) * 4);
    const size_t ph_attn = nh_align256(T * aq * 4) + nh_align256(T * aq * 4) + 2 * nh_align256(T * akv * 4);
    const size_t stage_b = size_t{2} * 8 * (nh_align256(max_exp_bytes) + 512);
    const size_t moe_out = std::max({d, lat, static_cast<size_t>(max_eff), static_cast<size_t>(h.shexp_ff)});
    const size_t ph_moe =
        nh_align256(T * d * 4) + nh_align256(T * lat * 4) + nh_align256(T * lat * 2) + nh_align256(T * lat * 8) +
        nh_align256(T * lat * 4) + nh_align256(std::max(T * moe_out * 4, size_t{32} * 4096 * 4)) +
        nh_align256(T * h.n_expert_max * 4) + 4 * nh_align256(T * max_n_used * 4) + nh_align256(stage_b);
    return base + std::max({ph_mamba, ph_attn, ph_moe}) + (8ull * 1024 * 1024);
}

inline int choose_nh_prefill_chunk(int64_t max_ctx, size_t usable, int req_ch, bool has_watchdog = false) {
    if (req_ch < 0) return 0;
    const int64_t cap = std::max<int64_t>(64, std::min<int64_t>(req_ch > 0 ? 4096 : 2048, max_ctx));
    // 9 GiB usable covers 12 GB GPUs (12,282 MiB physical minus reserve) while keeping 8 GB GPUs at 512.
    const int64_t auto_sz = (usable < (9ull << 30)) ? 512 : (has_watchdog ? 1024 : 2048);
    const int64_t want = (req_ch > 0) ? req_ch : auto_sz;
    return static_cast<int>(std::clamp<int64_t>(want, 64, cap));
}

inline void nh_assign_slots(std::vector<NhMoeLayerPlan>& moe, size_t avail, int forced_slots, size_t& exp_vram) {
    exp_vram = 0;
    if (forced_slots >= 0) {
        for (auto& mp : moe) {
            mp.slots = std::min<int>(forced_slots, static_cast<int>(mp.n_expert));
            exp_vram += static_cast<size_t>(mp.slots) * mp.one_exp_bytes;
        }
        return;
    }
    size_t total_exp = 0;
    for (const auto& mp : moe) total_exp += static_cast<size_t>(mp.n_expert) * mp.one_exp_bytes;
    if (total_exp == 0) return;
    const double frac = std::min(1.0, static_cast<double>(avail) / static_cast<double>(total_exp));
    for (auto& mp : moe) {
        const int want = static_cast<int>(static_cast<double>(mp.n_expert) * frac);
        mp.slots = std::clamp<int>(want, 0, static_cast<int>(mp.n_expert));
        exp_vram += static_cast<size_t>(mp.slots) * mp.one_exp_bytes;
    }
    // Trim any rounding overshoot from largest layers so exp_vram <= avail strictly.
    while (exp_vram > avail) {
        bool trimmed = false;
        for (auto& mp : moe) {
            if (mp.slots > 0 && exp_vram > avail) {
                --mp.slots;
                exp_vram -= mp.one_exp_bytes;
                trimmed = true;
            }
        }
        if (!trimmed) break;
    }
}

inline void nh_try_borrow(const std::vector<NhMoeLayerPlan>& moe, OffloadPlan& p) {
    if (p.prefill_pool_bytes == 0 || moe.empty()) return;
    size_t sum = 0;
    int bl = 0;
    for (int i = static_cast<int>(moe.size()) - 1; i >= 0; --i) {
        if (moe[i].slots < 4) break;
        sum += static_cast<size_t>(moe[i].slots) * moe[i].one_exp_bytes;
        ++bl;
        if (sum >= p.prefill_pool_bytes) {
            p.borrow_prefill_scratch = true;
            p.borrow_layers = bl;
            return;
        }
    }
}

inline uint32_t nh_collect_moe_plans(const std::vector<NemotronLayer>& layers, NhOffloadPlan& out) {
    uint32_t max_nkv = 1;
    for (uint32_t l = 0; l < layers.size(); ++l) {
        const NemotronLayer& ly = layers[l];
        if (ly.kind == BoltBlockKind::Attention) max_nkv = std::max(max_nkv, ly.n_kv);
        if (ly.kind != BoltBlockKind::Moe) continue;
        const size_t one_u = ly.moe.up_exps->bytes / ly.n_expert;
        const size_t one_d = ly.moe.down_exps->bytes / ly.n_expert;
        const size_t eb = nh_align256(one_u) + nh_align256(one_d);
        out.moe.push_back({l, ly.n_expert, ly.n_used, ly.expert_ff, eb, 0});
        out.max_exp_bytes = std::max(out.max_exp_bytes, eb);
        out.max_expert_ff = std::max(out.max_expert_ff, ly.expert_ff);
        out.max_n_used = std::max(out.max_n_used, ly.n_used);
    }
    return max_nkv;
}

inline void nh_finalize_residency(NhOffloadPlan& out) {
    bool all_res = true;
    int min_s = out.moe.empty() ? 0 : out.moe[0].slots;
    for (const auto& mp : out.moe) {
        if (mp.slots < static_cast<int>(mp.n_expert)) all_res = false;
        min_s = std::min(min_s, mp.slots);
    }
    out.base.resident = all_res;
    out.base.slots_per_layer = min_s;
}

inline void nh_resolve_borrow_chunk(const NemotronHparams& h, uint32_t max_nkv, const OffloadLimits& lim,
                                    NhOffloadPlan& out) {
    OffloadPlan& p = out.base;
    if (p.resident || p.prefill_pool_bytes == 0) return;
    if (lim.requested_prefill_chunk != 0) {
        nh_try_borrow(out.moe, p);
        return;
    }
    // Auto mode: pick the largest chunk whose pool fits inside borrowable MoE expert VRAM without reducing decode
    // slots.
    const int64_t cap = std::max<int64_t>(64, std::min<int64_t>(2048, lim.max_ctx));
    const int wd_cap = lim.has_watchdog ? (p.usable_vram_bytes < (9ull << 30) ? 512 : 1024) : 2048;
    for (const int cand : {2048, 1024, 512}) {
        if (cand > wd_cap) continue;
        const int ch = static_cast<int>(std::min<int64_t>(cand, cap));
        OffloadPlan trial = p;
        trial.prefill_chunk = ch;
        trial.prefill_pool_bytes =
            estimate_nh_prefill_pool_bytes(h, ch, out.max_exp_bytes, out.max_expert_ff, out.max_n_used, max_nkv);
        trial.borrow_prefill_scratch = false;
        trial.borrow_layers = 0;
        nh_try_borrow(out.moe, trial);
        if (trial.borrow_prefill_scratch) {
            p = std::move(trial);
            return;
        }
    }
}

// The scratch for the cold KV cells (prefill/kv_cold_stage.h) is one more term of the pool the borrowed tail layers
// hold, else off (the start says by how much it did not fit: stage_wanted_bytes). The largest layer sets the cell size.
inline void nh_take_cold_stage(const NhSeqLayout& sl, const OffloadLimits& lim, NhOffloadPlan& out) {
    OffloadPlan& p = out.base;
    size_t k = 0, v = 0;
    for (size_t i = 0; i < sl.kv_k_cell.size(); ++i) {
        k = std::max(k, sl.kv_k_cell[i]);
        v = std::max(v, sl.kv_v_cell[i]);
    }
    p.stage_cells = cold_stage_cells(lim.max_ctx, lim.kv_hot);
    p.stage_wanted_bytes = p.stage_cells > 0 ? static_cast<size_t>(p.stage_cells) * (k + v) + 512 : 0;
    if (p.stage_wanted_bytes == 0 || !p.borrow_prefill_scratch) return;
    OffloadPlan trial = p;
    trial.prefill_pool_bytes += p.stage_wanted_bytes;
    trial.borrow_prefill_scratch = false;
    trial.borrow_layers = 0;
    nh_try_borrow(out.moe, trial);
    if (!trial.borrow_prefill_scratch) return;
    trial.stage_wanted_bytes = 0;
    p = std::move(trial);
}

inline constexpr size_t kNhStepParamsBytes = size_t{11} * sizeof(int32_t);  // kernels/ops.h StepParams
inline constexpr size_t kNhQ8MetaBytes = 8;                                 // kernels/dequant_q8.h Q8Meta
inline constexpr size_t kNhQ8Group = 32;                                    // kernels/dequant_q8.h Q8_0 block size
inline constexpr size_t kNhAttnSplitsDefault = 128;                         // kernels/attn.h kAttnSplitsDefault
inline constexpr size_t kNhAttnSplitsMax = 256;                             // kernels/attn.h kAttnSplitsMax
inline constexpr size_t kNhLookaheadK = 24;                                 // lookahead.h Lookahead::kK
// Sub-allocation slack for small runner cudaMallocs; CUDA graph memory is driver-opaque (kVramReserveBytes).
inline constexpr size_t kNhRunnerAlignCushion = size_t{8} << 20;

inline size_t nh_pend_bytes(const NemotronHparams& h, const NhSeqLayout& sl, size_t n_seq) {
    if (sl.n_mamba == 0) return 0;
    const Mamba2Dims m = h.mamba2();
    const size_t per_tok = static_cast<size_t>(m.conv_dim()) + static_cast<size_t>(m.heads);
    return n_seq * static_cast<size_t>(sl.n_mamba) * static_cast<size_t>(backend::BMAX) * per_tok * sizeof(float);
}

inline size_t nh_runner_q8_bytes(size_t xq_cap, size_t lat, size_t shexp_ff) {
    constexpr size_t B = static_cast<size_t>(backend::BMAX);
    const size_t q = std::max<size_t>(kNhQ8Group, xq_cap);
    const size_t l = B * lat;
    const size_t s = B * shexp_ff;
    return (q + size_t{2} * l + s) +
           ((q / kNhQ8Group) + size_t{2} * (B * (lat / kNhQ8Group)) + B * (shexp_ff / kNhQ8Group)) * kNhQ8MetaBytes;
}

// Default attn_splits to kNhAttnSplitsMax (256) so >128-SM GPUs (e.g. RTX 5090, H100) do not underestimate part_o/ml.
inline size_t estimate_nh_runner_scratch_bytes(const NemotronHparams& h, const NhSeqLayout& sl,
                                               const NhOffloadPlan& out, uint32_t max_nkv, size_t n_seq,
                                               size_t attn_splits = kNhAttnSplitsMax) {
    constexpr size_t B = static_cast<size_t>(backend::BMAX);
    const size_t splits = std::clamp<size_t>(attn_splits, 1, kNhAttnSplitsMax);
    const size_t d = static_cast<size_t>(h.d);
    const size_t lat = h.latent ? static_cast<size_t>(h.latent) : d;
    const Mamba2Dims m = h.mamba2();
    const size_t inner = static_cast<size_t>(m.inner);
    const size_t aq = static_cast<size_t>(h.n_head) * static_cast<size_t>(h.head_dim);
    const size_t akv = static_cast<size_t>(std::max<uint32_t>(1, max_nkv)) * static_cast<size_t>(h.head_dim);
    const size_t nu = static_cast<size_t>(out.max_n_used);
    const size_t eff = static_cast<size_t>(out.max_expert_ff);
    const size_t sff = static_cast<size_t>(h.shexp_ff);
    const size_t xq_cap = std::max({B * d, B * inner, B * aq, B * nu * eff, B * sff});
    const size_t q8 = nh_runner_q8_bytes(xq_cap, lat, sff);
    const size_t nh = static_cast<size_t>(h.n_head);
    const size_t hd = static_cast<size_t>(h.head_dim);
    const size_t n_exp = static_cast<size_t>(h.n_expert_max);
    const size_t f32 =
        B *
        (size_t{5} * d + static_cast<size_t>(m.in_proj_dim()) + static_cast<size_t>(m.conv_dim()) + inner +
         size_t{2} * aq + size_t{2} * akv + nh * splits * (hd + size_t{2}) + n_exp + (size_t{2} + nu) * lat +
         size_t{2} * nu * eff + size_t{2} * sff + nu + static_cast<size_t>(h.vocab)) *
        sizeof(float);
    const size_t int_bufs =
        B * nu * sizeof(int) + sizeof(int) + std::max<size_t>(128, static_cast<size_t>(h.n_layer)) * sizeof(unsigned);
    const size_t work_cap = B * std::max<size_t>(1, nu);
    const size_t offload = size_t{3} * work_cap * sizeof(int) + B * lat * sizeof(int64_t) +
                           B * (kNhLookaheadK * (sizeof(int) + sizeof(float)) + n_exp * sizeof(float));
    return kNhStepParamsBytes + f32 + q8 + int_bufs + offload + nh_pend_bytes(h, sl, n_seq) + kNhRunnerAlignCushion;
}

inline OffloadPlan& base_of(NhOffloadPlan& p) { return p.base; }

inline NhOffloadPlan plan_nh_offload_vram(const WeightPlan& wp, const NemotronHparams& h,
                                          const std::vector<NemotronLayer>& layers, const NhSeqLayout& sl,
                                          const OffloadLimits& lim) {
    NhOffloadPlan out;
    OffloadPlan& p = out.base;
    p.n_expert = static_cast<int>(h.n_expert_max);
    const uint32_t max_nkv = nh_collect_moe_plans(layers, out);

    const size_t n_seq = 1 + static_cast<size_t>(lim.count().extra());
    const int64_t vram_cells = std::min(lim.max_ctx, lim.kv_hot);  // the cells beyond kv_hot are in pinned RAM
    const size_t state_kv =
        n_seq * 3 * sl.recurrent +
        static_cast<size_t>(std::max<int64_t>(1, backend::counted_cells(lim.count(), vram_cells))) * sl.kv_row_bytes;
    p.kv_hot = lim.kv_hot;
    p.max_ctx = lim.max_ctx;
    size_t usable = (lim.free_vram > lim.reserve_vram) ? (lim.free_vram - lim.reserve_vram) : 0;
    if (lim.vram_cap_bytes > 0) usable = std::min(usable, lim.vram_cap_bytes);
    p.usable_vram_bytes = usable;
    p.prefill_chunk = choose_nh_prefill_chunk(lim.max_ctx, usable, lim.requested_prefill_chunk, lim.has_watchdog);
    p.prefill_pool_bytes = estimate_nh_prefill_pool_bytes(h, p.prefill_chunk, out.max_exp_bytes, out.max_expert_ff,
                                                          out.max_n_used, max_nkv);
    const size_t runner_sc = estimate_nh_runner_scratch_bytes(h, sl, out, max_nkv, n_seq);
    const size_t res_extra = runner_sc > kDecodeScratchBytes ? (runner_sc - kDecodeScratchBytes) : 0;
    const size_t static_pf = (p.prefill_chunk > 0) ? p.prefill_pool_bytes : 0;
    if (try_plan_resident(wp, state_kv + res_extra, static_pf, 0, lim, p)) {
        for (auto& mp : out.moe) mp.slots = static_cast<int>(mp.n_expert);
        return out;
    }

    plan_host_tier(wp, lim, p, true);
    const size_t emb_vram = p.host_embd ? 0 : wp.embedding;
    const size_t base_fixed = emb_vram + wp.dense + state_kv + runner_sc;
    p.prefill_scratch_bytes = 0;
    p.fixed_vram_bytes = base_fixed;
    p.dense_fits = p.fixed_vram_bytes <= usable;
    if (!p.dense_fits) return out;

    nh_assign_slots(out.moe, usable - p.fixed_vram_bytes, lim.forced_slots, p.expert_vram_bytes);
    nh_finalize_residency(out);
    // Borrowing overwrites tail expert VRAM during chunked prefill and relies on the offload engine to evict and
    // refill those slots; never borrow when all experts are resident (offload_ is absent).
    nh_resolve_borrow_chunk(h, max_nkv, lim, out);
    nh_take_cold_stage(sl, lim, out);
    if (p.stage_wanted_bytes > 0) p.stage_cells = 0;
    if (p.prefill_pool_bytes > 0 && !p.borrow_prefill_scratch) {
        p.prefill_scratch_bytes = p.prefill_pool_bytes;
        p.fixed_vram_bytes = base_fixed + p.prefill_pool_bytes;
        p.dense_fits = p.fixed_vram_bytes <= usable;
        if (!p.dense_fits) return out;
        nh_assign_slots(out.moe, usable - p.fixed_vram_bytes, lim.forced_slots, p.expert_vram_bytes);
        nh_finalize_residency(out);
    }
    return out;
}

inline backend::PassCosts cuda_pass_costs_nemotron_h(double bw_gbps = 427.0, bool resident = false,
                                                     bool promotes = false) {
    backend::PassCosts c{};
    c.dflash_gate = true;
    // Calibrated on RTX 5060 Ti 16 GB (sm_120) with Bolt 74B-A9B (22.02 GB, ctx 18000, warm LRU).
    const double p[backend::BMAX + 1] = {0.0, 24.4, 28.7, 30.3, 35.3, 36.8, 42.2, 43.5, 49.0};
    for (int i = 0; i <= backend::BMAX; ++i) {
        c.pass[i] = p[i];
        c.multi[i] = p[i];
    }
    c.fill = 0.0;
    c.step = 0.0;
    // DFlash: the passes scale with the memory bandwidth of the card (the table is the 427 GB/s 5060 Ti); the
    // drafter reads ~1.1 GB per draft
    const double k = 427.0 / std::max(bw_gbps, 100.0);
    for (int i = 1; i <= backend::BMAX; ++i) c.dflash_pass[i] = p[i] * k;
    c.dflash_drf = 20.0 * k;
    if (promotes && !resident) {
        // Offloaded, every miss copied over PCIe into a slot (NhOffloadEngine::promote_misses): the pass grows with
        // the width by ~3.5 ms per token, not by the CPU's misses. Median pass of tona-bolt-bench --widths 1..8 on
        // the RTX 5060 Ti (prompt 2048, ids of real text, 3 runs within 0.1 ms; the drafter takes 6.7 ms of a cycle
        // measured in the server, research/measurements/2026-11-29-cuda-5060ti-bolt-dflash.md)
        const double q[backend::BMAX + 1] = {0.0, 19.4, 22.5, 26.8, 28.7, 34.4, 36.5, 42.5, 43.9};
        for (int i = 1; i <= backend::BMAX; ++i) {
            c.pass[i] = c.multi[i] = q[i];
            c.dflash_pass[i] = q[i] * k;
        }
        c.dflash_drf = 6.7 * k;
        c.dflash_gate = false;
    }
    if (resident) {
        // All experts in VRAM: the verify pass grows with the experts that the extra tokens touch, not with the
        // slot misses. Measured on the RTX 3090 Ti (957.6 GB/s, TONA_DRAFT_WIDTH, median pass of code 2K, width 1
        // scaled from the last table by width 2, research/measurements/2026-11-29-cuda-w20c-3090ti.md); the
        // drafter takes 5.1 ms and the injection of the last pass the rest.
        const double r[backend::BMAX + 1] = {0.0, 10.4, 12.45, 14.28, 16.07, 17.56, 19.07, 20.80, 22.73};
        const double kr = 957.6 / std::max(bw_gbps, 100.0);
        for (int i = 1; i <= backend::BMAX; ++i) c.dflash_pass[i] = r[i] * kr;
        c.dflash_drf = 5.6 * kr;
        // Gate off: without it decode is 0.3 to 8.2 % faster on all six workloads, code 2K 111.9 -> 121.1 tok/s
        // (1.85 -> 2.67 tokens per pass; research/measurements/2026-11-29-cuda-w20c-3090ti.md, section 6)
        c.dflash_gate = false;
    }
    return c;
}

// The planes of the saved KV rows: K then V of every attention layer (see kv_plane_widths.h)
inline std::vector<size_t> kv_widths(const NhSeqLayout& l) {
    return kv_layer_widths(
        l.n_attn, [&](size_t i) { return l.kv_k_cell[i]; }, [&](size_t i) { return l.kv_v_cell[i]; });
}

}  // namespace tona::cuda
