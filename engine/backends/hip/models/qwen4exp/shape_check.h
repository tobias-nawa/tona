// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape and prefill-scratch validation for HIP qwen4exp (no HIP headers).
#pragma once

#include <cstdint>

#include "backends/hip/kernels/mega_invariants.h"
#include "backends/hip/runtime/mega_mailbox_fwd.h"
#include "core/backend_types.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::gpu {

inline bool qwen4exp_aligned_pos(uint32_t v, uint32_t align) { return v > 0 && (v % align) == 0; }

// Q8 quantization and megakernel wave-32 ops (op_combine_norm, op_hc_mix_quant, op_act_quant, op_quant, upload_q8_0)
// require d, expert_ff, shexp_ff, and hc_rank to be positive multiples of 32.
inline bool qwen4exp_align_shapes_ok(const Hparams& h) {
    return qwen4exp_aligned_pos(h.d, 32) && qwen4exp_aligned_pos(h.expert_ff, 32) &&
           qwen4exp_aligned_pos(h.shexp_ff, 32) && qwen4exp_aligned_pos(h.hc_rank, 32);
}

// Fixed kernel assumptions for DeltaNet, QSA head geometry, residual streams, and MoE union bounds.
inline bool qwen4exp_fixed_shapes_ok(const Hparams& h, uint32_t max_experts) {
    if (h.dn_head_dim != kMegaDnHeadDim || h.head_dim != 256 || h.rope_dims != 64 || h.idx_dim != 128) return false;
    if (h.n_hc == 0 || h.n_hc > 4 || !qwen4exp_align_shapes_ok(h)) return false;
    const uint64_t w16_elems = static_cast<uint64_t>(3) * static_cast<uint64_t>(kMegaPrefillEb) * h.expert_ff * h.d;
    if (static_cast<uint64_t>(h.hc_rank) > w16_elems) return false;
    const uint64_t exp_slots = static_cast<uint64_t>(h.n_expert_used) * static_cast<uint64_t>(backend::BMAX);
    return exp_slots <= static_cast<uint64_t>(kMegaUmax) && max_experts <= static_cast<uint32_t>(MEGA_MAX_EXPERTS_WIDE);
}

// QSA indexer and PLE bounds: idx_block in [1, kMegaRawRing], idx_top_k >= idx_block (guarantees n_top >= 1 whenever
// n_pool >= 1 so topk_pick always finds a crossing in LDS), overflow-safe cell cap <= kMegaMaxCells, and valid GQA.
inline bool qwen4exp_attention_shapes_ok(const Hparams& h) {
    if (h.idx_block == 0 || h.idx_block > static_cast<uint32_t>(kMegaRawRing)) return false;
    if (h.idx_top_k < h.idx_block) return false;
    const uint64_t cells = static_cast<uint64_t>(h.idx_top_k) + static_cast<uint64_t>(h.idx_block) - 1u;
    if (cells > static_cast<uint64_t>(kMegaMaxCells)) return false;
    if (h.n_head == 0 || h.n_head_kv == 0 || (h.n_head % h.n_head_kv) != 0 || h.n_head / h.n_head_kv > 16) return false;
    return h.ple_layer <= 1;
}

// Whether fused gr.up + 4-stream HC mix fits the unpacked FP16 weight buffer w16 (3 * eb * expert_ff * d elements)
// when not cached in the dense weight cache. Comparing n_hc * hc_rank <= 3 * eb * expert_ff avoids uint64 overflow.
inline bool qwen4exp_mix_fused_fits(uint32_t n_hc, uint32_t d, uint32_t hc_rank, uint32_t expert_ff, int eb) {
    if (n_hc != 4 || d == 0 || (d % 64) != 0 || hc_rank == 0 || expert_ff == 0 || eb <= 0) return false;
    const uint64_t up_per_d = static_cast<uint64_t>(n_hc) * static_cast<uint64_t>(hc_rank);
    const uint64_t w16_per_d = static_cast<uint64_t>(3) * static_cast<uint64_t>(eb) * static_cast<uint64_t>(expert_ff);
    return up_per_d <= w16_per_d;
}

}  // namespace tona::gpu
