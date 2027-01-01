// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host-side VRAM/RAM planning for qwen4exp (Coder IQ1_M + external mtp-q8_0) on CUDA.
// No CUDA runtime headers so it compiles and is unit-tested under ctest -L unit even with -DTONA_BACKEND_CUDA=OFF.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/kernels/q4_idx_ring.h"
#include "backends/cuda/kv/kv_plane_widths.h"
#include "backends/cuda/kv/kv_realloc.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/prefill/kv_cold_stage.h"
#include "core/memory/kv_dynamic.h"
#include "core/memory/kv_rows.h"
#include "models/kv_int8.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::cuda {

constexpr int kQ4MtpMaxDim = 4096;         // k_q4_mtp_in / k_q4_mtp_in_batch __shared__ float s_emb[kQ4MtpMaxDim]
constexpr uint32_t kQ4PleMaxHist = 16;     // k_ple_conv_silu / k_ple_hist_only float ring[kQ4PleMaxHist]
constexpr uint32_t kQ4PleMaxHeads = 32;    // q4_ple.h collect_ple_rows int64_t rows[kQ4PleMaxHeads]
constexpr uint32_t kQ4PleMaxNgram = 8;     // models/qwen4exp/ple.h ple::MAX_NGRAM int64_t ctx[8]
constexpr uint32_t kQ4MaxExperts = 512;    // ops.h k_router_topk float vals[16] * 32 warp lanes
constexpr uint32_t kQ4MaxExpertUsed = 32;  // ops.h k_router_topk lane == k (32 warp lanes)
constexpr uint32_t kQ4MaxHeadDim = 256;    // ops.h k_attn_prep_q / k_attn_prep_kv __shared__ float s_x[256]
constexpr uint32_t kQ4MinDnConv = 2;       // ops.h / prefill_ops.h km1 = k_size - 1 >= 1
constexpr uint32_t kQ4MaxDnConv = 8;       // prefill_ops.h float wc[8], win[7], s[7]; ops.h float s[7]
constexpr uint32_t kQ4MaxIdxBlock = 256;   // q4_qsa_ops.h k_qsa_topk_blocks 256-thread block tail limit

inline void q4_check_router_shapes(uint32_t n_expert, uint32_t n_used, const char* ctx) {
    if (n_expert == 0 || n_expert > kQ4MaxExperts)
        throw std::runtime_error(std::string(ctx) + ": n_expert must be in [1, 512]");
    if (n_used == 0 || n_used > kQ4MaxExpertUsed || n_used > n_expert)
        throw std::runtime_error(std::string(ctx) + ": n_expert_used must be in [1, min(32, n_expert)]");
}

inline void q4_check_mtp_shapes(const Hparams& h) {
    if (h.d == 0 || h.d > static_cast<uint32_t>(kQ4MtpMaxDim))
        throw std::runtime_error("CUDA qwen4exp MTP: hidden dim exceeds shared memory limit 4096");
}

inline void q4_check_mtp_shapes(const Hparams& h, uint32_t mtp_n_expert, uint32_t mtp_n_used) {
    q4_check_mtp_shapes(h);
    q4_check_router_shapes(mtp_n_expert, mtp_n_used, "CUDA qwen4exp MTP");
}

inline void q4_check_mtp_prefill_shapes(const Hparams& h) { q4_check_mtp_shapes(h); }

inline void q4_check_ple_shapes(const Hparams& h) {
    if (h.ple_conv == 0 || h.ple_ngram > kQ4PleMaxNgram ||
        static_cast<uint64_t>(h.ple_conv - 1) * h.ple_ngram > kQ4PleMaxHist)
        throw std::runtime_error("CUDA qwen4exp PLE: history length exceeds static ring limit 16");
    if (h.ple_heads > kQ4PleMaxHeads)
        throw std::runtime_error("CUDA qwen4exp PLE: ple_heads exceeds static row buffer limit 32");
}

inline void q4_check_qsa_shapes(const Hparams& h) {
    if (h.idx_dim == 0 || h.idx_dim > static_cast<uint32_t>(kern::kQ4QsaIdxMaxDim))
        throw std::runtime_error("CUDA qwen4exp QSA: idx_dim must be in 1..256");
    if (h.rope_dims > h.idx_dim) throw std::runtime_error("CUDA qwen4exp QSA: rope_dims exceeds idx_dim");
    if (h.idx_block == 0 || h.idx_block > kQ4MaxIdxBlock)
        throw std::runtime_error("CUDA qwen4exp QSA: idx_block must be in [1, 256]");
    if (h.idx_top_k < h.idx_block) throw std::runtime_error("CUDA qwen4exp QSA: idx_top_k must be >= idx_block");
    if (static_cast<uint64_t>(h.idx_top_k) + h.idx_block > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error("CUDA qwen4exp QSA: idx_top_k + idx_block exceeds int32 range");
}

inline void q4_check_attn_dn_shapes(const Hparams& h) {
    if (h.d == 0 || h.n_hc == 0 || h.hc_rank == 0)
        throw std::runtime_error("CUDA qwen4exp: hidden dim, n_hc, and hc_rank must be positive");
    if (h.dn_conv < kQ4MinDnConv || h.dn_conv > kQ4MaxDnConv)
        throw std::runtime_error("CUDA qwen4exp: dn_conv must be in [2, 8]");
    if (h.n_head == 0 || h.n_head_kv == 0 || (h.n_head % h.n_head_kv) != 0)
        throw std::runtime_error("CUDA qwen4exp: invalid attention head counts");
    if (h.head_dim == 0 || h.head_dim > kQ4MaxHeadDim)
        throw std::runtime_error("CUDA qwen4exp: head_dim must be in [1, 256]");
    if (h.rope_dims > h.head_dim || (h.rope_dims % 2) != 0)
        throw std::runtime_error("CUDA qwen4exp: rope_dims must be even and <= head_dim");
}

inline void q4_check_runner_shapes(const Hparams& h, bool has_mtp = false, uint32_t mtp_n_expert = 0,
                                   uint32_t mtp_n_used = 0) {
    q4_check_router_shapes(h.n_expert, h.n_expert_used, "CUDA qwen4exp");
    q4_check_attn_dn_shapes(h);
    q4_check_ple_shapes(h);
    q4_check_qsa_shapes(h);
    if (has_mtp) q4_check_mtp_shapes(h, mtp_n_expert, mtp_n_used);
}

struct Q4SeqLayout {
    uint32_t n_dn = 0;
    uint32_t n_qsa = 0;
    size_t dn_state_one = 0;     // [dn_v_heads, S, S] f32
    size_t dn_conv_one = 0;      // [dn_conv - 1, ch] f32
    size_t ple_hist_bytes = 0;   // [(ple_conv - 1) * ple_ngram, n_hc * d] f32
    size_t idx_raw_one = 0;      // [idx_block, idx_dim] f32
    size_t recurrent = 0;        // contiguous live/backup/saved blob
    size_t kv_half_one = 0;      // one pos of K (or V) in one QSA layer (F16)
    int64_t kv_hot = INT64_MAX;  // cells of every QSA layer in VRAM, the rest in pinned RAM (kv_plan.h)
    size_t idx_pool_one = 0;     // [max_blocks, idx_dim] f32 per QSA layer (computed per max_ctx)
    int kv_row8 = 0;             // bytes of one int8 row (models/kv_int8.h) of one layer; 0: F16 tensors
    // Bytes of one position in the K and in the V tensor of one layer (int8: K holds the whole row, V nothing)
    size_t kv_k_one() const { return kv_row8 > 0 ? static_cast<size_t>(kv_row8) : kv_half_one; }
    size_t kv_v_one() const { return kv_row8 > 0 ? 0 : kv_half_one; }
    size_t kv_row() const { return static_cast<size_t>(n_qsa) * (kv_k_one() + kv_v_one()); }
    size_t idx_pool_bytes(int64_t max_ctx, uint32_t idx_block, uint32_t idx_dim) const {
        return static_cast<size_t>(n_qsa) * static_cast<size_t>(tona::kvrows::indexer_pool_total(
                                                max_ctx, static_cast<int>(idx_block), static_cast<int>(idx_dim)));
    }
};

inline Q4SeqLayout compute_q4_seq_layout(const Hparams& h, bool kv_int8 = false) {
    Q4SeqLayout l;
    for (uint32_t i = 0; i < h.n_layer; ++i) {
        if (h.is_qsa(i)) {
            ++l.n_qsa;
        } else {
            ++l.n_dn;
        }
    }
    const size_t ch = 2 * static_cast<size_t>(h.dn_k_dim()) + h.dn_v_dim();
    l.dn_state_one = static_cast<size_t>(h.dn_v_heads) * h.dn_head_dim * h.dn_head_dim * sizeof(float);
    l.dn_conv_one = static_cast<size_t>(h.dn_conv > 1 ? h.dn_conv - 1 : 0) * ch * sizeof(float);
    const size_t ple_rows = static_cast<size_t>(h.ple_conv > 1 ? h.ple_conv - 1 : 0) * h.ple_ngram;
    l.ple_hist_bytes = ple_rows * h.n_hc * h.d * sizeof(float);
    l.idx_raw_one = static_cast<size_t>(h.idx_block) * h.idx_dim * sizeof(float);
    l.recurrent = static_cast<size_t>(l.n_dn) * (l.dn_state_one + l.dn_conv_one) + l.ple_hist_bytes +
                  static_cast<size_t>(l.n_qsa) * l.idx_raw_one;
    l.kv_half_one = static_cast<size_t>(h.n_head_kv) * h.head_dim * sizeof(uint16_t);
    if (kv_int8 && h.head_dim % tona::kv8::kGroup == 0)
        l.kv_row8 = static_cast<int>(tona::kv8::row_bytes(static_cast<int>(h.n_head_kv), static_cast<int>(h.head_dim)));
    return l;
}

inline constexpr size_t kQ4StepParamsBytes = 11 * sizeof(int32_t);  // kernels/ops.h StepParams
inline constexpr size_t kQ4Q8MetaBytes = 8;                         // kernels/dequant_q8.h Q8Meta
inline constexpr size_t kQ4Q8Group = 32;                            // kernels/dequant_q8.h Q8_0 block size
inline constexpr size_t kQ4AttnSplitsDefault = 128;                 // kernels/attn.h kAttnSplitsDefault (up to 256)
inline constexpr size_t kQ4LookaheadK = 24;                         // lookahead.h Lookahead::kK
inline constexpr int kQ4PickBlocks = 64;  // 2-phase argmax reduction blocks across MTP vocab rows (q4_mtp.cu)
// Sub-allocation slack for small runner/MTP cudaMallocs; CUDA graph memory is driver-opaque (kVramReserveBytes).
inline constexpr size_t kQ4RunnerAlignCushion = 8ull << 20;
inline constexpr size_t kQ4MtpAlignCushion = 4ull << 20;

inline size_t q4_pend_bytes(const Hparams& h, const Q4SeqLayout& sl) {
    const size_t B = backend::BMAX;
    const size_t hcd = static_cast<size_t>(h.n_hc) * h.d;
    const size_t ch = 2 * static_cast<size_t>(h.dn_k_dim()) + h.dn_v_dim();
    return B *
           (hcd + sl.n_dn * (ch + 2 * static_cast<size_t>(h.dn_v_heads)) + sl.n_qsa * static_cast<size_t>(h.idx_dim)) *
           sizeof(float);
}

inline size_t estimate_q4_runner_scratch_bytes(const Hparams& h, const Q4SeqLayout& sl, int64_t max_ctx, size_t n_seq) {
    const size_t B = backend::BMAX, d = h.d, hcd = static_cast<size_t>(h.n_hc) * d;
    const size_t kd = h.dn_k_dim(), vd = h.dn_v_dim();
    const size_t aq = static_cast<size_t>(h.n_head) * h.head_dim, akv = static_cast<size_t>(h.n_head_kv) * h.head_dim;
    const size_t nu = h.n_expert_used, eff = h.expert_ff, sff = h.shexp_ff;
    const size_t max_q = std::max({B * hcd, B * vd, B * aq, B * nu * eff, B * sff, B * h.hc_rank});
    constexpr size_t G = kQ4Q8Group;
    const size_t q8 = (std::max(G, max_q) + std::max(G, B * nu * eff) + std::max(G, B * sff)) +
                      (std::max<size_t>(1, max_q / G) + std::max<size_t>(1, (B * nu * eff) / G) +
                       std::max<size_t>(1, (B * sff) / G)) *
                          kQ4Q8MetaBytes;
    const size_t stride = static_cast<size_t>(std::max<int64_t>(1, max_ctx) / std::max<uint32_t>(1, h.idx_block) + 1);
    const size_t max_cells = static_cast<size_t>(h.idx_top_k) + h.idx_block;
    const size_t dvh = h.dn_v_heads, nh = h.n_head, ih = h.idx_heads, id = h.idx_dim;
    const size_t f32 = B *
                       ((6 + nu) * d + 6 * hcd + h.hc_rank + h.n_hc + 6 * kd + 5 * vd + 2 * dvh +
                        (5 + kQ4AttnSplitsDefault) * aq + 2 * akv + 2 * nh * kQ4AttnSplitsDefault + (1 + ih) * id +
                        stride + max_cells + 1 + h.n_expert + 2 * nu + 3 * nu * eff + 3 * sff + h.vocab) *
                       sizeof(float);
    const size_t offload = 3 * B * nu * sizeof(int) + B * d * sizeof(int64_t) +
                           B * (kQ4LookaheadK * (sizeof(int) + sizeof(float)) + h.n_expert * sizeof(float));
    return kQ4StepParamsBytes + sizeof(int) + f32 + q8 + offload + n_seq * q4_pend_bytes(h, sl) + kQ4RunnerAlignCushion;
}

inline size_t estimate_q4_mtp_scratch_bytes(const Hparams& h, size_t n_seq, size_t vocab_rows) {
    const size_t B = backend::BMAX, hcd = static_cast<size_t>(h.n_hc) * h.d;
    const size_t engine = 2 * kQ4StepParamsBytes + B * (sizeof(int32_t) + sizeof(uint8_t)) +
                          4 * B * hcd * sizeof(float) + B * 2 * hcd + B * (2 * hcd / kQ4Q8Group) * kQ4Q8MetaBytes +
                          (static_cast<size_t>(kQ4PickBlocks) * 3 + 3) * sizeof(float) +
                          vocab_rows * (sizeof(int32_t) + sizeof(float));
    const size_t per_slot = 2 * kern::q4_mtp_idx_raw_bytes(static_cast<int>(h.idx_block), backend::BMAX, h.idx_dim) +
                            (3 + B) * hcd * sizeof(float);  // includes Q4Runner trunk_h_
    return engine + n_seq * per_slot + kQ4MtpAlignCushion;
}

inline size_t estimate_q4_mtp_vram(size_t mtp_weights_bytes, const WeightPlan& wp, const Hparams& h,
                                   const Q4SeqLayout& sl, backend::SeqCount seqs, const OffloadLimits& lim) {
    const int64_t max_ctx = lim.max_ctx;
    if (mtp_weights_bytes == 0) return 0;
    constexpr size_t kTruncRows = 41500 + 8192;
    const size_t trunc_rows = std::min(static_cast<size_t>(h.vocab), kTruncRows);
    const size_t trunc_head = trunc_rows * (h.vocab > 0 ? wp.dense_lm_head / h.vocab : 0);
    const size_t n_seq = 1 + static_cast<size_t>(seqs.extra());
    const int64_t cells = std::max<int64_t>(1, backend::counted_cells(seqs, max_ctx));
    const size_t mtp_kv = static_cast<size_t>(cells) * (sl.kv_k_one() + sl.kv_v_one());
    const size_t mtp_pool = n_seq * static_cast<size_t>(tona::kvrows::indexer_pool_total(
                                        max_ctx, static_cast<int>(h.idx_block), static_cast<int>(h.idx_dim)));
    const size_t growth_peak =
        kv_head_growth_peak_bytes(max_ctx, sl.kv_k_one(), lim.env.kv_step_init);  // plane by plane, see grow_kv_pair
    return mtp_weights_bytes + trunc_head + mtp_kv + growth_peak + mtp_pool +
           estimate_q4_mtp_scratch_bytes(h, n_seq, trunc_rows);
}

// The staging buffers of the host experts that miss the ring. With sweeps they sit outside the phase memory: the
// attention half of the next chunk runs over the phases while the experts of the one before are staged.
inline size_t stage_b_of(size_t expert_bytes) {
    return size_t{2} * 8 * (((2 * expert_bytes + 255) & ~size_t{255}) + 768);
}

// The same buffers as the engine carves them (kQ4StageBatch experts of the stage stride, twice)
inline size_t stage_apart_bytes(size_t expert_bytes) {
    return size_t{2} * 16 * (expert_bytes + expert_bytes / 3 + 4096);
}

// Worst-case FP16 element count for Qwen4Exp prefill w_f16 dequantization scratch.
// Covers DeltaNet, QSA (+ indexer), PLE key/value, GR down/up/inject, MTP eh_proj, router, shared/routed experts, and
// 4096-row LM head NLL tiles.
inline size_t q4_prefill_max_w_elems(const Hparams& h) {
    constexpr const char* kCtx = "CUDA qwen4exp prefill";
    const size_t d = static_cast<size_t>(h.d);
    const size_t hcd = checked_mul_size(static_cast<size_t>(h.n_hc), d, kCtx);
    const size_t kd = checked_mul_size(static_cast<size_t>(h.dn_k_heads), static_cast<size_t>(h.dn_head_dim), kCtx);
    const size_t vd = checked_mul_size(static_cast<size_t>(h.dn_v_heads), static_cast<size_t>(h.dn_head_dim), kCtx);
    const size_t ch = checked_add_size(checked_mul_size(2, kd, kCtx), vd, kCtx);
    const size_t aq = checked_mul_size(static_cast<size_t>(h.n_head), static_cast<size_t>(h.head_dim), kCtx);
    const size_t akv = checked_mul_size(static_cast<size_t>(h.n_head_kv), static_cast<size_t>(h.head_dim), kCtx);
    const size_t idx_q = checked_mul_size(static_cast<size_t>(h.idx_heads), static_cast<size_t>(h.idx_dim), kCtx);
    const size_t max_d_rows =
        std::max({ch, checked_mul_size(2, aq, kCtx), akv, hcd, checked_mul_size(2, d, kCtx), idx_q,
                  static_cast<size_t>(h.idx_dim), static_cast<size_t>(h.shexp_ff), static_cast<size_t>(h.expert_ff),
                  static_cast<size_t>(h.n_expert), size_t{4096}});
    const size_t gr_cols = std::max(static_cast<size_t>(h.hc_rank), static_cast<size_t>(h.n_hc));
    const size_t max_elems = std::max(checked_mul_size(max_d_rows, d, kCtx), checked_mul_size(hcd, gr_cols, kCtx));
    return checked_f16_elems(max_elems, kCtx);
}

// Worst-case per-token FP16 input width for Qwen4Exp prefill a_f16 scratch (includes hc_rank for GR up).
inline size_t q4_prefill_max_in_cols(const Hparams& h) {
    const size_t d = static_cast<size_t>(h.d);
    const size_t hcd = static_cast<size_t>(h.n_hc) * d;
    const size_t vd = h.dn_v_dim();
    const size_t aq = static_cast<size_t>(h.n_head) * h.head_dim;
    return std::max({hcd, 2 * d, vd, aq, static_cast<size_t>(h.expert_ff), static_cast<size_t>(h.shexp_ff),
                     static_cast<size_t>(h.hc_rank)});
}

// Worst-case per-token FP32 width for Qwen4Exp prefill dn_qkv scratch (DeltaNet QKV, PLE key, and GR down).
inline size_t q4_prefill_dn_qkv_cols(const Hparams& h) {
    const size_t hcd = static_cast<size_t>(h.n_hc) * h.d;
    const size_t ch = 2 * static_cast<size_t>(h.dn_k_dim()) + h.dn_v_dim();
    return std::max({ch, hcd, static_cast<size_t>(h.hc_rank)});
}

// Worst-case per-token FP32 width for Qwen4Exp prefill router scratch (MoE router logits and MTP GR down).
inline size_t q4_prefill_router_cols(const Hparams& h) {
    return std::max(static_cast<size_t>(h.n_expert), static_cast<size_t>(h.hc_rank));
}

inline size_t estimate_q4_prefill_pool_bytes(const Hparams& h, int chunk, int64_t max_ctx, size_t expert_bytes,
                                             int sweep) {
    if (chunk <= 0) return 0;
    auto a256 = [](size_t v) { return (v + 255) & ~size_t{255}; };
    const size_t T = static_cast<size_t>(chunk);
    const size_t d = h.d;
    const size_t hcd = static_cast<size_t>(h.n_hc) * d;
    const size_t ch = 2 * static_cast<size_t>(h.dn_k_dim()) + h.dn_v_dim();
    const size_t vd = h.dn_v_dim();
    const size_t aq = static_cast<size_t>(h.n_head) * h.head_dim;
    const size_t akv = static_cast<size_t>(h.n_head_kv) * h.head_dim;
    const size_t moe_out = std::max({d, static_cast<size_t>(h.expert_ff), static_cast<size_t>(h.shexp_ff)});
    const size_t max_in = q4_prefill_max_in_cols(h);
    const size_t max_w = q4_prefill_max_w_elems(h);
    // two lanes of buffers that live from a chunk's attention half to its experts (layer-major sweeps)
    const size_t lanes = sweep > 1 ? static_cast<size_t>(std::max(2, sweep)) * (2 * a256(T * d * 4) + a256(T * d * 2) +
                                                                                a256(T * h.n_hc * 4) + a256(T * d * 8))
                                   : 0;
    const size_t base = a256(T * sizeof(int32_t)) + a256(64) + a256(sizeof(int)) +
                        a256(T * hcd * 4 * static_cast<size_t>(std::max(1, sweep))) + a256(T * hcd * 4) +
                        a256(T * d * 4) + a256(T * d * 2) + a256(max_w * 2) + a256(T * max_in * 2) +
                        a256(T * h.n_hc * 4) + lanes + (sweep > 1 ? a256(stage_apart_bytes(expert_bytes)) : 0);
    const size_t ph_dn = a256(T * q4_prefill_dn_qkv_cols(h) * 4) + a256(std::max(T * ch, T * hcd) * 4) +
                         a256(std::max(T * vd, T * hcd) * 4) + a256(T * 2 * h.dn_v_heads * 4);
    const size_t stride = static_cast<size_t>(std::max<int64_t>(1, max_ctx) / std::max<uint32_t>(1, h.idx_block) + 1);
    const size_t max_cells = static_cast<size_t>(h.idx_top_k) + h.idx_block;
    const size_t ph_qsa = a256(T * 2 * aq * 4) + a256(T * aq * 4) + a256(T * aq * 4) + a256(T * akv * 4) +
                          a256(T * akv * 4) + a256(T * h.idx_dim * 4) + a256(T * h.idx_heads * h.idx_dim * 4) +
                          a256(T * stride * 4) + a256(T * max_cells * 4) + a256(T * 4);
    const size_t stage_b = stage_b_of(expert_bytes);
    const size_t ph_moe = a256(T * d * 4) + a256(std::max({T * d * 8, 2 * T * akv * 4, T * hcd * 4})) +
                          a256(std::max({T * moe_out * 4, T * hcd * 4, size_t{32} * 4096 * 4})) +
                          a256(std::max(T * moe_out * 4, T * h.idx_dim * 4)) + a256(T * q4_prefill_router_cols(h) * 4) +
                          4 * a256(T * h.n_expert_used * 4) + (sweep > 1 ? 0 : a256(stage_b));
    return base + std::max({ph_dn, ph_qsa, ph_moe}) + (8ull * 1024 * 1024);
}

// One expert in a ring buffer: its three matrices, each aligned (q4_pf_align) in the engine
inline size_t q4_ring_expert_bytes(size_t expert_bytes) { return expert_bytes + 1024; }

// Chunks per sweep: the residual streams of a sweep (hc x d floats per token) stay in VRAM while the layers run over
// all of its chunks; a hundred and twenty-eighth of the usable VRAM, at most the chunks of the longest context
// Layer-major sweeps by the VRAM budget (TONA_CUDA_PF_SWEEP=N overrides, 1 = chunk by chunk); more than 4 chunks gave
// no further gain on the RTX 4090 (research/measurements/2026-12-01-cuda-prefill-copies.md)
constexpr bool kQ4SweepAuto = true;

inline int choose_q4_sweep(const Hparams& h, int chunk, size_t usable, int64_t max_ctx, int override_chunks) {
    if (chunk <= 0) return 1;
    const int64_t need = (std::max<int64_t>(1, max_ctx) + chunk - 1) / chunk;
    if (override_chunks > 0) return static_cast<int>(std::min<int64_t>(override_chunks, need));
    if (!kQ4SweepAuto) return 1;
    const size_t per = static_cast<size_t>(chunk) * h.n_hc * h.d * sizeof(float);
    const int64_t cap = std::min<int64_t>(4, need);
    return static_cast<int>(std::clamp<int64_t>(static_cast<int64_t>(usable / 64 / per), 1, cap));
}

inline int choose_q4_prefill_chunk(int64_t max_ctx, size_t usable, int req_ch, bool has_watchdog = false) {
    if (req_ch < 0) return 0;
    const int64_t cap = std::max<int64_t>(64, std::min<int64_t>(4096, max_ctx));
    int64_t auto_sz = (usable >= (48ull << 30)) ? 2048 : (usable >= (8ull << 30) ? 1024 : 512);
    if (has_watchdog) auto_sz = std::min<int64_t>(auto_sz, usable < (9ull << 30) ? 512 : 1024);
    const int64_t want = (req_ch > 0) ? req_ch : auto_sz;
    return static_cast<int>(std::clamp<int64_t>(want, 64, cap));
}

inline void try_plan_q4_borrow(const Hparams& h, size_t expert_bytes, int slots, OffloadPlan& p) {
    const size_t one_layer = static_cast<size_t>(slots) * expert_bytes;
    const int max_borrow = std::max(1, static_cast<int>(h.n_layer / 4));
    // Never borrow when all experts are resident: resident runners have no offload engine to evict/refill tail layers.
    if (p.prefill_pool_bytes == 0 || slots >= p.n_expert || slots < 16 || one_layer == 0) return;
    const int bl = static_cast<int>((p.prefill_pool_bytes + one_layer - 1) / one_layer);
    if (bl <= max_borrow) {
        p.borrow_prefill_scratch = true;
        p.borrow_layers = bl;
    }
}

// The prefill's scratch for the cold KV cells of one layer (kv_cold_stage.h) is one more term of the pool the loan of
// the tail layers holds. Where the loan cannot hold the pool with it, the staging stays off and the prefill reads the
// cold cells over PCIe as before (the start logs why); the plan of the experts does not change either way.
inline void plan_q4_stage_and_borrow(const Hparams& h, size_t expert_bytes, const Q4SeqLayout& sl,
                                     const OffloadLimits& lim, int slots, OffloadPlan& p) {
    const int64_t cells = cold_stage_cells(lim.max_ctx, lim.kv_hot);
    const size_t bytes = static_cast<size_t>(cells) * (sl.kv_k_one() + sl.kv_v_one());
    if (sl.n_qsa == 0 || bytes == 0 || p.prefill_pool_bytes == 0) {
        try_plan_q4_borrow(h, expert_bytes, slots, p);
        return;
    }
    p.prefill_pool_bytes += bytes;
    p.stage_cells = cells;
    try_plan_q4_borrow(h, expert_bytes, slots, p);
    if (p.borrow_prefill_scratch) return;
    p.prefill_pool_bytes -= bytes;
    p.stage_cells = 0;
    p.stage_wanted_bytes = bytes;
    try_plan_q4_borrow(h, expert_bytes, slots, p);
}

// The ring holds the experts outside the slots of a layer (plus a margin: layers differ), inside the prefill pool.
// In auto mode (lim.ring_depth < 0) skip the ring when it costs more than one full layer of resident experts: batch-
// major moe_tail already shares host-expert copies across sweep chunks inside the ~56 MiB double-buffered stage.
inline void plan_q4_ring(const WeightPlan& wp, const OffloadLimits& lim, int slots, OffloadPlan& p) {
    if (lim.ring_depth == 0 || p.prefill_pool_bytes == 0 || slots >= p.n_expert) return;
    const int depth = (lim.ring_depth < 0) ? 3 : lim.ring_depth;
    const int experts = std::min(p.n_expert, p.n_expert - slots + 8);
    const size_t ring_bytes = static_cast<size_t>(depth) * experts * q4_ring_expert_bytes(wp.expert_bytes);
    const size_t one_layer = static_cast<size_t>(slots) * wp.expert_bytes;
    if (lim.ring_depth < 0 && (one_layer == 0 || ring_bytes > one_layer)) return;
    p.ring_depth = depth;
    p.ring_experts = experts;
    p.prefill_pool_bytes += ring_bytes;
}

// The first conversation decides alone whether the MTP head fits; the bytes of the others (their cache and, with the
// head, its cache) are reserved after it, as far as they fit (core/memory/seq_kv_terms.h). Returns the fixed bytes
// without the head.
inline size_t reserve_with_first_mtp(OffloadPlan& p, size_t first_fixed, size_t mtp_first, size_t extra_kv,
                                     size_t extra_mtp, size_t usable) {
    p.mtp_enabled = mtp_first > 0 && first_fixed + mtp_first <= usable;
    p.mtp_vram_bytes = p.mtp_enabled ? mtp_first : 0;
    const size_t others = extra_kv + (p.mtp_enabled ? extra_mtp : 0);
    return first_fixed + backend::reserved_extra(first_fixed + p.mtp_vram_bytes, others, usable);
}

// What the conversations after the first add to the cache: their state, the first KV step and the index pool of it
// (core/memory/seq_kv_terms.h)
inline size_t q4_extra_kv_bytes(const Hparams& h, const Q4SeqLayout& sl, const OffloadLimits& lim, int64_t vram_cells) {
    const int64_t cells = std::max<int64_t>(1, vram_cells);
    const size_t others = static_cast<size_t>(lim.count().extra());
    const size_t step = static_cast<size_t>(backend::counted_cells(lim.count(), cells) - cells) * sl.kv_row();
    const size_t pool = others * sl.idx_pool_bytes(lim.max_ctx, h.idx_block, h.idx_dim);
    return others * (3 * sl.recurrent + q4_pend_bytes(h, sl)) + step + pool;
}

inline int finalize_q4_static_pf(const WeightPlan& wp, const OffloadLimits& lim, size_t base_fixed, size_t static_pf,
                                 size_t per_slot, OffloadPlan& p) {
    const size_t usable = p.usable_vram_bytes;
    p.fixed_vram_bytes = base_fixed + static_pf + p.mtp_vram_bytes;
    p.dense_fits = p.fixed_vram_bytes <= usable;
    if (!p.dense_fits) return 0;
    int slots = compute_vram_slots(usable, p.fixed_vram_bytes, per_slot, p.n_expert, lim.forced_slots);
    for (;;) {  // Re-evaluate ring at lowered slots so pool bytes and ring_experts match.
        p.prefill_pool_bytes = static_pf, p.ring_depth = p.ring_experts = 0;
        plan_q4_ring(wp, lim, slots, p);
        const size_t fx = base_fixed + p.prefill_pool_bytes + p.mtp_vram_bytes;
        const int s2 = fx <= usable ? compute_vram_slots(usable, fx, per_slot, p.n_expert, lim.forced_slots) : -1;
        if (s2 >= slots) break;
        if (s2 < 0) {
            p.prefill_pool_bytes = static_pf, p.ring_depth = p.ring_experts = 0;
            break;
        }
        slots = s2;
    }
    p.prefill_scratch_bytes = p.prefill_pool_bytes;
    p.fixed_vram_bytes = base_fixed + p.prefill_pool_bytes + p.mtp_vram_bytes;
    return compute_vram_slots(usable, p.fixed_vram_bytes, per_slot, p.n_expert, lim.forced_slots);
}

inline OffloadPlan plan_q4_offload_vram(const WeightPlan& wp, const Hparams& h, const Q4SeqLayout& sl,
                                        const OffloadLimits& lim, size_t mtp_weights_bytes) {
    OffloadPlan p;
    p.n_expert = static_cast<int>(h.n_expert);
    const int64_t vram_cells = std::min(lim.max_ctx, lim.kv_hot);  // the cells beyond kv_hot are in pinned RAM
    p.kv_hot = lim.kv_hot, p.max_ctx = lim.max_ctx;
    const size_t state_first = 3 * sl.recurrent + static_cast<size_t>(std::max<int64_t>(1, vram_cells)) * sl.kv_row() +
                               sl.idx_pool_bytes(lim.max_ctx, h.idx_block, h.idx_dim);
    const size_t extra_kv = q4_extra_kv_bytes(h, sl, lim, vram_cells);
    const size_t state_kv = state_first + extra_kv;
    size_t usable = (lim.free_vram > lim.reserve_vram) ? (lim.free_vram - lim.reserve_vram) : 0;
    if (lim.vram_cap_bytes > 0) usable = std::min(usable, lim.vram_cap_bytes);
    p.usable_vram_bytes = usable;
    p.prefill_chunk = choose_q4_prefill_chunk(lim.max_ctx, usable, lim.requested_prefill_chunk, lim.has_watchdog);
    const size_t pf_res =
        (p.prefill_chunk > 0) ? estimate_q4_prefill_pool_bytes(h, p.prefill_chunk, lim.max_ctx, wp.expert_bytes, 1) : 0;
    const size_t mtp_b = lim.enable_mtp ? estimate_q4_mtp_vram(mtp_weights_bytes, wp, h, sl, lim.count(), lim) : 0;
    // extra_kv already counts q4_pend_bytes for extra seqs, so runner_first gives exact total scratch for n_seq.
    const size_t runner_first = estimate_q4_runner_scratch_bytes(h, sl, lim.max_ctx, 1);
    const size_t res_extra = runner_first > kDecodeScratchBytes ? (runner_first - kDecodeScratchBytes) : 0;
    if (try_plan_resident(wp, state_kv + res_extra, pf_res, mtp_b, lim, p)) {
        p.sweep_chunks = 1, p.prefill_pool_bytes = pf_res;
        return p;
    }
    p.sweep_chunks = choose_q4_sweep(h, p.prefill_chunk, usable, lim.max_ctx, lim.sweep_override);
    p.prefill_pool_bytes =
        estimate_q4_prefill_pool_bytes(h, p.prefill_chunk, lim.max_ctx, wp.expert_bytes, p.sweep_chunks);
    const size_t static_pf = (p.prefill_chunk > 0) ? p.prefill_pool_bytes : 0;
    plan_host_tier(wp, lim, p, true);
    const size_t first_fixed = (p.host_embd ? 0 : wp.embedding) + wp.dense + state_first + runner_first;
    const size_t mtp_first = lim.enable_mtp ? estimate_q4_mtp_vram(mtp_weights_bytes, wp, h, sl, {1}, lim) : 0;
    const size_t base_fixed = reserve_with_first_mtp(p, first_fixed, mtp_first, extra_kv, mtp_b - mtp_first, usable);
    p.prefill_scratch_bytes = 0, p.fixed_vram_bytes = base_fixed + p.mtp_vram_bytes;
    p.dense_fits = p.fixed_vram_bytes <= usable;
    if (!p.dense_fits) return p;
    const size_t per_slot = static_cast<size_t>(h.n_layer) * wp.expert_bytes;
    int slots = compute_vram_slots(usable, p.fixed_vram_bytes, per_slot, p.n_expert, lim.forced_slots);
    plan_q4_ring(wp, lim, slots, p);
    plan_q4_stage_and_borrow(h, wp.expert_bytes, sl, lim, slots, p);
    if (p.prefill_pool_bytes > 0 && !p.borrow_prefill_scratch) {
        slots = finalize_q4_static_pf(wp, lim, base_fixed, static_pf, per_slot, p);
        if (!p.dense_fits) return p;
    }
    p.slots_per_layer = slots, p.expert_vram_bytes = static_cast<size_t>(slots) * per_slot;
    p.resident = (slots >= p.n_expert);
    return p;
}

// Calibrated NVIDIA speculative cost table (ms) for qwen4exp + external mtp-q8_0.
// Offload: RTX 5060 Ti 16 GB (58 GB Coder IQ1_M). Resident: RTX 4090 24 GB (Qwen4-35B-A3B Q4_K_M), scaled by BW.
inline backend::PassCosts cuda_pass_costs_qwen4exp(bool resident = false, double bw_gbps = 1008.0) {
    backend::PassCosts c{};
    c.dflash_gate = true;
    if (resident) {
        const double scale = std::clamp(1008.0 / std::max(100.0, bw_gbps), 0.5, 4.0);
        const double p[backend::BMAX + 1] = {0.0, 6.2, 7.1, 7.9, 8.7, 9.6, 10.5, 11.4, 12.3};
        for (int i = 0; i <= backend::BMAX; ++i) c.pass[i] = c.multi[i] = p[i] * scale;
        c.fill = 0.9 * scale, c.step = 0.7 * scale;
        return c;
    }
    const double p[backend::BMAX + 1] = {0.0, 34.0, 41.2, 47.2, 58.0, 65.0, 70.0, 81.0, 90.8};
    for (int i = 0; i <= backend::BMAX; ++i) c.pass[i] = c.multi[i] = p[i];
    c.fill = 2.0, c.step = 1.5;
    return c;
}

// The planes of the saved KV rows: K then V of every QSA layer (see kv_plane_widths.h)
inline std::vector<size_t> kv_widths(const Q4SeqLayout& l) {
    return kv_layer_widths(l.n_qsa, [&](size_t) { return l.kv_k_one(); }, [&](size_t) { return l.kv_v_one(); });
}

}  // namespace tona::cuda
