// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Embedded MTP speculative drafter for qwen35moe (blk.<n_layer>) on CUDA with truncated LM head and CUDA Graph steps.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kv_plane_widths.h"
#include "backends/cuda/seq.h"
#include "backends/cuda/weights.h"
#include "core/backend_types.h"
#include "core/spec/mtp_stash.h"
#include "core/spec/mtp_track.h"
#include "models/qwen35moe/qwen35moe.h"
#include "models/qwen4exp/mtp_vocab.h"

namespace tona::cuda {

struct MtpStats {
    int64_t passes = 0;
    int64_t stale = 0;
    int64_t dyn_rows = 0;
};

struct MtpSlot {
    DevBuf kv_k;  // [kv_cap, n_kv, head_dim] F16, or int8 rows with K and V; grows in steps up to max_ctx
    DevBuf kv_v;  // F16 only: int8 rows keep both in kv_k
    int64_t kv_cap = 0;
    DevBuf hlast;        // [d] f32
    DevBuf hlast_saved;  // [d] f32
    DevBuf hout;         // [d] f32
    backend::MtpTrack trk;
};

struct MtpConfig {
    int64_t max_ctx = 0;
    int seqs = 1;
    bool use_graphs = true;
    bool kv_int8 = false;  // the head's cache follows the trunk's format (models/kv_int8.h rows), else F16
};

struct MtpFillReq {
    int slot = 0;
    const std::vector<int32_t>* tokens = nullptr;
    int64_t pos = 0;
    int32_t next = -1;
    const float* d_trunk_h = nullptr;
    backend::PassWindow fw{};
};

struct MtpPassReq {
    int slot = 0;
    const int32_t* toks = nullptr;
    int nb = 0;
    int64_t pos0 = 0;
    const float* const* hs = nullptr;
    bool kv_only = false;
};

class MtpEngine {
public:
    MtpEngine(const Qwen35MoeModel& m, const Weights& w, Scratch& sc, const MtpConfig& cfg, cudaStream_t st);

    backend::MtpPick fill(const MtpFillReq& req, cudaStream_t st);
    backend::MtpPick step(int slot, int32_t tok, cudaStream_t st);
    void step_multi(const int* slots, const int32_t* toks, int k, backend::MtpPick* out, cudaStream_t st);

    // Batch-fill MTP KV entries for [pos0, pos0 + n) after a prefill chunk using trunk hidden states d_H [n, d].
    void prefill_kv(int slot, const int32_t* toks, int n, int64_t pos0, const float* d_H, cudaStream_t st);
    // Accessors for PrefillEngine's batched Tensor-Core MTP KV fill (avoids per-8-token sync overhead).
    __half* slot_kv_k(int slot) { return slots_[slot].kv_k.as<__half>(); }
    __half* slot_kv_v(int slot) { return slots_[slot].kv_v.as<__half>(); }
    // Cells the head's KV holds; a batched writer checks pos + n against it before it writes
    int64_t slot_kv_cap(int slot) const { return slots_[slot].kv_cap; }
    // Bytes of an int8 row of the head's cache (K and V of every head in kv_k, kv_v empty); 0: F16 tensors
    int slot_kv_row8() const { return layout_.kv_row8; }
    const float* prefill_h0(int slot, int64_t pos0) const {
        const MtpSlot& sl = slots_[slot];
        return (pos0 > 0 && sl.trk.hlast_pos == pos0 - 1) ? sl.hlast.as<float>() : nullptr;
    }
    void finish_prefill_kv(int slot, int64_t end_pos, const float* d_last_h, cudaStream_t st);

    void on_target_commit(int slot, int64_t old_pos, int32_t tok0);
    void on_save(int slot, cudaStream_t st);
    void on_load(int slot, int64_t snap_pos, cudaStream_t st);
    void on_unstash(int slot, cudaStream_t st);
    void on_reset(int slot, cudaStream_t st);
    void on_recover();
    // Storage of one conversation slot: allocated when the slot is first used, freed when it is parked. Returns bytes.
    size_t alloc_slot(int slot, cudaStream_t st);
    // VRAM the head of slot `slot` needs to hold `positions`: its KV growth and, for a slot that holds nothing yet, the
    // rest of its storage (a conversation that comes back from a park)
    size_t kv_fits_bytes(int slot, int64_t positions) const;
    void free_slot(int slot);
    // The KV of the head holds `needed_pos` positions; grows in steps like the KV of the target (kv_dynamic.h)
    void ensure_kv(int slot, int64_t needed_pos, cudaStream_t st);

    // The head in a stashed conversation (core/spec/mtp_stash.h): its K and V as two planes of rows of the slot, the
    // saved h and the tracker's integers as bytes. stash_planes makes the KV hold `rows` positions first.
    backend::HeadStashShape stash_shape() const {
        return {layout_.kv_k_one(), layout_.kv_v_one(), h_.d * sizeof(float)};
    }
    std::vector<KvPlane> stash_planes(int slot, int64_t rows, cudaStream_t st);
    // Entries before this are computed at the restore point; the snapshot zeroes the rows from it on
    int64_t saved_valid(int slot) const { return slots_[slot].trk.snap_valid; }
    void stash_saved(int slot, uint8_t* dst, cudaStream_t st) const;
    void unstash_saved(int slot, const uint8_t* src, int64_t pos, cudaStream_t st);

    void keep_logits(bool on);
    const float* logits(int slot) const;
    size_t rows() const { return full_head_ ? static_cast<size_t>(h_.vocab) : vocab_.size(); }
    int32_t token(size_t r) const { return full_head_ ? static_cast<int32_t>(r) : vocab_.token(r); }
    size_t allocated_bytes() const { return alloc_bytes_; }
    const MtpStats& stats() const { return stats_; }

private:
    void init_head(const Qwen35MoeModel& m, cudaStream_t st);
    void sync_vocab(MtpSlot& s, const std::vector<int32_t>& tokens, int32_t next, cudaStream_t st);
    void encode_mtp_attn(int slot, int nb, bool kv_only, cudaStream_t st);
    void encode_mtp_moe_head(int slot, int nb, bool copy_hout, cudaStream_t st);
    void encode_mtp_pick(int slot, int nb, bool copy_hout, cudaStream_t st);
    void encode_mtp_pass(int slot, int nb, bool kv_only, bool copy_hout, cudaStream_t st);
    void run_pass(const MtpPassReq& req, cudaStream_t st);
    backend::MtpPick read_pick() const;

    const Weights& w_;
    Scratch& sc_;
    Qwen35Hparams h_;
    SeqLayout layout_;
    int64_t max_ctx_ = 0;
    bool use_graphs_ = true;

    bool full_head_ = false;
    backend::MtpVocabMap vocab_;
    DevBuf trunc_head_;
    DevBuf map_dev_;
    int64_t head_rb_ = 0;

    DevBuf m_step_, m_toks_, m_hvalid_, m_hin_, m_mx_, m_mq_, m_mmeta_, m_mr_, m_mlog_;
    DevBuf pick_part_, pick_out_;
    PinnedBuf h_pick_;
    PinnedBuf h_mlog_;
    bool keep_mlog_ = false;

    std::vector<MtpSlot> slots_;
    std::vector<CudaGraphExec> step_graphs_;  // [seqs] for nb = 1 chained step
    std::vector<CudaGraphExec> fill_graphs_;  // [seqs * BMAX] for !kv_only fill passes
    size_t alloc_bytes_ = 0;
    MtpStats stats_;
};

}  // namespace tona::cuda
