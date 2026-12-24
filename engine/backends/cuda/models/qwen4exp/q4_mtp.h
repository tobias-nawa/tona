// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// External MtpHead speculative drafter for qwen4exp (Coder IQ1_M + mtp-q8_0) on CUDA.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/q4_idx_ring.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "backends/cuda/models/qwen4exp/q4_seq.h"
#include "backends/cuda/models/qwen4exp/q4_weights.h"
#include "backends/cuda/mtp.h"
#include "core/backend_types.h"
#include "core/spec/mtp_stash.h"
#include "core/spec/mtp_track.h"
#include "models/qwen4exp/mtp_vocab.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::cuda {

struct Q4MtpSlot {
    DevBuf kv_k;  // [kv_cap, n_kv, head_dim] F16, or int8 rows with K and V; grows in steps up to max_ctx
    DevBuf kv_v;  // F16 only: int8 rows keep both in kv_k
    int64_t kv_cap = 0;
    DevBuf idx_raw;        // [idx_raw_ring_cap, idx_dim] f32
    DevBuf idx_raw_saved;  // [idx_raw_ring_cap, idx_dim] f32
    DevBuf idx_pool;
    DevBuf hlast;        // [n_hc * d] f32
    DevBuf hlast_saved;  // [n_hc * d] f32
    DevBuf hout;         // [n_hc * d] f32
    backend::MtpTrack trk;
};

class Q4MtpEngine {
public:
    Q4MtpEngine(const Qwen4ExpModel& m, const Q4Weights& w, Q4Scratch& sc, const MtpConfig& cfg, cudaStream_t st);

    backend::MtpPick fill(const MtpFillReq& req, cudaStream_t st);
    backend::MtpPick step(int slot, int32_t tok, cudaStream_t st);
    void step_multi(const int* slots, const int32_t* toks, int k, backend::MtpPick* out, cudaStream_t st);

    __half* slot_kv_k(int slot) { return slots_[slot].kv_k.as<__half>(); }
    __half* slot_kv_v(int slot) { return slots_[slot].kv_v.as<__half>(); }
    // Cells the head's KV holds; a batched writer checks pos + n against it before it writes
    int64_t slot_kv_cap(int slot) const { return slots_[slot].kv_cap; }
    // Bytes of an int8 row of the head's cache (K and V of every head in kv_k, kv_v empty); 0: F16 tensors
    int slot_kv_row8() const { return layout_.kv_row8; }
    float* slot_idx_raw(int slot) { return slots_[slot].idx_raw.as<float>(); }
    float* slot_idx_pool(int slot) { return slots_[slot].idx_pool.as<float>(); }
    int idx_raw_ring_cap() const { return idx_raw_ring_cap_; }
    const float* prefill_h0(int slot, int64_t pos0) const {
        const Q4MtpSlot& sl = slots_[slot];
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
    void ensure_kv(int slot, int64_t needed_pos, cudaStream_t st);  // grows the KV of the head in steps

    // The head in a stashed conversation (core/spec/mtp_stash.h): K and V as two planes, the saved h and raw rows of
    // the open block behind the recurrent state, the pool as one more pool plane. stash_planes makes the KV hold
    // `rows` positions first.
    backend::HeadStashShape stash_shape() const {
        const size_t raw = kern::q4_mtp_idx_raw_bytes(static_cast<int>(h_.idx_block), backend::BMAX, h_.idx_dim);
        return {layout_.kv_k_one(), layout_.kv_v_one(), static_cast<size_t>(h_.n_hc) * h_.d * sizeof(float) + raw};
    }
    std::vector<KvPlane> stash_planes(int slot, int64_t rows, cudaStream_t st);
    // Entries before this are computed at the restore point; the snapshot zeroes the rows from it on
    int64_t saved_valid(int slot) const { return slots_[slot].trk.snap_valid; }
    void stash_saved(int slot, uint8_t* dst, cudaStream_t st) const;
    void stash_pool(int slot, uint8_t* dst, size_t bytes, cudaStream_t st) const;
    void unstash_saved(int slot, const uint8_t* src, int64_t pos, cudaStream_t st);
    void unstash_pool(int slot, const uint8_t* src, size_t bytes, cudaStream_t st);

    void keep_logits(bool on);
    const float* logits(int slot) const;
    size_t rows() const { return full_head_ ? h_.vocab : vocab_.size(); }
    int32_t token(size_t r) const { return full_head_ ? static_cast<int32_t>(r) : vocab_[r]; }
    size_t allocated_bytes() const { return alloc_bytes_; }
    const MtpStats& stats() const { return stats_; }

private:
    void free_graphs(int slot);
    void init_head(cudaStream_t st);
    void sync_vocab(Q4MtpSlot& s, const std::vector<int32_t>& tokens, int32_t next, cudaStream_t st);
    void encode_gr(const DevGR& gr, float* R_buf, float* inj_out, int nb, cudaStream_t st);
    void encode_mtp_in(int nb, cudaStream_t st);
    void encode_qsa_proj(int slot, int nb, bool kv_only, cudaStream_t st);
    void encode_qsa(int slot, int nb, bool kv_only, cudaStream_t st);
    void encode_moe_head(int slot, int nb, bool copy_hout, cudaStream_t st);
    void encode_pass(int slot, int nb, bool kv_only, bool copy_hout, cudaStream_t st);
    void run_pass(const MtpPassReq& req, cudaStream_t st);
    backend::MtpPick read_pick() const;

    const Q4Weights& w_;
    Q4Scratch& sc_;
    Hparams h_;
    Q4SeqLayout layout_;
    int64_t max_ctx_ = 0;
    int idx_raw_ring_cap_ = kern::kQ4MtpIdxRingMin;
    bool use_graphs_ = true;
    bool full_head_ = false;
    bool keep_mlog_ = false;
    int64_t head_rb_ = 0;

    backend::MtpVocabMap vocab_;
    DevBuf trunc_head_, map_dev_;
    DevBuf m_step_, m_step_last_, m_toks_, m_hvalid_, m_hin_, m_mx_, m_mq_, m_mmeta_, m_mr_, m_mlog_;
    DevBuf pick_part_, pick_out_;
    PinnedBuf h_pick_, h_mlog_;
    std::vector<Q4MtpSlot> slots_;
    std::vector<CudaGraphExec> step_graphs_;
    std::vector<CudaGraphExec> fill_graphs_;
    size_t alloc_bytes_ = 0;
    MtpStats stats_;
};

}  // namespace tona::cuda
