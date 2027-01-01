// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-sequence GPU state (DeltaNet live/backup/saved recurrent state + F16 KV cache) and HostSnap stash/unstash.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kv/kv_cold.h"
#include "backends/cuda/kv/kv_plane_widths.h"
#include "backends/cuda/plan.h"
#include "backends/cuda/vmm/kv_pages.h"
#include "core/backend_types.h"
#include "core/spec/mtp_stash.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::cuda {

struct Recurrent {
    DevBuf blob;  // contiguous [dn_state_0..n_dn-1, dn_conv_0..n_dn-1] for single-call D2D copy
    std::vector<float*> dn_state;
    std::vector<float*> dn_conv;
};

struct SeqState {
    // Pages of the pool for the KV (vmm/kv_pages.h): ranges K0, V0, K1, V1 ... of this slot; null: DevBuf allocations
    KvPages* kv_pages = nullptr;
    std::vector<KvRange>* kv_ranges = nullptr;
    Recurrent live;
    Recurrent backup;
    Recurrent saved;
    std::vector<DevBuf> kv_k;  // per attention layer: [min(kv_cap, kv_hot), n_head_kv, head_dim] F16
    std::vector<DevBuf> kv_v;
    // The cells from kv_hot on, per attention layer, in mapped pinned host memory that the kernels read in place
    // (kv_plan.h); empty when the whole cache sits in VRAM
    std::vector<PinnedBuf> kv_k_cold;
    std::vector<PinnedBuf> kv_v_cold;
    int64_t kv_hot = INT64_MAX;
    int kv_row8 = 0;  // bytes of an int8 row of one layer (models/kv_int8.h), 0: F16 tensors; fixed by the layout
    int kv_row8_of(uint32_t) const { return kv_row8; }
    int64_t kv_cap = 0;  // currently usable KV cells (grows geometrically up to max_ctx; the VRAM part stops at kv_hot)
    int64_t pos = 0;
    std::vector<int32_t> tokens;
    bool has_saved = false;
    int64_t snap_pos = 0;
    std::vector<int32_t> snap_tokens;
    // M-RoPE (core/image_rows.h): RoPE position minus cache index of the next token, and the same at the snapshot. A
    // context with an image is not drafted by the MTP head (its tokens are virtual ids with no embedding row)
    int64_t rope_delta = 0, snap_rope_delta = 0;
    bool has_image = false, snap_has_image = false;
    int pending_nb = 0;
    int32_t pending_tokens[backend::BMAX] = {};
};

// Bytes of the cache in VRAM (0 when backed by SlotPool pages, already counted in Weights::total_bytes())
inline size_t seq_kv_vram_bytes(const SeqState& s, const SeqLayout& l) {
    if (s.kv_pages != nullptr) return 0;
    return static_cast<size_t>(std::min(s.kv_cap, s.kv_hot)) * l.kv_row();
}

struct Scratch {
    DevBuf step, nan_rows;
    DevBuf r, xnorm, y, xq, xmeta;
    DevBuf qkv, conv, dn_q, dn_k, dn_v, dn_z, dn_beta, dn_alpha, dn_out;
    DevBuf qfull, q, gate, k, v, attn_out, part_o, part_ml;
    DevBuf router, exp_ids, exp_w, exp_g, exp_u, exp_act, exp_aq, exp_am, exp_down;
    DevBuf sh_g, sh_u, sh_act, sh_xq, sh_xmeta, sh_down;
    DevBuf logits;
    size_t total_bytes = 0;
};

Scratch alloc_scratch(const Qwen35Hparams& h, int attn_splits, size_t step_bytes, size_t meta_bytes, cudaStream_t st);

SeqState make_seq(const Qwen35Hparams& h, const SeqLayout& l, int64_t max_ctx, cudaStream_t st,
                  KvPages* pages = nullptr, size_t slot = 0);
// The KV of the sequence on pages of the pool (vmm/seq_pages.cu): true when its first step is mapped and bound
bool kv_pages_make(SeqState& s, const SeqLayout& l, int64_t max_ctx, KvPages* pages, size_t slot);
// Map the pages for `new_cap` cells (VRAM part) and bind the buffers to them; false: the pool has no pages for it
bool kv_pages_grow(SeqState& s, const SeqLayout& l, int64_t new_cap);
// Give the pages beyond `cap` cells back (0: all of them); false if the pool is faulted or the batch failed
bool kv_pages_shrink(SeqState& s, const SeqLayout& l, int64_t cap);
// The pages of the sequence's KV go back to the pool (the slot is freed); no-op without pages
void release_seq_kv(SeqState& s);
// Grows s.kv_k/kv_v geometrically to hold needed_pos tokens, copying [0..live_pos). Returns true if reallocated.
bool ensure_seq_kv(SeqState& s, const SeqLayout& l, int64_t needed_pos, int64_t max_ctx, cudaStream_t st);
// Shrinks s.kv_k/kv_v back to the initial step capacity on reset(). Returns true if reallocated.
bool shrink_seq_kv(SeqState& s, const SeqLayout& l, int64_t max_ctx, cudaStream_t st);
void clear_seq(SeqState& s, cudaStream_t st);
void copy_recurrent(const Recurrent& from, Recurrent& to, cudaStream_t st);
// The KV of the sequence as planes of the saved conversation (K then V of every attention layer), and the saved state
// without them for a file written in pieces
std::vector<KvPlane> seq_kv_planes(const SeqState& s, const SeqLayout& l);
void stash_seq_head(const SeqState& s, const SeqLayout& l, backend::HostSnap& out, cudaStream_t st);
void stash_seq(const SeqState& s, const SeqLayout& l, backend::HostSnap& out, cudaStream_t st);
// Restores the trunk; the part of the MTP head (core/spec/mtp_stash.h) is the caller's
void unstash_seq(SeqState& s, const SeqLayout& l, const backend::HostSnap& in, const backend::SnapLimits& lim,
                 cudaStream_t st);
bool snap_fits_seq(const SeqLayout& l, const backend::HostSnap& in, const backend::SnapLimits& lim);

}  // namespace tona::cuda
