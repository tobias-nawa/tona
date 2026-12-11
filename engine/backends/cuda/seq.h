// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-sequence GPU state (DeltaNet live/backup/saved recurrent state + F16 KV cache) and HostSnap stash/unstash.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/plan.h"
#include "core/backend_types.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::cuda {

struct Recurrent {
    DevBuf blob;  // contiguous [dn_state_0..n_dn-1, dn_conv_0..n_dn-1] for single-call D2D copy
    std::vector<float*> dn_state;
    std::vector<float*> dn_conv;
};

struct SeqState {
    Recurrent live;
    Recurrent backup;
    Recurrent saved;
    std::vector<DevBuf> kv_k;  // per attention layer: [kv_cap, n_head_kv, head_dim] F16
    std::vector<DevBuf> kv_v;
    int64_t kv_cap = 0;  // currently allocated KV cells (grows geometrically up to max_ctx)
    int64_t pos = 0;
    std::vector<int32_t> tokens;
    bool has_saved = false;
    int64_t snap_pos = 0;
    std::vector<int32_t> snap_tokens;
    int pending_nb = 0;
    int32_t pending_tokens[backend::BMAX] = {};
};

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

SeqState make_seq(const Qwen35Hparams& h, const SeqLayout& l, int64_t max_ctx, cudaStream_t st);
// Grows s.kv_k/kv_v geometrically to hold needed_pos tokens, copying [0..live_pos). Returns true if reallocated.
bool ensure_seq_kv(SeqState& s, const SeqLayout& l, int64_t needed_pos, int64_t max_ctx, cudaStream_t st);
// Shrinks s.kv_k/kv_v back to the initial step capacity on reset(). Returns true if reallocated.
bool shrink_seq_kv(SeqState& s, const SeqLayout& l, int64_t max_ctx, cudaStream_t st);
void clear_seq(SeqState& s, cudaStream_t st);
void copy_recurrent(const Recurrent& from, Recurrent& to, cudaStream_t st);
void stash_seq(const SeqState& s, const SeqLayout& l, backend::HostSnap& out, cudaStream_t st);
void unstash_seq(SeqState& s, const SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx, cudaStream_t st);
bool snap_fits_seq(const SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx);

}  // namespace tona::cuda
