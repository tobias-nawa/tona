// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 attention layers (sliding-window ring + NVFP4 token-level indexed sparse) and leading dense FFN.
#include <cmath>
#include <cstdint>

#include "backends/hip/kernels/mega_ops.h"
#include "backends/hip/models/kolibri1/nvfp4_dev.h"
#include "backends/hip/models/kolibri1/prefill.h"
#include "backends/hip/models/kolibri1/program.h"
#include "backends/hip/runtime/mega_util.h"
#include "models/kolibri1/slot_state.h"

namespace tona::gpu {

static_assert(tona::kolibri1::nvfp4_head_bytes(kolibri::kHeadDim) == kolibri::kNvfp4HeadBytes);

void Kolibri1Program::layer_sliding(uint32_t l, const Kolibri1Layer& S) {
    const Dims& s = dm_;
    const GatedAttentionWeights& W = S.attn;
    PfLayer& F = g_.pf_[l];
    // Ring cache in f16: rcap * 2 * nkv * 128 _Float16 = rcap * nkv * 128 floats (saved/restored by Mega state slots)
    float* ring = g_.alloc_state(tona::kolibri1::hip_ring_floats(h_, MEGA_BMAX));
    res_->ring[l] = reinterpret_cast<_Float16*>(ring);
    const void *w_q = g_.upload(*W.q), *w_k = g_.upload(*W.k), *w_v = g_.upload(*W.v);
    F.attn.q = pb_.pw(*W.q, w_q), F.attn.k = pb_.pw(*W.k, w_k), F.attn.v = pb_.pw(*W.v, w_v);
    pb_.mv_begin();
    pb_.addw(*W.q, w_q, b_.xn, &b_.qxn, b_.t_q);
    pb_.addw(*W.k, w_k, b_.xn, &b_.qxn, b_.t_k);
    pb_.addw(*W.v, w_v, b_.xn, &b_.qxn, b_.t_v);
    pb_.mv_end("attn.in");
    const float *q_norm = g_.upload_f32(*W.q_norm), *k_norm = g_.upload_f32(*W.k_norm);
    F.attn.q_norm = q_norm, F.attn.k_norm = k_norm;
    pb_.op(OP_KOLIBRI_SLIDING_PREP, {b_.t_q, (void*)q_norm, b_.t_k, (void*)k_norm, b_.t_v, ring}, {s.nh, s.nkv, s.rcap},
           {s.eps, s.base});
    pb_.op(OP_KOLIBRI_SLIDING_ATTN, {b_.t_q, ring, b_.attn_part}, {s.nh, s.nkv, s.win, s.rcap},
           {1.0f / std::sqrt((float)s.hd)});
    pb_.op(OP_KOLIBRI_ATTN_MERGE, {b_.attn_part, b_.t_o, b_.q_o.q, b_.q_o.meta}, {s.nh, 0, s.win});
    const void* w_o = g_.upload(*W.o);
    F.attn.o = pb_.pw(*W.o, w_o);
    pb_.mv_begin();
    pb_.addw(*W.o, w_o, b_.t_o, &b_.q_o, b_.y);
    pb_.mv_end("attn.out");
}

void Kolibri1Program::layer_sparse(uint32_t l, const Kolibri1Layer& S) {
    const Dims& s = dm_;
    const GatedAttentionWeights& W = S.attn;
    PfLayer& F = g_.pf_[l];
    const bool owns = h_.owns_kv(l);
    const uint32_t src = h_.kv_source[l];
    uint8_t* kv = nullptr;
    uint8_t* blk = nullptr;
    float* raw = nullptr;
    if (owns) {
        const KvBuf kvb = pb_.kv_buffer(g_.max_ctx_);
        kv = kvb.kv;
        blk = reinterpret_cast<uint8_t*>(g_.alloc_state(tona::kolibri1::hip_blk_floats(h_, g_.max_ctx_)));
        raw = g_.alloc_state(tona::kolibri1::hip_raw_floats(h_, MEGA_BMAX));
        sparse_kv_[l] = kv, sparse_blk_[l] = blk, sparse_raw_[l] = raw;
    } else {
        kv = sparse_kv_[src], blk = sparse_blk_[src], raw = sparse_raw_[src];
    }
    F.attn.kv = kv;
    res_->blk_sum[l] = blk;
    res_->raw_k0[l] = raw;

    const void* w_q = g_.upload(*W.q);
    F.attn.q = pb_.pw(*W.q, w_q);
    pb_.mv_begin();
    pb_.addw(*W.q, w_q, b_.xn, &b_.qxn, b_.t_q);
    if (owns) {
        const void *w_k = g_.upload(*W.k), *w_v = g_.upload(*W.v);
        F.attn.k = pb_.pw(*W.k, w_k), F.attn.v = pb_.pw(*W.v, w_v);
        pb_.addw(*W.k, w_k, b_.xn, &b_.qxn, b_.t_k);
        pb_.addw(*W.v, w_v, b_.xn, &b_.qxn, b_.t_v);
    }
    pb_.mv_end("attn.in");
    const float* q_norm = g_.upload_f32(*W.q_norm);
    const float* k_norm = owns ? g_.upload_f32(*W.k_norm) : nullptr;
    F.attn.q_norm = q_norm, F.attn.k_norm = k_norm;
    pb_.op(OP_KOLIBRI_SPARSE_PREP,
           {b_.t_q, (void*)q_norm, owns ? b_.t_k : nullptr, (void*)k_norm, owns ? b_.t_v : nullptr, kv, raw, b_.q_route,
            owns ? blk : nullptr},
           {s.nh, s.nkv, owns ? 1 : 0, s.pblk + MEGA_BMAX, s.pblk}, {s.eps});
    if (h_.is_pool_source[l] && blk && b_.pool_mask) {
        pb_.op(OP_KOLIBRI_POOL_SCORE, {blk, b_.pool_mask, b_.scores, b_.q_route},
               {s.nh, s.nkv, s.pblk, s.pblks, s.max_blk, (int)g_.max_ctx_});
        pb_.op(OP_KOLIBRI_POOL_SELECT, {b_.pool_mask, b_.scores}, {s.pblk, s.pblks, s.max_blk, (int)g_.max_ctx_});
    }
    pb_.op(OP_KOLIBRI_SPARSE_SCORE, {kv, b_.pool_mask, b_.scores, b_.q_route},
           {s.nh, s.nkv, s.topk, s.pblk, s.max_blk, (int)g_.max_ctx_});
    pb_.op(OP_KOLIBRI_SPARSE_SELECT, {b_.scores, b_.cells}, {s.topk, (int)g_.max_ctx_});
    pb_.op(OP_KOLIBRI_SPARSE_ATTN, {b_.t_q, kv, b_.cells, b_.attn_part}, {s.nh, s.nkv},
           {1.0f / std::sqrt((float)s.hd)});
    pb_.op(OP_KOLIBRI_ATTN_MERGE, {b_.attn_part, b_.t_o, b_.q_o.q, b_.q_o.meta}, {s.nh, 1, 0});
    const void* w_o = g_.upload(*W.o);
    F.attn.o = pb_.pw(*W.o, w_o);
    pb_.mv_begin();
    pb_.addw(*W.o, w_o, b_.t_o, &b_.q_o, b_.y);
    pb_.mv_end("attn.out");
}

void Kolibri1Program::layer_dense_ffn(uint32_t l, const Kolibri1Layer& S) {
    const void* wg = g_.upload(*S.dense_gate);
    const void* wu = g_.upload(*S.dense_up);
    const void* wd = g_.upload(*S.dense_down);
    res_->dense_gate[l] = pb_.pw(*S.dense_gate, wg);
    res_->dense_up[l] = pb_.pw(*S.dense_up, wu);
    res_->dense_down[l] = pb_.pw(*S.dense_down, wd);
    pb_.mv_begin();
    pb_.addw(*S.dense_gate, wg, b_.xn, &b_.qxn, b_.dg);
    pb_.addw(*S.dense_up, wu, b_.xn, &b_.qxn, b_.du);
    pb_.mv_end("ffn.gu");
    pb_.op(OP_SWIGLU, {b_.dg, b_.du, b_.dact, b_.q_dact.q, b_.q_dact.meta}, {dm_.dense_ff});
    pb_.mv_begin();
    pb_.addw(*S.dense_down, wd, b_.dact, &b_.q_dact, b_.y);
    pb_.program().tasks->back().wide = 0;
    pb_.mv_end("ffn.down");
}

}  // namespace tona::gpu
