// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Buffer allocations and KV geometry for Kolibri 1.1 (models/kolibri1/program.h).
#include <algorithm>
#include <cstdint>

#include "backends/hip/kernels/mega_ops.h"
#include "backends/hip/models/kolibri1/nvfp4_dev.h"
#include "backends/hip/models/kolibri1/program.h"
#include "backends/hip/models/kolibri1/shape_check.h"
#include "backends/hip/runtime/mega_util.h"

namespace tona::gpu {

void Kolibri1Program::alloc_buffers() {
    alloc_streams();
    alloc_attn_buffers();
    setup_kv();
    alloc_moe_buffers();
    const uint32_t n_moe = h_.n_layer - h_.n_dense;
    router_dev_.assign(n_moe, {nullptr, 0});
    sparse_kv_.assign(h_.n_layer, nullptr);
    sparse_blk_.assign(h_.n_layer, nullptr);
    sparse_raw_.assign(h_.n_layer, nullptr);
}

void Kolibri1Program::alloc_streams() {
    b_.R[0] = g_.alloc_b(dm_.d);
    b_.R[1] = g_.alloc_b(dm_.d);
    b_.xn = g_.alloc_b(dm_.d);
    b_.qxn = g_.alloc_q8_b(dm_.d);
    b_.y = g_.alloc_b(dm_.d);
}

void Kolibri1Program::alloc_attn_buffers() {
    const Dims& s = dm_;
    b_.t_q = g_.alloc_b((size_t)s.nh * s.hd);
    b_.t_k = g_.alloc_b((size_t)s.nkv * s.hd);
    b_.t_v = g_.alloc_b((size_t)s.nkv * s.hd);
    b_.t_o = g_.alloc_b((size_t)s.nh * s.hd);
    b_.attn_part = g_.alloc_b((size_t)s.nh * 32 * (s.hd + 2));  // kKolibriSpl = 32 Split-K partials
    b_.q_o = g_.alloc_q8_b((size_t)s.nh * s.hd);
    // Routing Q (up to 12 NVFP4 heads per token), pool mask, scores, and selected cell indices (per-token row stride)
    g_.sstride_ = kolibri1_scores_stride(g_.max_ctx_, h_.pool_block);
    b_.q_route = reinterpret_cast<uint8_t*>(g_.alloc_b((size_t)12 * kolibri::kNvfp4HeadBytes / 4));
    b_.pool_mask = reinterpret_cast<uint8_t*>(g_.alloc_b((size_t)s.max_blk / 4));
    b_.scores = g_.alloc_b(g_.sstride_);
    b_.cells = reinterpret_cast<int32_t*>(g_.alloc_b(MEGA_MAX_CELLS));
}

// Indexed sparse KV: 4 owning layers in NVFP4 (2 * nkv * 72 bytes per position) -> ~604 MB at 262K context
void Kolibri1Program::setup_kv() {
    const Dims& s = dm_;
    g_.kv_row_ = (int64_t)2 * s.nkv * kolibri::kNvfp4HeadBytes;
    g_.kv_format_ = "NVFP4";
    int n_sparse_own = 0;
    for (uint32_t l = 0; l < h_.n_layer; l++)
        if (!h_.is_window[l] && h_.owns_kv(l)) n_sparse_own++;
    g_.kv_bytes_ = (size_t)n_sparse_own * g_.max_ctx_ * g_.kv_row_;
    g_.kv_host_ = false;
}

void Kolibri1Program::alloc_moe_buffers() {
    const Dims& s = dm_;
    b_.dg = g_.alloc_b(s.dense_ff);
    b_.du = g_.alloc_b(s.dense_ff);
    b_.dact = g_.alloc_b(s.dense_ff);
    b_.q_dact = g_.alloc_q8_b(s.dense_ff);

    b_.act_n = UMAX * s.ff + s.sff;
    b_.eg = g_.alloc_b(b_.act_n);
    b_.eu = g_.alloc_b(b_.act_n);
    b_.act = g_.alloc_b(b_.act_n);
    b_.q_act = g_.alloc_q8_b(b_.act_n);
    b_.ed = g_.alloc_b((size_t)UMAX * s.d);
    b_.sh_d = g_.alloc_b(s.d);
    g_.e_ = g_.alloc_b(s.d);
    g_.logits_ = g_.alloc_b(h_.vocab);
    g_.logits_host_.resize((size_t)MEGA_BMAX * h_.vocab);
    g_.logits1_.resize(h_.vocab);
    b_.router_out = g_.alloc_b(MEGA_MAX_EXPERTS_WIDE);
    b_.pred_out = g_.alloc_b(MEGA_MAX_EXPERTS_WIDE);
}

}  // namespace tona::gpu
