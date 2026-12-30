// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Building blocks of the Coder's program: the gated residual (hyper-connection) and the QSA attention steps.
#include <cmath>

#include "backends/hip/kernels/mega_ops.h"
#include "backends/hip/models/qwen4exp/hc_planes.h"
#include "backends/hip/models/qwen4exp/program.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/env.h"

namespace tona::gpu {

namespace {
int64_t gr_up_lds_need(int64_t rank, bool two_planes) {
    const int64_t one_plane = MEGA_BMAX * (rank + rank / 32 * (int64_t)sizeof(Q8Meta));
    const int64_t p1_bytes = two_planes ? ((one_plane + 15) & ~int64_t{15}) : one_plane;
    return p1_bytes + (two_planes ? one_plane : 0) + MEGA_BMAX * 32 * (int64_t)sizeof(float);
}
}  // namespace

// Two int8 planes per activation need the fused steps (OP_GR_DOWN, OP_GR_UP_MIX), the only ones that read the second
// plane: the shapes of their conditions (gr_down, gr_up) and the LDS of the up step with both planes. The model's own
// entry in hc_planes.h says whether it takes them; TONA_MEGA_HC_PLANES=1 or 2 overrides it.
bool Qwen4ExpProgram::hc_planes_fit(const Dims& dm, int64_t rank, const Gguf& file) {
    const int planes =
        (int)env::integer("TONA_MEGA_HC_PLANES",
                          hc_planes_of(file.has("general.name") ? file.get_string("general.name") : std::string()));
    if (env::flag("TONA_MEGA_NO_FUSE_GR") || planes < 2) return false;
    const int64_t lds_need = gr_up_lds_need(rank, true);
    return dm.hd_all % 64 == 0 && dm.hd_all >= 2048 && dm.hc == 4 && dm.d % 32 == 0 && rank % 32 == 0 &&
           lds_need <= XSTAGE_BYTES;
}

void Qwen4ExpProgram::gr_down(const GatedResidual& S, float* inject_out, bool fuse_gr, PfGR* rec) {
    const int64_t r_in = (int64_t)S.down->dims[0], r_out = (int64_t)S.down->elements() / r_in;
    const void* wdown = hc8_ ? g_.upload_q8_0(*S.down) : g_.upload(*S.down);
    const bool fast_down = hc8_ && fuse_gr && r_in % 64 == 0 && r_in >= 2048;
    const int64_t n_inj = S.inject ? (int64_t)S.inject->elements() / r_in : 0;
    const void* winj = S.inject ? (fast_down ? g_.upload_q8_0(*S.inject) : g_.upload(*S.inject)) : nullptr;
    if (fast_down) {
        pb_.op(OP_GR_DOWN,
               {(void*)wdown, (void*)winj, b_.qxn.q, b_.qxn.meta, b_.lo, inject_out, nullptr, nullptr, b_.qxn2.q,
                b_.qxn2.meta},
               {(int)r_in, (int)r_out, (int)n_inj}, {1.0f / dm_.hc});
    } else {
        pb_.mv_begin();
        if (hc8_)
            pb_.add({8, r_in, r_out, wdown, b_.xn, &b_.qxn, b_.lo}, {-1, 0, 1.0f / dm_.hc});
        else
            pb_.addw(*S.down, wdown, b_.xn, nullptr, b_.lo, 1.0f / dm_.hc);
        if (S.inject) pb_.addw(*S.inject, winj, b_.xn, nullptr, inject_out);
        pb_.mv_end("gr.down");
    }
    rec->down = {hc8_ ? 8u : S.down->type, r_in, r_out, wdown};
    if (S.inject) rec->inject = fast_down ? PfW{8u, r_in, n_inj, winj} : pb_.pw(*S.inject, winj);
}

void Qwen4ExpProgram::gr_up(const GatedResidual& S, int64_t r_out, bool fuse_gr, PfGR* rec) {
    const int64_t u_out = (int64_t)S.up->elements() / r_out;
    const void* wup = hc8_ ? g_.upload_q8_0(*S.up) : g_.upload(*S.up);
    const int64_t lds_need = gr_up_lds_need(r_out, hc2_);
    const bool fast_up =
        hc8_ && fuse_gr && dm_.hc == 4 && dm_.d % 32 == 0 && r_out % 32 == 0 && lds_need <= XSTAGE_BYTES;
    if (fast_up) {
        pb_.op(OP_GR_UP_MIX, {(void*)wup, b_.lo, b_.xn, b_.mixed, b_.qmix.q, b_.qmix.meta},
               {dm_.hc, dm_.d, (int)r_out, (int)hc2_});
    } else {
        // quantization of lo while gr.up loads it (TONA_FUSE_QUANT=0: a step of its own)
        static const bool fuse_q = env::integer("TONA_FUSE_QUANT", 1) != 0;
        if (hc8_ && !fuse_q) pb_.op(OP_QUANT, {b_.lo, b_.qlo.q, b_.qlo.meta}, {(int)r_out});
        pb_.mv_begin();
        if (hc8_)
            pb_.add({8, r_out, u_out, wup, b_.lo, &b_.qlo, b_.gate});
        else
            pb_.addw(*S.up, wup, b_.lo, nullptr, b_.gate);
        pb_.mv_end("gr.up");
        if (hc8_ && fuse_q) pb_.program().ops->back().i[6] = (int)r_out, pb_.program().ops->back().p[2] = b_.lo;
        pb_.op(OP_HC_MIX_QUANT, {b_.xn, b_.gate, b_.mixed, b_.qmix.q, b_.qmix.meta}, {dm_.hc, dm_.d});
    }
    rec->up = {hc8_ ? 8u : S.up->type, r_out, u_out, wup};
}

// Gated residual: xn is ready -> down (with silu(./hc)) and inject, up, mix + int8
void Qwen4ExpProgram::gr(const GatedResidual& S, float* inject_out, PfGR* rec) {
    static const bool fuse_gr = !env::flag("TONA_MEGA_NO_FUSE_GR");
    const int64_t r_out = (int64_t)S.down->elements() / (int64_t)S.down->dims[0];
    gr_down(S, inject_out, fuse_gr, rec);
    gr_up(S, r_out, fuse_gr, rec);
    rec->norm = g_.upload_f32(*S.norm);
}

void Qwen4ExpProgram::combine(const float* yy, const float* inj, const GatedResidual* next) {
    pb_.op(OP_COMBINE_NORM,
           {b_.R[cur_], (void*)yy, (void*)inj, b_.R[cur_ ^ 1], next ? (void*)g_.upload_f32(*next->norm) : nullptr,
            b_.xn, b_.qxn.q, b_.qxn.meta, b_.qxn2.q, b_.qxn2.meta},
           {dm_.hc, dm_.d}, {dm_.eps});
    cur_ ^= 1;
}

// The input of layer l is in R[cur] after the last combine before it (before PLE)
void Qwen4ExpProgram::feat(uint32_t l) {
    const int nfeat = (int)g_.feat_layers_.size() * dm_.d;
    for (size_t k = 0; k < g_.feat_layers_.size(); k++)
        if (g_.feat_layers_[k] == (int64_t)l)
            pb_.op(OP_HC_MEAN, {b_.R[cur_], g_.feat_}, {dm_.hc, dm_.d, nfeat, (int)k * dm_.d});
}

// Index scores, top-k and attention over the KV cache `kv` (target layer or MTP head) with the pool `pool`
void Qwen4ExpProgram::emit_attention(uint8_t* kv, float* pool) {
    const int topk = (int)h_.idx_top_k, kv_row = (int)g_.kv_row_, sstride = (int)g_.sstride_;
    const float scale = 1.0f / std::sqrt((float)dm_.hd);
    // A shared layer attends to b_.cells as the last full layer left it: the buffer is one per pass and no step
    // between the two layers writes it.
    if (!idx_shared_) {
        pb_.op(OP_IDX_SCORE, {b_.t_idxq, pool, b_.scores},
               {(int)h_.idx_heads, dm_.idim, dm_.blk, sstride, 0, dm_.blk, 0, topk});
        pb_.op(OP_TOPK, {b_.scores, b_.cells}, {dm_.blk, topk, 0, sstride, 0, dm_.blk, 0, topk});
    }
    if (attn_old_) {
        pb_.op(OP_ATTN, {b_.t_qn, kv, nullptr, b_.cells, b_.t_g, b_.t_o, b_.q_o.q, b_.q_o.meta},
               {dm_.nh, dm_.nkv, dm_.hd, dm_.ost, kv_row, dm_.blk, 0, topk}, {scale});
        return;
    }
    pb_.op(attn_wave_ ? OP_ATTN_SPLIT : OP_ATTN_WMMA,
           {b_.t_qn, kv, b_.attn_part, b_.cells, b_.t_g, b_.t_o, b_.q_o.q, b_.q_o.meta},
           {dm_.nh, dm_.nkv, dm_.hd, dm_.ost, kv_row, dm_.blk, 0, topk}, {scale});
    pb_.op(OP_ATTN_MERGE, {b_.t_qn, kv, b_.attn_part, b_.cells, b_.t_g, b_.t_o, b_.q_o.q, b_.q_o.meta},
           {dm_.nh, dm_.nkv, dm_.hd, dm_.ost, kv_row, dm_.blk, attn_wave_ ? 0 : 1, topk});
}

}  // namespace tona::gpu
