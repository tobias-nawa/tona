// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 ArchProgram: shape checks, target program build (embedding, 50 layers, LM head).
#include "backends/hip/models/kolibri1/program.h"

#include <algorithm>
#include <stdexcept>

#include "backends/hip/kernels/mega_ops.h"
#include "backends/hip/models/kolibri1/prefill.h"
#include "backends/hip/runtime/mega_util.h"

namespace tona::gpu {

void kolibri1_check_shapes(const Kolibri1Model& m, const backend::ExpertLayout& experts) {
    const Kolibri1Hparams& h = m.hp();
    const bool ok = h.head_dim == 128 && h.d % 128 == 0 && h.dense_ff % 32 == 0 && h.expert_ff % 32 == 0 &&
                    h.shexp_ff % 32 == 0 && h.n_head_kv > 0 && h.n_head % h.n_head_kv == 0 &&
                    h.n_head / h.n_head_kv <= 16 && h.n_expert_used * BMAX <= UMAX &&
                    experts.max_experts() <= (uint32_t)MEGA_MAX_EXPERTS_WIDE &&
                    h.index_topk + Kolibri1Hparams::N_SINK + Kolibri1Hparams::N_RECENT <= (uint32_t)MEGA_MAX_CELLS;
    if (!ok) throw std::runtime_error("gpu::Mega: Kolibri 1.1 shapes do not match the fixed kernel assumptions");
}

Kolibri1Program::Kolibri1Program(ProgramBuilder& pb)
    : pb_(pb),
      g_(pb.mega()),
      m_(model_as<Kolibri1Model>(pb.base())),
      h_(m_.hp()),
      dm_(dims_of(h_, pb.mega().max_ctx_)) {}

Kolibri1Program::Dims Kolibri1Program::dims_of(const Kolibri1Hparams& h, int64_t max_ctx) {
    Dims s{};
    s.d = (int)h.d, s.dense_ff = (int)h.dense_ff, s.ff = (int)h.expert_ff, s.sff = (int)h.shexp_ff;
    s.ne = (int)h.n_expert_used;
    s.nh = (int)h.n_head, s.nkv = (int)h.n_head_kv, s.hd = (int)h.head_dim;
    s.win = (int)h.window, s.rcap = (int)h.window + MEGA_BMAX;
    s.topk = (int)h.index_topk, s.pblk = (int)h.pool_block, s.pblks = (int)h.pool_blocks;
    const int raw_blk = (int)((max_ctx + s.pblk - 1) / s.pblk) + 1;
    s.max_blk = ((raw_blk + 3) / 4) * 4;  // 4-byte aligned row stride for per-slot alloc_b patching
    s.eps = h.rms_eps, s.base = h.rope_base;
    return s;
}

void Kolibri1Program::build_mtp() {}
void Kolibri1Program::build_drafter() { throw std::runtime_error("gpu::Mega: Kolibri 1.1 has no drafter"); }

void Kolibri1Program::build_target() {
    res_ = &Kolibri1PfRes::reset(g_.pf_arch_, h_.n_layer);
    const float* first = g_.upload_f32(*m_.layers()[0].attn_norm);
    res_->norm_attn[0] = first;
    cur_ = 0;
    pb_.op(OP_SANDWICH_NORM, {g_.e_, nullptr, nullptr, (void*)first, b_.R[0], b_.xn, b_.qxn.q, b_.qxn.meta}, {dm_.d},
           {dm_.eps});
    for (uint32_t l = 0; l < h_.n_layer; l++) layer(l);
    head();
}

void Kolibri1Program::layer(uint32_t l) {
    const Kolibri1Layer& S = m_.layers()[l];
    if (h_.is_window[l])
        layer_sliding(l, S);
    else
        layer_sparse(l, S);
    const float* post_attn = g_.upload_f32(*S.post_attn_norm);
    const float* ffn_norm = g_.upload_f32(*S.ffn_norm);
    res_->post_attn[l] = post_attn;
    res_->norm_ffn[l] = ffn_norm;
    pb_.op(OP_SANDWICH_NORM,
           {b_.R[cur_], b_.y, (void*)post_attn, (void*)ffn_norm, b_.R[cur_ ^ 1], b_.xn, b_.qxn.q, b_.qxn.meta}, {dm_.d},
           {dm_.eps});
    cur_ ^= 1;
    if (h_.is_moe(l))
        layer_moe(l, (uint32_t)m_.moe_ordinal(l), S);
    else
        layer_dense_ffn(l, S);
    const bool last = l + 1 == h_.n_layer;
    const float* post_ffn = g_.upload_f32(*S.post_ffn_norm);
    const float* next = g_.upload_f32(last ? *m_.output_norm() : *m_.layers()[l + 1].attn_norm);
    res_->post_ffn[l] = post_ffn;
    (last ? res_->head_norm : res_->norm_attn[l + 1]) = next;
    pb_.op(OP_SANDWICH_NORM,
           {b_.R[cur_], b_.y, (void*)post_ffn, (void*)next, b_.R[cur_ ^ 1], b_.xn, b_.qxn.q, b_.qxn.meta}, {dm_.d},
           {dm_.eps});
    cur_ ^= 1;
}

void Kolibri1Program::head() {
    pb_.mv_begin();
    g_.head_w_ = g_.upload(*m_.output());
    pb_.addw(*m_.output(), g_.head_w_, b_.xn, &b_.qxn, g_.logits_);
    pb_.mv_end("head.out");
    g_.pf_out_ = pb_.pw(*m_.output(), g_.head_w_);
}

}  // namespace tona::gpu
