// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Bolt as an ArchProgram: construction, shape checks and the flow of the target program (embedding, blocks, head).
#include "backends/hip/models/nemotron_h/program.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "backends/hip/kernels/mega_ops.h"
#include "backends/hip/models/nemotron_h/prefill.h"
#include "backends/hip/models/nemotron_h/shape_check.h"
#include "backends/hip/runtime/mega_tap.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/env.h"

namespace tona::gpu {

void nemotron_h_check_shapes(const NemotronHMoeModel& m, const backend::ExpertLayout& experts) {
    const NemotronHparams& h = m.hp();
    latent_check_shapes(m);
    uint32_t kv = 0;
    for (const NemotronLayer& L : m.layers())
        if (L.kind == BoltBlockKind::Attention) kv = kv ? kv : L.n_kv;
    bool ok = nemotron_h_attn_ssm_shapes_ok(h.d, h.head_dim, h.n_head, kv, h.ssm_conv, h.ssm_inner) &&
              experts.max_experts() <= (uint32_t)MEGA_MAX_EXPERTS_WIDE;
    // One KV row geometry for all attention blocks (Mega::kv_row_)
    for (const NemotronLayer& L : m.layers()) ok = ok && (L.kind != BoltBlockKind::Attention || L.n_kv == kv);
    if (!ok) throw std::runtime_error("gpu::Mega: shapes of the model do not match the fixed kernel assumptions");
}

NemotronHProgram::NemotronHProgram(ProgramBuilder& pb)
    : pb_(pb),
      g_(pb.mega()),
      m_(model_as<NemotronHMoeModel>(pb.base())),
      h_(m_.hp()),
      dm_(dims_of(h_, m_)),
      moe_(pb, m_),
      tap_(env::flag("TONA_BOLT_TAP") || env::text("TONA_TAP_OUT")) {}

NemotronHProgram::Dims NemotronHProgram::dims_of(const NemotronHparams& h, const NemotronHMoeModel& m) {
    Dims s{};
    const Mamba2Dims D = h.mamba2();
    s.d = (int)h.d, s.inner = (int)h.ssm_inner, s.heads = (int)h.ssm_heads, s.state = (int)h.ssm_state;
    s.groups = (int)h.ssm_groups, s.conv = (int)h.ssm_conv, s.conv_dim = (int)D.conv_dim();
    s.in_dim = (int)D.in_proj_dim();
    s.nh = (int)h.n_head, s.hd = (int)h.head_dim;
    for (const NemotronLayer& L : m.layers())
        if (L.kind == BoltBlockKind::Attention) s.nkv = (int)L.n_kv;
    s.ost = std::max(s.inner, s.nh * s.hd);  // output of a Mamba-2 or attention block per token
    s.eps = h.rms_eps;
    return s;
}

namespace {

// Bolt verify-pass costs (ms, widths 1..8) from research/measurements/2026-11-19-bolt-opt2.md and measured LiLiCorr
// draft cost (11.5 ms, research/measurements/2026-11-28-bolt-lilicorr-hip.md)
const backend::PassCosts& bolt_pass_costs() {
    static constexpr backend::PassCosts kBolt{
        .pass = {0, 24.4, 30.8, 33.8, 36.8, 41.3, 45.8, 50.3, 54.9},
        .multi = {0, 24.4, 30.8, 33.8, 36.8, 41.3, 45.8, 50.3, 54.9},
        .step = 0,
        .fill = 0,
        .dflash_pass = {0, 24.4, 30.8, 33.8, 36.8, 41.3, 45.8, 50.3, 54.9},
        .dflash_drf = 11.5,
    };
    return kBolt;
}

}  // namespace

void NemotronHProgram::build_mtp() { throw std::runtime_error("gpu::Mega: Bolt has no MTP head"); }

// The embedding row of every token becomes the residual stream; its norm feeds the first block
void NemotronHProgram::build_target() {
    g_.pass_costs_ = &bolt_pass_costs();
    if (g_.feat_) g_.feat_taps_ = g_.alloc((size_t)g_.feat_layers_.size() * MEGA_BMAX * dm_.d);
    res_ = &NemotronPfRes::reset(g_.pf_arch_, h_.n_layer);
    const float* first = g_.upload_f32(*m_.layers()[0].attn_norm);
    res_->norm[0] = first;
    cur_ = 0;
    pb_.op(OP_RES_NORM, {g_.e_, nullptr, (void*)first, b_.R[0], b_.xn, b_.qxn.q, b_.qxn.meta}, {dm_.d}, {dm_.eps});
    for (uint32_t b = 0; b < h_.n_layer; b++) block(b);
    head();
}

void NemotronHProgram::feat(uint32_t b) {
    if (!g_.feat_taps_) return;
    // Reuse existing OP_RES_NORM copy mode (y = w = null) so NemotronHProfile needs zero new ops
    for (size_t k = 0; k < g_.feat_layers_.size(); k++)
        if (g_.feat_layers_[k] == (int64_t)b)
            pb_.op(OP_RES_NORM, {b_.R[cur_], nullptr, nullptr, g_.feat_taps_ + (int64_t)k * MEGA_BMAX * dm_.d},
                   {dm_.d});
}

const float* NemotronHProgram::residual_norm(const float* y, const TensorInfo& w) {
    // Double-buffered: Rout must not alias R when y and w are set (res_scales uses per-block lds_sync only)
    const float* gain = g_.upload_f32(w);
    pb_.op(OP_RES_NORM, {b_.R[cur_], (void*)y, (void*)gain, b_.R[cur_ ^ 1], b_.xn, b_.qxn.q, b_.qxn.meta}, {dm_.d},
           {dm_.eps});
    cur_ ^= 1;
    return gain;
}

// One block, then the residual add and the norm of the next block's input. The latent MoE is the i-th of its kind: the
// expert caches and the host's selection are indexed by that ordinal.
void NemotronHProgram::block(uint32_t b) {
    feat(b);
    const NemotronLayer& L = m_.layers()[b];
    PfLayer& F = g_.pf_[b];
    switch (L.kind) {
        case BoltBlockKind::Mamba2:
            mamba(L, F.mamba);
            break;
        case BoltBlockKind::Attention:
            attention(L, F.attn);
            break;
        case BoltBlockKind::Moe:
            res_->ordinal[b] = (int)moe_ord_;
            moe_.build(moe_ord_++, {b_.xn, &b_.qxn, b_.y});
            break;
    }
    const bool last = b + 1 == h_.n_layer;
    const float* next = residual_norm(b_.y, last ? *m_.output_norm() : *m_.layers()[b + 1].attn_norm);
    (last ? res_->head_norm : res_->norm[b + 1]) = next;
    if (tap_) tap_block(b);
}

void NemotronHProgram::head() {
    pb_.mv_begin();
    g_.head_w_ = g_.upload(*m_.output());
    pb_.addw(*m_.output(), g_.head_w_, b_.xn, &b_.qxn, g_.logits_);
    pb_.mv_end("head.out");
    g_.pf_out_ = pb_.pw(*m_.output(), g_.head_w_);
}

// TONA_BOLT_TAP=1: the residual stream after every block is copied to a buffer of its own (y = R + 0), so that a test
// can compare each block against the oracle's trace (Mega::taps). TONA_TAP_OUT: the same copies go to the tap file in
// the format every model writes (gpu/mega_tap.h), for tona-check --layers.
void NemotronHProgram::tap_block(uint32_t b) {
    float* dst = g_.alloc_b(dm_.d);
    pb_.op(OP_MOE_ADD, {b_.R[cur_], tap_zero_, dst}, {dm_.d});
    g_.taps_.emplace_back("block" + std::to_string(b), dst);
    static const char* const out = env::text("TONA_TAP_OUT");
    if (!out) return;
    if (!g_.tap_) {
        g_.tap_ = new MegaTap;
        g_.tap_->d = dm_.d;
        g_.tap_->fp = std::fopen(out, "wb");
        if (!g_.tap_->fp) throw std::runtime_error(std::string("TONA_TAP_OUT: cannot open ") + out);
    }
    g_.tap_->bufs.push_back(dst);
}

}  // namespace tona::gpu
