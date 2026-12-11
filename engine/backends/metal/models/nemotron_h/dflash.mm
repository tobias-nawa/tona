// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/nemotron_h/dflash.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/metal/kernels/params.h"
#include "backends/metal/switches.h"

namespace tona::metal::nh {

namespace {

constexpr int DF_BMAX = 8;
MTLSize n1(uint64_t n) { return MTLSizeMake(n, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

void blit_buf(id<MTLBlitCommandEncoder> b, const Buf& src, const Buf& dst, uint64_t bytes) {
    [b copyFromBuffer:src.b sourceOffset:src.off toBuffer:dst.b destinationOffset:dst.off size:bytes];
}

}  // namespace

DFlashPass::DFlashPass(Device& dev, Weights& w, const Gguf& g, const NemotronHMoeModel& m, int64_t max_ctx)
    : dev_(dev), w_(w), vocab_(m.hp().vocab) {
    read_hparams(g, max_ctx);
    if (d_ != (int64_t)m.hp().d || (hd_ != 128 && hd_ > 32) || n_head_ % n_kv_ || n_head_ / n_kv_ > 32)
        throw std::runtime_error("Metal DFlash: unsupported drafter shapes");
    mvc_ = {false, mma_from_env(), mma_tokens_from_env(), mv5_from_env(), 0, UINT32_MAX, 0, 1024};
    binder_ = std::make_unique<Binder>(g, "Metal DFlash");
    bind_tensors(g);
    alloc_scratch();
}

void DFlashPass::read_hparams(const Gguf& g, int64_t max_ctx) {
    if (g.get_string("general.architecture") != "dflash") throw std::runtime_error("Metal DFlash: not a dflash file");
    d_ = (int64_t)g.get_uint("dflash.embedding_length");
    n_head_ = (int64_t)g.get_uint("dflash.attention.head_count");
    n_kv_ = (int64_t)g.get_uint("dflash.attention.head_count_kv");
    hd_ = (int64_t)g.get_uint("dflash.attention.key_length");
    ff_ = (int64_t)g.get_uint("dflash.feed_forward_length");
    n_swa_ = g.has("dflash.attention.sliding_window") ? (int64_t)g.get_uint("dflash.attention.sliding_window") : 0;
    block_size_ = g.has("dflash.block_size") ? (int)g.get_uint("dflash.block_size") : 16;
    group_ = (int64_t)g.get_uint("dflash.conv_group_size");
    rank_ = g.has("dflash.selector_rank") ? (int64_t)g.get_uint("dflash.selector_rank") : 0;
    eps_ = (float)g.get_float("dflash.attention.layer_norm_rms_epsilon");
    rope_base_ = (float)g.get_float("dflash.rope.freq_base");
    target_layers_ = g.get_int_array("dflash.target_layers");
    has_lilicorr_ = g.has("lilicorr.candidate_topk") && g.get_uint("lilicorr.candidate_topk") > 0;
    if (g.get_uint("dflash.conv_kernel_size") != 2 || group_ <= 0 || d_ % group_ || block_size_ > DF_BMAX)
        throw std::runtime_error("Metal DFlash: unsupported kernel/group/block_size");
    ring_kv_ = n_swa_ > 0 ? (uint32_t)std::min<int64_t>(n_swa_ + 2 * DF_BMAX, max_ctx) : (uint32_t)max_ctx;
    g_ring_rows_ = (uint32_t)(block_size_ + 1);
    cs_inj_cap_ = (uint32_t)std::max<int64_t>(n_swa_ > 0 ? n_swa_ : max_ctx, DF_BMAX);
}

void DFlashPass::bind_tensors(const Gguf& g) {
    Binder& b = *binder_;
    const uint64_t D = (uint64_t)d_, QD = (uint64_t)(n_head_ * hd_), KVD = (uint64_t)(n_kv_ * hd_);
    const uint64_t P = (uint64_t)(4 * (d_ / group_));
    fc_ = b.need("fc.weight", {(uint64_t)target_layers_.size() * D, D});
    fc_scale_ = b.optional("fc.scale", {1});
    enc_norm_ = b.need("enc.output_norm.weight", {D});
    out_norm_ = b.need("output_norm.weight", {D});
    const int64_t n_layer = (int64_t)g.get_uint("dflash.block_count");
    layers_.resize((size_t)n_layer);
    for (int64_t l = 0; l < n_layer; l++) {
        Layer& L = layers_[(size_t)l];
        const std::string p = "blk." + std::to_string(l) + ".";
        L.attn_norm = b.need(p + "attn_norm.weight", {D});
        L.q = b.need(p + "attn_q.weight", {D, QD});
        L.k = b.need(p + "attn_k.weight", {D, KVD});
        L.v = b.need(p + "attn_v.weight", {D, KVD});
        L.o = b.need(p + "attn_output.weight", {QD, D});
        L.q_scale = b.optional(p + "attn_q.scale", {1}), L.k_scale = b.optional(p + "attn_k.scale", {1});
        L.v_scale = b.optional(p + "attn_v.scale", {1}), L.o_scale = b.optional(p + "attn_output.scale", {1});
        L.q_norm = b.need(p + "attn_q_norm.weight", {(uint64_t)hd_});
        L.k_norm = b.need(p + "attn_k_norm.weight", {(uint64_t)hd_});
        L.attn_sinks = b.optional(p + "attn_sinks.weight", {(uint64_t)n_head_});
        L.ffn_norm = b.need(p + "ffn_norm.weight", {D});
        L.gate = b.need(p + "ffn_gate.weight", {D, (uint64_t)ff_});
        L.up = b.need(p + "ffn_up.weight", {D, (uint64_t)ff_});
        L.down = b.need(p + "ffn_down.weight", {(uint64_t)ff_, D});
        L.gate_scale = b.optional(p + "ffn_gate.scale", {1}), L.up_scale = b.optional(p + "ffn_up.scale", {1});
        L.down_scale = b.optional(p + "ffn_down.scale", {1});
        L.attn_conv_base = b.need(p + "attn_conv_base", {D, 2, 2});
        L.attn_conv_proj = b.need(p + "attn_conv_proj.weight", {D, P});
        L.ffn_conv_base = b.need(p + "ffn_conv_base", {D, 2, 2});
        L.ffn_conv_proj = b.need(p + "ffn_conv_proj.weight", {D, P});
    }
    if (!has_lilicorr_) {
        sel_hidden_ = b.need("selector_hidden.weight", {D, (uint64_t)rank_});
        b.need("selector_predecessor.weight", {(uint64_t)rank_, vocab_});
        b.need("selector_successor.weight", {(uint64_t)rank_, vocab_});
    }
}

void DFlashPass::finalize_binding() {
    binder_->expect_all_used();
    binder_.reset();
}

void DFlashPass::alloc_scratch() {
    const uint64_t kvd = (uint64_t)(n_kv_ * hd_), qd = (uint64_t)(n_head_ * hd_);
    const uint64_t P = (uint64_t)(4 * (d_ / group_));
    kv_layer_bytes_ = (size_t)ring_kv_ * kvd * sizeof(uint16_t);
    g_ring_bytes_ = (size_t)g_ring_rows_ * (size_t)d_ * sizeof(float);
    dring_bytes_ = layers_.size() * 2 * kv_layer_bytes_ + g_ring_bytes_;

    g_inj_ = dev_.floats((uint64_t)inj_cap_ * d_);
    k_inj_ = dev_.floats((uint64_t)inj_cap_ * kvd);
    v_inj_ = dev_.floats((uint64_t)inj_cap_ * kvd);
    cs_inj_ = dev_.floats((uint64_t)cs_inj_cap_ * hd_);

    dx_ = dev_.floats((uint64_t)DF_BMAX * d_);
    dh_ = dev_.floats((uint64_t)DF_BMAX * d_);
    dh2_ = dev_.floats((uint64_t)DF_BMAX * d_);
    ddyn_ = dev_.floats((uint64_t)DF_BMAX * P);
    dq_ = dev_.floats((uint64_t)DF_BMAX * qd);
    dk_ = dev_.floats((uint64_t)DF_BMAX * kvd);
    dv_ = dev_.floats((uint64_t)DF_BMAX * kvd);
    do_ = dev_.floats((uint64_t)DF_BMAX * qd);
    da_ = dev_.floats((uint64_t)DF_BMAX * d_);
    dfg_ = dev_.floats((uint64_t)DF_BMAX * ff_);
    dfu_ = dev_.floats((uint64_t)DF_BMAX * ff_);
    cs_blk_ = dev_.floats((uint64_t)DF_BMAX * hd_);
    attn_part_ = dev_.floats((uint64_t)DF_BMAX * n_head_ * DF_ATTN_PARTS * (hd_ + 2));
    logits_ = dev_.floats((uint64_t)(DF_BMAX - 1) * vocab_);
    if (!has_lilicorr_ && rank_ > 0) gate_ = dev_.floats((uint64_t)(DF_BMAX - 1) * rank_);
    dummy_sinks_ = dev_.floats((uint64_t)n_head_);
}

DFlashSlot DFlashPass::make_slot() const {
    DFlashSlot s;
    const uint64_t kv_f32 = (kv_layer_bytes_ + 3) / 4;
    for (size_t l = 0; l < layers_.size(); l++) {
        s.ring_k.push_back(dev_.floats(kv_f32));
        s.ring_v.push_back(dev_.floats(kv_f32));
        s.saved_ring_k.push_back(dev_.floats(kv_f32));
        s.saved_ring_v.push_back(dev_.floats(kv_f32));
    }
    s.g_ring = dev_.floats((uint64_t)g_ring_rows_ * d_);
    s.saved_g_ring = dev_.floats((uint64_t)g_ring_rows_ * d_);
    s.feat_keep = dev_.floats((uint64_t)DF_BMAX * target_layers_.size() * d_);
    return s;
}

void DFlashPass::reset_slot(DFlashSlot& s) const {
    for (size_t l = 0; l < layers_.size(); l++) {
        std::memset(s.ring_k[l].b.contents, 0, kv_layer_bytes_);
        std::memset(s.ring_v[l].b.contents, 0, kv_layer_bytes_);
        std::memset(s.saved_ring_k[l].b.contents, 0, kv_layer_bytes_);
        std::memset(s.saved_ring_v[l].b.contents, 0, kv_layer_bytes_);
    }
    std::memset(s.g_ring.b.contents, 0, g_ring_bytes_);
    std::memset(s.saved_g_ring.b.contents, 0, g_ring_bytes_);
}

void DFlashPass::save_slot(id<MTLCommandBuffer> cb, const DFlashSlot& s) const {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (size_t l = 0; l < layers_.size(); l++) {
        blit_buf(blit, s.ring_k[l], s.saved_ring_k[l], kv_layer_bytes_);
        blit_buf(blit, s.ring_v[l], s.saved_ring_v[l], kv_layer_bytes_);
    }
    blit_buf(blit, s.g_ring, s.saved_g_ring, g_ring_bytes_);
    [blit endEncoding];
}

void DFlashPass::load_slot(id<MTLCommandBuffer> cb, DFlashSlot& s) const {
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (size_t l = 0; l < layers_.size(); l++) {
        blit_buf(blit, s.saved_ring_k[l], s.ring_k[l], kv_layer_bytes_);
        blit_buf(blit, s.saved_ring_v[l], s.ring_v[l], kv_layer_bytes_);
    }
    blit_buf(blit, s.saved_g_ring, s.g_ring, g_ring_bytes_);
    [blit endEncoding];
}

void DFlashPass::stash_slot(const DFlashSlot& s, uint8_t* dst) const {
    for (size_t l = 0; l < layers_.size(); l++) {
        std::memcpy(dst, s.saved_ring_k[l].b.contents, kv_layer_bytes_), dst += kv_layer_bytes_;
        std::memcpy(dst, s.saved_ring_v[l].b.contents, kv_layer_bytes_), dst += kv_layer_bytes_;
    }
    std::memcpy(dst, s.saved_g_ring.b.contents, g_ring_bytes_);
}

void DFlashPass::unstash_slot(DFlashSlot& s, const uint8_t* src) const {
    for (size_t l = 0; l < layers_.size(); l++) {
        std::memcpy(s.saved_ring_k[l].b.contents, src, kv_layer_bytes_), src += kv_layer_bytes_;
        std::memcpy(s.saved_ring_v[l].b.contents, src, kv_layer_bytes_), src += kv_layer_bytes_;
    }
    std::memcpy(s.saved_g_ring.b.contents, src, g_ring_bytes_);
}

void DFlashPass::fill_rope_cs(const Buf& cs, int64_t p0, int n) const {
    const int64_t half = hd_ / 2;
    float* out = cs.f32();
    for (int t = 0; t < n; t++) {
        const double p = (double)(p0 + t);
        float* row = out + (size_t)t * (size_t)hd_;
        for (int64_t i = 0; i < half; i++) {
            const double th = p * std::pow((double)rope_base_, -2.0 * (double)i / (double)hd_);
            row[i] = (float)std::cos(th);
            row[half + i] = (float)std::sin(th);
        }
    }
}

void DFlashPass::mv(Dispatch& d, const DfMat& m, const Buf& x, const Buf& y, int nb) {
    const Mat mat = w_.mat(m.w);
    MvConfig c = mvc_;
    c.gemm = m.gemm && mat.k % 32 == 0 && mat.rows >= 16;
    metal::mv(d, c, mat, x, y, nb);
    if (m.scale) {
        const uint32_t n = mat.rows * (uint32_t)nb;
        d.run("mul_scalar", {y, w_.vec(m.scale)}, n, n1(ceil_div(n, 256)), n1(256));
    }
}

void DFlashPass::rms(Dispatch& d, const Buf& x, const Buf& y, T w, int nb) {
    const uint32_t n = (uint32_t)d_;
    d.run("rms_rows", {x, y, w_.vec(w)}, NormParams{n, n, n, n, 1, 1, eps_, 1.0f}, n1(nb), n1(256));
}

void DFlashPass::conv(Dispatch& d, const Buf& x, const Buf& out, const DfConv& c) {
    const DFlashConvParams p{(uint32_t)d_, (uint32_t)group_, c.side, c.add_res, (uint32_t)c.nb};
    d.run("dflash_conv", {x, ddyn_, w_.vec(c.base), out}, p, MTLSizeMake(ceil_div(d_, 256), c.nb, 1), n1(256));
}

void DFlashPass::inject(id<MTLComputeCommandEncoder> enc, DFlashSlot& slot, const DFlashInjectIn& in) {
    if (in.m <= 0) return;
    if ((uint32_t)in.m > cs_inj_cap_) throw std::runtime_error("Metal DFlash: inject batch exceeds capacity");
    fill_rope_cs(cs_inj_, in.p0, in.m);
    Dispatch d{enc, dev_};
    const uint64_t fstride = (uint64_t)target_layers_.size() * (uint64_t)d_ * 4;
    const uint32_t kvd = (uint32_t)(n_kv_ * hd_);
    const int g_first = std::max(0, in.m - (int)g_ring_rows_);
    for (int t0 = 0; t0 < in.m; t0 += (int)inj_cap_) {
        const int n = std::min((int)inj_cap_, in.m - t0);
        const bool use_gemm = in.gemm && n >= 16;
        mv(d, {fc_, fc_scale_, use_gemm}, in.feat.at((uint64_t)t0 * fstride), g_inj_, n);
        rms(d, g_inj_, g_inj_, enc_norm_, n);
        for (int t = std::max(0, g_first - t0); t < n; t++) {
            const uint64_t dst_row = (uint64_t)((in.p0 + t0 + t) % g_ring_rows_);
            d.run("copy_f32", {g_inj_.at((uint64_t)t * d_ * 4), slot.g_ring.at(dst_row * d_ * 4)}, (uint32_t)d_,
                  n1(ceil_div(d_, 256)), n1(256));
        }
        const Buf cs_t = cs_inj_.at((uint64_t)t0 * hd_ * 4);
        const NormRopeParams kp{(uint32_t)hd_, (uint32_t)hd_, (uint32_t)hd_, (uint32_t)n_kv_, kvd, eps_};
        const DFlashKvParams kvp{(uint32_t)n_kv_, (uint32_t)hd_, ring_kv_, (uint32_t)n, (uint32_t)(in.p0 + t0)};
        for (size_t l = 0; l < layers_.size(); l++) {
            const Layer& L = layers_[l];
            mv(d, {L.k, L.k_scale, use_gemm}, g_inj_, k_inj_, n);
            mv(d, {L.v, L.v_scale, use_gemm}, g_inj_, v_inj_, n);
            d.run("norm_rope", {k_inj_, w_.vec(L.k_norm), cs_t}, kp, n1((uint64_t)n * n_kv_), n1(256));
            d.run("dflash_kv_store", {k_inj_, v_inj_, slot.ring_k[l], slot.ring_v[l]}, kvp,
                  MTLSizeMake(ceil_div(kvd, 256), n, 1), n1(256));
        }
    }
}

void DFlashPass::layer_attn(Dispatch& d, const Layer& L, const DFlashSlot& slot, int l, int64_t pos, int nb) {
    const uint32_t qd = (uint32_t)(n_head_ * hd_), kvd = (uint32_t)(n_kv_ * hd_);
    rms(d, dx_, dh_, L.attn_norm, nb);
    mv(d, {L.attn_conv_proj}, dh_, ddyn_, nb);
    conv(d, dh_, dh2_, {L.attn_conv_base, 0, 0, nb});
    mv(d, {L.q, L.q_scale}, dh2_, dq_, nb);
    mv(d, {L.k, L.k_scale}, dh2_, dk_, nb);
    mv(d, {L.v, L.v_scale}, dh2_, dv_, nb);
    const NormRopeParams qp{(uint32_t)hd_, (uint32_t)hd_, (uint32_t)hd_, (uint32_t)n_head_, qd, eps_};
    const NormRopeParams kp{(uint32_t)hd_, (uint32_t)hd_, (uint32_t)hd_, (uint32_t)n_kv_, kvd, eps_};
    d.run("norm_rope", {dq_, w_.vec(L.q_norm), cs_blk_}, qp, n1((uint64_t)nb * n_head_), n1(256));
    d.run("norm_rope", {dk_, w_.vec(L.k_norm), cs_blk_}, kp, n1((uint64_t)nb * n_kv_), n1(256));
    const uint32_t n_tot_max = (uint32_t)(n_swa_ > 0 ? std::min<int64_t>(pos, n_swa_) : pos) + (uint32_t)nb;
    const uint32_t ps = dflash_part_size(n_tot_max), parts = (n_tot_max + ps - 1) / ps;
    const uint32_t sink = L.attn_sinks ? 1u : 0u;
    const float scale = 1.0f / std::sqrt((float)hd_);
    const DFlashAttnParams ap{(uint32_t)n_head_, (uint32_t)n_kv_, (uint32_t)hd_, (uint32_t)pos, (uint32_t)nb,
                              (uint32_t)n_swa_,  ring_kv_,        DF_ATTN_PARTS, sink,          scale};
    const std::string pk = hd_ == 128 ? "dflash_attn_part_128" : "dflash_attn_part_gen";
    d.run(pk, {dq_, slot.ring_k[l], slot.ring_v[l], dk_, dv_, attn_part_}, ap, MTLSizeMake(parts, n_kv_, nb),
          n1(32ull * (n_head_ / n_kv_)));
    d.run("dflash_attn_join", {attn_part_, L.attn_sinks ? w_.vec(L.attn_sinks) : dummy_sinks_, do_}, ap,
          MTLSizeMake(n_head_, nb, 1), n1(256));
    mv(d, {L.o, L.o_scale}, do_, da_, nb);
    conv(d, da_, dx_, {L.attn_conv_base, 1, 1, nb});
}

void DFlashPass::layer_ffn(Dispatch& d, const Layer& L, int nb) {
    rms(d, dx_, dh_, L.ffn_norm, nb);
    mv(d, {L.ffn_conv_proj}, dh_, ddyn_, nb);
    conv(d, dh_, dh2_, {L.ffn_conv_base, 0, 0, nb});
    mv(d, {L.gate, L.gate_scale}, dh2_, dfg_, nb);
    mv(d, {L.up, L.up_scale}, dh2_, dfu_, nb);
    const uint32_t nff = (uint32_t)(nb * ff_);
    d.run("swiglu", {dfg_, dfu_}, nff, n1(ceil_div(nff, 256)), n1(256));
    mv(d, {L.down, L.down_scale}, dfg_, da_, nb);
    conv(d, da_, dx_, {L.ffn_conv_base, 1, 1, nb});
}

void DFlashPass::forward(id<MTLComputeCommandEncoder> enc, const DFlashSlot& slot, const DFlashForwardIn& in) {
    if (in.nb < 2 || in.nb > DF_BMAX) throw std::logic_error("Metal DFlash: block width outside 2..8");
    std::memcpy(dx_.f32(), in.emb, (size_t)in.nb * (size_t)d_ * sizeof(float));
    fill_rope_cs(cs_blk_, in.pos, in.nb);
    Dispatch d{enc, dev_};
    for (int l = 0; l < (int)layers_.size(); l++) {
        layer_attn(d, layers_[l], slot, l, in.pos, in.nb);
        layer_ffn(d, layers_[l], in.nb);
    }
    rms(d, dx_, dh_, out_norm_, in.nb);
    const Buf h_masks = hidden_buf();
    MvConfig hc = mvc_;
    hc.gemm = false;
    hc.vocab = UINT32_MAX;  // allow 7-token MMA on DFlash LM head (verified by target)
    metal::mv(d, hc, in.lm_head, h_masks, logits_, in.nb - 1);
    if (!has_lilicorr_ && sel_hidden_) mv(d, {sel_hidden_}, h_masks, gate_, in.nb - 1);
}

}  // namespace tona::metal::nh
