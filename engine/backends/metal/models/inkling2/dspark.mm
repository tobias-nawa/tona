// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/inkling2/dspark.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backends/metal/kernels/params.h"
#include "backends/metal/models/inkling2/shape_check.h"
#include "base/env.h"
#include "models/binder.h"

namespace tona::metal::ink {

namespace {

MTLSize n1(uint64_t x) { return MTLSizeMake(x, 1, 1); }
uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

void finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error)
        throw std::runtime_error(std::string("Metal DSpark: pass failed: ") + cb.error.description.UTF8String);
}

}  // namespace

DSpark::DSpark(Device& dev, const Gguf& g, const DsparkCfg& cfg)
    : dev_(dev), w_(dev, g), vocab_(cfg.vocab_real), max_ctx_(cfg.max_ctx), cap_(std::max(cfg.chunk, kMaxBlock)) {
    d_ = (int64_t)g.get_uint("dflash.embedding_length");
    ff_ = (int64_t)g.get_uint("dflash.feed_forward_length");
    nh_ = (int64_t)g.get_uint("dflash.attention.head_count");
    nkv_ = (int64_t)g.get_uint("dflash.attention.head_count_kv");
    hd_ = (int64_t)g.get_uint("dflash.attention.key_length");
    swa_ = (int64_t)g.get_uint("dflash.attention.sliding_window");
    eps_ = (float)g.get_float("dflash.attention.layer_norm_rms_epsilon");
    rope_base_ = (float)g.get_float("dflash.rope.freq_base");
    softcap_ = g.has("dflash.final_logit_softcapping") ? (float)g.get_float("dflash.final_logit_softcapping") : 30.0f;
    target_layers_ = g.get_int_array("dflash.target_layers");
    dspark_check_target_layers(target_layers_, cfg.n_visits);
    const TensorInfo* w1_meta = g.find("markov_w1.weight");
    if (!w1_meta || w1_meta->dims.size() != 2) throw std::runtime_error("Metal DSpark: missing markov_w1.weight");
    check_dspark_shapes({(int64_t)g.get_uint("dflash.block_count"), (int64_t)target_layers_.size(), d_, cfg.target_d,
                         ff_, nh_, nkv_, hd_, swa_, (int64_t)w1_meta->dims[0], (int64_t)w1_meta->dims[1], w1_meta->type,
                         cfg.vocab_real});
    mvc_.mma = env::integer("TONA_METAL_MMA", 1) != 0 && !env::flag("TONA_DETERMINISTIC");
    mvc_.mma_tokens = env::flag("TONA_METAL_MMA_WIDE") ? 16 : 8;
    mvc_.mv5 = env::integer("TONA_METAL_MV5", 1) != 0;
    mvc_.vocab = (uint32_t)cfg.vocab_pad;
    load_weights(g);
    alloc_scratch(std::max((size_t)markov_w1_.rows, (size_t)cfg.vocab_pad));
}

void DSpark::load_weights(const Gguf& g) {
    Binder b(g, "DSpark");
    const uint64_t D = (uint64_t)d_, QD = (uint64_t)(nh_ * hd_), KVD = (uint64_t)(nkv_ * hd_), FF = (uint64_t)ff_;
    tok_norm_ = w_.vec(b.need("token_embd_norm.weight", {D}));
    out_norm_ = w_.vec(b.need("output_norm.weight", {D}));
    mask_embd_ = w_.vec(b.need("mask_embd.weight", {D, (uint64_t)(kMaxBlock - 1)}));
    markov_ctx_mix_ = w_.vec(b.need("markov_ctx_mix.weight", {kTargets}));
    markov_ctx_norm_ = w_.vec(b.need("markov_ctx_norm.weight", {D}));
    const TensorInfo* w1_meta = g.find("markov_w1.weight");
    if (!w1_meta || w1_meta->dims.size() != 2) throw std::runtime_error("Metal DSpark: missing markov_w1.weight");
    if (w1_meta->type != kGgmlTypeF32 && w1_meta->type != kGgmlTypeBf16)
        throw std::runtime_error("Metal DSpark: markov_w1.weight must be F32 (type 0) or BF16 (type 30)");
    rank_ = (int64_t)w1_meta->dims[0];
    w1_bf16_ = w1_meta->type == kGgmlTypeBf16 ? 1u : 0u;
    const TensorInfo* w1 = b.need("markov_w1.weight", {(uint64_t)rank_, w1_meta->dims[1]});
    markov_w1_ = w_.mat(w1);
    markov_w2_ = w_.mat(b.need("markov_w2.weight", {(uint64_t)rank_, w1->dims[1]}));
    w2_bias_ = w_.vec(b.need("markov_w2.bias", {w1->dims[1]}));
    joint_proj_ = w_.mat(b.need("joint_proj.weight", {(uint64_t)(2 * d_ + 2 * rank_), (uint64_t)(3 * rank_)}));
    joint_bias_ = w_.vec(b.need("joint_proj.bias", {(uint64_t)(3 * rank_)}));
    for (int l = 0; l < kLayers; l++) {
        Layer& L = layers_[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        L.attn_norm = w_.vec(b.need(p + "attn_norm.weight", {D}));
        L.q_norm = w_.vec(b.need(p + "attn_q_norm.weight", {(uint64_t)hd_}));
        L.k_norm = w_.vec(b.need(p + "attn_k_norm.weight", {(uint64_t)hd_}));
        L.k_ctx_norm = w_.vec(b.need(p + "attn_k_ctx_norm.weight", {(uint64_t)hd_}));
        L.ffn_norm = w_.vec(b.need(p + "ffn_norm.weight", {D}));
        L.ctx_mix = w_.vec(b.need(p + "ctx_mix.weight", {kTargets}));
        L.ctx_norm = w_.vec(b.need(p + "ctx_norm.weight", {D}));
        L.q = w_.mat(b.need(p + "attn_q.weight", {D, QD}));
        L.k = w_.mat(b.need(p + "attn_k.weight", {D, KVD}));
        L.v = w_.mat(b.need(p + "attn_v.weight", {D, KVD}));
        L.o = w_.mat(b.need(p + "attn_output.weight", {QD, D}));
        L.k_ctx = w_.mat(b.need(p + "attn_k_ctx.weight", {D, KVD}));
        L.v_ctx = w_.mat(b.need(p + "attn_v_ctx.weight", {D, KVD}));
        L.gate = w_.mat(b.need(p + "ffn_gate.weight", {D, FF}));
        L.up = w_.mat(b.need(p + "ffn_up.weight", {D, FF}));
        L.down = w_.mat(b.need(p + "ffn_down.weight", {FF, D}));
        L.is_swa = (l != 1);
        L.ring = L.is_swa ? (uint32_t)(swa_ + kMaxBlock) : 0u;
        if (!L.is_swa) kv_cap_ = kv_first_step(max_ctx_);
        const uint64_t cells = L.is_swa ? (uint64_t)L.ring : (uint64_t)kv_cap_;
        const uint64_t kv_floats = ceil_div(cells * KVD, 2);  // halfs -> floats
        L.K_cache = dev_.floats(kv_floats);
        L.V_cache = dev_.floats(kv_floats);
    }
    b.expect_all_used();
}

void DSpark::alloc_scratch(size_t v_alloc) {
    const uint64_t C = (uint64_t)cap_, D = (uint64_t)d_, QD = (uint64_t)(nh_ * hd_);
    const uint64_t KVD = (uint64_t)(nkv_ * hd_), FF = (uint64_t)ff_;
    ctx_tmp_ = dev_.floats(C * D), kv_tmp_ = dev_.floats(C * KVD), f_rnn_ = dev_.floats(D), anchor_ = dev_.floats(D);
    x_ = dev_.floats(kMaxBlock * D), xn_ = dev_.floats(kMaxBlock * D), h_out_ = dev_.floats(kMaxBlock * D);
    q_ = dev_.floats(kMaxBlock * QD), k_ = dev_.floats(kMaxBlock * KVD), v_ = dev_.floats(kMaxBlock * KVD);
    o_ = dev_.floats(kMaxBlock * QD), g_ = dev_.floats(kMaxBlock * FF), u_ = dev_.floats(kMaxBlock * FF);
    base_lg_ = dev_.floats(kMaxBlock * v_alloc), m_lg_ = dev_.floats(v_alloc);
    state_ = dev_.floats((uint64_t)rank_), joint_in_ = dev_.floats((uint64_t)(2 * rank_ + 2 * d_));
    joint_out_ = dev_.floats((uint64_t)(3 * rank_)), markov_ = dev_.floats((uint64_t)rank_);
    blk_max_ = dev_.floats(DSPARK_PICK_BLOCKS), blk_sum_ = dev_.floats(DSPARK_PICK_BLOCKS);
    blk_idx_ = dev_.floats(DSPARK_PICK_BLOCKS), prev_tok_ = dev_.floats(1);
    out_tok_ = dev_.floats(kMaxBlock), out_prob_ = dev_.floats(kMaxBlock);
    cs_ = dev_.floats(C * (uint64_t)hd_);
    attn_part_ = dev_.floats((uint64_t)kMaxBlock * (uint64_t)nh_ * DSPARK_ATTN_PARTS * 130u);
}

void DSpark::reset_state() {
    if (f_rnn_.b) std::memset(f_rnn_.b.contents, 0, f_rnn_.b.length);
    for (Layer& L : layers_) {
        if (L.K_cache.b) std::memset(L.K_cache.b.contents, 0, L.K_cache.b.length);
        if (L.V_cache.b) std::memset(L.V_cache.b.contents, 0, L.V_cache.b.length);
    }
}

size_t DSpark::state_bytes() const {
    const size_t kvd = (size_t)(nkv_ * hd_) * sizeof(uint16_t);
    size_t bytes = (size_t)d_ * sizeof(float);
    for (int l = 0; l < kLayers; l++) {
        if (layers_[l].is_swa) bytes += 2 * (size_t)layers_[l].ring * kvd;
    }
    return bytes;
}

size_t DSpark::kv_row_bytes() const {
    const size_t kvd = (size_t)(nkv_ * hd_) * sizeof(uint16_t);
    size_t bytes = 0;
    for (int l = 0; l < kLayers; l++) {
        if (!layers_[l].is_swa) bytes += 2 * kvd;
    }
    return bytes;
}

void DSpark::export_state(uint8_t* host) const {
    const size_t fb = (size_t)d_ * sizeof(float);
    const size_t kvd = (size_t)(nkv_ * hd_) * sizeof(uint16_t);
    std::memcpy(host, f_rnn_.b.contents, fb);
    host += fb;
    for (int l = 0; l < kLayers; l++) {
        if (!layers_[l].is_swa) continue;
        const size_t rb = (size_t)layers_[l].ring * kvd;
        std::memcpy(host, layers_[l].K_cache.b.contents, rb);
        host += rb;
        std::memcpy(host, layers_[l].V_cache.b.contents, rb);
        host += rb;
    }
}

void DSpark::import_state(const uint8_t* host) {
    const size_t fb = (size_t)d_ * sizeof(float);
    const size_t kvd = (size_t)(nkv_ * hd_) * sizeof(uint16_t);
    std::memcpy(f_rnn_.b.contents, host, fb);
    host += fb;
    for (int l = 0; l < kLayers; l++) {
        if (!layers_[l].is_swa) continue;
        const size_t rb = (size_t)layers_[l].ring * kvd;
        std::memcpy(layers_[l].K_cache.b.contents, host, rb);
        host += rb;
        std::memcpy(layers_[l].V_cache.b.contents, host, rb);
        host += rb;
    }
}

void DSpark::export_kv(uint8_t* host, int64_t n_pos) const {
    if (n_pos <= 0) return;
    const size_t nb = (size_t)n_pos * (size_t)(nkv_ * hd_) * sizeof(uint16_t);
    for (int l = 0; l < kLayers; l++) {
        if (layers_[l].is_swa) continue;
        std::memcpy(host, layers_[l].K_cache.b.contents, nb);
        host += nb;
        std::memcpy(host, layers_[l].V_cache.b.contents, nb);
        host += nb;
    }
}

void DSpark::kv_planes(std::vector<std::pair<const uint8_t*, size_t>>& out) const {
    const size_t row = (size_t)(nkv_ * hd_) * sizeof(uint16_t);
    for (int l = 0; l < kLayers; l++) {
        if (layers_[l].is_swa) continue;
        out.emplace_back(static_cast<const uint8_t*>(layers_[l].K_cache.b.contents), row);
        out.emplace_back(static_cast<const uint8_t*>(layers_[l].V_cache.b.contents), row);
    }
}

void DSpark::import_kv(const uint8_t* host, int64_t n_pos) {
    if (n_pos <= 0) return;
    const size_t nb = (size_t)n_pos * (size_t)(nkv_ * hd_) * sizeof(uint16_t);
    for (int l = 0; l < kLayers; l++) {
        if (layers_[l].is_swa) continue;
        std::memcpy(layers_[l].K_cache.b.contents, host, nb);
        host += nb;
        std::memcpy(layers_[l].V_cache.b.contents, host, nb);
        host += nb;
    }
}

void DSpark::write_rope(int64_t pos0, int n) {
    const int64_t half = hd_ / 2;
    for (int t = 0; t < n; t++) {
        float* dst = cs_.f32() + (size_t)t * (size_t)hd_;
        for (int64_t i = 0; i < half; i++) {
            const double th = (double)(pos0 + t) * std::pow((double)rope_base_, -2.0 * (double)i / (double)hd_);
            dst[i] = (float)std::cos(th);
            dst[half + i] = (float)std::sin(th);
        }
    }
}

void DSpark::inject(const Buf& feats, int n, int feat_stride, int64_t pos0) {
    if (n <= 0) return;
    write_rope(pos0, n);
    const uint32_t kvd = (uint32_t)(nkv_ * hd_);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ComputeEncoderGuard enc_guard{enc};
        Dispatch d{enc, dev_};
        const DsparkMixParams mp{(uint32_t)n, (uint32_t)feat_stride, (uint32_t)d_, eps_};
        d.run("dspark_ctx_mix", {feats, markov_ctx_mix_, markov_ctx_norm_, ctx_tmp_}, mp, n1(n), n1(256));
        d.run("inkling_copy", {ctx_tmp_.at((uint64_t)(n - 1) * (uint64_t)d_ * 4), f_rnn_}, u32((uint32_t)d_),
              n1(ceil_div((uint64_t)d_, 256)), n1(256));
        for (int l = 0; l < kLayers; l++) {
            Layer& L = layers_[l];
            const DsparkInjectWindow w = dspark_inject_window(n, pos0, static_cast<int64_t>(L.ring));
            MvConfig cfg = mvc_;
            cfg.gemm = w.count > kMaxBlock;
            const Buf feats_w = feats.at((uint64_t)w.off * (uint64_t)d_ * sizeof(float));
            const Buf cs_w = cs_.at((uint64_t)w.off * (uint64_t)hd_ * sizeof(float));
            const DsparkMixParams lmp{(uint32_t)w.count, (uint32_t)feat_stride, (uint32_t)d_, eps_};
            d.run("dspark_ctx_mix", {feats_w, L.ctx_mix, L.ctx_norm, ctx_tmp_}, lmp, n1(w.count), n1(256));
            metal::mv(d, cfg, L.k_ctx, ctx_tmp_, kv_tmp_, w.count);
            const DsparkRopeParams rp{
                (uint32_t)w.count, (uint32_t)nkv_, (uint32_t)hd_, (uint32_t)w.pos, L.ring, 1u, eps_};
            d.run("dspark_head_norm_rope", {kv_tmp_, L.k_ctx_norm, cs_w, L.K_cache}, rp, MTLSizeMake(nkv_, w.count, 1),
                  n1(256));
            metal::mv(d, cfg, L.v_ctx, ctx_tmp_, kv_tmp_, w.count);
            const DsparkKvParams kp{(uint32_t)w.count, kvd, (uint32_t)w.pos, L.ring};
            d.run("dspark_kv_write_f16", {kv_tmp_, L.V_cache}, kp, n1(ceil_div((uint64_t)w.count * kvd, 256)), n1(256));
        }
        enc_guard.end();
        finish(cb);
    }
}

void DSpark::run_layer(Dispatch& d, int l, int nb, int64_t pos) {
    Layer& L = layers_[l];
    const uint32_t unb = (uint32_t)nb, ud = (uint32_t)d_, uff = (uint32_t)ff_;
    const NormParams np{ud, ud, ud, ud, 1, 1, eps_, 1.0f};
    d.run("rms_rows", {x_, xn_, L.attn_norm}, np, n1(nb), n1(256));
    metal::mv(d, mvc_, L.q, xn_, q_, nb);
    metal::mv(d, mvc_, L.k, xn_, k_, nb);
    metal::mv(d, mvc_, L.v, xn_, v_, nb);
    d.run("dspark_head_norm_rope", {q_, L.q_norm, cs_, L.K_cache},
          DsparkRopeParams{unb, (uint32_t)nh_, (uint32_t)hd_, (uint32_t)pos, 0u, 0u, eps_}, MTLSizeMake(nh_, nb, 1),
          n1(256));
    d.run("dspark_head_norm_rope", {k_, L.k_norm, cs_, L.K_cache},
          DsparkRopeParams{unb, (uint32_t)nkv_, (uint32_t)hd_, (uint32_t)pos, 0u, 0u, eps_}, MTLSizeMake(nkv_, nb, 1),
          n1(256));
    const uint32_t win = L.is_swa ? (uint32_t)swa_ : 0u;
    const DsparkAttnParams ap{(uint32_t)nh_, (uint32_t)nkv_,    (uint32_t)hd_,
                              unb,           (uint32_t)pos,     win,
                              L.ring,        DSPARK_ATTN_PARTS, 1.0f / std::sqrt((float)hd_)};
    if (hd_ == 128) {
        const uint32_t first = (win > 0u && (uint32_t)pos + 1u > win) ? ((uint32_t)pos + 1u - win) : 0u;
        const uint32_t total = ((uint32_t)pos > first ? ((uint32_t)pos - first) : 0u) + unb;
        const uint32_t ps = dspark_attn_part_size(total);
        const uint32_t parts = (total + ps - 1u) / ps;
        d.run("dspark_attend_part", {q_, k_, v_, L.K_cache, L.V_cache, attn_part_}, ap,
              MTLSizeMake(parts, (uint64_t)nkv_, unb), n1(32ull * (uint64_t)(nh_ / nkv_)));
        d.run("dspark_attend_join", {attn_part_, o_}, ap, MTLSizeMake((uint64_t)nh_, unb, 1), n1(128));
    } else {
        d.run("dspark_attend", {q_, k_, v_, L.K_cache, L.V_cache, o_}, ap, MTLSizeMake(nb, nkv_, 1),
              n1(32ull * (uint64_t)(nh_ / nkv_)));
    }
    metal::mv(d, mvc_, L.o, o_, xn_, nb);
    d.run("inkling_add", {x_, xn_, x_}, u32(unb * ud), n1(ceil_div((uint64_t)unb * ud, 256)), n1(256));
    d.run("rms_rows", {x_, xn_, L.ffn_norm}, np, n1(nb), n1(256));
    metal::mv(d, mvc_, L.gate, xn_, g_, nb);
    metal::mv(d, mvc_, L.up, xn_, u_, nb);
    d.run("swiglu", {g_, u_}, u32(unb * uff), n1(ceil_div((uint64_t)unb * uff, 256)), n1(256));
    metal::mv(d, mvc_, L.down, g_, xn_, nb);
    d.run("inkling_add", {x_, xn_, x_}, u32(unb * ud), n1(ceil_div((uint64_t)unb * ud, 256)), n1(256));
}

void DSpark::draft(const DsparkDraftReq& req, std::vector<int32_t>& out_tokens, std::vector<float>& out_probs) {
    const int n_draft = req.nb - 1;
    if (n_draft <= 0) {
        out_tokens.clear(), out_probs.clear();
        return;
    }
    out_tokens.resize(n_draft), out_probs.resize(n_draft);
    std::memcpy(anchor_.f32(), req.anchor_emb, (size_t)d_ * sizeof(float));
    std::memset(state_.f32(), 0, (size_t)rank_ * sizeof(float));
    prev_tok_.i32()[0] = req.last_tok;
    write_rope(req.pos, req.nb);
    const uint32_t ud = (uint32_t)d_, ur = (uint32_t)rank_;
    const uint64_t v_pad = req.lm_head.rows;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [dev_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        ComputeEncoderGuard enc_guard{enc};
        Dispatch d{enc, dev_};
        d.run("dspark_build_inputs", {anchor_, tok_norm_, mask_embd_, x_},
              DsparkInputParams{(uint32_t)req.nb, ud, eps_}, n1(req.nb), n1(256));
        for (int l = 0; l < kLayers; l++) run_layer(d, l, req.nb, req.pos);
        d.run("rms_rows", {x_.at((uint64_t)ud * 4), h_out_, out_norm_}, NormParams{ud, ud, ud, ud, 1, 1, eps_, 1.0f},
              n1(n_draft), n1(256));
        metal::mv(d, mvc_, req.lm_head, h_out_, base_lg_, n_draft);
        const DsparkMarkovInParams mip{ur, ud, w1_bf16_};
        const DsparkPickParams pp{(uint32_t)vocab_, 1u, ur, softcap_};
        const bool fused_w2 = markov_w2_.kernel_type == "BF16" && (rank_ % 8) == 0;
        for (int i = 0; i < n_draft; i++) {
            const Buf prev = i == 0 ? prev_tok_ : out_tok_.at((uint64_t)(i - 1) * 4);
            d.run("dspark_markov_in", {state_, h_out_.at((uint64_t)i * ud * 4), f_rnn_, markov_w1_.w, prev, joint_in_},
                  mip, n1(ceil_div(2ull * ur + 2ull * ud, 256)), n1(256));
            metal::mv(d, mvc_, joint_proj_, joint_in_, joint_out_, 1);
            d.run("dspark_gru_update", {joint_out_, joint_bias_, state_, markov_}, u32(ur), n1(ceil_div(ur, 256)),
                  n1(256));
            if (fused_w2) {
                d.run("dspark_markov_pick_s1",
                      {markov_w2_.w, markov_, base_lg_.at((uint64_t)i * v_pad * 4), w2_bias_, blk_max_, blk_sum_,
                       blk_idx_},
                      pp, n1(DSPARK_PICK_BLOCKS), n1(256));
            } else {
                metal::mv(d, mvc_, markov_w2_, markov_, m_lg_, 1);
                d.run("dspark_pick_stage1",
                      {base_lg_.at((uint64_t)i * v_pad * 4), m_lg_, w2_bias_, blk_max_, blk_sum_, blk_idx_}, pp,
                      n1(DSPARK_PICK_BLOCKS), n1(256));
            }
            // the kernel takes no constant; the 4 bytes at the next index are never read
            d.run("dspark_pick_stage2",
                  {blk_max_, blk_sum_, blk_idx_, out_tok_.at((uint64_t)i * 4), out_prob_.at((uint64_t)i * 4)}, u32(0u),
                  n1(1), n1(256));
        }
        enc_guard.end();
        finish(cb);
    }
    std::memcpy(out_tokens.data(), out_tok_.i32(), (size_t)n_draft * sizeof(int32_t));
    std::memcpy(out_probs.data(), out_prob_.f32(), (size_t)n_draft * sizeof(float));
}

}  // namespace tona::metal::ink
