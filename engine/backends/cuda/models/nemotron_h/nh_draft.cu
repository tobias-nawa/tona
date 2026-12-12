// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// NhDrafter: weights, buffers, state (see nh_draft.h); the passes are in nh_draft_pass.cu.
#include <cstring>
#include <format>
#include <stdexcept>

#include "backends/cuda/models/nemotron_h/nh_draft.h"
#include "base/env.h"
#include "models/ref/ref_ops.h"

namespace tona::cuda {

namespace {

constexpr int kHd = 128;

const TensorInfo& need(const Gguf& g, const std::string& name) {
    const TensorInfo* t = g.find(name);
    if (!t) throw std::runtime_error("CUDA drafter: tensor missing: " + name);
    return *t;
}

float opt_scale(const Gguf& g, const std::string& name) {
    const TensorInfo* t = g.find(name);
    if (!t) return 1.0f;
    if (t->type != 0 || t->elements() != 1) throw std::runtime_error("CUDA drafter: " + name + " is not one F32");
    return ref::dequant_all(*t)[0];
}

}  // namespace

size_t NhDrafter::estimate_bytes(const Gguf& draft) {
    size_t b = 0;
    for (const TensorInfo& t : draft.tensors()) b += t.bytes;
    const size_t taps = draft.get_int_array("dflash.target_layers").size();
    const size_t d = draft.get_uint("dflash.embedding_length");
    return b + (size_t)kWindow * taps * d * sizeof(float) + (96ull << 20);  // 96 MiB: scratch, logits, rings
}

DevMat NhDrafter::upload_mat(const TensorInfo& t) {
    DevMat m;
    m.type = t.type;
    m.k = (int64_t)t.dims[0];
    m.out_rows = (int64_t)t.dims[1];
    m.row_bytes = type_row_bytes(t.type, m.k);
    m.buf.alloc(t.bytes);
    cuda_memcpy_h2d(m.buf.raw(), t.data, t.bytes, stage_, "drafter upload");
    bytes_ += t.bytes;
    return m;
}

DevBuf NhDrafter::upload_f32(const TensorInfo& t) {
    const std::vector<float> v = ref::dequant_all(t);
    DevBuf b(v.size() * sizeof(float));
    cuda_check(cudaMemcpy(b.raw(), v.data(), b.bytes(), cudaMemcpyHostToDevice), "drafter upload f32");
    bytes_ += b.bytes();
    return b;
}

void NhDrafter::load_layers(const Gguf& g) {
    layers_.resize((size_t)g.get_uint("dflash.block_count"));
    for (size_t l = 0; l < layers_.size(); l++) {
        Layer& L = layers_[l];
        auto n = [&](const char* s) { return std::format("blk.{}.{}", l, s); };
        L.q = upload_mat(need(g, n("attn_q.weight")));
        L.k = upload_mat(need(g, n("attn_k.weight")));
        L.v = upload_mat(need(g, n("attn_v.weight")));
        L.o = upload_mat(need(g, n("attn_output.weight")));
        L.attn_cp = upload_mat(need(g, n("attn_conv_proj.weight")));
        L.ffn_cp = upload_mat(need(g, n("ffn_conv_proj.weight")));
        L.gate = upload_mat(need(g, n("ffn_gate.weight")));
        L.up = upload_mat(need(g, n("ffn_up.weight")));
        L.down = upload_mat(need(g, n("ffn_down.weight")));
        L.attn_norm = upload_f32(need(g, n("attn_norm.weight")));
        L.ffn_norm = upload_f32(need(g, n("ffn_norm.weight")));
        L.q_norm = upload_f32(need(g, n("attn_q_norm.weight")));
        L.k_norm = upload_f32(need(g, n("attn_k_norm.weight")));
        L.attn_base = upload_f32(need(g, n("attn_conv_base")));
        L.ffn_base = upload_f32(need(g, n("ffn_conv_base")));
        if (g.find(n("attn_sinks.weight"))) L.sinks = upload_f32(need(g, n("attn_sinks.weight")));
        L.q_s = opt_scale(g, n("attn_q.scale")), L.k_s = opt_scale(g, n("attn_k.scale"));
        L.v_s = opt_scale(g, n("attn_v.scale")), L.o_s = opt_scale(g, n("attn_output.scale"));
        L.g_s = opt_scale(g, n("ffn_gate.scale")), L.u_s = opt_scale(g, n("ffn_up.scale"));
        L.d_s = opt_scale(g, n("ffn_down.scale"));
        const size_t kvb = (size_t)ring_ * nkv_ * kHd * sizeof(__half);
        L.Kc.alloc(kvb), L.Vc.alloc(kvb);
        bytes_ += 2 * kvb;
    }
}

void NhDrafter::alloc_buffers() {
    const size_t R = kMaxRows, d = (size_t)d_, taps = taps_.size();
    auto f = [&](DevBuf& b, size_t n) {
        b.alloc(n * sizeof(float));
        bytes_ += b.bytes();
    };
    f(feat_, R * taps * d), f(win_, (size_t)kWindow * taps * d), f(x_, R * d), f(hn_, R * d), f(h2_, R * d);
    f(qb_, R * nh_ * kHd), f(kb_, R * nkv_ * kHd), f(vb_, R * nkv_ * kHd), f(ob_, R * nh_ * kHd), f(ab_, R * d);
    f(dyn_, R * p4_), f(fg_, R * ff_), f(fu_, R * ff_), f(fa_, R * ff_), f(hid_, R * d), f(dg_, R * d), f(dgn_, R * d);
    f(log_, (size_t)(block_ - 1) * vocab_), f(anchor_, d), f(anchor_ring_, (size_t)ring_rows_ * d);
    step_.alloc(sizeof(kern::DrStep));
    xq_.alloc(R * taps * d), meta_.alloc(R * taps * d / 32 * sizeof(kern::Q8Meta));
    anchor_ring_.zero(st_);
    ring_bytes_ = (size_t)ring_rows_ * d * sizeof(float) + layers_.size() * 2 * (size_t)ring_ * nkv_ * kHd * 2;
    if (host_mode_) {
        h_logits_.alloc((size_t)(block_ - 1) * vocab_ * sizeof(float));
        h_hidden_.alloc((size_t)(block_ - 1) * d * sizeof(float));
        h_anchor_.alloc(d * sizeof(float));
    }
}

NhDrafter::NhDrafter(const Gguf& g, const NhWeights& w, const LcEmbed& emb, cudaStream_t st) : st_(st), w_(w) {
    if (g.get_string("general.architecture") != "dflash") throw std::runtime_error("CUDA drafter: not a dflash file");
    d_ = (int)g.get_uint("dflash.embedding_length");
    nh_ = (int)g.get_uint("dflash.attention.head_count");
    nkv_ = (int)g.get_uint("dflash.attention.head_count_kv");
    ff_ = (int)g.get_uint("dflash.feed_forward_length");
    group_ = (int)g.get_uint("dflash.conv_group_size");
    swa_ = g.has("dflash.attention.sliding_window") ? (int)g.get_uint("dflash.attention.sliding_window") : 0;
    block_ = g.has("dflash.block_size") ? (int)g.get_uint("dflash.block_size") : 8;
    eps_ = (float)g.get_float("dflash.attention.layer_norm_rms_epsilon");
    rope_base_ = (float)g.get_float("dflash.rope.freq_base");
    taps_ = g.get_int_array("dflash.target_layers");
    lilicorr_ = g.has("lilicorr.candidate_topk") && g.get_uint("lilicorr.candidate_topk") > 0;
    if (!lilicorr_ || block_ != kMaxRows || (int)g.get_uint("dflash.attention.key_length") != kHd ||
        g.get_uint("dflash.conv_kernel_size") != 2 || swa_ <= 0 || d_ % group_ != 0 || w.tok_embd().k != d_)
        throw std::runtime_error("CUDA drafter: only the LiLiCorr drafter of Bolt (block 8, head 128) is supported");
    vocab_ = emb.vocab;
    p4_ = 4 * (d_ / group_);
    ring_ = swa_ + 2 * kMaxRows;
    ring_rows_ = block_ + 1;
    cpu_scorer_ = env::flag("TONA_LILICORR_CPU");
    host_mode_ = cpu_scorer_ || env::flag("TONA_LILICORR_CHECK");
    fc_ = upload_mat(need(g, "fc.weight"));
    fc_scale_ = opt_scale(g, "fc.scale");
    enc_norm_ = upload_f32(need(g, "enc.output_norm.weight"));
    out_norm_ = upload_f32(need(g, "output_norm.weight"));
    load_layers(g);
    stage_prof_ = env::integer("TONA_DRAFT_PROF", 0) == 2;
    if (stage_prof_) {
        const size_t n_ev = 2 * layers_.size() + 16;
        ev_.reserve(n_ev);
        for (size_t i = 0; i < n_ev; ++i) ev_.emplace_back(0u);  // cudaEventDefault keeps timing enabled
    }
    lc_ = std::make_unique<LilicorrCuda>(g, emb);
    bytes_ += lc_->bytes();
    alloc_buffers();
    g_inj_.resize(kMaxRows + 1);
    cuda_check(cudaStreamSynchronize(st_), "drafter init");
}

bool NhDrafter::result(std::vector<int32_t>& tokens, std::vector<float>& probs) const {
    if (cpu_scorer_ || !have_lat_) return false;
    tokens = lat_.tokens, probs = lat_.probs;
    return true;
}

void NhDrafter::save_ring(uint8_t* host) {
    size_t off = 0;
    auto cp = [&](const DevBuf& b) {
        cuda_check(cudaMemcpyAsync(host + off, b.raw(), b.bytes(), cudaMemcpyDeviceToHost, st_), "drafter save");
        off += b.bytes();
    };
    cp(anchor_ring_);
    for (const Layer& L : layers_) cp(L.Kc), cp(L.Vc);
    cuda_check(cudaStreamSynchronize(st_), "drafter save sync");
}

void NhDrafter::load_ring(const uint8_t* host) {
    size_t off = 0;
    auto cp = [&](DevBuf& b) {
        cuda_check(cudaMemcpyAsync(b.raw(), host + off, b.bytes(), cudaMemcpyHostToDevice, st_), "drafter load");
        off += b.bytes();
    };
    cp(anchor_ring_);
    for (Layer& L : layers_) cp(L.Kc), cp(L.Vc);
    cuda_check(cudaStreamSynchronize(st_), "drafter load sync");
}

}  // namespace tona::cuda
