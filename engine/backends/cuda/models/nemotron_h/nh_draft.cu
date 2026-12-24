// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// NhDrafter: weights, buffers, state (see nh_draft.h); the passes are in nh_draft_pass.cu.
#include <cstdio>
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

namespace {

size_t align256(size_t v) { return (v + 255) & ~size_t{255}; }
size_t mat_bytes(const Gguf& g, const std::string& name) {
    const TensorInfo* t = g.find(name);
    return t ? align256(t->bytes) : 0;
}
size_t f32_bytes(const Gguf& g, const std::string& name) {
    const TensorInfo* t = g.find(name);
    return t ? align256(static_cast<size_t>(t->elements()) * sizeof(float)) : 0;
}

}  // namespace

uint8_t* NhDrafter::arena_take(size_t bytes) {
    const size_t aligned = align256(bytes);
    if (!arena_cur_ || aligned > arena_rem_) {
        ++arena_misses_;
        return nullptr;
    }
    uint8_t* p = arena_cur_;
    arena_cur_ += aligned;
    arena_rem_ -= aligned;
    return p;
}

// One allocation for the drafter's weights and its K/V rings, the sum of what load_layers and the constructor take
// from it: a cudaMalloc per tensor costs the driver bookkeeping (117 MiB beyond the buffers on the 16 GB card). A
// buffer that does not fit is allocated alone and the load line says so.
void NhDrafter::alloc_arena(const Gguf& g, size_t n_layer) {
    size_t need =
        mat_bytes(g, "fc.weight") + f32_bytes(g, "enc.output_norm.weight") + f32_bytes(g, "output_norm.weight");
    const size_t kvb = (size_t)ring_ * nkv_ * kHd * sizeof(__half);
    for (size_t l = 0; l < n_layer; l++) {
        const std::string p = std::format("blk.{}.", l);
        for (const char* m :
             {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_conv_proj.weight",
              "ffn_conv_proj.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"})
            need += mat_bytes(g, p + m);
        for (const char* f : {"attn_norm.weight", "ffn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                              "attn_conv_base", "ffn_conv_base", "attn_sinks.weight"})
            need += f32_bytes(g, p + f);
        need += 2 * align256(kvb);
    }
    if (need == 0) return;
    arena_.alloc(need);
    arena_cur_ = arena_.as<uint8_t>();
    arena_rem_ = need;
    bytes_ += need;
}

DevMat NhDrafter::upload_mat(const TensorInfo& t, uint64_t want_k, uint64_t want_out_rows) {
    validate_nh_drafter_mat(t, want_k, want_out_rows);
    DevMat m;
    m.type = t.type;
    m.k = (int64_t)t.dims[0];
    m.out_rows = (int64_t)t.dims[1];
    m.row_bytes = type_row_bytes(t.type, m.k);
    if (uint8_t* p = arena_take(t.bytes)) {
        m.ext_ptr = p;
        cuda_memcpy_h2d(p, t.data, t.bytes, stage_, "drafter upload");
    } else {
        m.buf.alloc(t.bytes);
        cuda_memcpy_h2d(m.buf.raw(), t.data, t.bytes, stage_, "drafter upload");
        bytes_ += t.bytes;
    }
    return m;
}

DevBuf NhDrafter::upload_f32(const TensorInfo& t, std::initializer_list<uint64_t> want_dims) {
    validate_nh_drafter_shape(t, want_dims);
    const std::vector<float> v = ref::dequant_all(t);
    DevBuf b;
    const size_t bytes = v.size() * sizeof(float);
    if (uint8_t* p = arena_take(bytes)) {
        b.bind(p, bytes);
    } else {
        b.alloc(bytes);
        bytes_ += bytes;
    }
    cuda_check(cudaMemcpy(b.raw(), v.data(), bytes, cudaMemcpyHostToDevice), "drafter upload f32");
    return b;
}

void NhDrafter::load_layers(const Gguf& g, size_t n_layer) {
    const uint64_t ud = static_cast<uint64_t>(d_);
    const uint64_t qd = static_cast<uint64_t>(nh_) * kHd;
    const uint64_t kvd = static_cast<uint64_t>(nkv_) * kHd;
    const uint64_t uff = static_cast<uint64_t>(ff_);
    const uint64_t up4 = static_cast<uint64_t>(p4_);
    layers_.resize(n_layer);
    for (size_t l = 0; l < layers_.size(); l++) {
        Layer& L = layers_[l];
        auto n = [&](const char* s) { return std::format("blk.{}.{}", l, s); };
        L.q = upload_mat(need(g, n("attn_q.weight")), ud, qd);
        L.k = upload_mat(need(g, n("attn_k.weight")), ud, kvd);
        L.v = upload_mat(need(g, n("attn_v.weight")), ud, kvd);
        L.o = upload_mat(need(g, n("attn_output.weight")), qd, ud);
        L.attn_cp = upload_mat(need(g, n("attn_conv_proj.weight")), ud, up4);
        L.ffn_cp = upload_mat(need(g, n("ffn_conv_proj.weight")), ud, up4);
        L.gate = upload_mat(need(g, n("ffn_gate.weight")), ud, uff);
        L.up = upload_mat(need(g, n("ffn_up.weight")), ud, uff);
        L.down = upload_mat(need(g, n("ffn_down.weight")), uff, ud);
        L.attn_norm = upload_f32(need(g, n("attn_norm.weight")), {ud});
        L.ffn_norm = upload_f32(need(g, n("ffn_norm.weight")), {ud});
        L.q_norm = upload_f32(need(g, n("attn_q_norm.weight")), {static_cast<uint64_t>(kHd)});
        L.k_norm = upload_f32(need(g, n("attn_k_norm.weight")), {static_cast<uint64_t>(kHd)});
        L.attn_base = upload_f32(need(g, n("attn_conv_base")), {ud, 2, 2});
        L.ffn_base = upload_f32(need(g, n("ffn_conv_base")), {ud, 2, 2});
        if (g.find(n("attn_sinks.weight"))) {
            L.sinks = upload_f32(need(g, n("attn_sinks.weight")), {static_cast<uint64_t>(nh_)});
        }
        L.q_s = opt_scale(g, n("attn_q.scale")), L.k_s = opt_scale(g, n("attn_k.scale"));
        L.v_s = opt_scale(g, n("attn_v.scale")), L.o_s = opt_scale(g, n("attn_output.scale"));
        L.g_s = opt_scale(g, n("ffn_gate.scale")), L.u_s = opt_scale(g, n("ffn_up.scale"));
        L.d_s = opt_scale(g, n("ffn_down.scale"));
        const size_t kvb = (size_t)ring_ * nkv_ * kHd * sizeof(__half);
        for (DevBuf* b : {&L.Kc, &L.Vc}) {
            if (uint8_t* p = arena_take(kvb)) {
                b->bind(p, kvb);
            } else {
                b->alloc(kvb);
                bytes_ += kvb;
            }
        }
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
    const size_t max_k = nh_drafter_max_q8_k(taps, d, static_cast<size_t>(ff_), static_cast<size_t>(nh_), kHd);
    const size_t xq_bytes = checked_mul_size(R, max_k, "CUDA nemotron_h drafter");
    const size_t meta_bytes =
        checked_mul_size(nh_drafter_q8_meta_count(R, max_k), sizeof(kern::Q8Meta), "CUDA nemotron_h drafter");
    xq_.alloc(xq_bytes), meta_.alloc(meta_bytes);
    bytes_ += xq_.bytes() + meta_.bytes();
    feat_.zero(st_);
    win_.zero(st_);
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
    taps_ = g.get_int_array("dflash.target_layers");
    nh_check_target_layers(taps_, static_cast<uint32_t>(w.layers().size()));
    const NhDrafterHparams hp = read_nh_drafter_hparams(g, taps_.size(), w.tok_embd().k);
    validate_nh_drafter_hparams(hp);
    d_ = static_cast<int>(hp.d);
    nh_ = static_cast<int>(hp.nh);
    nkv_ = static_cast<int>(hp.nkv);
    ff_ = static_cast<int>(hp.ff);
    group_ = static_cast<int>(hp.group);
    swa_ = static_cast<int>(hp.swa);
    block_ = static_cast<int>(hp.block_size);
    lilicorr_ = hp.has_lilicorr;
    eps_ = (float)g.get_float("dflash.attention.layer_norm_rms_epsilon");
    rope_base_ = (float)g.get_float("dflash.rope.freq_base");
    vocab_ = emb.vocab;
    p4_ = 4 * (d_ / group_);
    ring_ = swa_ + 2 * kMaxRows;
    ring_rows_ = block_ + 1;
    cpu_scorer_ = env::flag("TONA_LILICORR_CPU");
    host_mode_ = cpu_scorer_ || env::flag("TONA_LILICORR_CHECK");
    const uint64_t ud = static_cast<uint64_t>(d_);
    const uint64_t fc_in =
        static_cast<uint64_t>(checked_mul_size(taps_.size(), static_cast<size_t>(d_), "CUDA nemotron_h drafter"));
    alloc_arena(g, static_cast<size_t>(hp.n_layer));
    fc_ = upload_mat(need(g, "fc.weight"), fc_in, ud);
    fc_scale_ = opt_scale(g, "fc.scale");
    enc_norm_ = upload_f32(need(g, "enc.output_norm.weight"), {ud});
    out_norm_ = upload_f32(need(g, "output_norm.weight"), {ud});
    load_layers(g, static_cast<size_t>(hp.n_layer));
    stage_prof_ = env::integer("TONA_DRAFT_PROF", 0) == 2;
    if (stage_prof_) {
        const size_t n_ev = 2 * layers_.size() + 16;
        ev_.reserve(n_ev);
        for (size_t i = 0; i < n_ev; ++i) ev_.emplace_back(0u);  // cudaEventDefault keeps timing enabled
    }
    lc_ = std::make_unique<LilicorrCuda>(g, emb);
    bytes_ += lc_->bytes();
    alloc_buffers();
    if (arena_misses_ > 0 || arena_rem_ > 0)
        std::fprintf(stderr, "CUDA drafter: arena of %zu bytes, %zu left over, %d buffers allocated alone\n",
                     arena_.bytes(), arena_rem_, arena_misses_);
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
