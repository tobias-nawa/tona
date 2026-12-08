// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Contiguous VRAM arena weight upload and host expert tier for Kolibri 1.1 on CUDA.
#include <cstring>
#include <stdexcept>
#include <vector>

#include "backends/cuda/models/kolibri1/weights.h"
#include "gguf/quant.h"

namespace tona::cuda::kolibri {

namespace {

void require_data(const TensorInfo& t) {
    if (!t.data) throw std::runtime_error("CUDA kolibri1: tensor " + t.name + " has null data");
}

size_t f32_bytes(const TensorInfo& t) { return static_cast<size_t>(t.elements()) * sizeof(float); }

size_t exp_slice_bytes(const TensorInfo& t, int slots) {
    if (slots <= 0) return 0;
    const int64_t n_exp = t.dims[2];
    const size_t eb = static_cast<size_t>(t.bytes / n_exp);
    return align256(static_cast<size_t>(slots) * eb);
}

}  // namespace

size_t KolibriWeights::measure_arena(const Kolibri1Model& m) const {
    const Kolibri1Hparams& h = m.hp();
    size_t n = 0;
    if (!plan_.base.host_embd) n += align256(m.tok_embd()->bytes);
    n += align256(f32_bytes(*m.output_norm()));
    n += align256(m.output()->bytes);
    const int slots = plan_.base.slots_per_layer;
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        const Kolibri1Layer& s = m.layers()[l];
        n += align256(f32_bytes(*s.attn_norm)) + align256(f32_bytes(*s.post_attn_norm));
        n += align256(f32_bytes(*s.ffn_norm)) + align256(f32_bytes(*s.post_ffn_norm));
        n += align256(s.attn.q->bytes) + align256(s.attn.o->bytes) + align256(f32_bytes(*s.attn.q_norm));
        if (h.owns_kv(l)) {
            n += align256(s.attn.k->bytes) + align256(s.attn.v->bytes) + align256(f32_bytes(*s.attn.k_norm));
        }
        if (h.is_moe(l)) {
            n += align256(s.moe.router->bytes) + align256(f32_bytes(*s.moe.router_bias));
            n +=
                align256(s.moe.shexp_gate->bytes) + align256(s.moe.shexp_up->bytes) + align256(s.moe.shexp_down->bytes);
            n += exp_slice_bytes(*s.moe.gate_exps, slots);
            n += exp_slice_bytes(*s.moe.up_exps, slots);
            n += exp_slice_bytes(*s.moe.down_exps, slots);
        } else {
            n += align256(s.dense_gate->bytes) + align256(s.dense_up->bytes) + align256(s.dense_down->bytes);
        }
    }
    return n;
}

void KolibriWeights::upload_mat(const TensorInfo& t, size_t& off, DevMat& out) {
    require_data(t);
    out.type = t.type;
    out.k = t.dims[0];
    out.out_rows = t.dims[1];
    out.row_bytes = t.bytes / t.dims[1];
    out.exp_bytes = 0;
    uint8_t* dst = arena_.as<uint8_t>() + off;
    out.buf.bind(dst, t.bytes);
    cuda_memcpy_h2d(dst, t.data, t.bytes, stage_buf_, "kolibri mat h2d");
    off += align256(t.bytes);
}

void KolibriWeights::upload_f32(const TensorInfo& t, size_t& off, DevBuf& out) {
    require_data(t);
    const size_t n = static_cast<size_t>(t.elements());
    std::vector<float> tmp(n);
    if (t.type == 0) {
        std::memcpy(tmp.data(), t.data, n * sizeof(float));
    } else {
        dequantize_row(t.type, t.data, tmp.data(), static_cast<int64_t>(n));
    }
    uint8_t* dst = arena_.as<uint8_t>() + off;
    out.bind(dst, n * sizeof(float));
    cuda_check(cudaMemcpy(dst, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice), "kolibri f32 h2d");
    off += align256(n * sizeof(float));
}

void KolibriWeights::upload_exps(const TensorInfo& t, int slots, size_t& off, DevMat& out) {
    require_data(t);
    out.type = t.type;
    out.k = t.dims[0];
    out.out_rows = t.dims[1];
    const int64_t n_exp = t.dims[2];
    out.exp_bytes = t.bytes / n_exp;
    out.row_bytes = out.exp_bytes / t.dims[1];
    const size_t alloc_b = static_cast<size_t>(slots) * static_cast<size_t>(out.exp_bytes);
    if (alloc_b == 0) return;
    uint8_t* dst = arena_.as<uint8_t>() + off;
    out.buf.bind(dst, alloc_b);
    cuda_memcpy_h2d(dst, t.data, alloc_b, stage_buf_, "kolibri exps h2d");
    off += align256(alloc_b);
}

void KolibriWeights::upload_layer(const Kolibri1Model& m, uint32_t l, size_t& off) {
    const Kolibri1Hparams& h = m.hp();
    const Kolibri1Layer& s = m.layers()[l];
    KolibriDevLayer& d = layers_[l];
    d.is_window = (h.is_window[l] != 0);
    d.is_moe = h.is_moe(l);
    d.moe_ord = m.moe_ordinal(l);
    d.attn.owns_kv = h.owns_kv(l);

    upload_f32(*s.attn_norm, off, d.attn_norm);
    upload_f32(*s.post_attn_norm, off, d.post_attn_norm);
    upload_f32(*s.ffn_norm, off, d.ffn_norm);
    upload_f32(*s.post_ffn_norm, off, d.post_ffn_norm);
    upload_mat(*s.attn.q, off, d.attn.q);
    upload_mat(*s.attn.o, off, d.attn.o);
    upload_f32(*s.attn.q_norm, off, d.attn.q_norm);
    if (d.attn.owns_kv) {
        upload_mat(*s.attn.k, off, d.attn.k);
        upload_mat(*s.attn.v, off, d.attn.v);
        upload_f32(*s.attn.k_norm, off, d.attn.k_norm);
    }
    if (d.is_moe) {
        const int slots = plan_.base.slots_per_layer;
        d.moe.slots = slots;
        upload_mat(*s.moe.router, off, d.moe.router);
        upload_f32(*s.moe.router_bias, off, d.moe.router_bias);
        upload_mat(*s.moe.shexp_gate, off, d.moe.shexp_gate);
        upload_mat(*s.moe.shexp_up, off, d.moe.shexp_up);
        upload_mat(*s.moe.shexp_down, off, d.moe.shexp_down);
        upload_exps(*s.moe.gate_exps, slots, off, d.moe.gate_exps);
        upload_exps(*s.moe.up_exps, slots, off, d.moe.up_exps);
        upload_exps(*s.moe.down_exps, slots, off, d.moe.down_exps);
    } else {
        upload_mat(*s.dense_gate, off, d.dense_gate);
        upload_mat(*s.dense_up, off, d.dense_up);
        upload_mat(*s.dense_down, off, d.dense_down);
    }
}

void KolibriWeights::setup_host_experts(const Kolibri1Model& m) {
    const Kolibri1Hparams& h = m.hp();
    if (plan_.base.resident) return;
    size_t total = 0;
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        if (!h.is_moe(l)) continue;
        const MoeWeights& w = m.layers()[l].moe;
        total += align256(w.gate_exps->bytes) + align256(w.up_exps->bytes) + align256(w.down_exps->bytes);
    }
    bool pinned = false;
    if (plan_.base.pin_experts && total > 0) {
        try {
            host_exps_buf_.alloc(total);
            pinned = true;
            pinned_bytes_ += total;
        } catch (const std::runtime_error&) {
            host_exps_buf_.reset();
        }
    }
    size_t off = 0;
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        if (!h.is_moe(l)) continue;
        const MoeWeights& s = m.layers()[l].moe;
        KolibriHostMoeExps& dst = layers_[l].moe.host_exps;
        dst.t_gate = s.gate_exps->type;
        dst.t_up = s.up_exps->type;
        dst.t_down = s.down_exps->type;
        dst.gate_eb = s.gate_exps->bytes / s.gate_exps->dims[2];
        dst.up_eb = s.up_exps->bytes / s.up_exps->dims[2];
        dst.down_eb = s.down_exps->bytes / s.down_exps->dims[2];
        if (pinned) {
            uint8_t* base = host_exps_buf_.as<uint8_t>();
            std::memcpy(base + off, s.gate_exps->data, s.gate_exps->bytes);
            dst.gate = base + off;
            off += align256(s.gate_exps->bytes);
            m.gguf().drop(*s.gate_exps);
            std::memcpy(base + off, s.up_exps->data, s.up_exps->bytes);
            dst.up = base + off;
            off += align256(s.up_exps->bytes);
            m.gguf().drop(*s.up_exps);
            std::memcpy(base + off, s.down_exps->data, s.down_exps->bytes);
            dst.down = base + off;
            off += align256(s.down_exps->bytes);
            m.gguf().drop(*s.down_exps);
        } else {
            dst.gate = static_cast<const uint8_t*>(s.gate_exps->data);
            dst.up = static_cast<const uint8_t*>(s.up_exps->data);
            dst.down = static_cast<const uint8_t*>(s.down_exps->data);
        }
    }
}

KolibriWeights::KolibriWeights(const Kolibri1Model& m, const KolibriOffloadPlan& plan)
    : plan_(plan), layers_(m.hp().n_layer) {
    const size_t arena_b = measure_arena(m);
    arena_.alloc(arena_b);
    vram_bytes_ = arena_b;
    size_t off = 0;
    const TensorInfo& emb = *m.tok_embd();
    require_data(emb);
    if (plan_.base.host_embd) {
        tok_embd_host_.alloc_mapped(emb.bytes);
        std::memcpy(tok_embd_host_.as<uint8_t>(), emb.data, emb.bytes);
        tok_embd_.ext_ptr = tok_embd_host_.dev_as<uint8_t>();
        tok_embd_.type = emb.type;
        tok_embd_.k = emb.dims[0];
        tok_embd_.out_rows = emb.dims[1];
        tok_embd_.row_bytes = emb.bytes / emb.dims[1];
        pinned_bytes_ += emb.bytes;
    } else {
        upload_mat(emb, off, tok_embd_);
    }
    upload_f32(*m.output_norm(), off, output_norm_);
    upload_mat(*m.output(), off, output_);
    for (uint32_t l = 0; l < m.hp().n_layer; ++l) upload_layer(m, l, off);
    stage_buf_.reset();
    setup_host_experts(m);
    for (const TensorInfo& t : m.gguf().tensors()) {
        if (plan_.base.resident || host_exps_buf_.as<uint8_t>() || t.name.find("_exps") == std::string::npos) {
            m.gguf().drop(t);
        }
    }
}

}  // namespace tona::cuda::kolibri
