// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Contiguous VRAM arena weight upload and host expert tier for Kolibri 1.1 on CUDA.
#include "backends/cuda/models/kolibri1/weights.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "core/memory/budget.h"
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
            if (!in_block(l)) {
                n += exp_slice_bytes(*s.moe.gate_exps, slots);
                n += exp_slice_bytes(*s.moe.up_exps, slots);
                n += exp_slice_bytes(*s.moe.down_exps, slots);
            }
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

void KolibriWeights::upload_exps(const TensorInfo& t, int slots, uint8_t* base, size_t& off, DevMat& out) {
    require_data(t);
    out.type = t.type;
    out.k = t.dims[0];
    out.out_rows = t.dims[1];
    const int64_t n_exp = t.dims[2];
    out.exp_bytes = t.bytes / n_exp;
    out.row_bytes = out.exp_bytes / t.dims[1];
    const size_t alloc_b = static_cast<size_t>(slots) * static_cast<size_t>(out.exp_bytes);
    if (alloc_b == 0) return;
    uint8_t* dst = base + off;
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
        uint8_t* base = arena_.as<uint8_t>();
        size_t exp_off = off;
        if (in_block(l)) {  // the slots of this layer lie in the lendable block, in the order gate, up, down
            base = borrow_arena_.as<uint8_t>();
            exp_off = block_.offset_of(static_cast<int>(l));
        }
        upload_exps(*s.moe.gate_exps, slots, base, exp_off, d.moe.gate_exps);
        upload_exps(*s.moe.up_exps, slots, base, exp_off, d.moe.up_exps);
        upload_exps(*s.moe.down_exps, slots, base, exp_off, d.moe.down_exps);
        if (!in_block(l)) off = exp_off;
    } else {
        upload_mat(*s.dense_gate, off, d.dense_gate);
        upload_mat(*s.dense_up, off, d.dense_up);
        upload_mat(*s.dense_down, off, d.dense_down);
    }
}

// The host tier of one MoE layer: gate, up and down experts in one pinned buffer, or read from the model file
void KolibriWeights::point_host_exps(const Kolibri1Model& m, uint32_t l, bool pinned) {
    const MoeWeights& s = m.layers()[l].moe;
    KolibriHostMoeExps& dst = layers_[l].moe.host_exps;
    PinnedBuf& buf = host_blk_[static_cast<size_t>(layers_[l].moe_ord)];
    if (!pinned) {
        dst.gate = static_cast<const uint8_t*>(s.gate_exps->data);
        dst.up = static_cast<const uint8_t*>(s.up_exps->data);
        dst.down = static_cast<const uint8_t*>(s.down_exps->data);
        buf.reset();  // after the pointers: no task names it
        return;
    }
    buf.alloc(align256(s.gate_exps->bytes) + align256(s.up_exps->bytes) + align256(s.down_exps->bytes));
    uint8_t* base = buf.as<uint8_t>();
    std::memcpy(base, s.gate_exps->data, s.gate_exps->bytes);
    dst.gate = base;
    base += align256(s.gate_exps->bytes);
    std::memcpy(base, s.up_exps->data, s.up_exps->bytes);
    dst.up = base;
    base += align256(s.up_exps->bytes);
    std::memcpy(base, s.down_exps->data, s.down_exps->bytes);
    dst.down = base;
}

void KolibriWeights::setup_host_experts(const Kolibri1Model& m) {
    const Kolibri1Hparams& h = m.hp();
    if (plan_.base.resident) return;
    std::vector<uint32_t> blocks;  // the MoE layers, in order
    std::vector<backend::PinPiece> pieces;
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        if (!h.is_moe(l)) continue;
        const MoeWeights& w = m.layers()[l].moe;
        blocks.push_back(l);
        pieces.push_back({static_cast<int64_t>(align256(w.gate_exps->bytes) + align256(w.up_exps->bytes) +
                                               align256(w.down_exps->bytes)),
                          0});  // no profile for this model: the last layers go back first
    }
    std::vector<bool> pin_set(blocks.size(), false);
    if (plan_.base.pin_experts)
        pin_set = backend::pin_start_set(pieces, static_cast<int64_t>(plan_.base.pin_expert_bytes));
    host_blk_.resize(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) {
        const uint32_t l = blocks[i];
        const MoeWeights& s = m.layers()[l].moe;
        KolibriHostMoeExps& dst = layers_[l].moe.host_exps;
        dst.t_gate = s.gate_exps->type;
        dst.t_up = s.up_exps->type;
        dst.t_down = s.down_exps->type;
        dst.gate_eb = s.gate_exps->bytes / s.gate_exps->dims[2];
        dst.up_eb = s.up_exps->bytes / s.up_exps->dims[2];
        dst.down_eb = s.down_exps->bytes / s.down_exps->dims[2];
        bool pinned = pin_set[i];
        if (pinned) {
            try {
                point_host_exps(m, l, true);
            } catch (const std::runtime_error&) {
                pinned = false;
                pin_set[i] = false;
            }
        }
        if (!pinned) point_host_exps(m, l, false);
        if (pinned) {
            pinned_any_ = true;
            pinned_bytes_ += host_blk_[i].bytes();
            m.gguf().drop(*s.gate_exps);
            m.gguf().drop(*s.up_exps);
            m.gguf().drop(*s.down_exps);
        }
    }
    all_pinned_ = std::find(pin_set.begin(), pin_set.end(), false) == pin_set.end();
    if (!plan_.base.pin_experts) return;
    HostExpsTier::Hooks hooks;
    hooks.release = [this, &m, blocks](uint32_t i) { point_host_exps(m, blocks[i], false); };
    hooks.reload = [this, &m, blocks](uint32_t i) {
        try {
            point_host_exps(m, blocks[i], true);
        } catch (const std::exception&) {
            point_host_exps(m, blocks[i], false);
            return false;
        }
        return true;
    };
    tier_.start(std::move(pieces), pin_set, false, std::move(hooks), static_cast<int64_t>(backend::free_ram_bytes()));
}

void KolibriWeights::ram_tick(bool idle, bool copies_idle) { tier_.tick(idle, copies_idle); }

// The block of the lendable slots (cache_rule/lend_block.h): no prefill borrows from this model, so it holds only the
// layers a loan needs, counted from the last. Each layer keeps its slot count, so nothing changes at rest.
void KolibriWeights::plan_lend_block(const Kolibri1Model& m) {
    if (plan_.base.lend_bytes == 0 || plan_.base.resident || plan_.base.slots_per_layer <= 0) return;
    const Kolibri1Hparams& h = m.hp();
    const int slots = plan_.base.slots_per_layer;
    std::vector<size_t> unit(h.n_layer, 0);
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        if (!h.is_moe(l)) continue;
        const MoeWeights& s = m.layers()[l].moe;
        unit[l] = exp_slice_bytes(*s.gate_exps, slots) + exp_slice_bytes(*s.up_exps, slots) +
                  exp_slice_bytes(*s.down_exps, slots);
    }
    block_ = ::tona::cuda::plan_lend_block(unit, 0, plan_.base.lend_bytes, static_cast<int>(h.n_layer));
}

KolibriWeights::KolibriWeights(const Kolibri1Model& m, const KolibriOffloadPlan& plan)
    : plan_(plan), layers_(m.hp().n_layer) {
    plan_lend_block(m);
    const size_t arena_b = measure_arena(m);
    arena_.alloc(arena_b);
    vram_bytes_ = arena_b;
    if (block_.total_bytes > 0) {
        borrow_arena_.alloc(block_.total_bytes);
        vram_bytes_ += block_.total_bytes;
    }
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
        if (plan_.base.resident || all_pinned_ || t.name.find("_exps") == std::string::npos) {
            m.gguf().drop(t);
        }
    }
}

}  // namespace tona::cuda::kolibri
