// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/cuda/models/nemotron_h/nh_weights.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "core/memory/budget.h"
#include "gguf/quant.h"

namespace tona::cuda {

namespace {

float read_f32_scalar(const TensorInfo* t) {
    if (!t) return 1.0f;
    if (t->type != 0 || t->elements() != 1 || !t->data) {
        throw std::runtime_error("CUDA nemotron_h_moe: " + t->name + " is not a single F32 scalar");
    }
    float v = 1.0f;
    std::memcpy(&v, t->data, sizeof(v));
    return v;
}

size_t nh_f32_bytes(const TensorInfo& t) { return static_cast<size_t>(t.elements()) * sizeof(float); }

void nh_require_data(const TensorInfo& t) {
    if (!t.data) throw std::runtime_error("CUDA nemotron_h_moe: tensor " + t.name + " has null data");
}

}  // namespace

void NhWeights::stage_h2d(uint8_t* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    uint8_t* stg = stage_buf_.as<uint8_t>();
    const size_t cap = stage_buf_.bytes();
    if (!stg || cap == 0) {
        cuda_check(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "nh h2d");
        return;
    }
    const auto* sp = static_cast<const uint8_t*>(src);
    for (size_t off = 0; off < bytes; off += cap) {
        const size_t n = std::min(cap, bytes - off);
        std::memcpy(stg, sp + off, n);
        cuda_check(cudaMemcpy(dst + off, stg, n, cudaMemcpyHostToDevice), "nh staged h2d");
    }
}

void NhWeights::upload_arena_mat(const TensorInfo& t, size_t& off, DevMat& out) {
    nh_require_data(t);
    out.type = t.type;
    out.k = t.dims[0];
    out.out_rows = t.dims[1];
    out.row_bytes = t.bytes / t.dims[1];
    out.exp_bytes = 0;
    uint8_t* dst = weight_arena_.as<uint8_t>() + off;
    out.buf.bind(dst, t.bytes);
    stage_h2d(dst, t.data, t.bytes);
    off += align_up(t.bytes);
}

void NhWeights::upload_arena_f32(const TensorInfo& t, size_t& off, DevBuf& out) {
    nh_require_data(t);
    const size_t n = static_cast<size_t>(t.elements());
    std::vector<float> tmp(n);
    if (t.type == 0) {
        std::memcpy(tmp.data(), t.data, n * sizeof(float));
    } else {
        dequantize_row(t.type, t.data, tmp.data(), static_cast<int64_t>(n));
    }
    uint8_t* dst = weight_arena_.as<uint8_t>() + off;
    out.bind(dst, n * sizeof(float));
    cuda_check(cudaMemcpy(dst, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice), "nh arena f32");
    off += align_up(n * sizeof(float));
}

void NhWeights::bind_expert_arena(const TensorInfo& t, int slots, uint8_t* base, size_t& off, DevMat& out,
                                  const std::vector<int>& slot_experts) {
    nh_require_data(t);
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
    upload_expert_slots(t.data, dst, static_cast<size_t>(out.exp_bytes), slots, slot_experts,
                        [&](uint8_t* d, const uint8_t* sp, size_t n) { stage_h2d(d, sp, n); });
    off += align_up(alloc_b);
}

size_t NhWeights::measure_weight_arena(const NemotronHMoeModel& m) const {
    size_t bytes = align_up(nh_f32_bytes(*m.output_norm())) + align_up(m.output()->bytes);
    if (!plan_.base.host_embd) bytes += align_up(m.tok_embd()->bytes);
    const int n_moe = static_cast<int>(plan_.moe.size());
    const int borrow_start = std::max(0, n_moe - block_.units());
    int mi = 0;
    for (const NemotronLayer& L : m.layers()) {
        bytes += align_up(nh_f32_bytes(*L.attn_norm));
        if (L.kind == BoltBlockKind::Mamba2) {
            bytes += align_up(L.ssm.in_proj->bytes) + align_up(L.ssm.out_proj->bytes) +
                     align_up(nh_f32_bytes(*L.ssm.conv1d)) + align_up(nh_f32_bytes(*L.ssm.conv1d_bias)) +
                     align_up(nh_f32_bytes(*L.ssm.dt_bias)) + align_up(nh_f32_bytes(*L.ssm.a)) +
                     align_up(nh_f32_bytes(*L.ssm.dskip)) + align_up(nh_f32_bytes(*L.ssm.norm));
        } else if (L.kind == BoltBlockKind::Attention) {
            bytes += align_up(L.attn.q->bytes) + align_up(L.attn.k->bytes) + align_up(L.attn.v->bytes) +
                     align_up(L.attn.o->bytes);
        } else {
            const int cur_m = mi++;
            bytes += align_up(L.moe.router->bytes) + align_up(nh_f32_bytes(*L.moe.router_bias)) +
                     align_up(L.moe.shexp_up->bytes) + align_up(L.moe.shexp_down->bytes);
            if (L.moe.latent_down) bytes += align_up(L.moe.latent_down->bytes);
            if (L.moe.latent_up) bytes += align_up(L.moe.latent_up->bytes);
            if (cur_m < borrow_start && !(slot_pool_ && static_cast<uint32_t>(cur_m) < slot_pool_layers_) &&
                plan_.moe[cur_m].slots > 0) {
                const size_t s = static_cast<size_t>(plan_.moe[cur_m].slots);
                bytes += align_up(s * (L.moe.up_exps->bytes / L.n_expert)) +
                         align_up(s * (L.moe.down_exps->bytes / L.n_expert));
            }
        }
    }
    return bytes;
}

void NhWeights::alloc_borrow_arena(const NemotronHMoeModel& m) {
    if (!plan_.base.borrow_prefill_scratch || plan_.base.borrow_layers <= 0 || plan_.base.resident) return;
    const int n_moe = static_cast<int>(plan_.moe.size());
    int bl = std::min(plan_.base.borrow_layers, n_moe);
    std::vector<size_t> unit(static_cast<size_t>(n_moe));
    for (int i = 0; i < n_moe; ++i) {
        const NemotronLayer& L = m.layers()[plan_.moe[i].block];
        const size_t s = static_cast<size_t>(plan_.moe[i].slots);
        unit[static_cast<size_t>(i)] =
            align_up(s * (L.moe.up_exps->bytes / L.n_expert)) + align_up(s * (L.moe.down_exps->bytes / L.n_expert));
    }
    auto tail_bytes = [&](int k) {
        size_t tot = 0;
        for (int i = n_moe - k; i < n_moe; ++i) tot += unit[static_cast<size_t>(i)];
        return tot;
    };
    while (bl < n_moe && tail_bytes(bl) < plan_.base.prefill_pool_bytes) ++bl;
    if (tail_bytes(bl) < plan_.base.prefill_pool_bytes || tail_bytes(bl) == 0) return;
    // MoE blocks behind the prefill part join the block as far as a loan needs them (cache_rule/lend_block.h): only
    // their cached experts are lost and refill by misses
    block_ = plan_lend_block(unit, bl, plan_.base.lend_bytes, n_moe);
    borrow_arena_.alloc(block_.total_bytes);
    borrow_layers_ = bl;
}

void NhWeights::upload_mamba(const Mamba2Weights& src, size_t& off, NhDevMamba& dst) {
    upload_arena_mat(*src.in_proj, off, dst.in_proj);
    upload_arena_mat(*src.out_proj, off, dst.out_proj);
    upload_arena_f32(*src.conv1d, off, dst.conv1d);
    upload_arena_f32(*src.conv1d_bias, off, dst.conv1d_bias);
    upload_arena_f32(*src.dt_bias, off, dst.dt_bias);
    upload_arena_f32(*src.a, off, dst.a);
    upload_arena_f32(*src.dskip, off, dst.dskip);
    upload_arena_f32(*src.norm, off, dst.norm);
    dst.in_scale = read_f32_scalar(src.in_scale);
    dst.out_scale = read_f32_scalar(src.out_scale);
}

void NhWeights::upload_attn(const GatedAttentionWeights& src, uint32_t n_kv, size_t& off, NhDevAttn& dst) {
    dst.n_kv = n_kv;
    upload_arena_mat(*src.q, off, dst.q);
    upload_arena_mat(*src.k, off, dst.k);
    upload_arena_mat(*src.v, off, dst.v);
    upload_arena_mat(*src.o, off, dst.o);
}

void NhWeights::upload_moe(const NemotronLayer& src, int moe_idx, size_t& w_off, size_t& b_off, NhDevMoe& dst) {
    dst.n_expert = src.n_expert;
    dst.n_used = src.n_used;
    dst.expert_ff = src.expert_ff;
    dst.slots = slots_of(static_cast<size_t>(moe_idx));
    upload_arena_mat(*src.moe.router, w_off, dst.router);
    upload_arena_f32(*src.moe.router_bias, w_off, dst.router_bias);
    if (src.moe.latent_down) upload_arena_mat(*src.moe.latent_down, w_off, dst.latent_down);
    if (src.moe.latent_up) upload_arena_mat(*src.moe.latent_up, w_off, dst.latent_up);
    upload_arena_mat(*src.moe.shexp_up, w_off, dst.shexp_up);
    upload_arena_mat(*src.moe.shexp_down, w_off, dst.shexp_down);
    if (slot_pool_ && static_cast<uint32_t>(moe_idx) < slot_pool_layers_) {
        upload_moe_pool(src, static_cast<size_t>(moe_idx), dst);
        return;
    }
    const int n_moe = static_cast<int>(plan_.moe.size());
    const bool in_borrow = (block_.units() > 0 && moe_idx >= n_moe - block_.units());
    uint8_t* base = in_borrow ? borrow_arena_.as<uint8_t>() : weight_arena_.as<uint8_t>();
    if (in_borrow) b_off = block_.offset_of(moe_idx);
    size_t& eoff = in_borrow ? b_off : w_off;
    const std::vector<int> picked = seed_.slot_experts(static_cast<size_t>(moe_idx), dst.slots);
    bind_expert_arena(*src.moe.up_exps, dst.slots, base, eoff, dst.up_exps, picked);
    bind_expert_arena(*src.moe.down_exps, dst.slots, base, eoff, dst.down_exps, picked);
}

// The host tier of one MoE block: its up and down experts in one pinned buffer, or read from the model file
static size_t nh_block_bytes(const MoeWeights& w) { return w.up_exps->bytes + w.down_exps->bytes; }

void NhWeights::point_host_exps(const NemotronHMoeModel& m, uint32_t blk, bool pinned) {
    const MoeWeights& w = m.layers()[blk].moe;
    NhHostMoeExps& he = layers_[blk].moe.host_exps;
    if (!pinned) {
        he.up = w.up_exps->data;
        he.down = w.down_exps->data;
        host_blk_[static_cast<size_t>(layers_[blk].moe_idx)].reset();  // after the pointers: no task names it
        return;
    }
    PinnedBuf& buf = host_blk_[static_cast<size_t>(layers_[blk].moe_idx)];
    buf.alloc(align_up(w.up_exps->bytes) + align_up(w.down_exps->bytes));
    uint8_t* p = buf.as<uint8_t>();
    std::memcpy(p, w.up_exps->data, w.up_exps->bytes);
    std::memcpy(p + align_up(w.up_exps->bytes), w.down_exps->data, w.down_exps->bytes);
    he.up = p;
    he.down = p + align_up(w.up_exps->bytes);
}

void NhWeights::pin_host_experts(const NemotronHMoeModel& m) {
    std::vector<backend::PinPiece> pieces;
    for (size_t i = 0; i < moe_blocks_.size(); ++i)
        pieces.push_back({static_cast<int64_t>(nh_block_bytes(m.layers()[moe_blocks_[i]].moe)), seed_.layer_use(i)});
    std::vector<bool> pin_set(pieces.size(), false);
    if (plan_.base.pin_experts)
        pin_set = backend::pin_start_set(pieces, static_cast<int64_t>(plan_.base.pin_expert_bytes));
    host_blk_.resize(moe_blocks_.size());
    for (size_t i = 0; i < moe_blocks_.size(); ++i) {
        const uint32_t blk = moe_blocks_[i];
        const MoeWeights& w = m.layers()[blk].moe;
        NhHostMoeExps& he = layers_[blk].moe.host_exps;
        he.t_up = w.up_exps->type;
        he.t_down = w.down_exps->type;
        he.up_eb = w.up_exps->bytes / m.layers()[blk].n_expert;
        he.down_eb = w.down_exps->bytes / m.layers()[blk].n_expert;
        he.up_rb = he.up_eb / w.up_exps->dims[1];
        he.down_rb = he.down_eb / w.down_exps->dims[1];
        point_host_exps(m, blk, pin_set[i]);
        if (pin_set[i]) {
            pinned_any_ = true;
            pinned_bytes_ += host_blk_[i].bytes();
            m.gguf().drop(*w.up_exps);
            m.gguf().drop(*w.down_exps);
        }
    }
    all_pinned_ = std::find(pin_set.begin(), pin_set.end(), false) == pin_set.end();
    if (!plan_.base.pin_experts) return;
    HostExpsTier::Hooks hooks;
    hooks.release = [this, &m, blks = moe_blocks_](uint32_t i) { point_host_exps(m, blks[i], false); };
    hooks.reload = [this, &m, blks = moe_blocks_](uint32_t i) {
        try {
            point_host_exps(m, blks[i], true);
        } catch (const std::exception&) {
            point_host_exps(m, blks[i], false);
            return false;
        }
        return true;
    };
    tier_.start(std::move(pieces), pin_set, seed_.active(), std::move(hooks),
                static_cast<int64_t>(backend::free_ram_bytes()));
}

void NhWeights::ram_tick(bool idle, bool copies_idle) { tier_.tick(idle, copies_idle); }

static backend::ExpertLayout moe_block_layout(const NemotronHMoeModel& m) {
    std::vector<uint32_t> n_exp;
    for (uint32_t i = 0; i < m.moe_shape().n_layer; ++i)
        n_exp.push_back(static_cast<uint32_t>(m.moe_weights(i).up_exps->dims[2]));
    return backend::ExpertLayout(std::move(n_exp));
}

NhWeights::NhWeights(const NemotronHMoeModel& m, const NhOffloadPlan& plan, const NhSeqLayout* kv_layout)
    : plan_(plan) {
    seed_ = ExpertSeed(!plan_.base.resident, moe_block_layout(m), plan_.base.profile_path, "CUDA experts");
    alloc_borrow_arena(m);
    const uint32_t n_moe = static_cast<uint32_t>(plan_.moe.size());
    if (n_moe > static_cast<uint32_t>(block_.units()))
        start_slot_pool(m, n_moe - static_cast<uint32_t>(block_.units()), kv_layout);
    const size_t w_bytes = measure_weight_arena(m);
    weight_arena_.alloc(w_bytes);
    vram_bytes_ = weight_arena_.bytes() + borrow_arena_.bytes();
    if (slot_pool_) vram_bytes_ += slot_pool_->total_bytes();
    stage_buf_.alloc(32ull * 1024 * 1024);

    size_t w_off = 0;
    size_t b_off = 0;
    if (plan_.base.host_embd) {
        const TensorInfo& t = *m.tok_embd();
        nh_require_data(t);
        tok_embd_host_.alloc_mapped(t.bytes);
        std::memcpy(tok_embd_host_.as<uint8_t>(), t.data, t.bytes);
        tok_embd_.type = t.type;
        tok_embd_.k = t.dims[0];
        tok_embd_.out_rows = t.dims[1];
        tok_embd_.row_bytes = t.bytes / t.dims[1];
        tok_embd_.ext_ptr = tok_embd_host_.dev_as<uint8_t>();
        pinned_bytes_ += tok_embd_host_.bytes();
    } else {
        upload_arena_mat(*m.tok_embd(), w_off, tok_embd_);
    }
    upload_arena_f32(*m.output_norm(), w_off, output_norm_);
    upload_arena_mat(*m.output(), w_off, output_);

    layers_.resize(m.hp().n_layer);
    int mi = 0;
    for (uint32_t l = 0; l < m.hp().n_layer; ++l) {
        const NemotronLayer& src = m.layers()[l];
        NhDevLayer& dst = layers_[l];
        dst.kind = src.kind;
        upload_arena_f32(*src.attn_norm, w_off, dst.attn_norm);
        if (src.kind == BoltBlockKind::Mamba2) {
            upload_mamba(src.ssm, w_off, dst.ssm);
        } else if (src.kind == BoltBlockKind::Attention) {
            upload_attn(src.attn, src.n_kv, w_off, dst.attn);
        } else {
            dst.moe_idx = mi;
            moe_blocks_.push_back(l);
            upload_moe(src, mi++, w_off, b_off, dst.moe);
        }
    }
    if (!resident()) pin_host_experts(m);
    stage_buf_.reset();
    for (const TensorInfo& t : m.gguf().tensors()) {
        if (resident() || all_pinned_ || t.name.find("_exps") == std::string::npos) m.gguf().drop(t);
    }
}

}  // namespace tona::cuda
