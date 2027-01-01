// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/cuda/weights.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "backends/cuda/pin/host_exps_pin.h"
#include "core/memory/budget.h"
#include "cpu/experts/experts.h"
#include "gguf/quant.h"
#include "models/rope_yarn.h"

namespace tona::cuda {

namespace {

size_t align256(size_t v) { return (v + 255) & ~size_t{255}; }

// Bytes a tensor takes in the weight arena: as uploaded (matrix as stored, f32 vector dequantized), 256-aligned
size_t mat_bytes(const TensorInfo* t) { return t ? align256(t->bytes) : 0; }
size_t f32_bytes(const TensorInfo* t) { return t ? align256(static_cast<size_t>(t->elements()) * sizeof(float)) : 0; }

size_t moe_dense_bytes(const MoeWeights& m) {
    return mat_bytes(m.router) + f32_bytes(m.shexp_gate_inp) + mat_bytes(m.shexp_gate) + mat_bytes(m.shexp_up) +
           mat_bytes(m.shexp_down);
}

size_t attn_bytes(const GatedAttentionWeights& a) {
    return mat_bytes(a.q) + mat_bytes(a.k) + mat_bytes(a.v) + mat_bytes(a.o) + f32_bytes(a.q_norm) +
           f32_bytes(a.k_norm);
}

size_t deltanet_bytes(const DeltaNetWeights& d) {
    return mat_bytes(d.qkv) + mat_bytes(d.gate) + mat_bytes(d.beta) + mat_bytes(d.alpha) + mat_bytes(d.ssm_out) +
           f32_bytes(d.conv1d) + f32_bytes(d.dt_bias) + f32_bytes(d.a) + f32_bytes(d.ssm_norm);
}

void drop_layer_exps(const Gguf& g, const MoeWeights& moe, bool pin) {
    if (!pin) return;
    g.drop(*moe.gate_exps);
    g.drop(*moe.up_exps);
    g.drop(*moe.down_exps);
}

void drop_uploaded_gguf(const Gguf& g, bool drop_exps) {
    for (const TensorInfo& t : g.tensors()) {
        if (drop_exps || t.name.find("_exps") == std::string::npos) g.drop(t);
    }
}

void upload_rope_table(const Qwen35Hparams& h, DevBuf& out, float& mscale, size_t& total_bytes) {
    const int half = static_cast<int>(h.rope_dims / 2);
    const rope::YarnTable& yarn = rope::yarn_active(h.rope_base);
    mscale = yarn.mscale;
    std::vector<double> inv_freq(half);
    for (int i = 0; i < half; ++i) {
        const double mul = (i < rope::YARN_PAIRS) ? yarn.mul[i] : 1.0;
        inv_freq[i] = std::pow(static_cast<double>(h.rope_base), -2.0 * i / static_cast<double>(h.rope_dims)) * mul;
    }
    out.alloc(inv_freq.size() * sizeof(double));
    cuda_check(cudaMemcpy(out.raw(), inv_freq.data(), out.bytes(), cudaMemcpyHostToDevice), "upload_rope");
    total_bytes += out.bytes();
}

}  // namespace

uint8_t* Weights::arena_take(size_t bytes) {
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

// One allocation for the dense tensors and the expert arenas: the driver takes about 0.4 MiB of bookkeeping per
// cudaMalloc (329 MiB for the 752 tensors of Ornith, measured), one arena takes 33 (Bolt). The sizes follow the upload
// order below; a tensor that does not fit is allocated alone, so a wrong sum loses memory, not the start.
void Weights::alloc_weight_arena(const Qwen35MoeModel& m, const OffloadPlan& plan) {
    const Qwen35Hparams& h = m.hp();
    size_t need = f32_bytes(m.output_norm()) + mat_bytes(m.output());
    if (!plan.host_embd) need += mat_bytes(m.tok_embd());
    const uint32_t borrow_first = h.n_layer - static_cast<uint32_t>(block_.units());
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        const Qwen35Layer& s = m.layers()[l];
        need += f32_bytes(s.attn_norm) + f32_bytes(s.post_attn_norm) + moe_dense_bytes(s.moe);
        need += s.kind == Qwen35LayerKind::DeltaNet ? deltanet_bytes(s.dn) : attn_bytes(s.attn);
        if (resident_) {
            need += mat_bytes(s.moe.gate_exps) + mat_bytes(s.moe.up_exps) + mat_bytes(s.moe.down_exps);
        } else if (slot_pool_ && l < slot_pool_layers_) {
            // its slots are pages of the pool
        } else if (block_.units() == 0 || l < borrow_first) {
            const size_t n = static_cast<size_t>(slots_of(l));
            need += align256(n * bytes_per_expert(s.moe.gate_exps)) + align256(n * bytes_per_expert(s.moe.up_exps)) +
                    align256(n * bytes_per_expert(s.moe.down_exps));
        }
    }
    if (plan.mtp_enabled && h.n_mtp > 0) {
        const Qwen35Mtp& t = m.mtp();
        need += mat_bytes(t.eh_proj) + f32_bytes(t.enorm) + f32_bytes(t.hnorm) + f32_bytes(t.shared_head_norm) +
                f32_bytes(t.layer.attn_norm) + f32_bytes(t.layer.post_attn_norm) + attn_bytes(t.layer.attn) +
                moe_dense_bytes(t.layer.moe) + mat_bytes(t.layer.moe.gate_exps) + mat_bytes(t.layer.moe.up_exps) +
                mat_bytes(t.layer.moe.down_exps);
    }
    if (need == 0) return;
    weight_arena_.alloc(need);
    arena_cur_ = weight_arena_.as<uint8_t>();
    arena_rem_ = need;
    total_bytes_ += need;
}

DevMat Weights::upload_mat(const TensorInfo& t) {
    DevMat dm;
    dm.type = t.type;
    dm.k = static_cast<int64_t>(t.dims[0]);
    dm.out_rows = static_cast<int64_t>(t.dims[1]);
    dm.row_bytes = type_row_bytes(t.type, dm.k);
    dm.exp_bytes = (t.dims.size() >= 3) ? static_cast<int64_t>(bytes_per_expert(&t)) : 0;
    if (uint8_t* p = arena_take(t.bytes)) {
        dm.ext_ptr = p;
        cuda_memcpy_h2d(p, t.data, t.bytes, upload_stage_, "upload_mat");
    } else {
        dm.buf.alloc(t.bytes);
        cuda_memcpy_h2d(dm.buf.raw(), t.data, t.bytes, upload_stage_, "upload_mat");
        total_bytes_ += t.bytes;
    }
    return dm;
}

DevMat Weights::upload_mat_mapped(const TensorInfo& t) {
    DevMat dm;
    dm.type = t.type;
    dm.k = static_cast<int64_t>(t.dims[0]);
    dm.out_rows = static_cast<int64_t>(t.dims[1]);
    dm.row_bytes = type_row_bytes(t.type, dm.k);
    dm.exp_bytes = (t.dims.size() >= 3) ? static_cast<int64_t>(bytes_per_expert(&t)) : 0;
    dm.host_buf.alloc_mapped(t.bytes);
    std::memcpy(dm.host_buf.as<uint8_t>(), t.data, t.bytes);
    dm.ext_ptr = dm.host_buf.dev_as<uint8_t>();
    pinned_bytes_ += t.bytes;
    return dm;
}

DevMat Weights::upload_exps_arena(const TensorInfo& t, int slots, size_t layer) {
    DevMat dm;
    dm.type = t.type;
    dm.k = static_cast<int64_t>(t.dims[0]);
    dm.out_rows = static_cast<int64_t>(t.dims[1]);
    dm.row_bytes = type_row_bytes(t.type, dm.k);
    dm.exp_bytes = static_cast<int64_t>(bytes_per_expert(&t));
    const size_t arena_bytes = static_cast<size_t>(slots) * static_cast<size_t>(dm.exp_bytes);
    if (arena_bytes > 0) {
        if (uint8_t* p = arena_take(arena_bytes)) {
            dm.ext_ptr = p;
            upload_expert_slots(static_cast<const uint8_t*>(t.data), p, dm.exp_bytes, slots,
                                seed_.slot_experts(layer, slots), [&](uint8_t* d, const uint8_t* sp, size_t n) {
                                    cuda_memcpy_h2d(d, sp, n, upload_stage_, "upload_exps_arena");
                                });
        } else {
            dm.buf.alloc(arena_bytes);
            upload_expert_slots(static_cast<const uint8_t*>(t.data), dm.buf.as<uint8_t>(), dm.exp_bytes, slots,
                                seed_.slot_experts(layer, slots), [&](uint8_t* d, const uint8_t* sp, size_t n) {
                                    cuda_memcpy_h2d(d, sp, n, upload_stage_, "upload_exps_arena");
                                });
            total_bytes_ += arena_bytes;
        }
    }
    return dm;
}

DevMat Weights::upload_exps_slice(const TensorInfo& t, int slots, uint8_t* dst, size_t layer) {
    DevMat dm;
    dm.type = t.type;
    dm.k = static_cast<int64_t>(t.dims[0]);
    dm.out_rows = static_cast<int64_t>(t.dims[1]);
    dm.row_bytes = type_row_bytes(t.type, dm.k);
    dm.exp_bytes = static_cast<int64_t>(bytes_per_expert(&t));
    dm.ext_ptr = dst;
    const size_t arena_bytes = static_cast<size_t>(slots) * static_cast<size_t>(dm.exp_bytes);
    if (arena_bytes > 0 && dst) {
        upload_expert_slots(static_cast<const uint8_t*>(t.data), dst, dm.exp_bytes, slots,
                            seed_.slot_experts(layer, slots), [&](uint8_t* d, const uint8_t* sp, size_t n) {
                                cuda_memcpy_h2d(d, sp, n, upload_stage_, "upload_exps_slice");
                            });
    }
    return dm;
}

void Weights::alloc_borrow_arena(const Qwen35MoeModel& m, const OffloadPlan& plan) {
    if (!plan.borrow_prefill_scratch || plan.borrow_layers <= 0 || plan.slots_per_layer <= 0 || plan.resident) return;
    const uint32_t nl = m.hp().n_layer;
    borrow_layers_ = std::min<int>(plan.borrow_layers, static_cast<int>(nl));
    borrow_pool_layers_ =
        std::min(plan.borrow_pool_layers > 0 ? plan.borrow_pool_layers : borrow_layers_, borrow_layers_);
    std::vector<size_t> layer(nl);
    for (uint32_t l = 0; l < nl; ++l) {
        const MoeWeights& src = m.layers()[l].moe;
        layer[l] = align256(static_cast<size_t>(plan.slots_per_layer) * bytes_per_expert(src.gate_exps)) +
                   align256(static_cast<size_t>(plan.slots_per_layer) * bytes_per_expert(src.up_exps)) +
                   align256(static_cast<size_t>(plan.slots_per_layer) * bytes_per_expert(src.down_exps));
    }
    // Layers behind the prefill part join the block as far as a loan needs them (cache_rule/lend_block.h): only their
    // cached experts are lost and refill by misses
    block_ = plan_lend_block(layer, borrow_layers_, plan.lend_bytes, static_cast<int>(nl));
    if (block_.total_bytes > 0) {
        borrow_arena_.alloc(block_.total_bytes);
        total_bytes_ += block_.total_bytes;
    }
}

DevBuf Weights::upload_f32(const TensorInfo& t) {
    const size_t n = static_cast<size_t>(t.elements());
    std::vector<float> host(n);
    const int64_t k = static_cast<int64_t>(t.dims[0]);
    dequantize_rows(t.type, t.data, 0, static_cast<int64_t>(n) / k, k, host.data());
    DevBuf b;
    const size_t bytes = n * sizeof(float);
    if (uint8_t* p = arena_take(bytes)) {
        b.bind(p, bytes);
    } else {
        b.alloc(bytes);
        total_bytes_ += bytes;
    }
    cuda_check(cudaMemcpy(b.raw(), host.data(), bytes, cudaMemcpyHostToDevice), "upload_f32");
    return b;
}

void Weights::setup_host_exps(const MoeWeights& src, HostLayerExps& dst, bool pin) {
    dst.t_gate = src.gate_exps->type;
    dst.t_up = src.up_exps->type;
    dst.t_down = src.down_exps->type;
    if (!cpu::expert_type_supported(dst.t_gate) || !cpu::expert_type_supported(dst.t_up) ||
        !cpu::expert_type_supported(dst.t_down)) {
        throw std::runtime_error("CUDA offload: CPU expert kernel does not support this expert quant type");
    }
    dst.gate_eb = static_cast<int64_t>(bytes_per_expert(src.gate_exps));
    dst.up_eb = static_cast<int64_t>(bytes_per_expert(src.up_exps));
    dst.down_eb = static_cast<int64_t>(bytes_per_expert(src.down_exps));
    if (pin) {
        experts_pinned_ = true;
        pin_layer_exps(src, dst);
        pinned_bytes_ += layer_exps_bytes(src);
    } else {
        dst.gate = src.gate_exps->data;
        dst.up = src.up_exps->data;
        dst.down = src.down_exps->data;
    }
}

void Weights::upload_mtp(const Qwen35Mtp& src) {
    mtp_.eh_proj = upload_mat(*src.eh_proj);
    mtp_.enorm = upload_f32(*src.enorm);
    mtp_.hnorm = upload_f32(*src.hnorm);
    mtp_.shared_head_norm = upload_f32(*src.shared_head_norm);
    DevLayer& dl = mtp_.layer;
    dl.kind = Qwen35LayerKind::GatedAttn;
    dl.attn_norm = upload_f32(*src.layer.attn_norm);
    dl.post_attn_norm = upload_f32(*src.layer.post_attn_norm);
    dl.attn.q = upload_mat(*src.layer.attn.q);
    dl.attn.k = upload_mat(*src.layer.attn.k);
    dl.attn.v = upload_mat(*src.layer.attn.v);
    dl.attn.o = upload_mat(*src.layer.attn.o);
    if (src.layer.attn.q_norm) dl.attn.q_norm = upload_f32(*src.layer.attn.q_norm);
    if (src.layer.attn.k_norm) dl.attn.k_norm = upload_f32(*src.layer.attn.k_norm);
    dl.moe.router = upload_mat(*src.layer.moe.router);
    dl.moe.gate_exps = upload_mat(*src.layer.moe.gate_exps);
    dl.moe.up_exps = upload_mat(*src.layer.moe.up_exps);
    dl.moe.down_exps = upload_mat(*src.layer.moe.down_exps);
    dl.moe.shexp_gate_inp = upload_f32(*src.layer.moe.shexp_gate_inp);
    dl.moe.shexp_gate = upload_mat(*src.layer.moe.shexp_gate);
    dl.moe.shexp_up = upload_mat(*src.layer.moe.shexp_up);
    dl.moe.shexp_down = upload_mat(*src.layer.moe.shexp_down);
    has_mtp_ = true;
}

// The experts of one layer: whole when resident, else the slots (pages of the pool, the borrowed block, or the arena)
void Weights::upload_layer_exps(const Qwen35MoeModel& m, uint32_t l, uint32_t borrow_first, DevLayer& dl, bool pinned) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool pool_layer = slot_pool_ && l < slot_pool_layers_;
    const MoeWeights& src = m.layers()[l].moe;
    if (resident_) {
        dl.moe.gate_exps = upload_mat(*src.gate_exps);
        dl.moe.up_exps = upload_mat(*src.up_exps);
        dl.moe.down_exps = upload_mat(*src.down_exps);
        return;
    }
    if (slot_pool_ && l < slot_pool_layers_) {
        upload_exps_pool(src, dl.moe, l);
    } else if (block_.units() > 0 && l >= borrow_first && borrow_arena_.raw()) {
        uint8_t* base = borrow_arena_.as<uint8_t>();
        size_t borrow_off = block_.offset_of(static_cast<int>(l));
        auto take = [&](const TensorInfo& ti) {
            uint8_t* p = base + borrow_off;
            borrow_off += align256(static_cast<size_t>(slots_of(l)) * bytes_per_expert(&ti));
            return upload_exps_slice(ti, slots_of(l), p, l);
        };
        dl.moe.gate_exps = take(*src.gate_exps);
        dl.moe.up_exps = take(*src.up_exps);
        dl.moe.down_exps = take(*src.down_exps);
    } else {
        dl.moe.gate_exps = upload_exps_arena(*src.gate_exps, slots_of(l), l);
        dl.moe.up_exps = upload_exps_arena(*src.up_exps, slots_of(l), l);
        dl.moe.down_exps = upload_exps_arena(*src.down_exps, slots_of(l), l);
    }
    (pool_layer ? upload_s_pool_ : upload_s_arena_) +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    setup_host_exps(src, dl.host_exps, pinned);
    drop_layer_exps(m.gguf(), src, pinned);
}

Weights::Weights(const Qwen35MoeModel& m, const OffloadPlan& plan, const SeqLayout* kv_layout)
    : slots_per_layer_(plan.slots_per_layer), resident_(plan.resident) {
    const Qwen35Hparams& h = m.hp();
    seed_ = ExpertSeed(!plan.resident, backend::ExpertLayout::uniform(h.n_layer, h.n_expert), plan.profile_path,
                       "CUDA experts");
    alloc_borrow_arena(m, plan);
    start_slot_pool(m, plan, h.n_layer - static_cast<uint32_t>(block_.units()), kv_layout);
    alloc_weight_arena(m, plan);
    tok_embd_ = plan.host_embd ? upload_mat_mapped(*m.tok_embd()) : upload_mat(*m.tok_embd());
    output_norm_ = upload_f32(*m.output_norm());
    output_ = upload_mat(*m.output());
    const uint32_t borrow_first = h.n_layer - static_cast<uint32_t>(block_.units());
    const auto moe_of = [&m](uint32_t l) -> const MoeWeights& { return m.layers()[l].moe; };
    PinSet pins = choose_pins(h.n_layer, moe_of, seed_, plan.tier_pin_bytes());
    const std::vector<bool> pin_set = pins.held;

    layers_.reserve(h.n_layer);
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        const Qwen35Layer& src = m.layers()[l];
        DevLayer dl;
        dl.kind = src.kind;
        dl.attn_norm = upload_f32(*src.attn_norm);
        dl.post_attn_norm = upload_f32(*src.post_attn_norm);
        if (src.kind == Qwen35LayerKind::DeltaNet) {
            dl.dn.qkv = upload_mat(*src.dn.qkv);
            dl.dn.gate = upload_mat(*src.dn.gate);
            dl.dn.beta = upload_mat(*src.dn.beta);
            dl.dn.alpha = upload_mat(*src.dn.alpha);
            dl.dn.ssm_out = upload_mat(*src.dn.ssm_out);
            dl.dn.conv1d = upload_f32(*src.dn.conv1d);
            dl.dn.dt_bias = upload_f32(*src.dn.dt_bias);
            dl.dn.a_log = upload_f32(*src.dn.a);
            dl.dn.ssm_norm = upload_f32(*src.dn.ssm_norm);
        } else {
            dl.attn.q = upload_mat(*src.attn.q);
            dl.attn.k = upload_mat(*src.attn.k);
            dl.attn.v = upload_mat(*src.attn.v);
            dl.attn.o = upload_mat(*src.attn.o);
            if (src.attn.q_norm) dl.attn.q_norm = upload_f32(*src.attn.q_norm);
            if (src.attn.k_norm) dl.attn.k_norm = upload_f32(*src.attn.k_norm);
        }
        dl.moe.router = upload_mat(*src.moe.router);
        upload_layer_exps(m, l, borrow_first, dl, pin_set[l]);
        dl.moe.shexp_gate_inp = upload_f32(*src.moe.shexp_gate_inp);
        dl.moe.shexp_gate = upload_mat(*src.moe.shexp_gate);
        dl.moe.shexp_up = upload_mat(*src.moe.shexp_up);
        dl.moe.shexp_down = upload_mat(*src.moe.shexp_down);
        layers_.push_back(std::move(dl));
    }
    if (plan.mtp_enabled && h.n_mtp > 0) upload_mtp(m.mtp());
    upload_rope_table(h, rope_inv_freq_, rope_mscale_, total_bytes_);
    if (!resident_)
        std::fprintf(stderr, "CUDA weights: expert slot upload %.2f s on pages of the pool, %.2f s in arenas\n",
                     upload_s_pool_, upload_s_arena_);
    if (arena_misses_ > 0 || arena_rem_ > 0)
        std::fprintf(stderr, "CUDA weights: arena of %zu bytes, %zu left over, %d tensors allocated alone\n",
                     weight_arena_.bytes(), arena_rem_, arena_misses_);
    upload_stage_.reset();
    finish_host_tier(m, plan, std::move(pins), pin_set);
}

void Weights::finish_host_tier(const Qwen35MoeModel& m, const OffloadPlan& plan, PinSet pins,
                               const std::vector<bool>& pin_set) {
    const bool all_pinned = std::find(pin_set.begin(), pin_set.end(), false) == pin_set.end();
    drop_uploaded_gguf(m.gguf(), resident_ || (plan.pin_experts && all_pinned));
    if (resident_ || !plan.pin_experts) return;
    start_host_tier(
        tier_, std::move(pins), seed_, [&m](uint32_t l) -> const MoeWeights& { return m.layers()[l].moe; },
        [this](uint32_t l) -> HostLayerExps& { return layers_[l].host_exps; },
        static_cast<int64_t>(backend::free_ram_bytes()));
}

void Weights::ram_tick(bool idle, bool copies_idle) { tier_.tick(idle, copies_idle); }

}  // namespace tona::cuda
