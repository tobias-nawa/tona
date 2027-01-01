// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/cuda/models/qwen4exp/q4_weights.h"

#include <algorithm>
#include <cmath>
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

size_t q4_align256(size_t v) { return (v + 255) & ~size_t{255}; }

size_t q4_f32_bytes(const TensorInfo* t) { return t ? q4_align256(static_cast<size_t>(t->elements()) * 4) : 0; }
size_t q4_mat_bytes(const TensorInfo* t) { return t ? q4_align256(t->bytes) : 0; }
size_t q4_gr_bytes(const GatedResidual& g) {
    return q4_f32_bytes(g.norm) + q4_mat_bytes(g.down) + q4_mat_bytes(g.up) + q4_mat_bytes(g.inject);
}
size_t q4_qsa_bytes(const Layer& s) {
    return q4_mat_bytes(s.q) + q4_mat_bytes(s.k) + q4_mat_bytes(s.v) + q4_mat_bytes(s.o) + q4_f32_bytes(s.q_norm) +
           q4_f32_bytes(s.k_norm) + q4_mat_bytes(s.idx_q) + q4_mat_bytes(s.idx_k) + q4_f32_bytes(s.idx_q_norm) +
           q4_f32_bytes(s.idx_k_norm);
}
size_t q4_dn_bytes(const Layer& s) {
    return q4_mat_bytes(s.qkv) + q4_mat_bytes(s.gate) + q4_mat_bytes(s.beta) + q4_mat_bytes(s.alpha) +
           q4_mat_bytes(s.ssm_out) + q4_f32_bytes(s.conv1d) + q4_f32_bytes(s.dt_bias) + q4_f32_bytes(s.a) +
           q4_f32_bytes(s.ssm_norm);
}
size_t q4_layer_dense_bytes(const Layer& s, bool is_qsa) {
    return q4_gr_bytes(s.gr_attn) + q4_gr_bytes(s.gr_ffn) + (is_qsa ? q4_qsa_bytes(s) : q4_dn_bytes(s)) +
           q4_mat_bytes(s.router) + q4_f32_bytes(s.shexp_gate_inp) + q4_mat_bytes(s.shexp_gate) +
           q4_mat_bytes(s.shexp_up) + q4_mat_bytes(s.shexp_down);
}

void drop_q4_layer_exps(const Gguf& g, const Layer& src, bool pin) {
    if (!pin) return;
    g.drop(*src.gate_exps);
    g.drop(*src.up_exps);
    g.drop(*src.down_exps);
}

void drop_q4_gguf(const Qwen4ExpModel& m, const MtpHead* mtp, bool drop_exps, bool drop_mtp) {
    for (const TensorInfo& t : m.gguf().tensors()) {
        if (&t == m.ple_embd()) continue;
        if (drop_exps || t.name.find("_exps") == std::string::npos) m.gguf().drop(t);
    }
    if (drop_mtp && mtp) {
        for (const TensorInfo& t : mtp->gguf.tensors()) mtp->gguf.drop(t);
    }
}

}  // namespace

size_t q4_mtp_weight_bytes(const MtpHead* mtp) {
    if (!mtp) return 0;
    size_t total = 0;
    for (const auto& t : mtp->gguf.tensors()) {
        if (t.name == "token_embd.weight" || t.name == "output.weight") continue;
        total += t.bytes;
    }
    return total;
}

uint8_t* Q4Weights::arena_take(size_t bytes) {
    const size_t aligned = q4_align256(bytes);
    if (!arena_cur_ || aligned > arena_rem_) return nullptr;
    uint8_t* p = arena_cur_;
    arena_cur_ += aligned;
    arena_rem_ -= aligned;
    return p;
}

void Q4Weights::alloc_weight_arena(const Qwen4ExpModel& m, const MtpHead* mtp, const OffloadPlan& plan) {
    const Hparams& h = m.hp();
    size_t need = 0;
    if (!plan.host_embd) need += q4_mat_bytes(m.tok_embd());
    need += q4_mat_bytes(m.output()) + q4_gr_bytes(m.gr_head());
    const Layer& pl = m.layers()[h.ple_layer];
    need += q4_mat_bytes(pl.ple_key) + q4_mat_bytes(pl.ple_value) + q4_f32_bytes(pl.ple_conv1d) +
            q4_f32_bytes(pl.ple_norm_key) + q4_f32_bytes(pl.ple_norm_query) + q4_f32_bytes(pl.ple_norm_conv);
    const uint32_t borrow_first = h.n_layer - static_cast<uint32_t>(block_.units());
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        const Layer& s = m.layers()[l];
        need += q4_layer_dense_bytes(s, h.is_qsa(l));
        if (resident_) {
            need += q4_mat_bytes(s.gate_exps) + q4_mat_bytes(s.up_exps) + q4_mat_bytes(s.down_exps);
        } else if (slot_pool_ && l < slot_pool_layers_) {
            // its slots live on pages of the pool
        } else if (block_.units() == 0 || l < borrow_first) {
            need += q4_align256(static_cast<size_t>(slots_per_layer_) * bytes_per_expert(s.gate_exps));
            need += q4_align256(static_cast<size_t>(slots_per_layer_) * bytes_per_expert(s.up_exps));
            need += q4_align256(static_cast<size_t>(slots_per_layer_) * bytes_per_expert(s.down_exps));
        }
    }
    if (plan.mtp_enabled && mtp) {
        need += q4_mat_bytes(mtp->eh_proj) + q4_f32_bytes(mtp->enorm) + q4_f32_bytes(mtp->hnorm) +
                q4_gr_bytes(mtp->gr_head) + q4_layer_dense_bytes(mtp->L, true) + q4_mat_bytes(mtp->L.gate_exps) +
                q4_mat_bytes(mtp->L.up_exps) + q4_mat_bytes(mtp->L.down_exps) + q4_align256(h.rope_dims * 4);
    }
    need += q4_align256(h.rope_dims * 4);
    weight_arena_.alloc(need);
    arena_cur_ = weight_arena_.as<uint8_t>();
    arena_rem_ = need;
    total_bytes_ += need;
}

DevMat Q4Weights::upload_mat(const TensorInfo& t) {
    DevMat dm;
    dm.type = t.type;
    dm.k = static_cast<int64_t>(t.dims[0]);
    dm.out_rows = static_cast<int64_t>(t.dims[1]);
    dm.row_bytes = type_row_bytes(t.type, dm.k);
    dm.exp_bytes = (t.dims.size() >= 3) ? static_cast<int64_t>(bytes_per_expert(&t)) : 0;
    if (uint8_t* p = arena_take(t.bytes)) {
        dm.ext_ptr = p;
        cuda_memcpy_h2d(p, t.data, t.bytes, upload_stage_, "q4 upload_mat");
    } else {
        dm.buf.alloc(t.bytes);
        cuda_memcpy_h2d(dm.buf.raw(), t.data, t.bytes, upload_stage_, "q4 upload_mat");
        total_bytes_ += t.bytes;
    }
    return dm;
}

DevMat Q4Weights::upload_mat_mapped(const TensorInfo& t) {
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

DevMat Q4Weights::upload_exps_arena(const TensorInfo& t, int slots, size_t layer) {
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
            upload_expert_slots(t.data, p, dm.exp_bytes, slots, seed_.slot_experts(layer, slots),
                                [&](uint8_t* d, const uint8_t* sp, size_t n) {
                                    cuda_memcpy_h2d(d, sp, n, upload_stage_, "q4 upload_exps");
                                });
        } else {
            dm.buf.alloc(arena_bytes);
            upload_expert_slots(t.data, dm.buf.as<uint8_t>(), dm.exp_bytes, slots, seed_.slot_experts(layer, slots),
                                [&](uint8_t* d, const uint8_t* sp, size_t n) {
                                    cuda_memcpy_h2d(d, sp, n, upload_stage_, "q4 upload_exps");
                                });
            total_bytes_ += arena_bytes;
        }
    }
    return dm;
}

DevMat Q4Weights::upload_exps_slice(const TensorInfo& t, int slots, uint8_t* dst, size_t layer) {
    DevMat dm;
    dm.type = t.type;
    dm.k = static_cast<int64_t>(t.dims[0]);
    dm.out_rows = static_cast<int64_t>(t.dims[1]);
    dm.row_bytes = type_row_bytes(t.type, dm.k);
    dm.exp_bytes = static_cast<int64_t>(bytes_per_expert(&t));
    dm.ext_ptr = dst;
    const size_t arena_bytes = static_cast<size_t>(slots) * static_cast<size_t>(dm.exp_bytes);
    if (arena_bytes > 0 && dst) {
        upload_expert_slots(t.data, dst, dm.exp_bytes, slots, seed_.slot_experts(layer, slots),
                            [&](uint8_t* d, const uint8_t* sp, size_t n) {
                                cuda_memcpy_h2d(d, sp, n, upload_stage_, "q4 upload_exps_slice");
                            });
    }
    return dm;
}

DevBuf Q4Weights::upload_f32(const TensorInfo& t) {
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
    cuda_check(cudaMemcpy(b.raw(), host.data(), bytes, cudaMemcpyHostToDevice), "q4 upload_f32");
    return b;
}

DevGR Q4Weights::upload_gr(const GatedResidual& g) {
    DevGR out;
    out.norm = upload_f32(*g.norm);
    out.down = upload_mat(*g.down);
    out.up = upload_mat(*g.up);
    if (g.inject) out.inject = upload_mat(*g.inject);
    return out;
}

DevQsa Q4Weights::upload_qsa(const Layer& src) {
    DevQsa q;
    q.q = upload_mat(*src.q);
    q.k = upload_mat(*src.k);
    q.v = upload_mat(*src.v);
    q.o = upload_mat(*src.o);
    if (src.q_norm) q.q_norm = upload_f32(*src.q_norm);
    if (src.k_norm) q.k_norm = upload_f32(*src.k_norm);
    q.idx_q = upload_mat(*src.idx_q);
    q.idx_k = upload_mat(*src.idx_k);
    q.idx_q_norm = upload_f32(*src.idx_q_norm);
    q.idx_k_norm = upload_f32(*src.idx_k_norm);
    return q;
}

DevDeltaNet Q4Weights::upload_dn(const Layer& src) {
    DevDeltaNet dn;
    dn.qkv = upload_mat(*src.qkv);
    dn.gate = upload_mat(*src.gate);
    dn.beta = upload_mat(*src.beta);
    dn.alpha = upload_mat(*src.alpha);
    dn.ssm_out = upload_mat(*src.ssm_out);
    dn.conv1d = upload_f32(*src.conv1d);
    dn.dt_bias = upload_f32(*src.dt_bias);
    dn.a_log = upload_f32(*src.a);
    dn.ssm_norm = upload_f32(*src.ssm_norm);
    return dn;
}

void Q4Weights::setup_host_exps(const MoeWeights& src, HostLayerExps& dst, bool pin) {
    dst.t_gate = src.gate_exps->type;
    dst.t_up = src.up_exps->type;
    dst.t_down = src.down_exps->type;
    if (!cpu::expert_type_supported(dst.t_gate) || !cpu::expert_type_supported(dst.t_up) ||
        !cpu::expert_type_supported(dst.t_down)) {
        throw std::runtime_error("CUDA qwen4exp: CPU expert kernel does not support this quant type");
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

void Q4Weights::alloc_borrow_arena(const Qwen4ExpModel& m, const OffloadPlan& plan) {
    if (!plan.borrow_prefill_scratch || plan.borrow_layers <= 0 || plan.slots_per_layer <= 0 || plan.resident) return;
    const uint32_t nl = m.hp().n_layer;
    const int max_bl = std::max(1, static_cast<int>(nl / 2));
    borrow_layers_ = std::min<int>(plan.borrow_layers, max_bl);
    size_t total = 0;
    while (true) {
        total = 0;
        const uint32_t first = nl - static_cast<uint32_t>(borrow_layers_);
        for (uint32_t l = first; l < nl; ++l) {
            const MoeWeights& src = m.moe_weights(l);
            total += q4_align256(static_cast<size_t>(plan.slots_per_layer) * bytes_per_expert(src.gate_exps));
            total += q4_align256(static_cast<size_t>(plan.slots_per_layer) * bytes_per_expert(src.up_exps));
            total += q4_align256(static_cast<size_t>(plan.slots_per_layer) * bytes_per_expert(src.down_exps));
        }
        if (total >= plan.prefill_pool_bytes || borrow_layers_ >= max_bl) break;
        ++borrow_layers_;
    }
    std::vector<size_t> layer(nl);
    for (uint32_t l = 0; l < nl; ++l) {
        const MoeWeights& src = m.moe_weights(l);
        layer[l] = q4_align256(static_cast<size_t>(plan.slots_per_layer) * bytes_per_expert(src.gate_exps)) +
                   q4_align256(static_cast<size_t>(plan.slots_per_layer) * bytes_per_expert(src.up_exps)) +
                   q4_align256(static_cast<size_t>(plan.slots_per_layer) * bytes_per_expert(src.down_exps));
    }
    // Layers behind the prefill part join the block as far as a loan needs them (cache_rule/lend_block.h): only their
    // cached experts are lost and refill by misses
    block_ = plan_lend_block(layer, borrow_layers_, plan.lend_bytes, static_cast<int>(nl));
    if (block_.total_bytes > 0) {
        borrow_arena_.alloc(block_.total_bytes);
        total_bytes_ += block_.total_bytes;
    }
}

void Q4Weights::upload_rope(uint32_t rope_dims, float rope_base, DevBuf& out_freq, float& out_mscale) {
    const int half = static_cast<int>(rope_dims / 2);
    const rope::YarnTable& yarn = rope::yarn_active(rope_base);
    out_mscale = yarn.mscale;
    std::vector<double> inv_freq(half);
    for (int i = 0; i < half; ++i) {
        const double mul = (i < rope::YARN_PAIRS) ? yarn.mul[i] : 1.0;
        inv_freq[i] = std::pow(static_cast<double>(rope_base), -2.0 * i / static_cast<double>(rope_dims)) * mul;
    }
    const size_t bytes = inv_freq.size() * sizeof(double);
    if (uint8_t* p = arena_take(bytes)) {
        out_freq.bind(p, bytes);
    } else {
        out_freq.alloc(bytes);
        total_bytes_ += bytes;
    }
    cuda_check(cudaMemcpy(out_freq.raw(), inv_freq.data(), bytes, cudaMemcpyHostToDevice), "q4 upload_rope");
}

void Q4Weights::upload_mtp(const MtpHead& src, uint32_t rope_dims) {
    mtp_.n_expert = src.n_expert;
    mtp_.n_used = src.n_used;
    mtp_.eh_proj = upload_mat(*src.eh_proj);
    mtp_.enorm = upload_f32(*src.enorm);
    mtp_.hnorm = upload_f32(*src.hnorm);
    mtp_.gr_head = upload_gr(src.gr_head);
    Q4DevLayer& dl = mtp_.layer;
    dl.is_qsa = true;
    dl.gr_attn = upload_gr(src.L.gr_attn);
    dl.gr_ffn = upload_gr(src.L.gr_ffn);
    dl.qsa = upload_qsa(src.L);
    dl.moe.router = upload_mat(*src.L.router);
    dl.moe.gate_exps = upload_mat(*src.L.gate_exps);
    dl.moe.up_exps = upload_mat(*src.L.up_exps);
    dl.moe.down_exps = upload_mat(*src.L.down_exps);
    dl.moe.shexp_gate_inp = upload_f32(*src.L.shexp_gate_inp);
    dl.moe.shexp_gate = upload_mat(*src.L.shexp_gate);
    dl.moe.shexp_up = upload_mat(*src.L.shexp_up);
    dl.moe.shexp_down = upload_mat(*src.L.shexp_down);
    upload_rope(rope_dims, src.rope_base, mtp_.rope_inv_freq, mtp_.rope_mscale);
    has_mtp_ = true;
}

Q4Weights::Q4Weights(const Qwen4ExpModel& m, const MtpHead* mtp, const OffloadPlan& plan, const Q4SeqLayout* kv_layout)
    : slots_per_layer_(plan.slots_per_layer), n_layers_(m.hp().n_layer), resident_(plan.resident) {
    const Hparams& h = m.hp();
    seed_ = ExpertSeed(!plan.resident, backend::ExpertLayout::uniform(h.n_layer, h.n_expert), plan.profile_path,
                       "CUDA experts");
    alloc_borrow_arena(m, plan);
    start_slot_pool(m, plan, h.n_layer - static_cast<uint32_t>(block_.units()), kv_layout);
    alloc_weight_arena(m, mtp, plan);
    tok_embd_ = plan.host_embd ? upload_mat_mapped(*m.tok_embd()) : upload_mat(*m.tok_embd());
    output_ = upload_mat(*m.output());
    gr_head_ = upload_gr(m.gr_head());
    const Layer& pl = m.layers()[h.ple_layer];
    ple_.key = upload_mat(*pl.ple_key);
    ple_.value = upload_mat(*pl.ple_value);
    ple_.conv1d = upload_f32(*pl.ple_conv1d);
    ple_.norm_key = upload_f32(*pl.ple_norm_key);
    ple_.norm_query = upload_f32(*pl.ple_norm_query);
    ple_.norm_conv = upload_f32(*pl.ple_norm_conv);

    const uint32_t borrow_first = h.n_layer - static_cast<uint32_t>(block_.units());
    const auto moe_of = [&m](uint32_t l) -> const MoeWeights& { return m.moe_weights(l); };
    PinSet pins = choose_pins(h.n_layer, moe_of, seed_, plan.tier_pin_bytes());
    const std::vector<bool> pin_set = pins.held;

    layers_.reserve(h.n_layer);
    for (uint32_t l = 0; l < h.n_layer; ++l) {
        const Layer& src = m.layers()[l];
        Q4DevLayer dl;
        dl.is_qsa = h.is_qsa(l);
        dl.gr_attn = upload_gr(src.gr_attn);
        dl.gr_ffn = upload_gr(src.gr_ffn);
        if (dl.is_qsa) {
            dl.qsa = upload_qsa(src);
        } else {
            dl.dn = upload_dn(src);
        }
        dl.moe.router = upload_mat(*src.router);
        if (resident_) {
            dl.moe.gate_exps = upload_mat(*src.gate_exps);
            dl.moe.up_exps = upload_mat(*src.up_exps);
            dl.moe.down_exps = upload_mat(*src.down_exps);
        } else {
            if (slot_pool_ && l < slot_pool_layers_) {
                upload_exps_pool(m.moe_weights(l), dl.moe, l);
            } else if (block_.units() > 0 && l >= borrow_first && borrow_arena_.raw()) {
                uint8_t* base = borrow_arena_.as<uint8_t>();
                size_t borrow_off = block_.offset_of(static_cast<int>(l));
                auto take = [&](const TensorInfo& ti) {
                    uint8_t* p = base + borrow_off;
                    borrow_off += q4_align256(static_cast<size_t>(slots_per_layer_) * bytes_per_expert(&ti));
                    return upload_exps_slice(ti, slots_per_layer_, p, l);
                };
                dl.moe.gate_exps = take(*src.gate_exps);
                dl.moe.up_exps = take(*src.up_exps);
                dl.moe.down_exps = take(*src.down_exps);
            } else {
                dl.moe.gate_exps = upload_exps_arena(*src.gate_exps, slots_per_layer_, l);
                dl.moe.up_exps = upload_exps_arena(*src.up_exps, slots_per_layer_, l);
                dl.moe.down_exps = upload_exps_arena(*src.down_exps, slots_per_layer_, l);
            }
            setup_host_exps(m.moe_weights(l), dl.host_exps, pin_set[l]);
            drop_q4_layer_exps(m.gguf(), src, pin_set[l]);
        }
        dl.moe.shexp_gate_inp = upload_f32(*src.shexp_gate_inp);
        dl.moe.shexp_gate = upload_mat(*src.shexp_gate);
        dl.moe.shexp_up = upload_mat(*src.shexp_up);
        dl.moe.shexp_down = upload_mat(*src.shexp_down);
        layers_.push_back(std::move(dl));
    }
    if (plan.mtp_enabled && mtp) upload_mtp(*mtp, h.rope_dims);
    upload_rope(h.rope_dims, h.rope_base, rope_inv_freq_, rope_mscale_);
    upload_stage_.reset();
    finish_host_tier(m, mtp, plan, std::move(pins), pin_set);
}

void Q4Weights::finish_host_tier(const Qwen4ExpModel& m, const MtpHead* mtp, const OffloadPlan& plan, PinSet pins,
                                 const std::vector<bool>& pin_set) {
    const bool all_pinned = std::find(pin_set.begin(), pin_set.end(), false) == pin_set.end();
    drop_q4_gguf(m, mtp, resident_ || (plan.pin_experts && all_pinned), plan.mtp_enabled);
    if (resident_ || !plan.pin_experts) return;
    start_host_tier(
        tier_, std::move(pins), seed_, [&m](uint32_t l) -> const MoeWeights& { return m.moe_weights(l); },
        [this](uint32_t l) -> HostLayerExps& { return layers_[l].host_exps; },
        static_cast<int64_t>(backend::free_ram_bytes()));
}

void Q4Weights::ram_tick(bool idle, bool copies_idle) { tier_.tick(idle, copies_idle); }

}  // namespace tona::cuda
