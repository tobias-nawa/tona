// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "backends/cuda/weights.h"
#include "cpu/experts/experts.h"
#include "gguf/quant.h"
#include "models/rope_yarn.h"

namespace tona::cuda {

namespace {

size_t align256(size_t v) { return (v + 255) & ~size_t{255}; }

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

DevMat Weights::upload_mat(const TensorInfo& t) {
    DevMat dm;
    dm.type = t.type;
    dm.k = static_cast<int64_t>(t.dims[0]);
    dm.out_rows = static_cast<int64_t>(t.dims[1]);
    dm.row_bytes = type_row_bytes(t.type, dm.k);
    dm.exp_bytes = (t.dims.size() >= 3) ? static_cast<int64_t>(bytes_per_expert(&t)) : 0;
    dm.buf.alloc(t.bytes);
    cuda_memcpy_h2d(dm.buf.raw(), t.data, t.bytes, upload_stage_, "upload_mat");
    total_bytes_ += t.bytes;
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

DevMat Weights::upload_exps_arena(const TensorInfo& t, int slots) {
    DevMat dm;
    dm.type = t.type;
    dm.k = static_cast<int64_t>(t.dims[0]);
    dm.out_rows = static_cast<int64_t>(t.dims[1]);
    dm.row_bytes = type_row_bytes(t.type, dm.k);
    dm.exp_bytes = static_cast<int64_t>(bytes_per_expert(&t));
    const size_t arena_bytes = static_cast<size_t>(slots) * static_cast<size_t>(dm.exp_bytes);
    if (arena_bytes > 0) {
        dm.buf.alloc(arena_bytes);
        cuda_memcpy_h2d(dm.buf.raw(), t.data, arena_bytes, upload_stage_, "upload_exps_arena");
        total_bytes_ += arena_bytes;
    }
    return dm;
}

DevMat Weights::upload_exps_slice(const TensorInfo& t, int slots, uint8_t* dst) {
    DevMat dm;
    dm.type = t.type;
    dm.k = static_cast<int64_t>(t.dims[0]);
    dm.out_rows = static_cast<int64_t>(t.dims[1]);
    dm.row_bytes = type_row_bytes(t.type, dm.k);
    dm.exp_bytes = static_cast<int64_t>(bytes_per_expert(&t));
    dm.ext_ptr = dst;
    const size_t arena_bytes = static_cast<size_t>(slots) * static_cast<size_t>(dm.exp_bytes);
    if (arena_bytes > 0 && dst) {
        cuda_memcpy_h2d(dst, t.data, arena_bytes, upload_stage_, "upload_exps_slice");
    }
    return dm;
}

void Weights::alloc_borrow_arena(const Qwen35MoeModel& m, const OffloadPlan& plan) {
    if (!plan.borrow_prefill_scratch || plan.borrow_layers <= 0 || plan.slots_per_layer <= 0 || plan.resident) return;
    const uint32_t nl = m.hp().n_layer;
    borrow_layers_ = std::min<int>(plan.borrow_layers, static_cast<int>(nl));
    size_t total = 0;
    const uint32_t first = nl - static_cast<uint32_t>(borrow_layers_);
    for (uint32_t l = first; l < nl; ++l) {
        const MoeWeights& src = m.layers()[l].moe;
        total += align256(static_cast<size_t>(plan.slots_per_layer) * bytes_per_expert(src.gate_exps));
        total += align256(static_cast<size_t>(plan.slots_per_layer) * bytes_per_expert(src.up_exps));
        total += align256(static_cast<size_t>(plan.slots_per_layer) * bytes_per_expert(src.down_exps));
    }
    if (total > 0) {
        borrow_arena_.alloc(total);
        total_bytes_ += total;
    }
}

DevBuf Weights::upload_f32(const TensorInfo& t) {
    const size_t n = static_cast<size_t>(t.elements());
    std::vector<float> host(n);
    const int64_t k = static_cast<int64_t>(t.dims[0]);
    dequantize_rows(t.type, t.data, 0, static_cast<int64_t>(n) / k, k, host.data());
    DevBuf b(n * sizeof(float));
    cuda_check(cudaMemcpy(b.raw(), host.data(), b.bytes(), cudaMemcpyHostToDevice), "upload_f32");
    total_bytes_ += b.bytes();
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
        dst.pin_gate.alloc(src.gate_exps->bytes);
        dst.pin_up.alloc(src.up_exps->bytes);
        dst.pin_down.alloc(src.down_exps->bytes);
        std::memcpy(dst.pin_gate.as<uint8_t>(), src.gate_exps->data, src.gate_exps->bytes);
        std::memcpy(dst.pin_up.as<uint8_t>(), src.up_exps->data, src.up_exps->bytes);
        std::memcpy(dst.pin_down.as<uint8_t>(), src.down_exps->data, src.down_exps->bytes);
        dst.gate = dst.pin_gate.as<uint8_t>();
        dst.up = dst.pin_up.as<uint8_t>();
        dst.down = dst.pin_down.as<uint8_t>();
        pinned_bytes_ += src.gate_exps->bytes + src.up_exps->bytes + src.down_exps->bytes;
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

Weights::Weights(const Qwen35MoeModel& m, const OffloadPlan& plan)
    : slots_per_layer_(plan.slots_per_layer), resident_(plan.resident) {
    const Qwen35Hparams& h = m.hp();
    tok_embd_ = plan.host_embd ? upload_mat_mapped(*m.tok_embd()) : upload_mat(*m.tok_embd());
    output_norm_ = upload_f32(*m.output_norm());
    output_ = upload_mat(*m.output());
    alloc_borrow_arena(m, plan);
    const uint32_t borrow_first = h.n_layer - static_cast<uint32_t>(borrow_layers_);
    size_t borrow_off = 0;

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
        if (resident_) {
            dl.moe.gate_exps = upload_mat(*src.moe.gate_exps);
            dl.moe.up_exps = upload_mat(*src.moe.up_exps);
            dl.moe.down_exps = upload_mat(*src.moe.down_exps);
        } else {
            if (borrow_layers_ > 0 && l >= borrow_first && borrow_arena_.raw()) {
                uint8_t* base = borrow_arena_.as<uint8_t>();
                auto take = [&](const TensorInfo& ti) {
                    uint8_t* p = base + borrow_off;
                    borrow_off += align256(static_cast<size_t>(slots_per_layer_) * bytes_per_expert(&ti));
                    return upload_exps_slice(ti, slots_per_layer_, p);
                };
                dl.moe.gate_exps = take(*src.moe.gate_exps);
                dl.moe.up_exps = take(*src.moe.up_exps);
                dl.moe.down_exps = take(*src.moe.down_exps);
            } else {
                dl.moe.gate_exps = upload_exps_arena(*src.moe.gate_exps, slots_per_layer_);
                dl.moe.up_exps = upload_exps_arena(*src.moe.up_exps, slots_per_layer_);
                dl.moe.down_exps = upload_exps_arena(*src.moe.down_exps, slots_per_layer_);
            }
            setup_host_exps(src.moe, dl.host_exps, plan.pin_experts);
            drop_layer_exps(m.gguf(), src.moe, plan.pin_experts);
        }
        dl.moe.shexp_gate_inp = upload_f32(*src.moe.shexp_gate_inp);
        dl.moe.shexp_gate = upload_mat(*src.moe.shexp_gate);
        dl.moe.shexp_up = upload_mat(*src.moe.shexp_up);
        dl.moe.shexp_down = upload_mat(*src.moe.shexp_down);
        layers_.push_back(std::move(dl));
    }
    if (plan.mtp_enabled && h.n_mtp > 0) upload_mtp(m.mtp());
    upload_rope_table(h, rope_inv_freq_, rope_mscale_, total_bytes_);
    upload_stage_.reset();
    drop_uploaded_gguf(m.gguf(), resident_ || plan.pin_experts);
}

}  // namespace tona::cuda
