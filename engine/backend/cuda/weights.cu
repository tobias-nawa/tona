#include <cmath>
#include <stdexcept>
#include <vector>

#include "backend/cuda/weights.h"
#include "backend/rope_yarn.h"
#include "model/quant.h"

namespace tona::cuda {

DevMat Weights::upload_mat(const TensorInfo& t) {
    DevMat dm;
    dm.type = t.type;
    dm.k = static_cast<int64_t>(t.dims[0]);
    dm.out_rows = static_cast<int64_t>(t.dims[1]);
    dm.row_bytes = type_row_bytes(t.type, dm.k);
    dm.exp_bytes = (t.dims.size() >= 3) ? static_cast<int64_t>(bytes_per_expert(&t)) : 0;
    dm.buf.alloc(t.bytes);
    cuda_check(cudaMemcpy(dm.buf.raw(), t.data, t.bytes, cudaMemcpyHostToDevice), "upload_mat");
    total_bytes_ += t.bytes;
    return dm;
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

Weights::Weights(const Qwen35MoeModel& m) {
    const Qwen35Hparams& h = m.hp();
    tok_embd_ = upload_mat(*m.tok_embd());
    output_norm_ = upload_f32(*m.output_norm());
    output_ = upload_mat(*m.output());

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
        dl.moe.gate_exps = upload_mat(*src.moe.gate_exps);
        dl.moe.up_exps = upload_mat(*src.moe.up_exps);
        dl.moe.down_exps = upload_mat(*src.moe.down_exps);
        dl.moe.shexp_gate_inp = upload_f32(*src.moe.shexp_gate_inp);
        dl.moe.shexp_gate = upload_mat(*src.moe.shexp_gate);
        dl.moe.shexp_up = upload_mat(*src.moe.shexp_up);
        dl.moe.shexp_down = upload_mat(*src.moe.shexp_down);
        layers_.push_back(std::move(dl));
    }

    const int half = static_cast<int>(h.rope_dims / 2);
    const rope::YarnTable& yarn = rope::yarn_active(h.rope_base);
    rope_mscale_ = yarn.mscale;
    std::vector<double> inv_freq(half);
    for (int i = 0; i < half; ++i) {
        const double mul = (i < rope::YARN_PAIRS) ? yarn.mul[i] : 1.0;
        inv_freq[i] = std::pow(static_cast<double>(h.rope_base), -2.0 * i / static_cast<double>(h.rope_dims)) * mul;
    }
    rope_inv_freq_.alloc(inv_freq.size() * sizeof(double));
    cuda_check(cudaMemcpy(rope_inv_freq_.raw(), inv_freq.data(), rope_inv_freq_.bytes(), cudaMemcpyHostToDevice),
               "upload_rope");
    total_bytes_ += rope_inv_freq_.bytes();
}

}  // namespace tona::cuda
