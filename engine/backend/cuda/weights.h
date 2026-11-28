// Resident GPU weight storage for qwen35moe on CUDA. Small 1D/conv tensors are dequantized to F32 once at load.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "backend/cuda/device.h"
#include "model/qwen35moe.h"

namespace tona::cuda {

struct DevMat {
    DevBuf buf;
    uint32_t type = 0;
    int64_t k = 0;
    int64_t out_rows = 0;
    int64_t row_bytes = 0;
    int64_t exp_bytes = 0;

    const uint8_t* ptr() const { return buf.as<uint8_t>(); }
};

struct DevDeltaNet {
    DevMat qkv, gate, beta, alpha, ssm_out;
    DevBuf conv1d;    // [ch, K] f32
    DevBuf dt_bias;   // [v_heads] f32
    DevBuf a_log;     // [v_heads] f32
    DevBuf ssm_norm;  // [head_dim] f32
};

struct DevAttn {
    DevMat q, k, v, o;
    DevBuf q_norm;  // [head_dim] f32
    DevBuf k_norm;  // [head_dim] f32
};

struct DevMoe {
    DevMat router;
    DevMat gate_exps, up_exps, down_exps;
    DevBuf shexp_gate_inp;  // [d] f32
    DevMat shexp_gate, shexp_up, shexp_down;
};

struct DevLayer {
    Qwen35LayerKind kind = Qwen35LayerKind::DeltaNet;
    DevBuf attn_norm;       // [d] f32
    DevBuf post_attn_norm;  // [d] f32
    DevDeltaNet dn;
    DevAttn attn;
    DevMoe moe;
};

class Weights {
public:
    explicit Weights(const Qwen35MoeModel& m);

    const DevMat& tok_embd() const { return tok_embd_; }
    const DevBuf& output_norm() const { return output_norm_; }
    const DevMat& output() const { return output_; }
    const std::vector<DevLayer>& layers() const { return layers_; }
    const double* rope_inv_freq() const { return rope_inv_freq_.as<double>(); }
    float rope_mscale() const { return rope_mscale_; }
    size_t total_bytes() const { return total_bytes_; }

private:
    DevMat upload_mat(const TensorInfo& t);
    DevBuf upload_f32(const TensorInfo& t);

    DevMat tok_embd_;
    DevBuf output_norm_;
    DevMat output_;
    std::vector<DevLayer> layers_;
    DevBuf rope_inv_freq_;
    float rope_mscale_ = 1.0f;
    size_t total_bytes_ = 0;
};

}  // namespace tona::cuda
