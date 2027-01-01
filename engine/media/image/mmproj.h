// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The vision tower of a model: the published `mmproj` GGUF (general.architecture "clip"). Supports four projector
// families: qwen3vl_merger (Qwen3.5 / Qwen3.8), inkling2v (Inkling 2 Mini), pixtral (Ministral 3 14B), and
// nemotron_omni (Nemotron 3.5 Bolt). Any other projector fails at load with its name.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "gguf/gguf.h"

namespace tona::vision {

enum class ProjectorKind {
    Qwen3VlMerger,
    Inkling2v,
    Pixtral,
    NemotronOmni,
};

struct TowerDims {
    ProjectorKind kind = ProjectorKind::Qwen3VlMerger;
    int n_layer = 0, n_embd = 0, n_head = 0, n_ff = 0;
    int patch = 0, merge = 2;
    int proj_dim = 0;            // width of the rows handed to the language model (its hidden size)
    int pos_grid = 0;            // learned position table is pos_grid x pos_grid (0 when absent)
    int n_registers = 0;         // class/register tokens prepended before patches (0, 1, or 10)
    int preproc_image_size = 0;  // pixtral optional longest-edge cap (e.g. 1540)
    int image_min_pixels = 0;    // nemotron_omni optional minimum pixel count
    int image_max_pixels = 0;    // nemotron_omni optional maximum pixel count
    float eps = 1e-6f;
    float mean[3] = {0.5f, 0.5f, 0.5f}, stdev[3] = {0.5f, 0.5f, 0.5f};
    int head_dim() const { return n_embd / n_head; }
};

struct TowerLayer {
    const TensorInfo* ln1_w = nullptr;
    const TensorInfo* ln1_b = nullptr;  // null for pixtral (RMSNorm)
    // Fused qkv (qwen3vl_merger) or separate q/k/v (inkling2v, pixtral, nemotron_omni)
    const TensorInfo* qkv_w = nullptr;
    const TensorInfo* qkv_b = nullptr;
    const TensorInfo* q_w = nullptr;
    const TensorInfo* q_b = nullptr;
    const TensorInfo* k_w = nullptr;
    const TensorInfo* k_b = nullptr;
    const TensorInfo* v_w = nullptr;
    const TensorInfo* v_b = nullptr;
    const TensorInfo* out_w = nullptr;
    const TensorInfo* out_b = nullptr;
    const TensorInfo* ls1_w = nullptr;  // optional layer scale 1 (inkling2v)
    const TensorInfo* ln2_w = nullptr;
    const TensorInfo* ln2_b = nullptr;   // null for pixtral (RMSNorm)
    const TensorInfo* gate_w = nullptr;  // pixtral SwiGLU gate projection
    const TensorInfo* up_w = nullptr;
    const TensorInfo* up_b = nullptr;
    const TensorInfo* down_w = nullptr;
    const TensorInfo* down_b = nullptr;
    const TensorInfo* ls2_w = nullptr;  // optional layer scale 2 (inkling2v)
};

class Mmproj {
public:
    // Throws std::runtime_error naming the missing key or tensor, or the shape that does not fit
    explicit Mmproj(const std::string& path);

    const TowerDims& dims() const { return dims_; }
    ProjectorKind kind() const { return dims_.kind; }
    const std::string& projector() const { return projector_; }
    const std::vector<TowerLayer>& layers() const { return layers_; }
    const Gguf& gguf() const { return *gguf_; }
    // Bytes of all tensors: what a resident tower costs, what streaming moves per image
    uint64_t weight_bytes() const;

    // Patch embedding, optional temporal slice (qwen3vl), bias, position table, class/register tokens, pre-norm
    const TensorInfo *patch0 = nullptr, *patch1 = nullptr, *patch_b = nullptr, *pos = nullptr;
    const TensorInfo *class_embd = nullptr, *class_pos_embd = nullptr;
    const TensorInfo *pre_ln_w = nullptr, *pre_ln_b = nullptr, *img_break = nullptr;
    // Post-norm and projector MLP weights (populated per projector kind)
    const TensorInfo *post_ln_w = nullptr, *post_ln_b = nullptr;
    const TensorInfo *mm_input_norm = nullptr, *mm_patch_merger = nullptr;
    const TensorInfo *mm0_w = nullptr, *mm0_b = nullptr;
    const TensorInfo *mm1_w = nullptr, *mm1_b = nullptr;
    const TensorInfo *mm2_w = nullptr, *mm2_b = nullptr;
    const TensorInfo *mm_mlp0_w = nullptr, *mm_mlp1_w = nullptr, *mm_mlp3_w = nullptr;

private:
    void read_dims();
    void read_projector_dims();
    void bind();
    void bind_pos();
    void bind_qwen();
    void bind_inkling2v();
    void bind_pixtral();
    void bind_nemotron_omni();
    const TensorInfo* need(const std::string& name, const std::vector<uint64_t>& dims) const;
    const TensorInfo* optional(const std::string& name, const std::vector<uint64_t>& dims) const;

    std::unique_ptr<Gguf> gguf_;
    std::string projector_;
    TowerDims dims_;
    std::vector<TowerLayer> layers_;
};

}  // namespace tona::vision
