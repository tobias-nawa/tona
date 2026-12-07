// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The vision tower of a model: the published `mmproj` GGUF (general.architecture "clip"). One projector family per
// loader variant; this one reads `qwen3vl_merger` (Qwen3.5 / Qwen3.8 ViT: patch 16, 2 x 2 merge, learned positions,
// 2D rotary attention). A tower of another family fails at load with its projector name; it does not guess.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "gguf/gguf.h"

namespace tona::vision {

struct TowerDims {
    int n_layer = 0, n_embd = 0, n_head = 0, n_ff = 0;
    int patch = 0, merge = 2;
    int proj_dim = 0;  // width of the rows handed to the language model (its hidden size)
    int pos_grid = 0;  // the learned position table is pos_grid x pos_grid
    float eps = 1e-6f;
    float mean[3] = {0.5f, 0.5f, 0.5f}, stdev[3] = {0.5f, 0.5f, 0.5f};
    int head_dim() const { return n_embd / n_head; }
};

struct TowerLayer {
    const TensorInfo *ln1_w, *ln1_b, *qkv_w, *qkv_b, *out_w, *out_b, *ln2_w, *ln2_b, *up_w, *up_b, *down_w, *down_b;
};

class Mmproj {
public:
    // Throws std::runtime_error naming the missing key or tensor, or the shape that does not fit
    explicit Mmproj(const std::string& path);

    const TowerDims& dims() const { return dims_; }
    const std::string& projector() const { return projector_; }
    const std::vector<TowerLayer>& layers() const { return layers_; }
    const Gguf& gguf() const { return *gguf_; }
    // Bytes of all tensors: what a resident tower costs, what streaming moves per image
    uint64_t weight_bytes() const;

    // Patch embedding: two 16 x 16 x 3 kernels (the two temporal slices), bias and the position table
    const TensorInfo *patch0 = nullptr, *patch1 = nullptr, *patch_b = nullptr, *pos = nullptr;
    // Final LayerNorm and the merger MLP (4 * n_embd -> 4 * n_embd -> proj_dim)
    const TensorInfo *post_ln_w = nullptr, *post_ln_b = nullptr, *mm0_w = nullptr, *mm0_b = nullptr, *mm2_w = nullptr,
                     *mm2_b = nullptr;

private:
    void read_dims();
    void bind();
    const TensorInfo* need(const std::string& name, const std::vector<uint64_t>& dims) const;

    std::unique_ptr<Gguf> gguf_;
    std::string projector_;
    TowerDims dims_;
    std::vector<TowerLayer> layers_;
};

}  // namespace tona::vision
