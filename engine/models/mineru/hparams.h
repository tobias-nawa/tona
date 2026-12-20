// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Hyperparameters and tensor bindings of the MinerU 2.5 Pro GGUF pair: the text model (arch "qwen2vl") and the vision
// projector (arch "clip", projector type "qwen2vl_merger"), both as written by llama.cpp's converter.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "gguf/gguf.h"

namespace tona::mineru {

struct TextHparams {
    int n_layer = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int n_ctx = 0;
    int n_vocab = 0;
    float rms_eps = 0.0f;
    float rope_base = 0.0f;
    std::array<int, 3> mrope_sections{};  // time, height, width; the sum is head_dim / 2
};

struct VisionHparams {
    int n_layer = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;
    int head_dim = 0;
    int patch = 0;
    int merge = 2;     // spatial merge: 2 x 2 patches become one language-model token
    int temporal = 2;  // Qwen2-VL stacks two frames per patch; a still image repeats its frame
    int proj_dim = 0;  // width of the language model
    float ln_eps = 0.0f;
    float rope_base = 10000.0f;  // Qwen2VLVisionConfig default (config.json of the model does not override it)
    std::array<float, 3> mean{};
    std::array<float, 3> stddev{};
};

struct TextLayerWeights {
    const TensorInfo *attn_norm = nullptr, *q = nullptr, *q_bias = nullptr, *k = nullptr, *k_bias = nullptr,
                     *v = nullptr, *v_bias = nullptr, *o = nullptr;
    const TensorInfo *ffn_norm = nullptr, *gate = nullptr, *up = nullptr, *down = nullptr;
};

struct TextWeights {
    const TensorInfo* tok_embd = nullptr;  // also the output projection (tied)
    const TensorInfo* out_norm = nullptr;
    std::vector<TextLayerWeights> layers;
};

struct VisionLayerWeights {
    const TensorInfo *ln1_w = nullptr, *ln1_b = nullptr, *q = nullptr, *q_b = nullptr, *k = nullptr, *k_b = nullptr,
                     *v = nullptr, *v_b = nullptr, *out = nullptr, *out_b = nullptr;
    const TensorInfo *ln2_w = nullptr, *ln2_b = nullptr, *up = nullptr, *up_b = nullptr, *down = nullptr,
                     *down_b = nullptr;
};

struct VisionWeights {
    std::array<const TensorInfo*, 2> patch_embd{};  // one kernel per frame of the temporal pair
    std::vector<VisionLayerWeights> layers;
    const TensorInfo *post_ln_w = nullptr, *post_ln_b = nullptr;  // LayerNorm in front of the merger
    const TensorInfo *mm0_w = nullptr, *mm0_b = nullptr, *mm2_w = nullptr, *mm2_b = nullptr;
};

// Each reader throws std::runtime_error with a plain message when the file is not what the engine expects.
TextHparams read_text_hparams(const Gguf& text);
VisionHparams read_vision_hparams(const Gguf& mmproj);

// A projector that does not output the width of the language model belongs to another model.
void check_pair(const TextHparams& t, const VisionHparams& v);

TextWeights bind_text(const Gguf& text, const TextHparams& hp);
VisionWeights bind_vision(const Gguf& mmproj, const VisionHparams& hp);

}  // namespace tona::mineru
