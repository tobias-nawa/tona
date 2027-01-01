// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Metal vision tower encoder (qwen3vl_merger): runs the ViT blocks and 2x2 merger MLP on Apple silicon GPUs through
// unified-memory weight mappings and Metal GEMM/attention kernels (mt_layer_norm, mt_qkv_post, mt_vit_attn_<hd>,
// mt_bias_*). Plain C++ header (no Metal SDK headers), so host tests can verify the 2D rotary tables without macOS.
#pragma once

#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include "media/image/gpu/tower_placement.h"
#include "media/image/image_encoder.h"

namespace tona::vision {

// 2D rotary cos/sin tables [n][head_dim / 2] for qwen3vl_merger attention: repeated products like ggml and
// encoder_ref.cpp so the GPU encoder matches the CPU reference.
inline void qwen3vl_rotary_tables(const std::vector<PatchPos>& order, int head_dim, std::vector<float>& cos_t,
                                  std::vector<float>& sin_t) {
    const int half = head_dim / 2, quarter = head_dim / 4;
    const float scale = std::pow(10000.0f, -2.0f / float(half));
    cos_t.resize(order.size() * size_t(half));
    sin_t.resize(order.size() * size_t(half));
    for (size_t r = 0; r < order.size(); r++) {
        float ty = float(order[r].y), tx = float(order[r].x);
        for (int i = 0; i < half; i++) {
            if (i == quarter) tx = float(order[r].x), ty = float(order[r].y);
            const float theta = i < quarter ? ty : tx;
            cos_t[r * size_t(half) + size_t(i)] = std::cos(theta);
            sin_t[r * size_t(half) + size_t(i)] = std::sin(theta);
            ty *= scale, tx *= scale;
        }
    }
}

class MetalEncoder final : public ImageEncoder {
public:
    explicit MetalEncoder(const Mmproj& tower, TowerPlacement where = TowerPlacement::Streamed);
    ~MetalEncoder() override;
    MetalEncoder(const MetalEncoder&) = delete;
    MetalEncoder& operator=(const MetalEncoder&) = delete;

    std::vector<float> encode(const Image& resized, const Plan& plan) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tona::vision
