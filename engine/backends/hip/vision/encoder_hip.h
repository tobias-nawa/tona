// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP encoder of the Qwen3-VL tower on the reference GPU (gfx1200): the same computation as encode_ref (encoder_ref.h),
// with F32 activations and the weights in their stored type (F32, F16 or BF16). Patch embedding and position rows come
// from the CPU functions of the reference (a few GFLOP at most); everything from the first LayerNorm on runs on the
// GPU. No architecture identifiers: it reads only the dimensions of the tower.
#pragma once

#include <memory>
#include <vector>

#include "media/image/gpu/tower_placement.h"
#include "media/image/image_encoder.h"

namespace tona::vision {

class HipEncoder final : public ImageEncoder {
public:
    explicit HipEncoder(const Mmproj& tower, TowerPlacement where = TowerPlacement::Resident);
    ~HipEncoder() override;
    HipEncoder(const HipEncoder&) = delete;
    HipEncoder& operator=(const HipEncoder&) = delete;

    // Rows for the language model: plan.tokens() x dims.proj_dim floats
    std::vector<float> encode(const Image& resized, const Plan& plan) override;
    // Streamed placement: the matrices and the workspace of the next encode calls come from this range (lent by the
    // backend, tower_vram(...).lent() bytes) instead of an allocation; null: allocate
    void set_scratch(void* base, size_t bytes) override;
    // Bytes of VRAM held between two images
    size_t resident_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tona::vision
