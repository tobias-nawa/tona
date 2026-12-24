// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA encoder of the Qwen3-VL tower: the same computation as encode_ref (encoder_ref.h) and as the HIP encoder, with
// F32 activations and the weights in their stored type (F32, F16 or BF16), one kernel source with HIP
// (media/image/gpu/tower_kernels.h). Patch embedding and position rows come from the CPU functions of the reference (a
// few GFLOP at most); everything from the first LayerNorm on runs on the GPU. No architecture identifiers: it reads
// only the dimensions of the tower.
#pragma once

#include <memory>
#include <vector>

#include "media/image/gpu/tower_placement.h"
#include "media/image/image_encoder.h"

namespace tona::vision {

class CudaEncoder final : public ImageEncoder {
public:
    explicit CudaEncoder(const Mmproj& tower, TowerPlacement where = TowerPlacement::Resident);
    ~CudaEncoder() override;
    CudaEncoder(const CudaEncoder&) = delete;
    CudaEncoder& operator=(const CudaEncoder&) = delete;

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
