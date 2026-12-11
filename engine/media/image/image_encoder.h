// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the server needs from an image encoder: rows for the language model from the resized pixels and their plan.
// Implemented by the HIP tower encoder (encoder_hip.h) and by the CPU reference (CpuEncoder, used by tests).
// GPU image encoders register in core/registry.h (add_vision / create_vision).
#pragma once

#include <vector>

#include "media/image/encoder_ref.h"

namespace tona::vision {

class ImageEncoder {
public:
    virtual ~ImageEncoder() = default;
    // plan.tokens() x proj_dim floats; called from the engine thread only
    virtual std::vector<float> encode(const Image& resized, const Plan& plan) = 0;
};

class CpuEncoder final : public ImageEncoder {
public:
    explicit CpuEncoder(const Mmproj& tower) : tower_(tower) {}
    std::vector<float> encode(const Image& resized, const Plan& plan) override {
        return encode_ref(tower_, resized, plan);
    }

private:
    const Mmproj& tower_;
};

}  // namespace tona::vision
