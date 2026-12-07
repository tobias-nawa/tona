// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the server needs from an image encoder: rows for the language model from the resized pixels and their plan.
// Implemented by the HIP tower encoder (encoder_hip.h) and by the CPU reference (CpuEncoder, used by tests).
#pragma once

#include <functional>
#include <memory>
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

// Backend-registered GPU image encoder factory: backends register themselves in register_builtin() so tona-server
// stays free of backend-specific #ifdefs and headers.
using EncoderFactory = std::function<std::shared_ptr<ImageEncoder>(const Mmproj&, bool resident)>;
void register_encoder_factory(EncoderFactory factory);
bool has_registered_encoder();
std::shared_ptr<ImageEncoder> create_registered_encoder(const Mmproj& tower, bool resident);

}  // namespace tona::vision
