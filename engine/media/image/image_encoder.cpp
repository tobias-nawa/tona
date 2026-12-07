// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "media/image/image_encoder.h"

#include <mutex>
#include <utility>

namespace tona::vision {

namespace {

std::mutex& factory_mu() {
    static std::mutex mu;
    return mu;
}

EncoderFactory& factory_slot() {
    static EncoderFactory fn;
    return fn;
}

}  // namespace

void register_encoder_factory(EncoderFactory factory) {
    std::lock_guard<std::mutex> lock(factory_mu());
    factory_slot() = std::move(factory);
}

bool has_registered_encoder() {
    std::lock_guard<std::mutex> lock(factory_mu());
    return static_cast<bool>(factory_slot());
}

std::shared_ptr<ImageEncoder> create_registered_encoder(const Mmproj& tower, bool resident) {
    EncoderFactory fn;
    {
        std::lock_guard<std::mutex> lock(factory_mu());
        fn = factory_slot();
    }
    return fn ? fn(tower, resident) : nullptr;
}

}  // namespace tona::vision
