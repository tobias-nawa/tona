// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The device memory each stage of the Inkling load takes, read from cudaMemGetInfo after the stage: the plan's
// estimates are checked against these (printed under TONA_CUDA_ALLOC_CHECK).
#pragma once

#include <cuda_runtime.h>

#include <string>

#include "backends/cuda/device.h"

namespace tona::cuda {

class IkMemStages {
public:
    IkMemStages() : last_(free_now()), last_buf_(dev_live_bytes().load()) {}
    // `planned`: the bytes the plan counts for this stage, printed beside the measured ones
    void mark(const char* stage, size_t planned) {
        const size_t f = free_now();
        text_ += std::string(text_.empty() ? "" : ", ") + stage + " " +
                 std::to_string((last_ > f ? last_ - f : 0) >> 20) + " MiB (plan " + std::to_string(planned >> 20) +
                 ")";
        const int64_t b = dev_live_bytes().load();
        text_ += ", of it buffers " + std::to_string((b - last_buf_) >> 20);
        last_ = f, last_buf_ = b;
    }
    const std::string& text() const { return text_; }

private:
    static size_t free_now() {
        size_t f = 0, t = 0;
        (void)cudaMemGetInfo(&f, &t);
        return f;
    }
    size_t last_;
    int64_t last_buf_;
    std::string text_;
};

}  // namespace tona::cuda
