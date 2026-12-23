// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The device memory each stage of the Inkling load takes, read from cudaMemGetInfo after the stage: the plan's
// estimates are checked against these (printed under TONA_CUDA_ALLOC_CHECK).
#pragma once

#include <cuda_runtime.h>

#include <string>

namespace tona::cuda {

class IkMemStages {
public:
    IkMemStages() : last_(free_now()) {}
    void mark(const char* stage) {
        const size_t f = free_now();
        text_ += std::string(text_.empty() ? "" : ", ") + stage + " " +
                 std::to_string((last_ > f ? last_ - f : 0) >> 20) + " MiB";
        last_ = f;
    }
    const std::string& text() const { return text_; }

private:
    static size_t free_now() {
        size_t f = 0, t = 0;
        (void)cudaMemGetInfo(&f, &t);
        return f;
    }
    size_t last_;
    std::string text_;
};

}  // namespace tona::cuda
