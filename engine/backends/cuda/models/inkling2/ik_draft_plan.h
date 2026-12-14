// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host helpers for Inkling-2-Mini DSpark sliding-window bounds and metadata parsing on CUDA.
// No CUDA runtime headers so they compile and are unit-tested under ctest -L unit with -DTONA_BACKEND_CUDA=OFF.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

#include "gguf/gguf.h"

namespace tona::cuda {

// First context position included in a sliding window of size `swa` before a draft block at `pos` (matches HIP
// dspark_kernels.hip, Metal dspark.metal, and CPU dflash.cpp).
inline int64_t ik_dspark_swa_start(int64_t pos, int swa) { return swa > 0 && pos + 1 > swa ? pos + 1 - swa : 0; }

// Number of cached context positions [c0..pos) visible to a draft block at `pos` under sliding window `swa`.
inline int64_t ik_dspark_swa_span(int64_t pos, int swa) {
    return swa > 0 && pos + 1 > swa ? static_cast<int64_t>(swa - 1) : pos;
}

// Reads `dflash.attention.sliding_window_pattern` from GGUF metadata, accepting both bool and integer array elements.
// When the key is absent with `swa_val > 0` and 3 layers, defaults to `{true, false, true}` (`l != 1`) to match HIP
// and Metal DSpark.
inline std::vector<bool> ik_dspark_swa_pattern(const std::map<std::string, GgufValue>& kv, int n_layer, int swa_val) {
    if (n_layer <= 0) return {};
    std::vector<bool> pat(static_cast<size_t>(n_layer), false);
    const auto it = kv.find("dflash.attention.sliding_window_pattern");
    if (it == kv.end()) {
        if (swa_val > 0 && n_layer == 3) {
            pat[0] = true;
            pat[2] = true;
        }
        return pat;
    }
    if (const auto* arr = std::get_if<GgufArray>(&it->second.v)) {
        for (size_t i = 0; i < arr->size() && i < pat.size(); ++i) {
            const auto& v = (*arr)[i].v;
            if (const auto* b = std::get_if<bool>(&v)) {
                pat[i] = *b;
            } else if (const auto* iv = std::get_if<int64_t>(&v)) {
                pat[i] = (*iv != 0);
            } else if (const auto* uv = std::get_if<uint64_t>(&v)) {
                pat[i] = (*uv != 0);
            }
        }
    }
    return pat;
}

}  // namespace tona::cuda
