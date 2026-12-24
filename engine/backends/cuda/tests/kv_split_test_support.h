// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared pieces of the KV split identity tests: random data, the whole and the split copy of one cache tensor.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "backends/cuda/device.h"

namespace tona::cuda::kvtest {

inline std::mt19937 rng(11);
inline int g_failed = 0;

inline void check(bool ok, const char* what, int64_t hot) {
    if (ok) return;
    std::printf("FAIL %s (hot %lld)\n", what, static_cast<long long>(hot));
    ++g_failed;
}

inline std::vector<__half> random_half(size_t n) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<__half> v(n);
    for (auto& x : v) x = __float2half(d(rng));
    return v;
}

inline std::vector<float> random_float(size_t n) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

// One K or V tensor of a layer: the whole cache in VRAM, and the same cells split at `hot`
struct KvPair {
    DevBuf flat, hot;
    PinnedBuf cold;
    int64_t hot_cells = 0;
    size_t cell_bytes = 0;

    void make(int64_t ctx, int64_t hot_at, size_t cell, const std::vector<__half>* fill) {
        hot_at = std::min(hot_at, ctx);  // a split point past the context: everything is hot, nothing is cold
        hot_cells = hot_at;
        cell_bytes = cell;
        flat.alloc(static_cast<size_t>(ctx) * cell);
        hot.alloc(std::max<size_t>(static_cast<size_t>(hot_at) * cell, 16));
        cold.alloc_mapped(std::max<size_t>(static_cast<size_t>(ctx - hot_at) * cell, 16));
        cuda_check(cudaMemset(flat.raw(), 0, flat.bytes()), "zero flat");
        cuda_check(cudaMemset(hot.raw(), 0, hot.bytes()), "zero hot");
        std::memset(cold.as<uint8_t>(), 0, cold.bytes());
        if (fill) load(*fill);
    }
    void load(const std::vector<__half>& v) { load_raw(reinterpret_cast<const uint8_t*>(v.data()), v.size() * 2); }
    void load_raw(const uint8_t* p, size_t bytes) {
        const size_t hot_bytes = static_cast<size_t>(hot_cells) * cell_bytes;
        cuda_check(cudaMemcpy(flat.raw(), p, bytes, cudaMemcpyHostToDevice), "flat");
        cuda_check(cudaMemcpy(hot.raw(), p, hot_bytes, cudaMemcpyHostToDevice), "hot");
        std::memcpy(cold.as<uint8_t>(), p + hot_bytes, bytes - hot_bytes);
    }
    // The cache as one array again: VRAM part first, then the host part
    std::vector<uint8_t> joined(int64_t ctx) const {
        std::vector<uint8_t> out(static_cast<size_t>(ctx) * cell_bytes);
        cuda_check(
            cudaMemcpy(out.data(), hot.raw(), static_cast<size_t>(hot_cells) * cell_bytes, cudaMemcpyDeviceToHost),
            "join hot");
        std::memcpy(out.data() + static_cast<size_t>(hot_cells) * cell_bytes, cold.as<uint8_t>(),
                    out.size() - static_cast<size_t>(hot_cells) * cell_bytes);
        return out;
    }
};

inline std::vector<float> download_f(const DevBuf& b, size_t n) {
    std::vector<float> v(n);
    cuda_check(cudaMemcpy(v.data(), b.raw(), n * sizeof(float), cudaMemcpyDeviceToHost), "download");
    return v;
}

inline DevBuf upload_f(const std::vector<float>& v) {
    DevBuf b(v.size() * sizeof(float));
    cuda_check(cudaMemcpy(b.raw(), v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
    return b;
}

}  // namespace tona::cuda::kvtest
