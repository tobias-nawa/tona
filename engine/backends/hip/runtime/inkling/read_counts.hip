// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>

#include "backends/hip/runtime/inkling/read_counts.h"

namespace tona::gpu::inkling {

void ReadCounts::init(const std::vector<DevLayer>& layers, int experts) {
    experts_ = experts;
    layer_.resize(layers.size());
    for (size_t l = 0; l < layers.size(); l++) {
        const DevExperts &gu = layers[l].gate_up, &dn = layers[l].down;
        Layer& L = layer_[l];
        L.pick_bytes = gu.bytes + dn.bytes;
        L.host.assign((size_t)experts, 0);
        // An expert is resident when its pointer lies in the VRAM block, which starts at base
        for (int e = 0; gu.host_ptrs && e < experts; e++) {
            const uint8_t* p = gu.host_ptrs[e];
            L.host[(size_t)e] = !(p >= gu.base && p < gu.vram_end);
        }
    }
    const size_t n = layers.size() * (size_t)experts;
    if (n == 0 || hipMalloc(&dev_, n * sizeof(uint32_t)) != hipSuccess) {
        dev_ = nullptr;
        return;
    }
    (void)hipMemset(dev_, 0, n * sizeof(uint32_t));
    last_.assign(n, 0);
}

ReadCounts::~ReadCounts() {
    if (dev_) (void)hipFree(dev_);
}

void ReadCounts::note_wide(int layer, const int32_t* off) {
    if (!dev_ || layer < 0 || layer >= (int)layer_.size()) return;
    const Layer& L = layer_[(size_t)layer];
    sum_.wide_passes++;
    for (int e = 0; e < experts_; e++) {
        const int rows = off[e + 1] - off[e];
        if (rows <= 0 || !L.host[(size_t)e]) continue;
        sum_.wide_host_experts++;
        wide_picks_bytes_ += (double)rows * (double)L.pick_bytes;
        wide_exact_bytes_ += (double)L.pick_bytes;
    }
}

ReadTotals ReadCounts::totals() {
    if (!dev_) return sum_;
    std::vector<uint32_t> now(last_.size());
    if (hipMemcpy(now.data(), dev_, now.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) != hipSuccess) return sum_;
    double picked_bytes = 0;
    int64_t vram = 0, host = 0;
    for (size_t l = 0; l < layer_.size(); l++)
        for (int e = 0; e < experts_; e++) {
            const size_t i = l * (size_t)experts_ + (size_t)e;
            const uint32_t d = now[i] - last_[i];  // modular: right across a wrap of the 32-bit counter
            last_[i] = now[i];
            if (layer_[l].host[(size_t)e]) {
                host += d;
                picked_bytes += (double)d * (double)layer_[l].pick_bytes;
            } else {
                vram += d;
            }
        }
    carry_vram_ += vram, carry_host_ += host, carry_picked_bytes_ += picked_bytes;
    ReadTotals t = sum_;
    t.picks_vram = carry_vram_, t.picks_host = carry_host_;
    t.host_bytes = carry_picked_bytes_ - wide_picks_bytes_ + wide_exact_bytes_;
    return t;
}

}  // namespace tona::gpu::inkling
