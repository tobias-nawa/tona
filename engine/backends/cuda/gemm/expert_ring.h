// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Prefetch ring of the batched prefill: the experts of a layer that are not in VRAM slots are copied to the GPU on the
// copy stream while earlier layers compute, before the router has said which of them a chunk uses. A chunk of 1,024
// tokens uses 87 % of them, so the extra bytes are small and nothing waits for the routing result
// (research/measurements/2026-12-01-cuda-prefill-copies.md). The result of the grouped expert kernels does not depend
// on where the weights of an expert were read from, so the numbers do not change.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/weights.h"

namespace tona::cuda {

struct RingLayout {
    size_t stride = 0, up_off = 0, down_off = 0;  // bytes of one expert slot of a ring buffer and its matrix offsets
};

class ExpertRing {
public:
    ExpertRing() = default;
    ~ExpertRing();
    ExpertRing(const ExpertRing&) = delete;
    ExpertRing& operator=(const ExpertRing&) = delete;

    // n_ring buffers in `mem` (`bytes` in all, from the prefill pool); 0 switches the ring off
    void configure(int n_ring, int n_expert, const RingLayout& lay, uint8_t* mem, size_t bytes);
    bool enabled() const { return n_ring_ > 0 && lay_.stride > 0; }

    // Start of a prefill: lists[layer] are the experts outside VRAM, total_steps = chunks * layers. False: the ring is
    // not used for this prefill (no host experts, or the buffers are too small for a useful share of the layers)
    bool begin(const std::vector<std::vector<int>>& lists, size_t total_steps);
    // After a pause that may have overwritten the buffers (or changed which experts are in VRAM): the same as begin(),
    // but the first copy is the one of `from_step`
    bool resume(const std::vector<std::vector<int>>& lists, size_t total_steps, size_t from_step);
    // Waits for the copies in flight
    void sync();
    // Copies for every step up to and including `last_step` that has not been issued
    void issue(size_t last_step, const std::function<const HostLayerExps&(size_t)>& he_of_layer, size_t n_layer);
    int depth() const { return n_ring_; }
    // The host set of `layer` does not fit a buffer: the layer is staged on demand
    bool oversize(size_t layer) const { return layer < lists_.size() && lists_[layer].size() > cap_; }
    // The buffer of `step`, with the index of every expert in it; null: step has no ring data
    const uint8_t* buffer(size_t step) const;
    const std::vector<int16_t>& index(size_t step) const { return slots_[step % n_ring_].idx; }
    void wait_ready(size_t step, cudaStream_t st);
    void release(size_t step, cudaStream_t st);
    void end();
    const RingLayout& layout() const { return lay_; }

private:
    struct Slot {
        uint8_t* buf = nullptr;
        cudaEvent_t ready = nullptr, free_ev = nullptr;
        size_t step = ~size_t{0};
        std::vector<int16_t> idx;
        bool used = false;
    };
    int n_ring_ = 0;
    int n_expert_ = 0;
    RingLayout lay_;
    size_t cap_ = 0;  // experts per buffer
    size_t issued_ = 0, total_ = 0;
    std::vector<std::vector<int>> lists_;
    std::vector<Slot> slots_;
    CudaStream copy_;
};

}  // namespace tona::cuda
