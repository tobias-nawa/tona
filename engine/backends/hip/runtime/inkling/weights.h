// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The weights of Inkling-2-Mini in VRAM as the forward pass reads them (runtime/inkling/forward.h): matrices as in the
// file (quantized, read by the matvec), small tensors as F32.
#pragma once

#include <cstdint>
#include <vector>

#include "backends/hip/runtime/inkling/device_arena.h"
#include "backends/hip/runtime/inkling/expert_key.h"
#include "core/experts/pick_order.h"
#include "models/inkling/inkling2_loop.h"

namespace tona::gpu::inkling {

struct DevMat {
    const void* w = nullptr;
    uint32_t type = 0;
    int64_t in = 0, rows = 0;
    const uint8_t* w8 = nullptr;
    const float* sw8 = nullptr;
};

// Expert tensor [in, rows, n_expert]: expert e starts at base + e * bytes when all experts reside in VRAM
// (ptrs == nullptr), or at ptrs[e] (device-side) / host_ptrs[e] (host-side) when cold experts live in mapped host RAM.
struct DevExperts {
    const uint8_t* base = nullptr;
    const uint8_t* const* ptrs = nullptr;
    const uint8_t* const* host_ptrs = nullptr;
    uint32_t type = 0;
    int64_t in = 0, rows = 0;
    size_t bytes = 0;
    const uint8_t* vram_end =
        nullptr;  // end of the VRAM block at base (host_ptrs set): the experts below it are resident
    const uint8_t* expert_ptr(int e) const { return host_ptrs ? host_ptrs[e] : base + (size_t)e * bytes; }
    DevMat expert(int e) const { return {expert_ptr(e), type, in, rows}; }
};

struct Ctrl {
    DevMat down, gain, forget;
};

struct DevLayer {
    bool local = true;
    DevMat q, k, v, o, gate, rel, sink, k_conv_proj, v_conv_proj, router;
    const float *attn_norm = nullptr, *q_inp_norm = nullptr, *k_inp_norm = nullptr, *v_inp_norm = nullptr;
    const float *q_clip = nullptr, *rel_bias = nullptr, *rel_clip = nullptr;
    const float *k_conv = nullptr, *v_conv = nullptr, *post_conv = nullptr, *ffn_post_conv = nullptr;
    const float *attn_res_query = nullptr, *ffn_res_query = nullptr, *ffn_norm = nullptr, *router_bias = nullptr;
    DevExperts gate_up, down;
    const float* msg_query = nullptr;  // core layers: [4][d]
    Ctrl ctrl[4];                      // Q, K, V and MoE inputs of the core layers
};

struct Weights {
    std::vector<DevLayer> layers;
    const float *tok_norm = nullptr, *output_norm = nullptr, *output_res_query = nullptr;
    DevMat output;
    const void* tok_embd = nullptr;  // host: the mapped file
    size_t vram = 0;
    size_t host_bytes = 0;
    int vram_experts = 0;
    std::vector<int> vram_experts_per_layer;
    DeviceArena arena;  // the device buffers above, from large blocks (device_arena.h)
    std::vector<void*> host_allocs;
    std::vector<std::vector<const uint8_t*>> host_ptr_tables;
    bool used_registered_host = false;
    bool fp8_core_ = false;
    tona::backend::PickOrder expert_order;  // which experts of a layer stay in VRAM (core/experts/pick_order.h)

    explicit Weights(const Inkling2LoopModel& m, std::vector<int> vram_experts_by_layer = {},
                     bool fp8_core_cache = false);
    ~Weights();
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;

private:
    DevMat mat(const TensorInfo* t, bool cache_fp8 = false);
    DevMat mat_small(const TensorInfo* t);
    // vram_n experts stay in VRAM: the first of `hot_first` (expert indices, most picked first)
    DevExperts experts(const TensorInfo* t, int vram_n, const std::vector<int>& hot_first);
    const float* f32(const TensorInfo* t);
    void* device(size_t bytes);
    const uint8_t* alloc_host_mapped(size_t bytes, void*& host_out);
    void layer(const Inkling2LoopModel& m, uint32_t il);
    void release_all() noexcept;
};

}  // namespace tona::gpu::inkling
