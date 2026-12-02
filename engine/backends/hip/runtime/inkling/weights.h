// The weights of Inkling-2-Mini in VRAM as the forward pass reads them (runtime/inkling/forward.h): matrices as in the
// file (quantized, read by the matvec), small tensors as F32.
#pragma once

#include <cstdint>
#include <vector>

#include "models/inkling/inkling2_loop.h"

namespace tona::gpu::inkling {

struct DevMat {
    const void* w = nullptr;
    uint32_t type = 0;
    int64_t in = 0, rows = 0;
};

// Expert tensor [in, rows, n_expert]: expert e starts at base + e * bytes
struct DevExperts {
    const uint8_t* base = nullptr;
    uint32_t type = 0;
    int64_t in = 0, rows = 0;
    size_t bytes = 0;
    DevMat expert(int e) const { return {base + (size_t)e * bytes, type, in, rows}; }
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
    std::vector<void*> allocs;

    explicit Weights(const Inkling2LoopModel& m);
    ~Weights();
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;

private:
    DevMat mat(const TensorInfo* t);
    DevMat mat_small(const TensorInfo* t);
    DevExperts experts(const TensorInfo* t);
    const float* f32(const TensorInfo* t);
    void* device(size_t bytes);
    void layer(const Inkling2LoopModel& m, uint32_t il);
};

}  // namespace tona::gpu::inkling
