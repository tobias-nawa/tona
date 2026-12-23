// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the CUDA Inkling planner and backend take from the model: weight and state sizes, the per-position KV rows and
// the workspace and drafter constants (the shared geometry is models/inkling/vram_geometry.h).
#pragma once

#include <cuda_fp16.h>

#include <cstddef>

#include "models/inkling/inkling2_loop.h"
#include "models/inkling/kv_format.h"
#include "models/inkling/vram_constants.h"
#include "models/inkling/vram_geometry.h"

namespace tona::cuda {

// The shape numbers the planners' buffer formulas take from the hyperparameters
inline inkling::BufferShape ik_buffer_shape(const Inkling2Hparams& h) {
    inkling::BufferShape s;
    s.d = h.d, s.n_head = h.n_head, s.n_head_kv = h.n_head_kv, s.head_dim = h.head_dim, s.expert_ff = h.expert_ff;
    s.gate_rank = h.gate_rank, s.n_used = h.n_used, s.conv = h.conv, s.window = h.window, s.vocab = h.vocab;
    s.visits = h.n_visits(), s.global_visits = h.n_global_visits(), s.rel = h.rel, s.vocab_real = h.vocab_real;
    s.res_block = h.res_block, s.n_layer = h.n_layer, s.n_expert = h.n_expert;
    return s;
}

// Bytes of the state outside the global caches (see ik_state.cu) for a pass of `pass` tokens
inline size_t ik_state_bytes(const Inkling2Hparams& h, int pass) {
    return static_cast<size_t>(inkling::cuda_state_bytes(ik_buffer_shape(h), pass));
}

// Scratch vectors, quantized inputs and the draft feature buffer of a pass of `pass` tokens (allocated at the load)
inline size_t ik_work_bytes(const Inkling2Hparams& h, int pass, bool has_drafter) {
    return static_cast<size_t>(
        inkling::cuda_work_bytes(ik_buffer_shape(h), pass, has_drafter ? inkling::kDsparkTargets : 0));
}

inline constexpr size_t kDrafterVram = static_cast<size_t>(inkling::kCudaDrafterVramBytes);

// The DSpark drafter keeps F16 K and V of its one global layer for every context position (IkDrafter::kv_row_bytes),
// with the KV head count and head size of the target
inline size_t ik_drafter_kv_row_bytes(const Inkling2Hparams& h) {
    return 2 * (size_t)h.n_head_kv * h.head_dim * sizeof(__half);
}

inline size_t ik_kv_row_bytes(const Inkling2Hparams& h) { return (size_t)inkling::kv_bytes_per_position(h); }

// Weights on the device: every tensor but the token embedding (a host lookup)
inline size_t ik_weight_bytes(const Inkling2LoopModel& m) {
    size_t n = 0;
    for (const TensorInfo& t : m.gguf().tensors()) n += t.bytes;
    return n - m.tok_embd()->bytes;
}

inline size_t ik_expert_weight_bytes(const Inkling2LoopModel& m) {
    size_t n = 0;
    for (const Inkling2Layer& L : m.layers()) {
        if (L.moe.gate_exps) n += L.moe.gate_exps->bytes;
        if (L.moe.down_exps) n += L.moe.down_exps->bytes;
    }
    return n;
}

}  // namespace tona::cuda
