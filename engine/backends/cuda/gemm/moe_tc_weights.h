// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The weights one grouped tensor-core expert call reads: the arrays, the strides and the quant types of one layer.
// The types come from the layer's own DevMoe: layers of one model may use different quant types for the same tensor.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/weights.h"

namespace tona::cuda {

struct TcWeights {
    const uint8_t *gate, *up, *down;
    int64_t row_g, row_u, row_d;  // bytes of one row
    int64_t eb_g, eb_u, eb_d;     // bytes between two experts
    uint32_t type_g, type_u, type_d;
};

// The experts in their VRAM slots
inline TcWeights tc_weights_resident(const DevMoe& m) {
    return {m.gate_exps.ptr(),     m.up_exps.ptr(),       m.down_exps.ptr(),     m.gate_exps.row_bytes,
            m.up_exps.row_bytes,   m.down_exps.row_bytes, m.gate_exps.exp_bytes, m.up_exps.exp_bytes,
            m.down_exps.exp_bytes, m.gate_exps.type,      m.up_exps.type,        m.down_exps.type};
}

// A staged batch: expert i at raw + i * stride, its up and down arrays at the given offsets
inline TcWeights tc_weights_staged(const DevMoe& m, const uint8_t* raw, size_t stride, size_t up_off, size_t down_off) {
    const int64_t s = static_cast<int64_t>(stride);
    return {
        raw, raw + up_off,     raw + down_off, m.gate_exps.row_bytes, m.up_exps.row_bytes, m.down_exps.row_bytes, s, s,
        s,   m.gate_exps.type, m.up_exps.type, m.down_exps.type};
}

}  // namespace tona::cuda
