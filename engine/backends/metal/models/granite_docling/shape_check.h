// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host shape validation against Metal granite_docling static kernel limits (no ObjC/Metal headers).
#pragma once

#include <cstdint>
#include <stdexcept>

#include "models/granite_docling/hparams.h"

namespace tona::metal::gd {

constexpr uint32_t kGdMaxHeadDim = 256;     // granite_docling.metal: generic decode 256 threads, RoPE hd/2 <= 128
constexpr uint32_t kGdMaxGqaGroup = 32;     // Metal 1024 threads/TG cap: 32 * (n_head / n_head_kv) <= 1024
constexpr uint32_t kGdVitMaxHeadDim = 256;  // granite_docling_vision.metal: gd_vit_mha 128 threads * 2 elems = 256

inline void check_attn_shapes(const GraniteDoclingHparams& h) {
    if (h.head_dim < 2 || h.head_dim % 2 != 0 || h.head_dim > kGdMaxHeadDim)
        throw std::runtime_error("Metal (granite_docling): head_dim must be even and <= 256");
    if (h.n_head == 0 || h.n_head_kv == 0 || h.n_head % h.n_head_kv != 0)
        throw std::runtime_error("Metal (granite_docling): Q heads not a multiple of KV heads");
    if (h.n_head / h.n_head_kv > kGdMaxGqaGroup)
        throw std::runtime_error("Metal (granite_docling): GQA group exceeds 32 simdgroups");
    if (h.n_rot == 0 || h.n_rot > h.head_dim || h.n_rot % 2 != 0)
        throw std::runtime_error("Metal (granite_docling): invalid RoPE dimension count");
}

inline void check_shapes(const GraniteDoclingHparams& h) {
    if (h.n_layer == 0 || h.d == 0 || h.d_ff == 0 || h.vocab == 0)
        throw std::runtime_error("Metal (granite_docling): zero model dimension");
    check_attn_shapes(h);
}

inline void check_vision_attn_shapes(const GraniteDoclingVisionHparams& v) {
    if (v.n_head == 0 || v.d % v.n_head != 0 || v.head_dim() == 0 || v.head_dim() > kGdVitMaxHeadDim)
        throw std::runtime_error("Metal (granite_docling): vision head_dim exceeds 256-dim MHA limit");
}

inline void check_vision_shapes(const GraniteDoclingVisionHparams& v, bool has_fine = false) {
    if (v.n_layer == 0 || v.d == 0 || v.d_ff == 0 || v.out_d == 0)
        throw std::runtime_error("Metal (granite_docling): zero vision dimension");
    check_vision_attn_shapes(v);
    if (v.patch_size == 0 || v.num_channels == 0 || v.scale_factor == 0)
        throw std::runtime_error("Metal (granite_docling): vision patch or scale parameter is zero");
    if (has_fine && v.scale_factor < 2)
        throw std::runtime_error("Metal (granite_docling): vision fine route requires scale_factor >= 2");
}

}  // namespace tona::metal::gd
