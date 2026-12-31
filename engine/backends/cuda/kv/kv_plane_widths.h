// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The planes of the saved KV rows (host only, no CUDA headers): which bytes a row of each plane has, in the order of
// the saved conversation. Backend::stash_plane_bytes returns them, and the tests check that the pieces add up to the
// whole stash.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tona::cuda {

// Where the rows of one plane live: cells [0, hot_rows) in VRAM, the rest in mapped pinned host memory that the
// kernels wrote through the link (kv_cold.h; null when the whole plane sits in VRAM)
struct KvPlane {
    uint8_t* hot = nullptr;
    uint8_t* cold = nullptr;
    size_t row = 0;
    size_t hot_rows = SIZE_MAX;
};

// Bytes of one row of each plane of a model with n_layers cached layers: K then V of every layer, in this order in
// the whole stash too. A V tensor without bytes (int8 rows hold K and V in one tensor) is left out: a plane has no
// width zero (checkpoint_file.cpp rejects it).
template <class KRow, class VRow>
std::vector<size_t> kv_layer_widths(size_t n_layers, KRow k_row, VRow v_row) {
    std::vector<size_t> w;
    for (size_t i = 0; i < n_layers; ++i) {
        if (const size_t k = k_row(i)) w.push_back(k);
        if (const size_t v = v_row(i)) w.push_back(v);
    }
    return w;
}

// The planes of a cache whose layers all have one row of layer_row bytes (Ministral layers, Inkling global visits):
// quantized rows are one tensor with K and V together, F16 rows are K and V of equal size.
inline std::vector<size_t> kv_uniform_widths(size_t n_layers, bool one_tensor, size_t layer_row) {
    return kv_layer_widths(
        n_layers, [&](size_t) { return one_tensor ? layer_row : layer_row / 2; },
        [&](size_t) { return one_tensor ? size_t{0} : layer_row / 2; });
}

inline std::vector<size_t> kv_plane_widths(const std::vector<KvPlane>& planes) {
    std::vector<size_t> w;
    w.reserve(planes.size());
    for (const KvPlane& p : planes) w.push_back(p.row);
    return w;
}

}  // namespace tona::cuda
