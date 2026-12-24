// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The CPU oracle's model of a quantized KV cache: K and V of one position go through the bytes of a real row (the row
// the GPU backends write, kv_int8.h) and come back as the cache would hand them to the attention. Going through the
// bytes, not through a rounding formula, makes the oracle check the packing too. Host only.
#pragma once

#include <vector>

#include "models/kv_int8.h"

namespace tona::kv8 {

// k and v [nkv][hd] replaced by what a cache of format f returns for them
inline void round_trip_row(float* k, float* v, int nkv, int hd, RowFormat f) {
    std::vector<uint8_t> row((size_t)row_bytes(nkv, hd, f));
    write_row(k, v, nkv, hd, row.data(), f);
    for (int h = 0; h < nkv; h++)
        for (int d = 0; d < hd; d++) {
            k[h * hd + d] = read_value(row.data(), {nkv, hd, f}, h, false, d);
            v[h * hd + d] = read_value(row.data(), {nkv, hd, f}, h, true, d);
        }
}

}  // namespace tona::kv8
