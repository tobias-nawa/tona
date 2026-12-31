// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// TONA_DIAG with TONA_DETERMINISTIC (a hash costs time, so never in a speed run): one line per pass with a hash of the
// logits of every row, so that two runs of the same conversation (with and without the drafter, alone and beside
// another chat) can be compared position by position and the first position where their numbers differ is found, not
// only the first different token.
#pragma once

#include <cstdint>
#include <cstdio>

#include "base/env.h"

namespace tona::gpu::inkling {

inline uint64_t hash_floats(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;  // FNV-1a over the bytes
    for (size_t i = 0; i < n * sizeof(float); i++) h = (h ^ reinterpret_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
    return h;
}

// `pos` is the position of the first row of the pass, `stride` the floats between two rows, `vocab` the ones that count
inline void log_pass_hash(int slot, int64_t pos, int width, const float* logits, size_t stride, size_t vocab) {
    static const bool on = env::flag("TONA_DIAG") && env::flag("TONA_DETERMINISTIC");
    if (!on) return;
    for (int r = 0; r < width; r++)
        std::fprintf(stderr, "LH slot %d pos %lld width %d row %d %016llx\n", slot, static_cast<long long>(pos), width,
                     r, static_cast<unsigned long long>(hash_floats(logits + r * stride, vocab)));
}

}  // namespace tona::gpu::inkling
