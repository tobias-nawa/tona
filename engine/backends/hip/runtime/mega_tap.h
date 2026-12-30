// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// TONA_TAP_OUT=file (Ornith): the residual stream of the decode pass after every mixer and after every layer, copied by
// plain OP_RES_NORM steps (no norm, no sum: a copy, so the pass's numbers do not change) into buffers that the host
// writes to a file after the pass. tools/tap_compare.py reads it next to the oracle's trace (TONA_REF_TRACE_OUT of
// tona-check). Off by default: without the variable the program has no extra step. Layout per pass: int32 {slots, d,
// nb, pos}, then slots buffers of nb * d floats; slot 2l is after the mixer of layer l, slot 2l + 1 after layer l.
// The prefill of a mini model writes the same records, one per token with slot l after layer l (prefill_layer).
#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "base/env.h"
#include "core/prefill_tap.h"

namespace tona::gpu {

// Test only: with TONA_TAP_OUT set, TONA_TAP_FAULT_ATTN_SCALE multiplies the scale of the prefill attention of every
// model (the proof that the layer check of the prefill sees a wrong scale). Without the tap file it is 1, so that the
// variable cannot change a serving run.
inline float tap_attn_fault() {
    static const float f = env::text("TONA_TAP_OUT") ? (float)env::number("TONA_TAP_FAULT_ATTN_SCALE", 1.0) : 1.0f;
    return f;
}

struct MegaTap {
    std::vector<float*> bufs;
    int d = 0;
    std::FILE* fp = nullptr;
    MegaTap() = default;
    MegaTap(const MegaTap&) = delete;
    MegaTap& operator=(const MegaTap&) = delete;
    void dump(int nb, int64_t pos);  // after a pass of nb tokens at pos
    // The prefill (core/prefill_tap.h): the residual of the n rows at pos0 after `layer`, copied to the host on
    // `stream`; prefill_done() writes one record per token, in the layout of a decode pass of one token
    void prefill_layer(int layer, int n_layer, int64_t pos0, int n, const float* dev, void* stream);
    void prefill_done() const;
    std::unique_ptr<backend::PrefillTapRows> rows;
    ~MegaTap() {
        if (fp) std::fclose(fp);
    }
};

}  // namespace tona::gpu
