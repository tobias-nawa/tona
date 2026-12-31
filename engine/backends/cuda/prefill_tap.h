// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// TONA_TAP_OUT on the CUDA prefill (test only): the residual of the chunk after each layer goes to the host sink of
// core/prefill_tap.h, and TONA_TAP_FAULT_ATTN_SCALE scales the queries of the prefill attention, for tona-check
// --layers prefill. The decode pass has no tap on CUDA yet. Without the file the calls do nothing.
#pragma once
#include <cuda_runtime.h>

#include <vector>

#include "backends/cuda/device.h"
#include "core/prefill_tap.h"

namespace tona::cuda {

// The attention scale multiplies q . k, so scaling the queries after their norm and rotation scales every score
void tap_fault_queries(float* q, int n, cudaStream_t st);

// The n rows of `width` floats at `dev`: the residual of the tokens at pos0 ... pos0 + n - 1
struct TapRows {
    int64_t pos0;
    int n;
    int width;
    const float* dev;
};

inline void tap_layer_rows(backend::PrefillTapSink& sink, int layer, const TapRows& r, cudaStream_t st) {
    if (!sink.on()) return;
    std::vector<float> h(static_cast<size_t>(r.n) * static_cast<size_t>(r.width));
    cuda_check(cudaMemcpyAsync(h.data(), r.dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "tap copy");
    cuda_check(cudaStreamSynchronize(st), "tap sync");
    sink.add(layer, r.pos0, r.n, h.data());
}

}  // namespace tona::cuda
