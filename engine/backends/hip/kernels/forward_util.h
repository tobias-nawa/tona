// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Helpers shared by the translation units of gpu::Forward (forward.hip, forward_moe.hip).
#pragma once

#include <format>
#include <stdexcept>

#include "backends/hip/kernels/matvec/matvec.h"
#include "base/env.h"

#define HIPCHECK(x)                                                                                           \
    do {                                                                                                      \
        hipError_t err_ = (x);                                                                                \
        if (err_ != hipSuccess) throw std::runtime_error(std::format("{}: {}", #x, hipGetErrorString(err_))); \
    } while (0)

namespace tona::gpu {

// Quantize x to int8 only when n is a positive multiple of 32; returns true if out was populated.
inline bool maybe_quantize_q8(const float* x, int64_t n, Q8Vec out, hipStream_t stream = nullptr) {
    if (!quantize_q8_len_supported(n)) return false;
    quantize_q8(x, n, out, stream);
    return true;
}

// Matvec through the int8 path if x is available as int8 and the format has the direct path, otherwise through float
inline void run_matvec(MatvecTask t, const Q8Vec* xq) {
    if (xq && quantize_q8_len_supported(t.in) && matvec_q8_direct_supported(t.type)) {
        t.xq = *xq;
        matvec_q8(t);
    } else {
        matvec(t);
    }
}

// TONA_FAKE_EXPERTS only for measuring: no reloading, slot e mod slots (wrong result!)
inline bool fake_experts() {
    static const bool fake = env::flag("TONA_FAKE_EXPERTS");
    return fake;
}

}  // namespace tona::gpu
