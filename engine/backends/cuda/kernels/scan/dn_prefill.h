// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// DeltaNet prefill dispatch (head size 128): the chunked WY kernels over the whole 32-token chunks when TONA_DN_WY is
// on, the serial kernel for everything else and for the last tokens.
#pragma once
#include "backends/cuda/kernels/prefill_fast.h"
#include "backends/cuda/kernels/scan/dn_wy_scan.h"

namespace tona::cuda::kern {

// `dn_out` is the output buffer; the floats behind its n_tok * v_heads * 128 values (`spare_floats` of them) are the
// scratch of the chunked kernels
inline void launch_dn_prefill(const DeltaNetArgs& a, float* dn_out, size_t spare_floats, cudaStream_t st) {
    int done = 0;
    if (dn_wy_enabled()) {
        float* scratch = dn_out + static_cast<int64_t>(a.nb) * a.v_heads * a.head_dim;
        done = launch_dn_wy(a, scratch, spare_floats * sizeof(float), st);
    }
    if (done < a.nb) k_deltanet_prefill_128_fast<<<dim3(a.v_heads, 8), 128, 0, st>>>(dn_args_from(a, done));
}

}  // namespace tona::cuda::kern
