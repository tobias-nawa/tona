// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compiled-once TU for IQ/NVFP4/Q2_0 matvec types and paired SB256 expert matvec (matvec.h).
#include "backends/cuda/kernels/tu/matvec_impl.h"

namespace tona::cuda::kern {

bool launch_matvec_iq(uint32_t type, const MatvecArgs& a, cudaStream_t st) {
    switch (type) {
        case 16:
            dispatch_q8<16>(a, st);
            return true;
        case 17:
            dispatch_q8<17>(a, st);
            return true;
        case 18:
            dispatch_q8<18>(a, st);
            return true;
        case 19:
            dispatch_q8<19>(a, st);
            return true;
        case 20:
            dispatch_q8<20>(a, st);
            return true;
        case 21:
            dispatch_q8<21>(a, st);
            return true;
        case 22:
            dispatch_q8<22>(a, st);
            return true;
        case 23:
            dispatch_q8<23>(a, st);
            return true;
        case 29:
            dispatch_q8<29>(a, st);
            return true;
        case 40:
            dispatch_q8<40>(a, st);
            return true;
        case 42:
            dispatch_q8<42>(a, st);
            return true;
        default:
            return false;
    }
}

bool launch_sb256_exp_w32_pair(uint32_t t0, uint32_t t1, const ExpPairArgs& p, cudaStream_t st) {
    return launch_sb256_exp_w32_pair_impl(t0, t1, p, st);
}

}  // namespace tona::cuda::kern
