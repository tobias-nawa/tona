// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Compiled-once TU for Gated DeltaNet recurrent kernels (deltanet.h).
#include "backends/cuda/kernels/tu/deltanet_impl.h"

namespace tona::cuda::kern {

void launch_deltanet(const DeltaNetArgs& a, cudaStream_t st) { launch_deltanet_impl<false>(a, st); }

void launch_deltanet_replay(const DeltaNetArgs& a, cudaStream_t st) { launch_deltanet_impl<true>(a, st); }

void launch_deltanet_gen(const DeltaNetArgs& a, cudaStream_t st) { k_deltanet_gen<<<a.v_heads, 32, 0, st>>>(a); }

}  // namespace tona::cuda::kern
