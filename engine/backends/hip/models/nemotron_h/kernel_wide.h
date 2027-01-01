// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host interface to Bolt's wide-batch (NB = 8) megakernel translation unit (kernel_wide.hip).
// Keeps k_mega<8, NemotronHProfile> compiling in parallel with k_mega<1> and k_mega<4> in kernel.hip.
#pragma once

#include "backends/hip/runtime/kernel_set.h"

namespace tona::gpu {

void nemotron_h_wide_init_tables();
KernelProbe nemotron_h_wide_probe();
void nemotron_h_wide_launch(const KernelArgs& a);

}  // namespace tona::gpu
