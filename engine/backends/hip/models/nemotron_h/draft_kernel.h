// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host interface to Bolt's separate DFlash/LiLiCorr drafter megakernel translation unit (draft_kernel.hip).
// Keeps NemotronHProfile's translation unit (kernel.hip) byte-identical to main.
#pragma once

#include "backends/hip/runtime/kernel_set.h"

namespace tona::gpu {

void nemotron_h_draft_init_tables();
KernelProbe nemotron_h_draft_probe(int width_class);
void nemotron_h_draft_launch(int width_class, const KernelArgs& a);

}  // namespace tona::gpu
