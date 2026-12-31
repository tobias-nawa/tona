// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The megakernel of Kolibri 1.1 (kolibri1, base formats): instantiations of k_mega with ExtraQuants::kNone.
#include "backends/hip/models/kolibri1/kernel_set.h"
#include "backends/hip/models/kolibri1/kernel_unit.h"

namespace tona::gpu {

const KernelSet& kolibri1_kernels() { return kolibri1_kernel_set<ExtraQuants::kNone>(); }

}  // namespace tona::gpu
