// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The megakernel of Kolibri 1.1 (kolibri1, extra IQ/NVFP4 formats): instantiations of k_mega with
// ExtraQuants::kKolibri, in a unit of its own (see kernel_unit.h).
#include "backends/hip/models/kolibri1/kernel_set.h"
#include "backends/hip/models/kolibri1/kernel_unit.h"

namespace tona::gpu {

const KernelSet& kolibri1_iq_kernels() { return kolibri1_kernel_set<ExtraQuants::kKolibri>(); }

}  // namespace tona::gpu
