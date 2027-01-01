// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The megakernel of Kolibri 1.1 (kolibri1), as the host sees it: defined in models/kolibri1/kernel.hip and
// models/kolibri1/kernel_kolibri.hip.
#pragma once

#include "backends/hip/runtime/kernel_set.h"

namespace tona::gpu {

const KernelSet& kolibri1_kernels();
const KernelSet& kolibri1_iq_kernels();

}  // namespace tona::gpu
