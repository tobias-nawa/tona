// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The mRoPE/vision megakernel of the Coder (qwen4exp, 256 experts per layer, M = true): compiled in its own unit so
// it builds in parallel with the text instantiations in kernel.hip.

#include "backends/hip/models/qwen4exp/kernel_set.h"
#include "backends/hip/models/qwen4exp/kernel_unit.h"

namespace tona::gpu {

const KernelSet& qwen4exp_mrope_kernels() { return kernel_set<Qwen4ExpProfile, true>(); }

}  // namespace tona::gpu
