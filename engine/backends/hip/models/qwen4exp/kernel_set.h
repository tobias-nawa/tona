// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The megakernel of the Coder (qwen4exp), as the host sees it: defined in backends/hip/models/qwen4exp/kernel.hip
// (text) and kernel_mrope.hip (mRoPE/vision).
#pragma once

#include "backends/hip/runtime/kernel_set.h"

namespace tona::gpu {

const KernelSet& qwen4exp_kernels();

// M-RoPE/vision variant of the 256-expert Coder megakernel (M = true), compiled in kernel_mrope.hip.
const KernelSet& qwen4exp_mrope_kernels();

// The same architecture with 512 experts per layer (expert_cap): kernels with the wide router rows
const KernelSet& qwen4exp_512_kernels();

}  // namespace tona::gpu
