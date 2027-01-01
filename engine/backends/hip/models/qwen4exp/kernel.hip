// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The text megakernel of the Coder (qwen4exp, 256 experts per layer): the M = false instantiations of k_mega with its
// profile; M = true (mRoPE/vision) lives in kernel_mrope.hip so both compile in parallel. A launch needs the kernel in
// the same translation unit (no -fgpu-rdc); the host code in runtime/mega_launch.cpp reaches them through KernelSet.

#include "backends/hip/models/qwen4exp/kernel_set.h"
#include "backends/hip/models/qwen4exp/kernel_unit.h"

namespace tona::gpu {
namespace {

void qwen4exp_init_tables(const rope::YarnTable& yarn) {
    kernel_set<Qwen4ExpProfile, false>().init_tables(yarn);
    qwen4exp_mrope_kernels().init_tables(yarn);
}

KernelProbe qwen4exp_probe(int width_class, KernelTraits traits) {
    return traits.mrope ? qwen4exp_mrope_kernels().probe(width_class, traits)
                        : kernel_set<Qwen4ExpProfile, false>().probe(width_class, traits);
}

void qwen4exp_launch(int width_class, KernelTraits traits, const KernelArgs& a) {
    if (traits.mrope)
        qwen4exp_mrope_kernels().launch(width_class, traits, a);
    else
        kernel_set<Qwen4ExpProfile, false>().launch(width_class, traits, a);
}

}  // namespace

const KernelSet& qwen4exp_kernels() {
    static constexpr KernelSet set{qwen4exp_init_tables, qwen4exp_probe, qwen4exp_launch};
    return set;
}

}  // namespace tona::gpu
