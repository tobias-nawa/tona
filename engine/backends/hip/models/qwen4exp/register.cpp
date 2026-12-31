// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Coder in the HIP backend: its program, megakernel, shape check and prefill sequence (runtime/arch_registry.h)
#include <memory>

#include "backends/hip/kernels/prefill_run.h"
#include "backends/hip/models/qwen4exp/kernel_set.h"
#include "backends/hip/models/qwen4exp/prefill.h"
#include "backends/hip/models/qwen4exp/program.h"
#include "backends/hip/runtime/arch_registry.h"
#include "backends/hip/runtime/mega_mailbox_fwd.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::gpu {

namespace {

std::unique_ptr<ArchProgram> program(ProgramBuilder& pb) { return std::make_unique<Qwen4ExpProgram>(pb); }

// The size class of the experts per layer picks the instantiation of the same architecture
const KernelSet& kernels(const ModelBase& m) {
    return expert_cap(model_as<Qwen4ExpModel>(m).hp().n_expert) > MEGA_MAX_EXPERTS ? qwen4exp_512_kernels()
                                                                                   : qwen4exp_kernels();
}

void check_shapes(const ModelBase& m, const backend::ExpertLayout& experts) {
    qwen4exp_check_shapes(model_as<Qwen4ExpModel>(m), experts);
}

bool supports_image_rows(const ModelBase& m, bool has_ple) {
    // The 512-expert kernels have no M-RoPE instantiation (models/qwen4exp/kernel_512.hip)
    const auto& hp = model_as<Qwen4ExpModel>(m).hp();
    const auto& s = hp.rope_sections;
    return has_ple && hp.n_expert <= MEGA_MAX_EXPERTS && s[0] == 11 && s[1] == 11 && s[2] == 10 && s[3] == 0;
}

}  // namespace

void register_qwen4exp() {
    add_arch({ArchId::Qwen4Exp, program, kernels, check_shapes, qwen4exp_prefill_sequence, supports_image_rows});
}

}  // namespace tona::gpu
