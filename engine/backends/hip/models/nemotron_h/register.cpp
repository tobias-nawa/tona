// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Bolt (nemotron_h_moe) in the HIP backend: its program, megakernel, shape check and prefill sequence
// (runtime/arch_registry.h)
#include <memory>

#include "backends/hip/kernels/prefill_run.h"
#include "backends/hip/models/nemotron_h/kernel_set.h"
#include "backends/hip/models/nemotron_h/prefill.h"
#include "backends/hip/models/nemotron_h/program.h"
#include "backends/hip/runtime/arch_registry.h"
#include "models/nemotron_h/nemotron_h_moe.h"

namespace tona::gpu {

namespace {

std::unique_ptr<ArchProgram> program(ProgramBuilder& pb) { return std::make_unique<NemotronHProgram>(pb); }

const KernelSet& kernels(const ModelBase&) { return nemotron_h_kernels(); }

void check_shapes(const ModelBase& m, const backend::ExpertLayout& experts) {
    nemotron_h_check_shapes(model_as<NemotronHMoeModel>(m), experts);
}

}  // namespace

void register_nemotron_h() {
    add_arch({ArchId::NemotronHMoe, program, kernels, check_shapes, nemotron_h_prefill_sequence});
}

}  // namespace tona::gpu
