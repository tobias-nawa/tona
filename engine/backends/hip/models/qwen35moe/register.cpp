// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Ornith (qwen35moe) in the HIP backend: its program, megakernel, shape check and prefill sequence
// (runtime/arch_registry.h)
#include <memory>

#include "backends/hip/kernels/prefill_run.h"
#include "backends/hip/models/qwen35moe/kernel_set.h"
#include "backends/hip/models/qwen35moe/prefill.h"
#include "backends/hip/models/qwen35moe/program.h"
#include "backends/hip/runtime/arch_registry.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::gpu {

namespace {

std::unique_ptr<ArchProgram> program(ProgramBuilder& pb) { return std::make_unique<Qwen35MoeProgram>(pb); }

const KernelSet& kernels(const ModelBase&) { return qwen35moe_kernels(); }

void check_shapes(const ModelBase& m, const backend::ExpertLayout& experts) {
    qwen35moe_check_shapes(model_as<Qwen35MoeModel>(m), experts);
}

}  // namespace

void register_qwen35moe() { add_arch({ArchId::Qwen35Moe, program, kernels, check_shapes, qwen35moe_prefill_sequence}); }

}  // namespace tona::gpu
