// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 (kolibri1) in the HIP backend: program, megakernel, shape check and prefill sequence.
#include <memory>

#include "backends/hip/kernels/prefill_run.h"
#include "backends/hip/models/kolibri1/kernel_set.h"
#include "backends/hip/models/kolibri1/prefill.h"
#include "backends/hip/models/kolibri1/program.h"
#include "backends/hip/models/kolibri1/shape_check.h"
#include "backends/hip/runtime/arch_registry.h"
#include "models/kolibri1/kolibri1.h"

namespace tona::gpu {

namespace {

std::unique_ptr<ArchProgram> program(ProgramBuilder& pb) { return std::make_unique<Kolibri1Program>(pb); }

const KernelSet& kernels(const ModelBase& m) {
    return kolibri1_uses_iq_extra(m.gguf().tensors()) ? kolibri1_iq_kernels() : kolibri1_kernels();
}

void check_shapes(const ModelBase& m, const backend::ExpertLayout& experts) {
    kolibri1_check_shapes(model_as<Kolibri1Model>(m), experts);
}

bool supports_image_rows(const ModelBase&, bool) { return false; }

}  // namespace

void register_kolibri1() {
    add_arch({ArchId::Kolibri1, program, kernels, check_shapes, kolibri1_prefill_sequence, supports_image_rows});
}

}  // namespace tona::gpu
