// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Kolibri 1.1 (kolibri1) in the HIP backend: program, megakernel, shape check and prefill sequence.
#include <memory>

#include "backends/hip/kernels/prefill_run.h"
#include "backends/hip/models/kolibri1/kernel_set.h"
#include "backends/hip/models/kolibri1/prefill.h"
#include "backends/hip/models/kolibri1/program.h"
#include "backends/hip/runtime/arch_registry.h"
#include "models/kolibri1/kolibri1.h"

namespace tona::gpu {

namespace {

std::unique_ptr<ArchProgram> program(ProgramBuilder& pb) { return std::make_unique<Kolibri1Program>(pb); }

bool uses_iq_extra(const ModelBase& m) {
    const MoeModel& moe = require_moe(m);
    const uint32_t nl = moe.moe_shape().n_layer;
    auto is_extra = [](const TensorInfo* t) {
        return t && (t->type == 16 || t->type == 17 || t->type == 19 || t->type == 29);
    };
    for (uint32_t l = 0; l < nl; l++) {
        const MoeWeights& w = moe.moe_weights(l);
        if (is_extra(w.gate_exps) || is_extra(w.up_exps) || is_extra(w.down_exps)) return true;
    }
    return false;
}

const KernelSet& kernels(const ModelBase& m) { return uses_iq_extra(m) ? kolibri1_iq_kernels() : kolibri1_kernels(); }

void check_shapes(const ModelBase& m, const backend::ExpertLayout& experts) {
    kolibri1_check_shapes(model_as<Kolibri1Model>(m), experts);
}

}  // namespace

void register_kolibri1() { add_arch({ArchId::Kolibri1, program, kernels, check_shapes, kolibri1_prefill_sequence}); }

}  // namespace tona::gpu
