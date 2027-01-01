// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The architectures the HIP backend serves. Each model module adds its entry (models/<arch>/register.cpp); CMake
// generates register_models() from the model list of backends/hip/module.cmake (models/register_models.cpp.in), and the
// first lookup calls it. Adding a model touches no file of the runtime. Host and cold path only.
#pragma once

#include <memory>

#include "models/model_base.h"

namespace tona::backend {
class ExpertLayout;
}

namespace tona::gpu {

// Declared only: the generated register_models() includes this header as plain C++, without the HIP headers
class ArchProgram;
class PrefillSequence;
class ProgramBuilder;
struct KernelSet;

struct ArchEntry {
    ArchId arch;
    std::unique_ptr<ArchProgram> (*program)(ProgramBuilder& pb);
    const KernelSet& (*kernels)(const ModelBase& m);
    void (*check_shapes)(const ModelBase& m, const backend::ExpertLayout& experts);
    const PrefillSequence& (*prefill)();
    bool (*supports_image_rows)(const ModelBase& m, bool has_ple) = nullptr;
};

// Called by the model modules from register_models(); an architecture registers once
void add_arch(const ArchEntry& e);

// The entry of an architecture; throws naming it when no model module of this build serves it
const ArchEntry& arch_entry(ArchId arch);

// Generated (models/register_models.cpp.in): calls each model module's register function
void register_models();

}  // namespace tona::gpu
