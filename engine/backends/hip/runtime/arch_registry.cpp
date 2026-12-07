// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/hip/runtime/arch_registry.h"

#include <stdexcept>
#include <string>
#include <vector>

#include "models/arch.h"

namespace tona::gpu {

namespace {

std::vector<ArchEntry>& entries() {
    static std::vector<ArchEntry> e;
    return e;
}

}  // namespace

void add_arch(const ArchEntry& e) {
    for (const ArchEntry& x : entries())
        if (x.arch == e.arch)
            throw std::logic_error("HIP architecture registered twice: " + std::string(arch_name(e.arch)));
    entries().push_back(e);
}

const ArchEntry& arch_entry(ArchId arch) {
    static const bool registered = (register_models(), true);
    (void)registered;
    for (const ArchEntry& e : entries())
        if (e.arch == arch) return e;
    throw std::runtime_error("gpu::Mega: no HIP model module for " + std::string(arch_name(arch)));
}

}  // namespace tona::gpu
