// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/module.h"

namespace tona::install {

const std::vector<const Module*>& modules() {
    static const std::vector<const Module*> all = {&hip_gfx1200_module(), &metal_apple_module(), &cuda_nvidia_module(),
                                                   &cpu_module()};
    return all;
}

// Neutral multi-GPU selection: pick the supported module whose chosen GPU has the largest VRAM.
const Module* find_module(const Hardware& h) {
    const Module* best_mod = nullptr;
    int64_t best_vram = -1;
    for (const Module* m : modules()) {
        const Gpu* g = m->pick(h);
        if (!g) continue;
        if (!best_mod || g->vram_total > best_vram) best_mod = m, best_vram = g->vram_total;
    }
    return best_mod;
}

const Module* find_module_named(const std::string& name) {
    for (const Module* m : modules())
        if (m->name() == name || (!m->alias().empty() && m->alias() == name)) return m;
    return nullptr;
}

}  // namespace tona::install
