// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/arch.h"

#include <algorithm>
#include <format>
#include <stdexcept>

#include "models/model_registry.h"

namespace tona {

const ArchNeeds& arch_needs(ArchId id) { return model_descriptor(id).needs; }

std::string_view arch_name(ArchId id) { return model_descriptor(id).name; }

ArchId detect_arch(const Gguf& g) {
    const std::string name = g.get_string("general.architecture");
    std::string known;
    for (const ModelDescriptor& d : registered_models()) {
        if (d.name == name) return d.id;
        known += (known.empty() ? "" : ", ") + std::string(d.name);
    }
    throw std::runtime_error(std::format("architecture {} is not supported (known: {})", name, known));
}

std::vector<WeightType> weight_types(const Gguf& g) {
    std::vector<WeightType> out;
    for (const TensorInfo& t : g.tensors()) {
        // The embedding tables are read row by row on the host (model/quant.cpp dequantizes every type there), so no
        // backend needs a kernel for their type
        if (t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight") continue;
        const bool seen = std::any_of(out.begin(), out.end(), [&](const WeightType& w) { return w.type == t.type; });
        if (!seen) out.push_back({t.type, t.name});
    }
    std::sort(out.begin(), out.end(), [](const WeightType& a, const WeightType& b) { return a.type < b.type; });
    return out;
}

}  // namespace tona
