// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/model_registry.h"

#include <mutex>
#include <stdexcept>
#include <utility>

namespace tona {

namespace {

std::vector<ModelDescriptor>& descriptors() {
    static std::vector<ModelDescriptor> list;
    return list;
}

void ensure_models_registered() {
    static std::once_flag once;
    std::call_once(once, register_builtin_models);
}

}  // namespace

void register_model(ModelDescriptor desc) {
    auto& list = descriptors();
    for (const ModelDescriptor& d : list)
        if (d.id == desc.id || d.name == desc.name)
            throw std::logic_error("model architecture registered twice: " + std::string(desc.name));
    list.push_back(std::move(desc));
}

const std::vector<ModelDescriptor>& registered_models() {
    ensure_models_registered();
    return descriptors();
}

const ModelDescriptor& model_descriptor(ArchId id) {
    for (const ModelDescriptor& d : registered_models())
        if (d.id == id) return d;
    throw std::logic_error("unknown ArchId");
}

std::unique_ptr<ModelBase> load_model(const std::string& path) {
    // Open and parse the GGUF once, then move ownership into the concrete model module
    Gguf gguf(path);
    const ArchId id = detect_arch(gguf);
    return model_descriptor(id).load(std::move(gguf));
}

}  // namespace tona
