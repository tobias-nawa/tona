// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Metal backend (Apple silicon): entry points for the registry (backend/registry.h). Plain C++; the implementation
// is Objective-C++ (backend.mm).
#pragma once
#include <cstdint>
#include <memory>
#include <set>
#include <string>

#include "core/backend.h"
#include "core/options.h"

namespace tona {
class Qwen4ExpModel;
class Qwen35MoeModel;
class NemotronHMoeModel;
class Kolibri1Model;
class Inkling2LoopModel;
class Mistral3Model;
class GraniteDoclingModel;
}  // namespace tona

namespace tona::metal {

bool probe(std::string& why);       // a Metal device is present
std::set<uint32_t> weight_types();  // the ggml types with a kernel (weights.h)
// models/qwen4exp/backend.mm
std::unique_ptr<backend::Backend> create(const Qwen4ExpModel& m, const backend::CreateOptions& o);
// models/qwen35moe/backend.mm
std::unique_ptr<backend::Backend> create(const Qwen35MoeModel& m, const backend::CreateOptions& o);
// models/nemotron_h/backend.mm
std::unique_ptr<backend::Backend> create(const NemotronHMoeModel& m, const backend::CreateOptions& o);
// models/kolibri1/backend.mm
std::unique_ptr<backend::Backend> create(const Kolibri1Model& m, const backend::CreateOptions& o);
// models/inkling2/backend.mm
std::unique_ptr<backend::Backend> create(const Inkling2LoopModel& m, const backend::CreateOptions& o);
// models/ministral3/backend.mm
std::unique_ptr<backend::Backend> create(const Mistral3Model& m, const backend::CreateOptions& o);
// models/granite_docling/backend.mm
std::unique_ptr<backend::Backend> create(const GraniteDoclingModel& m, const backend::CreateOptions& o);
void register_backend();  // backend/metal/register.mm

}  // namespace tona::metal
