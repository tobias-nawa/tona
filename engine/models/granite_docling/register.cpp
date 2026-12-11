// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <memory>
#include <utility>

#include "models/granite_docling/granite_docling.h"
#include "models/model_registry.h"

namespace tona::models::granite_docling {

void register_model() {
    tona::register_model({ArchId::GraniteDocling,
                          "granite_docling",
                          {RecurrentKind::None, true, false, false, false, false},
                          {},
                          [](Gguf&& g) { return std::make_unique<GraniteDoclingModel>(std::move(g)); }});
}

}  // namespace tona::models::granite_docling
