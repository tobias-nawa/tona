// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <memory>
#include <utility>

#include "models/kv_choice.h"
#include "models/ministral3/kv_platform.h"
#include "models/ministral3/ministral3.h"
#include "models/model_registry.h"

namespace tona::models::ministral3 {

void register_model() {
    tona::register_model({ArchId::Mistral3,
                          "mistral3",
                          {RecurrentKind::None, true, false, false, false, false},
                          {},
                          [](Gguf&& g) { return std::make_unique<Mistral3Model>(std::move(g)); },
                          tona::ministral3::kFormats});
}

}  // namespace tona::models::ministral3
