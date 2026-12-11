// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <memory>
#include <utility>

#include "models/kolibri1/kolibri1.h"
#include "models/model_registry.h"

namespace tona::models::kolibri1 {

void register_model() {
    tona::register_model(
        {ArchId::Kolibri1, "kolibri1", {RecurrentKind::None, true, true, false, false, false}, {}, [](Gguf&& g) {
             return std::make_unique<Kolibri1Model>(std::move(g));
         }});
}

}  // namespace tona::models::kolibri1
