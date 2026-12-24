// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <memory>
#include <utility>

#include "models/kv_choice.h"
#include "models/model_registry.h"
#include "models/nemotron_h/nemotron_h_moe.h"

namespace tona::models::nemotron_h {

void register_model() {
    tona::register_model({ArchId::NemotronHMoe,
                          "nemotron_h_moe",
                          {RecurrentKind::Mamba2, true, false, true, false, false},
                          {true, false, false},
                          [](Gguf&& g) { return std::make_unique<NemotronHMoeModel>(std::move(g)); },
                          tona::kv8::ornith_family_rows("Bolt")});
}

}  // namespace tona::models::nemotron_h
