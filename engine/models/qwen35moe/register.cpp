// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <memory>
#include <utility>

#include "models/kv_choice.h"
#include "models/model_registry.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::models::qwen35moe {

void register_model() {
    tona::register_model({ArchId::Qwen35Moe,
                          "qwen35moe",
                          {RecurrentKind::DeltaNet, true, false, false, false, true},
                          {},
                          [](Gguf&& g) { return std::make_unique<Qwen35MoeModel>(std::move(g)); },
                          tona::kv8::int8_card_rows("Ornith and Coder")});
}

}  // namespace tona::models::qwen35moe
