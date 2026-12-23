// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <memory>
#include <utility>

#include "models/kv_choice.h"
#include "models/model_registry.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::models::qwen4exp {

void register_model() {
    tona::register_model({ArchId::Qwen4Exp,
                          "qwen4exp",
                          {RecurrentKind::DeltaNet, false, true, false, true, false},
                          {true, true, true},
                          [](Gguf&& g) { return std::make_unique<Qwen4ExpModel>(std::move(g)); },
                          tona::kv8::int8_card_rows("Qwen4 and Coder")});
}

}  // namespace tona::models::qwen4exp
