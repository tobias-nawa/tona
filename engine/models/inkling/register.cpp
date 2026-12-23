// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <memory>
#include <utility>

#include "models/inkling/inkling2_loop.h"
#include "models/inkling/kv_platform.h"
#include "models/kv_choice.h"
#include "models/model_registry.h"

namespace tona::models::inkling {

void register_model() {
    tona::register_model({ArchId::Inkling2Loop,
                          "inkling2_loop",
                          {RecurrentKind::ShortConv, true, false, false, false, false},
                          {true, false, false},
                          [](Gguf&& g) { return std::make_unique<Inkling2LoopModel>(std::move(g)); },
                          tona::inkling::kFormats});
}

}  // namespace tona::models::inkling
