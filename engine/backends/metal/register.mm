// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Metal backend's entry in the backend registry (core/registry.h); register_builtin() (generated from
// backend/register_all.cpp.in) calls it when the build links this backend
#include "backends/metal/metal.h"
#include "backends/metal/reader_register.h"
#include "backends/metal/vision/encoder_metal.h"
#include "core/registry.h"
#include "models/granite_docling/granite_docling.h"
#include "models/inkling/inkling2_loop.h"
#include "models/kolibri1/kolibri1.h"
#include "models/ministral3/ministral3.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "models/qwen35moe/qwen35moe.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::metal {

void register_backend() {
    namespace reg = backend::registry;
    const auto types = [] { return reg::QuantSet(weight_types()); };
    reg::add({"metal",
              probe,
              {{ArchId::Qwen4Exp, types(), reg::Tier::One},
               {ArchId::Qwen35Moe, types(), reg::Tier::One},
               {ArchId::NemotronHMoe, types(), reg::Tier::One},
               {ArchId::Kolibri1, types(), reg::Tier::One},
               {ArchId::Inkling2Loop, types(), reg::Tier::One},
               {ArchId::Mistral3, types(), reg::Tier::One},
               {ArchId::GraniteDocling, types(), reg::Tier::One}},
              [](const ModelBase& m, const backend::CreateOptions& o) -> std::unique_ptr<backend::Backend> {
                  if (m.arch() == ArchId::Qwen35Moe) return create(model_as<Qwen35MoeModel>(m), o);
                  if (m.arch() == ArchId::NemotronHMoe) return create(model_as<NemotronHMoeModel>(m), o);
                  if (m.arch() == ArchId::Kolibri1) return create(model_as<Kolibri1Model>(m), o);
                  if (m.arch() == ArchId::Inkling2Loop) return create(model_as<Inkling2LoopModel>(m), o);
                  if (m.arch() == ArchId::Mistral3) return create(model_as<Mistral3Model>(m), o);
                  if (m.arch() == ArchId::GraniteDocling) return create(model_as<GraniteDoclingModel>(m), o);
                  return create(model_as<Qwen4ExpModel>(m), o);
              }});
    add_mineru_reader();
    reg::add_vision({"metal", probe,
                     [](const vision::Mmproj& tower, bool resident) {
                         return std::make_shared<vision::MetalEncoder>(
                             tower, resident ? vision::TowerPlacement::Resident : vision::TowerPlacement::Streamed);
                     },
                     /*auto_pick=*/true});
}

}  // namespace tona::metal
