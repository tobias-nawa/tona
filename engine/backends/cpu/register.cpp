// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cpu backend's entry in the backend registry (core/registry.h). Never taken by "auto" (auto_pick false): only
// --backend cpu names it, so it is not in backends/auto_order.txt
#include "backends/cpu/cpu.h"
#include "core/registry.h"
#include "models/audio/registry.h"
#include "models/qwen3_embed/embedder.h"

namespace tona::backend::cpu {

void register_backend() {
    namespace reg = registry;
    reg::add({"cpu",
              probe,
              {{ArchId::Qwen4Exp, reg::QuantSet(weight_types()), reg::Tier::Three},
               {ArchId::Qwen35Moe, reg::QuantSet(weight_types()), reg::Tier::Three},
               {ArchId::NemotronHMoe, reg::QuantSet(weight_types()), reg::Tier::Three},
               {ArchId::Inkling2Loop, reg::QuantSet(weight_types()), reg::Tier::Three},
               {ArchId::Kolibri1, reg::QuantSet(weight_types()), reg::Tier::Three},
               {ArchId::Mistral3, reg::QuantSet(weight_types()), reg::Tier::Three},
               {ArchId::GraniteDocling, reg::QuantSet(weight_types()), reg::Tier::Three}},
              create,
              false});
    reg::add_embed({"cpu", probe,
                    [](const qwen3_embed::Model& m, int) { return qwen3_embed::make_cpu_embedder(m, false); },
                    /*auto_pick=*/false});
    reg::add_embed({"cpu-f32", probe,
                    [](const qwen3_embed::Model& m, int) { return qwen3_embed::make_cpu_embedder(m, true); },
                    /*auto_pick=*/false});
    reg::add_audio({"cpu", probe, [](const std::string& path, int) { return models::audio::load_cpu_model(path); },
                    /*auto_pick=*/false});
}

}  // namespace tona::backend::cpu
