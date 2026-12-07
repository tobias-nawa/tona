// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The cpu backend's entry in the backend registry (core/registry.h). Never taken by "auto" (auto_pick false): only
// --backend cpu names it, so it is not in backends/auto_order.txt
#include "backends/cpu/cpu.h"
#include "core/registry.h"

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
}

}  // namespace tona::backend::cpu
