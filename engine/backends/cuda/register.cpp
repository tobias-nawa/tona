// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The CUDA backend's entry in the backend registry (core/registry.h); register_builtin() (generated from
// backends/register_all.cpp.in) calls it when the build links this backend
#include "backends/cuda/cuda.h"
#include "core/registry.h"

namespace tona::cuda {

void register_backend() {
    namespace reg = backend::registry;
    reg::add({"cuda",
              probe,
              {{ArchId::Qwen35Moe, reg::QuantSet(weight_types()), reg::Tier::Three},
               {ArchId::Qwen4Exp, reg::QuantSet(weight_types()), reg::Tier::Three},
               {ArchId::NemotronHMoe, reg::QuantSet(weight_types()), reg::Tier::Three},
               {ArchId::Inkling2Loop, reg::QuantSet(weight_types()), reg::Tier::Three},
               {ArchId::Kolibri1, reg::QuantSet(weight_types()), reg::Tier::Three},
               {ArchId::Mistral3, reg::QuantSet(weight_types()), reg::Tier::Three}},
              create_any});
    qwen3_embed::register_backend("cuda", create_qwen3_embed, [] {
        std::string why;
        return probe(why);
    });
}

}  // namespace tona::cuda
