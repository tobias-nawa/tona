// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The CUDA backend's entry in the backend registry (core/registry.h); register_builtin() (generated from
// backends/register_all.cpp.in) calls it when the build links this backend
#include "backends/cuda/cuda.h"
#include "backends/cuda/vision/encoder_cuda.h"
#include "core/registry.h"

namespace tona::cuda {

void register_backend() {
    namespace reg = backend::registry;
    reg::add({"cuda",
              probe,
              {{ArchId::Qwen35Moe, reg::QuantSet(weight_types()), reg::Tier::One},
               {ArchId::Qwen4Exp, reg::QuantSet(weight_types()), reg::Tier::One},
               {ArchId::NemotronHMoe, reg::QuantSet(weight_types()), reg::Tier::One},
               {ArchId::Inkling2Loop, reg::QuantSet(weight_types()), reg::Tier::One},
               {ArchId::Kolibri1, reg::QuantSet(weight_types()), reg::Tier::One},
               {ArchId::Mistral3, reg::QuantSet(weight_types()), reg::Tier::One},
               {ArchId::GraniteDocling, reg::QuantSet(weight_types()), reg::Tier::One}},
              create_any});
    reg::add_embed({"cuda", probe, create_qwen3_embed, /*auto_pick=*/true});
    reg::add_vision({"cuda", probe,
                     [](const vision::Mmproj& tower, bool resident) {
                         return std::make_shared<vision::CudaEncoder>(
                             tower, resident ? vision::TowerPlacement::Resident : vision::TowerPlacement::Streamed);
                     },
                     /*auto_pick=*/true});
    // The page reader: tower and text model on the card (off with TONA_READER_GPU=0)
    reg::add_reader({"cuda", reader_probe, build_reader, reader_arena_bytes, reader_available, /*auto_pick=*/true});
}

}  // namespace tona::cuda
