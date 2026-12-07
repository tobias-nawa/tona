// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <stdexcept>

#include "models/granite_docling/ref/ref_granite_docling.h"
#include "models/inkling/ref/ref_inkling2_loop.h"
#include "models/kolibri1/ref/ref_kolibri1.h"
#include "models/ministral3/ref/ref_ministral3.h"
#include "models/nemotron_h/ref/ref_nemotron_h.h"
#include "models/qwen35moe/ref/ref_qwen35moe.h"
#include "models/qwen4exp/ref/ref_qwen4exp.h"
#include "models/ref/ref.h"

namespace tona::ref {

std::unique_ptr<Oracle> make_oracle(const ModelBase& m) {
    switch (m.arch()) {
        case ArchId::Qwen4Exp:
            return std::make_unique<Qwen4ExpOracle>(model_as<Qwen4ExpModel>(m));
        case ArchId::Qwen35Moe:
            return std::make_unique<Qwen35MoeOracle>(model_as<Qwen35MoeModel>(m));
        case ArchId::NemotronHMoe:
            return std::make_unique<NemotronHOracle>(model_as<NemotronHMoeModel>(m));
        case ArchId::Inkling2Loop:
            return std::make_unique<Inkling2Oracle>(model_as<Inkling2LoopModel>(m));
        case ArchId::Kolibri1:
            return std::make_unique<Kolibri1Oracle>(model_as<Kolibri1Model>(m));
        case ArchId::Mistral3:
            return std::make_unique<Mistral3Oracle>(model_as<Mistral3Model>(m));
        case ArchId::GraniteDocling:
            return std::make_unique<GraniteDoclingOracle>(model_as<GraniteDoclingModel>(m));
    }
    throw std::logic_error("unhandled ArchId");
}

}  // namespace tona::ref
