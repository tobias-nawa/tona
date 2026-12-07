// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/model_registry.h"

#include <stdexcept>
#include <utility>

#include "models/granite_docling/granite_docling.h"
#include "models/inkling/inkling2_loop.h"
#include "models/kolibri1/kolibri1.h"
#include "models/ministral3/ministral3.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "models/qwen35moe/qwen35moe.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona {

std::unique_ptr<ModelBase> load_model(const std::string& path) {
    // Open and parse the GGUF once, then move ownership into the concrete model module
    Gguf gguf(path);
    const ArchId id = detect_arch(gguf);
    switch (id) {
        case ArchId::Qwen4Exp:
            return std::make_unique<Qwen4ExpModel>(std::move(gguf));
        case ArchId::Qwen35Moe:
            return std::make_unique<Qwen35MoeModel>(std::move(gguf));
        case ArchId::NemotronHMoe:
            return std::make_unique<NemotronHMoeModel>(std::move(gguf));
        case ArchId::Inkling2Loop:
            return std::make_unique<Inkling2LoopModel>(std::move(gguf));
        case ArchId::Kolibri1:
            return std::make_unique<Kolibri1Model>(std::move(gguf));
        case ArchId::Mistral3:
            return std::make_unique<Mistral3Model>(std::move(gguf));
        case ArchId::GraniteDocling:
            return std::make_unique<GraniteDoclingModel>(std::move(gguf));
    }
    throw std::logic_error("unhandled ArchId");
}

}  // namespace tona
