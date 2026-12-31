// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Out-of-line ModelSlot constructor, destructor, and runtime reset so model_pool.h can forward-declare concrete model
// and engine types without pulling their headers into every server TU.
#include "core/backend.h"
#include "gguf/gguf.h"
#include "gguf/tokenizer.h"
#include "media/image/mmproj.h"
#include "models/chat/chat_format.h"
#include "models/model_base.h"
#include "models/nemotron_h/dflash.h"
#include "models/qwen3_embed/service.h"
#include "models/qwen4exp/qwen4exp.h"
#include "server/engine.h"
#include "server/generator.h"
#include "server/model_pool.h"

namespace tona::server {

ModelSlot::ModelSlot() = default;
ModelSlot::~ModelSlot() = default;

void ModelSlot::release_card() {
    std::lock_guard lk(card_mu);
    for (auto& [key, release] : card_release) release();
}

void ModelSlot::reset_runtime() {
    release_card();
    embed = nullptr;
    engine = nullptr;
    gen = nullptr;
    backend = nullptr;
    mtp = nullptr;
    dfl = nullptr;
    dg = nullptr;
    vision_encoder = false;
    vision_setup = {};
    tower = nullptr;
    wm_gates = {};
    tok = nullptr;
    chat = nullptr;
    model = nullptr;
}

}  // namespace tona::server
