// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pool of loaded/loadable model slots keyed by model ID, each with its own ModelLifecycle.
// Single-model servers register one default slot; multi-model servers can register additional slots and route
// OpenAI/Anthropic requests by the requested "model" field.
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/backend.h"
#include "gguf/tokenizer.h"
#include "media/image/mmproj.h"
#include "models/chat/chat_format.h"
#include "models/model_base.h"
#include "models/nemotron_h/dflash.h"
#include "models/qwen3_embed/service.h"
#include "models/qwen4exp/qwen4exp.h"
#include "server/engine.h"
#include "server/generator.h"
#include "server/lifecycle.h"
#include "server/prompt_images.h"
#include "watermark/mark.h"

namespace tona::server {

struct ModelSlot {
    std::string id;
    std::string display_name;
    // Declaration order is reverse destruction order: lifecycle stops first, then engine/gen/backend/model
    std::unique_ptr<tona::ModelBase> model;
    const ChatFormat* chat = nullptr;
    std::unique_ptr<tona::Tokenizer> tok;
    tona::watermark::GateTables wm_gates;  // rebuilt on every load_all() for the active tokenizer
    std::unique_ptr<vision::Mmproj> tower;
    VisionSetup vision_setup;
    bool vision_encoder = false;
    std::unique_ptr<tona::Gguf> dg;
    std::unique_ptr<tona::ref::DFlash> dfl;
    std::unique_ptr<tona::MtpHead> mtp;
    std::unique_ptr<tona::backend::TextBackend> backend;
    std::unique_ptr<Generator> gen;
    std::unique_ptr<Engine> engine;
    std::unique_ptr<tona::qwen3_embed::EmbeddingService> embed;
    std::unique_ptr<ModelLifecycle> lifecycle;

    void reset_runtime() {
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
};

struct SlotIdentity {
    std::string id;
    std::string display_name;
};

class ModelPool {
public:
    ModelPool();
    ~ModelPool() = default;
    ModelPool(const ModelPool&) = delete;
    ModelPool& operator=(const ModelPool&) = delete;

    // Adds a new model slot (or returns an existing slot with the same id).
    ModelSlot& add(std::string id, bool make_default = false);
    // Updates the default slot's identity once GGUF metadata is loaded.
    void set_default_identity(std::string id, std::string display_name);
    // Thread-safe snapshot of a slot's identity fields (avoids concurrent reads while set_default_identity runs).
    SlotIdentity identity_of(const ModelSlot& slot) const;

    // Resolves requested_model to a slot:
    // - empty or "default" -> default slot
    // - exact id match -> that slot
    // - single-slot pool -> default slot (preserves Claude Code / OpenAI client compatibility)
    // - multi-slot pool with unknown id -> nullptr
    ModelSlot* resolve(const std::string& requested_model);
    const ModelSlot* resolve(const std::string& requested_model) const;

    ModelSlot& active();
    const ModelSlot& active() const;
    std::vector<ModelSlot*> all();
    size_t size() const;

private:
    ModelSlot* resolve_locked(const std::string& requested_model) const;

    mutable std::mutex mu_;
    std::vector<std::unique_ptr<ModelSlot>> slots_;
    size_t default_idx_ = 0;
};

}  // namespace tona::server
