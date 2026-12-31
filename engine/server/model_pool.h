// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pool of loaded/loadable model slots keyed by model ID, each with its own ModelLifecycle.
// Single-model servers register one default slot; multi-model servers register all installed slots and perform
// serialized exclusive GPU hot-swaps so at most one model holds VRAM at a time.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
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

struct ModelSlotSpec {
    std::string model_path;
    std::string drafter_flag;  // "--mtp", "--dflash", or ""
    std::string drafter_path;
    std::string mmproj_path;
    std::string profile_path;
    int64_t n_ctx = 0;  // 0: inherit ServerOptions::ctx
};

struct ModelSlot : std::enable_shared_from_this<ModelSlot> {
    std::string id;
    std::string display_name;
    std::string task;  // optional catalog task ("coding", "knowledge", "documents", "embeddings", "chat")
    std::vector<std::string> aliases;
    ModelSlotSpec spec;
    std::atomic<bool> removed{false};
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

    // Users of the memory the engine's backend lends (the page reader): each gives it back, and drops what it built in
    // it, before the engine and the backend go, so nothing built in a lent range outlives the backend it borrowed from
    std::mutex card_mu;
    std::map<const void*, std::function<void()>> card_release;
    void release_card() {
        std::lock_guard lk(card_mu);
        for (auto& [key, release] : card_release) release();
    }

    void reset_runtime() {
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
};

struct SlotIdentity {
    std::string id;
    std::string display_name;
    std::string task;
};

struct SwitchResult {
    bool found = false;
    bool ok = false;
    std::string error;
    std::shared_ptr<ModelSlot> slot;
};

struct LoadResult {
    bool has_lifecycle = false;
    bool ok = false;
    std::string error;
};

struct RemoveResult {
    bool found = false;
    bool ok = false;
    bool last_slot = false;
    std::string error;
};

struct ModelCatalogEntry;

class ModelPool {
public:
    ModelPool();
    ~ModelPool();
    ModelPool(const ModelPool&) = delete;
    ModelPool& operator=(const ModelPool&) = delete;

    // Adds a new model slot (or returns an existing slot with the same id).
    ModelSlot& add(std::string id, bool make_default = false);
    // Publishes a fully populated slot atomically under mu_ if no slot with the same id exists; returns true if added.
    bool add_populated(std::shared_ptr<ModelSlot> slot);
    std::mutex& catalog_mutex() { return catalog_mu_; }
    void add_alias(ModelSlot& slot, std::string alias);
    // Updates the default slot's identity once GGUF metadata is loaded.
    void set_default_identity(std::string id, std::string display_name);
    // Updates a slot's identity from GGUF metadata: replaces "default" id, else keeps the registered catalog id and
    // records the GGUF id as an alias so either name routes to the same slot.
    void set_slot_identity(ModelSlot& slot, std::string id, std::string display_name);
    // Records an explicit task label on a slot when none is set yet (catalog metadata takes precedence over model
    // fallback).
    void set_slot_task(ModelSlot& slot, std::string task);
    // Thread-safe snapshot of a slot's identity fields (avoids concurrent reads while identity updates run).
    SlotIdentity identity_of(const ModelSlot& slot) const;
    // Thread-safe snapshot of a slot's load specification (avoids concurrent reads while catalog refresh runs).
    ModelSlotSpec spec_of(const ModelSlot& slot) const;
    // Fills empty spec fields on an existing slot from a catalog entry under mu_ without overwriting primary values.
    void fill_slot_spec(ModelSlot& slot, const ModelCatalogEntry& entry);

    void set_active(const ModelSlot& slot);
    bool is_active(const ModelSlot& slot) const;

    // Exact match on slot id or aliases (no fallback).
    std::shared_ptr<ModelSlot> find(const std::string& id);
    std::shared_ptr<const ModelSlot> find(const std::string& id) const;

    // Resolves requested_model to a slot:
    // - empty or "default" -> active default slot
    // - exact id or alias match -> that slot
    // - single-slot pool -> default slot
    // - multi-slot pool with "claude-*" alias (Claude Code subagents) -> active default slot
    // - multi-slot pool with unknown id -> nullptr
    std::shared_ptr<ModelSlot> resolve(const std::string& requested_model);
    std::shared_ptr<const ModelSlot> resolve(const std::string& requested_model) const;

    // Acquires a lifecycle lease on target; when evict_others is true (single-model GPU budget), drains and unloads
    // any other loaded slot under swap_mu_ first. When false (co-resident budget), keeps other loaded slots resident.
    ModelLifecycle::LeaseResult acquire_lease(const std::shared_ptr<ModelSlot>& target, bool evict_others = true);
    ModelLifecycle::LeaseResult acquire_lease(ModelSlot& target, bool evict_others = true);

    // Switches the active default slot to id live in-process: drains and unloads other loaded slots when evict_others
    // is true, marks id active, and loads it synchronously.
    SwitchResult switch_to(const std::string& id, bool evict_others = true);

    // Loads the currently active slot synchronously, evicting other loaded slots under swap_mu_ when evict_others is
    // true.
    LoadResult load_active(bool evict_others = true);

    // Drains, unloads, shuts down, and unregisters slot id when more than one slot exists. Refuses to remove the last
    // remaining slot so active() always stays valid.
    RemoveResult remove(const std::string& id);

    // Shuts down every registered slot's lifecycle thread cleanly.
    void shutdown_all();

    // Snapshots every slot that owns a ModelLifecycle (releases mu_ before locking each lifecycle).
    std::vector<IdleExitSnapshot> idle_exit_snapshots() const;

    std::shared_ptr<ModelSlot> active();
    std::shared_ptr<const ModelSlot> active() const;
    std::vector<std::shared_ptr<ModelSlot>> all();
    size_t size() const;

private:
    std::shared_ptr<ModelSlot> find_locked(const std::string& id) const;
    std::shared_ptr<ModelSlot> resolve_locked(const std::string& requested_model) const;
    bool contains(const ModelSlot& slot) const;
    bool drain_others_locked(const ModelSlot& keep);

    mutable std::mutex mu_;
    std::mutex swap_mu_;     // serializes exclusive unload-then-load transitions across slots
    std::mutex catalog_mu_;  // serializes catalog registration / refresh
    std::vector<std::shared_ptr<ModelSlot>> slots_;
    size_t default_idx_ = 0;
};

struct ModelCatalogEntry {
    std::string id;
    std::string display_name;
    std::string task;
    ModelSlotSpec spec;
};

constexpr int kModelCatalogVersion = 1;

// Reads a JSON catalog file written by tona (either {"version": 1, "models": [...]} or a top-level array).
// Omitted "version" defaults to 1; unsupported versions (< 1 or > kModelCatalogVersion) are rejected with an error.
// Entries whose model_path does not exist on disk are skipped.
std::vector<ModelCatalogEntry> load_model_catalog_file(const std::string& path, std::string* error = nullptr);

// Scans immediate subdirectories of dir (<dir>/<model_id>/*.gguf), skipping drafter/mmproj-only directories and
// preferring shard 1 (-00001-of-) for split GGUF models.
std::vector<ModelCatalogEntry> scan_models_dir(const std::string& dir);

// Registers catalog entries into pool. If an entry matches primary_path while the active slot still has the
// placeholder id "default", renames that slot to the catalog id and fills missing metadata. For every newly added
// slot, invokes on_new_slot so the caller can attach a ModelLifecycle. Returns the count of newly added slots.
using SlotInitFn = std::function<void(ModelSlot&)>;
size_t register_catalog_entries(ModelPool& pool, const std::vector<ModelCatalogEntry>& entries,
                                const std::string& primary_path, const SlotInitFn& on_new_slot);

// Evaluates pool-wide idle-exit readiness across all registered slots that own a lifecycle.
std::optional<ModelLifecycle::Clock::duration> pool_idle_exit_wait(const ModelPool& pool,
                                                                   std::chrono::milliseconds idle_exit,
                                                                   ModelLifecycle::Clock::time_point now);

}  // namespace tona::server
