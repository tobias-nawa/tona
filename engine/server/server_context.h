// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// State shared by the HTTP routes and the startup code
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "base/io/httplib_include.h"
#include "base/net.h"
#include "media/audio/service.h"
#include "server/api.h"
#include "server/context/context_hook.h"
#include "server/model_pool.h"

namespace tona::server {

struct ServerOptions {
    std::string host = "127.0.0.1", dflash_path, mtp_path, api_key;
    int port = tona::kDefaultPort;
    int64_t ctx = 16384;
    bool think_default = false;
    std::string backend;  // --backend, else TONA_BACKEND, else "auto"
    // Vision input: on when the model has a tower (an mmproj file next to it or --mmproj); --no-vision opts out
    std::string mmproj_path;
    bool vision = true;
    // Multi-model hot-swap catalog (--models-catalog JSON file or --models-dir scan)
    std::string models_catalog_path;
    std::string models_dir;
    // On-demand lifecycle (#291): 0 = never auto-unload, -1 = never auto-exit
    int64_t idle_unload_s = 0;
    int64_t idle_exit_s = -1;
    bool lazy_load = false;
    bool allow_no_auth = false;
    size_t max_audio_bytes = tona::audio::kMaxUploadBytes;
};

// Tracks active coding-agent requests (X-Tona-Project or x-claude-code-session-id). Finishing with tool_use/tool_calls
// arms a short cooldown (default 30 s) because the agent is mid-loop executing a tool; finishing with end_turn/stop
// clears the cooldown immediately (0 s).
class CodingActivity {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr std::chrono::milliseconds kDefaultCooldown{30000};

    class Guard {
    public:
        Guard() = default;
        Guard(CodingActivity* owner, std::string model);
        Guard(Guard&& other) noexcept;
        Guard& operator=(Guard&& other) noexcept;
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;
        ~Guard();

        void mark_tool_use() { tool_use_ = true; }
        void release();

    private:
        CodingActivity* owner_ = nullptr;
        std::string model_;
        bool tool_use_ = false;
    };

    Guard enter(std::string model);
    bool active() const;
    std::string model() const;
    void set_cooldown(std::chrono::milliseconds cooldown);

private:
    void leave(const std::string& model, bool tool_use);

    mutable std::mutex mu_;
    int active_requests_ = 0;
    Clock::time_point cooldown_until_{};
    std::chrono::milliseconds cooldown_{kDefaultCooldown};
    std::string model_;
};

// True when req comes from a coding agent harness (X-Tona-Project or x-claude-code-session-id header present).
bool is_coding_agent_request(const httplib::Request& req);

struct ServerContext {
    ServerOptions opt;
    httplib::Server svr;
    std::atomic<bool> ready{false};
    std::mutex load_mu;  // guards load_error and config
    std::string load_error;
    json config;
    ModelPool pool;
    // An embedding model instead of a chat model: only slot.embed is loaded, engine and the chat parts stay null, and
    // /v1/embeddings is served instead of the chat routes (register_embeddings_routes)
    bool embedding = false;
    std::shared_ptr<tona::audio::AudioService> audio;
    CodingActivity coding;
    // Optional callback invoked by POST /admin/models/refresh; returns count of newly registered slots
    std::function<size_t()> refresh_models;
    // Declared after pool so the Lookback thread joins and cancels background jobs before slots tear down
    std::unique_ptr<ContextHook> context;

    ModelSlot& active() { return pool.active(); }
    const ModelSlot& active() const { return pool.active(); }
};

std::vector<int32_t> prompt_of(const ModelSlot& slot, const Request& q);
// The job's prompt ids, image spans and images. std::invalid_argument: the request cannot be served (HTTP 400);
// ImageEncoderMissing: it names images and no encoder runs (HTTP 501).
struct ImageEncoderMissing : std::runtime_error {
    ImageEncoderMissing() : std::runtime_error("this server build cannot encode images yet") {}
};
void fill_prompt(const ModelSlot& slot, const Request& q, Job& job);
// "vision" object of /status and /v1/models
json vision_json(const ModelSlot& slot);
// Effective public model ID for a slot (slot.id when non-empty and not "default", else global model_id())
std::string slot_model_id(const ServerContext& ctx, const ModelSlot& slot);
void send_error(httplib::Response& res, int status, const json& body);
// Resolves the requested "model" field from req_body against ctx.pool; sends 404 and returns nullptr if unknown.
ModelSlot* resolve_request_slot(ServerContext& ctx, const std::string& req_body, httplib::Response& res,
                                bool openai_format);
// Acquires a lifecycle lease for a /v1/* request, performing an exclusive hot-swap through ctx.pool if needed; on
// failure sends 503 and returns null.
std::shared_ptr<ModelLifecycle::Lease> acquire_request_lease(ServerContext& ctx, ModelSlot& slot,
                                                             httplib::Response& res, bool openai_format);
// Single-slot overload without pool-level swapping (for direct unit tests).
std::shared_ptr<ModelLifecycle::Lease> acquire_request_lease(ModelSlot& slot, httplib::Response& res,
                                                             bool openai_format);
// tona_warm field of a warm-up answer: prompt tokens the stored state covers, the prompt, the last stored position, and
// whether a real request interrupted it
json warm_json(const Job& j);

// Configures the primary slot's ModelSlotSpec from ctx.opt, attaches lifecycles via attach_fn(slot, lazy), registers
// any catalog/models-dir entries, and wires ctx.refresh_models when a catalog or models directory is configured.
void setup_server_pool(ServerContext& ctx, const std::string& model_path,
                       const std::function<void(ModelSlot&, bool)>& attach_fn);

// /v1/* needs the API key (if set); until the model is loaded only /status answers
void register_gate(ServerContext& ctx);
// /status, /health, /v1/models, /admin/*, exception handler and request log
void register_status_routes(ServerContext& ctx);
void register_anthropic_routes(ServerContext& ctx);
void register_openai_routes(ServerContext& ctx);
// POST /v1/embeddings (OpenAI) on slot.embed
void register_embeddings_routes(ServerContext& ctx);
void register_audio_routes(ServerContext& ctx);

}  // namespace tona::server
