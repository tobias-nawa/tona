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
#include "server/cli/server_cli.h"
#include "server/context/context_hook.h"
#include "server/model_pool.h"
#include "server/scheduler/model_scheduler.h"
#include "server/tona_v1/job_store.h"

namespace tona::server {

class OcrService;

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
        Guard(CodingActivity* owner, std::string model, std::string project = {});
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
        std::string project_;
        bool tool_use_ = false;
    };

    Guard enter(std::string model, std::string project = {});
    bool active() const;
    std::string model() const;
    std::string project() const;
    int64_t retry_after_ms() const;
    void set_cooldown(std::chrono::milliseconds cooldown);

private:
    void leave(const std::string& model, const std::string& project, bool tool_use);

    mutable std::mutex mu_;
    int active_requests_ = 0;
    Clock::time_point cooldown_until_{};
    std::chrono::milliseconds cooldown_{kDefaultCooldown};
    std::string model_;
    std::string project_;
};

// True when req comes from a coding agent harness (X-Tona-Project or x-claude-code-session-id header present).
bool is_coding_agent_request(const httplib::Request& req);
// True when req carries X-Tona-Client: app (sent by tona-app chat requests).
bool is_app_request(const httplib::Request& req);
// True when req carries X-Tona-Force: 1/true (user confirmed unloading coding model).
bool is_force_request(const httplib::Request& req);
// True when JSON body has "stream": true.
bool peek_request_stream(const json& body);
bool peek_request_stream(const std::string& req_body);

struct ServerContext {
    ServerOptions opt;
    httplib::Server svr;
    std::atomic<bool> ready{false};
    // A stop in progress (stop_server): the conversations are saved before the engines go, until the deadline (steady
    // clock, ns since its epoch); a second stop signal sets stop_abort and ends the saving at once
    std::atomic<bool> stopping{false}, stop_abort{false};
    std::atomic<int64_t> stop_deadline_ns{0};
    std::mutex load_mu;     // guards load_error and config
    std::mutex refresh_mu;  // serializes POST /admin/models/refresh
    std::string load_error;
    json config;
    ModelPool pool;
    // An embedding model instead of a chat model: only slot.embed is loaded, engine and the chat parts stay null, and
    // /v1/embeddings is served instead of the chat routes (register_embeddings_routes)
    bool embedding = false;
    // Audio-only mode: no LLM GGUF configured, only /v1/audio/transcriptions, /status, /health, and /tona/v1/* run.
    bool audio_only = false;
    std::shared_ptr<tona::audio::AudioService> audio;
    // POST /v1/ocr: the page-reading model, loaded on demand beside whatever the server serves (never the chat slot)
    std::shared_ptr<OcrService> ocr;
    std::atomic<bool> ocr_stop{false};  // set on shutdown so a page being read stops between model calls
    CodingActivity coding;
    ModelScheduler scheduler;
    JobStore jobs;
    // Optional callback invoked by POST /admin/models/refresh; returns count of newly registered slots
    std::function<size_t()> refresh_models;
    // Declared after pool so the Lookback thread joins and cancels background jobs before slots tear down
    std::unique_ptr<ContextHook> context;

    std::shared_ptr<ModelSlot> active() { return pool.active(); }
    std::shared_ptr<const ModelSlot> active() const { return pool.active(); }
};

std::vector<int32_t> prompt_of(const ModelSlot& slot, const Request& q);
// The job's prompt ids, image spans and images. std::invalid_argument: the request cannot be served (HTTP 400);
// ImageEncoderMissing: it names images and no encoder runs (HTTP 501).
struct ImageEncoderMissing : std::runtime_error {
    ImageEncoderMissing() : std::runtime_error("this server build cannot encode images yet") {}
};
void fill_prompt(const ModelSlot& slot, const Request& q, Job& job);
// Checks the request against the model's vocabulary (logit_bias ids); std::invalid_argument: HTTP 400
void check_request_fields(const ModelSlot& slot, const Request& q);
// Tells the client which top-level fields of the body were accepted without effect: response header
// X-Tona-Ignored-Fields, and one log line per client (User-Agent) and field. Call before the response starts.
void note_ignored_fields(const httplib::Request& req, httplib::Response& res, const json& body, bool openai);
// "vision" object of /status and /v1/models
json vision_json(const ModelSlot& slot);
// Effective public model ID for a slot (slot.id when non-empty and not "default", else global model_id())
std::string slot_model_id(const ServerContext& ctx, const ModelSlot& slot);
void send_error(httplib::Response& res, int status, const json& body);
// Sends HTTP 413 Payload Too Large in OpenAI or Anthropic JSON error format.
void send_payload_too_large(httplib::Response& res, bool openai_format);
// Registers a POST route with a hard ctx.opt.max_json_body_bytes body cap enforced during streaming read, so oversized
// JSON requests (including chunked or compressed bodies) return HTTP 413 before buffering or JSON parsing.
void register_json_post(ServerContext& ctx, const std::string& pattern, bool openai_format,
                        std::function<void(const httplib::Request&, httplib::Response&)> handler);
// Resolves the requested "model" field from parsed body (or raw req_body) against ctx.pool; sends 404 and returns
// nullptr if unknown.
std::shared_ptr<ModelSlot> resolve_request_slot(ServerContext& ctx, const json& body, httplib::Response& res,
                                                bool openai_format);
std::shared_ptr<ModelSlot> resolve_request_slot(ServerContext& ctx, const std::string& req_body, httplib::Response& res,
                                                bool openai_format);
// Acquires a lifecycle lease for a /v1/* request, performing an exclusive hot-swap through ctx.pool if needed; on
// failure sends 503 and returns null.
std::shared_ptr<ModelLifecycle::Lease> acquire_request_lease(ServerContext& ctx, const std::shared_ptr<ModelSlot>& slot,
                                                             httplib::Response& res, bool openai_format);
// Single-slot overload without pool-level swapping (for direct unit tests).
std::shared_ptr<ModelLifecycle::Lease> acquire_request_lease(ModelSlot& slot, httplib::Response& res,
                                                             bool openai_format);
// tona_warm field of a warm-up answer: prompt tokens the stored state covers, the prompt, the last stored position, and
// whether a real request interrupted it
json warm_json(const Job& j);
// True when the loop guard ended the reply (finish reason length / stop reason max_tokens). Answers carry the extra
// field "tona_stop": "loop" then, and no such field otherwise, so a client can tell it from the plain length limit.
inline bool ended_by_loop(const Job& j) { return j.why == Stop::loop && j.stop_seq.empty(); }

// Sends 409 coding_active (OpenAI or Anthropic nested envelope + X-Tona-Error-Code header) and returns false when a
// tona-app request arrives while a coding agent holds the GPU exclusively without user confirmation (X-Tona-Force: 1).
bool check_app_scheduler_guard(ServerContext& ctx, const httplib::Request& req, httplib::Response& res,
                               bool openai_format);
// Estimates VRAM/RAM footprint of slot from its loaded backend or on-disk GGUF shard sizes.
ModelFootprint estimate_slot_footprint(const ModelSlot& slot, bool unified);
// Re-evaluates ctx.scheduler co-residency from hardware totals and registered model footprints.
void refresh_scheduler_co_residency(ServerContext& ctx);

// Configures the primary slot's ModelSlotSpec from ctx.opt, attaches lifecycles via attach_fn(slot, lazy), registers
// any catalog/models-dir entries, and wires ctx.refresh_models when a catalog or models directory is configured.
void setup_server_pool(ServerContext& ctx, const std::string& model_path,
                       const std::function<void(ModelSlot&, bool)>& attach_fn);
// Cancels active Lookback background jobs, wakes scheduler waiters, and stops the HTTP listener.
void stop_server(ServerContext& ctx);
// Joins the Lookback thread before draining model lifecycles so active idle jobs never stall shutdown.
void shutdown_server(ServerContext& ctx);

// Typed JSON response returned by shared control handlers so /tona/v1/* and /admin/* serialize JSON once.
struct ControlResponse {
    int status = 200;
    json body = json::object();
    std::vector<std::pair<std::string, std::string>> headers;
};

// Shared helpers exposed by routes_status.cpp for /tona/v1/* and /admin/* control endpoints.
json build_lifecycle_json(const ServerContext& ctx, const LifecycleSnapshot& snap);
void add_coding_status_fields(const ServerContext& ctx, const std::string& fallback_model, json& out);
ControlResponse exec_model_load(ServerContext& ctx);
ControlResponse exec_model_unload(ServerContext& ctx);
ControlResponse exec_model_switch(ServerContext& ctx, const json& req_body);
ControlResponse exec_scheduler_yield(ServerContext& ctx);
ControlResponse exec_models_refresh(ServerContext& ctx);
void send_control_response(httplib::Response& res, ControlResponse r, const char* api_version = nullptr);

// /v1/* needs the API key (if set); until the model is loaded only /status answers
void register_gate(ServerContext& ctx);
// /status, /health, /v1/models, /admin/*, exception handler and request log
void register_status_routes(ServerContext& ctx);
// /tona/v1/* (status, capabilities, models, scheduler, jobs, context/ledger)
void register_tona_v1_routes(ServerContext& ctx);
void register_anthropic_routes(ServerContext& ctx);
void register_openai_routes(ServerContext& ctx);
// POST /v1/embeddings (OpenAI) on slot.embed
void register_embeddings_routes(ServerContext& ctx);
void register_audio_routes(ServerContext& ctx);
// POST /admin/forget: removes what the prompt cache kept of a deleted chat (routes/forget.cpp)
void register_forget_routes(ServerContext& ctx);

}  // namespace tona::server
