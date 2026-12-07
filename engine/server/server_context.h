// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// State shared by the HTTP routes and the startup code
#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "base/io/httplib_include.h"
#include "base/net.h"
#include "media/audio/service.h"
#include "server/api.h"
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
    // On-demand lifecycle (#291): 0 = never auto-unload, -1 = never auto-exit
    int64_t idle_unload_s = 0;
    int64_t idle_exit_s = -1;
    bool lazy_load = false;
    bool allow_no_auth = false;
    size_t max_audio_bytes = tona::audio::kMaxUploadBytes;
};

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
void send_error(httplib::Response& res, int status, const json& body);
// Resolves the requested "model" field from req_body against ctx.pool; sends 404 and returns nullptr if unknown.
ModelSlot* resolve_request_slot(ServerContext& ctx, const std::string& req_body, httplib::Response& res,
                                bool openai_format);
// Acquires a lifecycle lease for a /v1/* request (loading on demand if unloaded); on failure sends 503 and returns null
std::shared_ptr<ModelLifecycle::Lease> acquire_request_lease(ModelSlot& slot, httplib::Response& res,
                                                             bool openai_format);
// tona_warm field of a warm-up answer: prompt tokens the stored state covers, the prompt, the last stored position, and
// whether a real request interrupted it
json warm_json(const Job& j);

// /v1/* needs the API key (if set); until the model is loaded only /status answers
void register_gate(ServerContext& ctx);
// /status, /health, /v1/models, exception handler and request log
void register_status_routes(ServerContext& ctx);
void register_anthropic_routes(ServerContext& ctx);
void register_openai_routes(ServerContext& ctx);
// POST /v1/embeddings (OpenAI) on slot.embed
void register_embeddings_routes(ServerContext& ctx);
void register_audio_routes(ServerContext& ctx);

}  // namespace tona::server
