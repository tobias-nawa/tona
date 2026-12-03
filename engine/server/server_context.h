// State shared by the HTTP routes and the startup code
#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "base/io/httplib_include.h"
#include "gguf/tokenizer.h"
#include "media/image/mmproj.h"
#include "models/chat/chat_format.h"
#include "models/model_base.h"
#include "models/nemotron_h/dflash.h"
#include "models/qwen4exp/qwen4exp.h"
#include "server/api.h"
#include "server/engine.h"
#include "server/generator.h"
#include "server/lifecycle.h"
#include "server/prompt_images.h"
#include "watermark/mark.h"

namespace tona::server {

struct ServerOptions {
    std::string host = "127.0.0.1", dflash_path, mtp_path, api_key;
    int port = 8662;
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
};

struct ServerContext {
    ServerOptions opt;
    httplib::Server svr;
    std::atomic<bool> ready{false};
    std::mutex load_mu;  // guards load_error and config
    std::string load_error;
    json config;
    // Declaration order is destruction order backwards: the engine goes first
    std::unique_ptr<tona::ModelBase> model;  // any architecture; the Coder-only parts take model_as<Qwen4ExpModel>
    const ChatFormat* chat = nullptr;        // format of the model's family, set at load
    std::unique_ptr<tona::Tokenizer> tok;
    tona::watermark::GateTables wm_gates;   // rebuilt on every load_all() for the active tokenizer
    std::unique_ptr<vision::Mmproj> tower;  // null: the model has no tower or it is off
    VisionSetup vision_setup;               // dims point into tower
    bool vision_encoder = false;            // an encoder runs on the backend (until then image requests get HTTP 501)
    std::unique_ptr<tona::Gguf> dg;
    std::unique_ptr<tona::ref::DFlash> dfl;
    std::unique_ptr<tona::MtpHead> mtp;
    std::unique_ptr<tona::backend::Backend> backend;  // the backend the registry picked
    std::unique_ptr<Generator> gen;
    std::unique_ptr<Engine> engine;
    std::unique_ptr<ModelLifecycle> lifecycle;  // destroyed first: stops idle timer before tearing down engine/backend
};

std::vector<int32_t> prompt_of(const ServerContext& ctx, const Request& q);
// The job's prompt ids, image spans and images. std::invalid_argument: the request cannot be served (HTTP 400);
// ImageEncoderMissing: it names images and no encoder runs (HTTP 501).
struct ImageEncoderMissing : std::runtime_error {
    ImageEncoderMissing() : std::runtime_error("this server build cannot encode images yet") {}
};
void fill_prompt(const ServerContext& ctx, const Request& q, Job& job);
// "vision" object of /status and /v1/models
json vision_json(const ServerContext& ctx);
void send_error(httplib::Response& res, int status, const json& body);
// Acquires a lifecycle lease for a /v1/* request (loading on demand if unloaded); on failure sends 503 and returns null
std::shared_ptr<ModelLifecycle::Lease> acquire_request_lease(ServerContext& ctx, httplib::Response& res,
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

}  // namespace tona::server
