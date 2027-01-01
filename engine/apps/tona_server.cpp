// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HTTP server with the Anthropic (/v1/messages) and OpenAI API (/v1/chat/completions), streaming over SSE. A Qwen3
// embedding GGUF is served as /v1/embeddings (OpenAI) instead, on the CPU or CUDA (--backend).
// One engine thread works through the queue (engine.h), the HTTP threads read the output.
// Usage: tona-server MODEL.gguf (--dflash DRAFTER.gguf | --mtp MTP.gguf) [--host 127.0.0.1] [--port 8662] [--ctx 16384]
//                   [--thinking on|off] [--profile EXPERTS.bin] [--api-key-file FILE] [--backend NAME|auto]
//                   [--models-catalog FILE | --models-dir DIR]
// HTTP listens while the model loads: GET /status (JSON, for tona) reports the startup phases and then live
// numbers; /v1/* answers 503 until loading is done. Sampling: temperature, top_p, top_k, seed of the request; without a
// temperature Qwen's recommendation (request_options.cpp).
#ifdef _WIN32
#include <process.h>
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <thread>

#include "backends/builtin.h"
#include "base/env.h"
#ifndef _WIN32
#include "base/parent_watch.h"
#endif
#include "base/progress.h"
#include "base/runtime_env.h"
#include "base/unknown_env.h"
#include "core/registry.h"
#include "media/image/gpu/tower_memory.h"
#include "media/image/image_encoder.h"
#include "models/model_registry.h"
#include "models/qwen3_embed/model.h"
#include "models/qwen3_embed/service.h"
#include "server/cache/warm_up.h"
#include "server/cli/server_cli.h"
#include "server/drafter_factory.h"
#include "server/drafter_options.h"
#include "server/engine.h"
#include "server/ocr/mineru_reader.h"
#include "server/ocr/ocr_service.h"
#include "server/ocr/routes_ocr.h"
#include "server/routes/http_util.h"
#include "server/routes/request_guard.h"
#include "server/server_context.h"
#include "watermark/detect.h"

using tona::server::CliAction;
using tona::server::LifecycleConfig;
using tona::server::ModelSlot;
using tona::server::ModelSlotSpec;
using tona::server::ServerContext;
using tona::server::ServerOptions;

namespace {

// The tower of the model: explicit mmproj, else the one mmproj*.gguf next to the model file. A tower that fails to load
// turns vision off with a warning, except when the user named it (then the error stops the start).
void load_tower(const ServerOptions& opt, const ModelSlotSpec& spec, ModelSlot& c) {
    if (!opt.vision) return;
    const std::string explicit_path = !spec.mmproj_path.empty() ? spec.mmproj_path : opt.mmproj_path;
    std::string path = explicit_path;
    if (path.empty()) {
        std::vector<std::string> found;
        std::error_code ec;
        for (const auto& f :
             std::filesystem::directory_iterator(std::filesystem::path(spec.model_path).parent_path(), ec)) {
            const std::string name = f.path().filename().string();
            if (name.starts_with("mmproj") && name.ends_with(".gguf")) found.push_back(f.path().string());
        }
        std::sort(found.begin(), found.end());
        if (found.empty()) return;
        path = found.front();
    }
    try {
        auto tower = std::make_unique<tona::vision::Mmproj>(path);
        const auto& d = tower->dims();
        if (d.proj_dim != int(c.model->dims().d_model))
            throw std::runtime_error("the tower is made for a model of width " + std::to_string(d.proj_dim));
        const int32_t start = c.tok->find("<|vision_start|>"), end = c.tok->find("<|vision_end|>");
        if (start < 0 || end < 0)
            throw std::runtime_error("the model has no <|vision_start|> and <|vision_end|> tokens");
        c.vision_setup.dims = &tower->dims();
        c.vision_setup.start_id = start, c.vision_setup.end_id = end;
        // The plan of the backend reserves the workspace for the default budget; a request that asks for more
        // (detail "high") is scaled down to it instead of running out of memory
        c.vision_setup.hard_max_tokens = c.vision_setup.budget.max_tokens;
        c.tower = std::move(tower);
        fprintf(stderr, "Vision tower: %s (%.0f MB, patch %d)\n", path.c_str(), c.tower->weight_bytes() / 1e6, d.patch);
    } catch (const std::exception& e) {
        if (!explicit_path.empty()) throw;
        fprintf(stderr, "Warning: vision off: %s: %s\n", path.c_str(), e.what());
    }
}

bool tower_resident() {
    const char* where = std::getenv("TONA_VISION_TOWER");
    return where && std::string(where) == "resident";
}

// VRAM the GPU image encoder takes beside the model: the plan of the backend keeps it free (0 without a tower or
// without a GPU encoder for this backend). The workspace is counted for the default budget, which is also the cap.
int64_t vision_vram_bytes(const ModelSlot& c, const std::string& backend_name) {
    if (!c.tower || !tona::backend::registry::has_vision(backend_name)) return 0;
    return tona::vision::tower_vram(*c.tower, c.vision_setup.hard_max_tokens, tower_resident()).total();
}

// What the encoder carves from memory the backend lends per image: the streamed matrices and the workspace
int64_t vision_lend_bytes(const ModelSlot& c, const std::string& backend_name) {
    // TONA_VISION_LEND=0: the tower keeps its own memory (the plan before the loan; for A/B runs of the loan)
    if (const char* e = std::getenv("TONA_VISION_LEND"); e && std::string(e) == "0") return 0;
    if (!c.tower || !tona::backend::registry::has_vision(backend_name)) return 0;
    return tona::vision::tower_vram(*c.tower, c.vision_setup.hard_max_tokens, tower_resident()).lent();
}

// Attaches the backend-registered GPU image encoder (if any). Weights stream layer by layer by default so the text
// path's VRAM budget stays free between images; TONA_VISION_TOWER=resident keeps the tower in VRAM instead.
void attach_encoder(ModelSlot& c, const std::string& backend_name) {
    if (!c.tower) return;
    try {
        auto enc = tona::backend::registry::create_vision(backend_name, *c.tower, tower_resident());
        if (!enc) return;
        c.engine->set_image_encoder(std::move(enc), c.tower->dims().proj_dim, vision_lend_bytes(c, backend_name));
        c.vision_encoder = true;
    } catch (const std::exception& e) {
        fprintf(stderr, "Warning: image encoder off: %s\n", e.what());
    }
}

// True if the file is an embedding model (models/qwen3_embed): it gets the embedding routes and no chat engine. A file
// that cannot be opened is no embedding model here; load_all reports the error.
bool is_embedding_file(const char* path) {
    try {
        return tona::qwen3_embed::is_qwen3_embedding(tona::Gguf(path));
    } catch (const std::exception&) {
        return false;
    }
}

// The embedding model: selects its backend through the unified modality registry, no drafter, no generator
void load_embedder(ServerContext& ctx, ModelSlot& slot) {
    const auto t0 = std::chrono::steady_clock::now();
    tona::progress::begin("Open model");
    if (!ctx.opt.dflash_path.empty() || !ctx.opt.mtp_path.empty())
        throw std::runtime_error("an embedding model takes no drafter");
    const ModelSlotSpec spec = ctx.pool.spec_of(slot);
    auto model = std::make_unique<tona::qwen3_embed::Model>(spec.model_path);
    auto embedder = tona::backend::registry::create_embed(ctx.opt.backend, *model);
    slot.embed = std::make_unique<tona::qwen3_embed::EmbeddingService>(std::move(model), std::move(embedder));
    const auto ident = tona::server::identity_of(slot.embed->model().name());
    tona::server::set_model_identity(ident);
    ctx.pool.set_slot_identity(slot, ident.id, ident.display_name);
    ctx.pool.set_slot_task(slot, "embeddings");
    tona::progress::finish();
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    {
        std::lock_guard lk(ctx.load_mu);
        ctx.config["backend"] = slot.embed->backend();
        ctx.config["purpose"] = "embeddings";
        ctx.config["load_s"] = load_s;
    }
    ctx.ready = true;
    fprintf(stderr, "embedding model loaded in %.1f s on %s\n", load_s, slot.embed->backend().c_str());
}

void publish_loaded_config(ServerContext& ctx, const ModelSlot& c, const ModelSlotSpec& spec, double load_s,
                           double warm_s) {
    const auto& info = c.backend->info();
    // The backend may plan less than the requested context (VRAM); report what it has
    const int64_t have_ctx = c.backend->max_ctx();
    const tona::server::DrafterStatus drafter = tona::server::drafter_status(spec.drafter_flag, info);
    {
        std::lock_guard lk(ctx.load_mu);
        ctx.load_error.clear();
        ctx.config["model"] = std::filesystem::path(spec.model_path).filename().string();
        ctx.config["drafter"] = drafter.name;
        ctx.config.erase("drafter_skipped");
        if (!drafter.skipped.empty()) ctx.config["drafter_skipped"] = drafter.skipped;
        ctx.config["n_ctx"] = have_ctx;
        ctx.config["kv_fast_ctx"] = info.kv_fast_ctx < 0 ? have_ctx : std::min<int64_t>(info.kv_fast_ctx, have_ctx);
        ctx.config["kv_gb"] = info.kv_bytes / 1e9;
        ctx.config["kv_format"] = info.kv_format;
        ctx.config["kv_in"] = info.kv_host ? "RAM" : "VRAM";
        ctx.config["vram_gb"] = info.vram_bytes / 1e9;
        ctx.config["pinned_gb"] = info.pinned_bytes / 1e9;
        ctx.config["slots"] = info.expert_slots;
        ctx.config["load_s"] = load_s;
        ctx.config["warmup_s"] = warm_s;
        ctx.config["warmup_stashed"] = c.gen->stashed();  // 0: the warm-up leaves nothing in the prompt cache
    }
    fprintf(stderr,
            "loaded %s in %.1f s: context %lld (KV%s%s %.2f GB in %s), VRAM %.2f GB, %d expert slots per layer, "
            "%.1f GB pinned\n",
            ctx.pool.identity_of(c).id.c_str(), load_s, (long long)have_ctx, info.kv_format.empty() ? "" : " ",
            info.kv_format.c_str(), info.kv_bytes / 1e9, info.kv_host ? "RAM" : "VRAM", info.vram_bytes / 1e9,
            info.expert_slots, info.pinned_bytes / 1e9);
}

// The page reader gives back the memory it holds on its own before a load takes it (card_host.cpp)
void release_reader_memory(ServerContext& ctx) {
    for (const auto& s : ctx.pool.all()) {
        if (s) s->release_card();
    }
}

// Loads the model, drafter, backend, generator and engine into slot c, then publishes the numbers for /status
void load_all(ServerContext& ctx, ModelSlot& c) {
    release_reader_memory(ctx);
    if (ctx.embedding) return load_embedder(ctx, c);
    const ServerOptions& opt = ctx.opt;
    struct LoadGuard {
        ModelSlot& slot;
        bool armed = true;
        ~LoadGuard() {
            if (armed) slot.reset_runtime();
        }
    } guard{c};
    const auto t0 = std::chrono::steady_clock::now();
    tona::progress::begin("Open model");
    const ModelSlotSpec spec = ctx.pool.spec_of(c);
    const std::string dflash_path = spec.drafter_flag == "--dflash" ? spec.drafter_path : std::string{};
    const std::string mtp_path = spec.drafter_flag == "--mtp" ? spec.drafter_path : std::string{};
    const int64_t slot_ctx = spec.n_ctx > 0 ? spec.n_ctx : opt.ctx;
    c.model = tona::load_model(spec.model_path.c_str());
    // The model declares which drafter files it takes (ModelBase::drafters); make_drafters builds them after this check
    const std::string drafter_err = tona::server::drafter_error(
        c.model->drafters(), std::string(tona::arch_name(c.model->arch())), !dflash_path.empty(), !mtp_path.empty());
    if (!drafter_err.empty()) throw std::runtime_error(drafter_err);
    const auto ident = tona::server::identity_of(
        c.model->gguf().has("general.name") ? c.model->gguf().get_string("general.name") : std::string());
    tona::server::set_model_identity(ident);
    ctx.pool.set_slot_identity(c, ident.id, ident.display_name);
    if (c.model->gguf().has("tona.task"))
        ctx.pool.set_slot_task(c, c.model->gguf().get_string("tona.task"));
    else
        ctx.pool.set_slot_task(c, std::string(c.model->default_task()));
    c.chat = &tona::server::chat_format(c.model->chat_family());
    c.tok = std::make_unique<tona::Tokenizer>(c.model->gguf());
    c.wm_gates = tona::watermark::gate_tables(*c.tok);
    load_tower(opt, spec, c);
    tona::server::Drafters dr = tona::server::make_drafters(*c.model, dflash_path, mtp_path);
    c.dg = std::move(dr.dflash_file), c.dfl = std::move(dr.dflash), c.mtp = std::move(dr.mtp);
    tona::backend::CreateOptions bo;
    bo.max_ctx = slot_ctx;
    bo.feat_layers = c.dfl ? c.dfl->target_layers() : std::vector<int64_t>{};
    bo.drafter = c.dg.get();
    bo.mtp = c.mtp.get();
    bo.vision_vram_bytes = vision_vram_bytes(c, opt.backend);
    bo.vision_lend_bytes = vision_lend_bytes(c, opt.backend);
    bo.reader_lend_bytes = tona::server::reader_lend_bytes(opt.models_dir);
    bo.profile_path = !spec.profile_path.empty() ? spec.profile_path : opt.profile_path;
    c.backend = tona::backend::registry::create(opt.backend, *c.model, bo);
    if (c.backend->max_ctx() < slot_ctx)  // the agent suite reads /status for the same gap; the cause is the VRAM plan
        fprintf(stderr, "context: %lld of %lld requested fit in VRAM\n", (long long)c.backend->max_ctx(),
                (long long)slot_ctx);
    c.gen = std::make_unique<tona::server::Generator>(*c.model, *c.backend, c.dfl.get(), *c.tok, *c.chat);
    const bool warm = c.backend->needs_warm_up() ||
                      tona::server::warm_up_backend(tona::backend::registry::pick(opt.backend, c.model->arch()).name);
    const double warm_s =
        tona::server::warm_up(*c.gen, *c.tok, warm);  // before the engine thread: nothing else uses the generator
    c.engine = std::make_unique<tona::server::Engine>(*c.gen, *c.tok);
    if (c.lifecycle) c.engine->set_pressure_unload([lc = c.lifecycle.get()] { lc->schedule_unload(); });
    attach_encoder(c, opt.backend);
    tona::progress::finish();
    fprintf(stderr, "warm-up: %.2f s, stashed conversations %d\n", warm_s, c.gen->stashed());
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    publish_loaded_config(ctx, c, spec, load_s, warm_s);
    tona::server::refresh_scheduler_co_residency(ctx);
    guard.armed = false;
    ctx.ready = true;
}

// Tears down the engine, backend and model in reverse order so VRAM and pinned host memory drop to zero (#291)
void unload_all(ServerContext& c, ModelSlot& slot) {
    if (c.context) c.context->cancel_background();
    slot.reset_runtime();
    const auto all_slots = c.pool.all();
    const bool any_loaded = std::any_of(all_slots.begin(), all_slots.end(), [&slot](const auto& s) {
        if (!s || s.get() == &slot) return false;
        return s->lifecycle ? (s->lifecycle->state() == tona::server::ModelState::Loaded)
                            : (s->tok != nullptr || s->embed != nullptr);
    });
    c.ready = any_loaded;
    if (!any_loaded) {
        std::lock_guard lk(c.load_mu);
        c.config["kv_gb"] = 0.0;
        c.config["vram_gb"] = 0.0;
        c.config["pinned_gb"] = 0.0;
        c.config["slots"] = 0;
        c.config["warmup_s"] = 0.0;
        c.config["warmup_stashed"] = 0;
    }
    fprintf(stderr, "unloaded model %s (0 GB VRAM)\n", c.pool.identity_of(slot).id.c_str());
}

void attach_lifecycle(ServerContext& ctx, ModelSlot& slot, bool lazy,
                      const std::shared_ptr<std::atomic<bool>>& idle_exited) {
    LifecycleConfig lcfg;
    lcfg.idle_unload = std::chrono::seconds(ctx.opt.idle_unload_s);
    lcfg.idle_exit =
        ctx.opt.idle_exit_s < 0 ? std::chrono::milliseconds(-1) : std::chrono::seconds(ctx.opt.idle_exit_s);
    lcfg.lazy_load = lazy;
    const auto idle_exit = lcfg.idle_exit;
    slot.lifecycle = std::make_unique<tona::server::ModelLifecycle>(
        lcfg, [&ctx, &slot] { load_all(ctx, slot); }, [&ctx, &slot] { unload_all(ctx, slot); },
        [&ctx, idle_exited] {
            if (idle_exited->exchange(true, std::memory_order_acq_rel)) return;
            fprintf(stderr, "idle exit: stopping tona-server\n");
            ctx.scheduler.shutdown();
            ctx.svr.stop();
        },
        [&ctx, idle_exit](tona::server::ModelLifecycle::Clock::time_point now) {
            return tona::server::pool_idle_exit_wait(ctx.pool, idle_exit, now);
        });
}

int check_bind_auth(const ServerOptions& opt) {
    if (!tona::server::bind_auth_allowed(opt.host, opt.api_key, opt.allow_no_auth)) {
        fprintf(stderr, "Error: refusing to bind %s without --api-key-file (pass --allow-no-auth to override)\n",
                opt.host.c_str());
        return 2;
    }
    return 0;
}

void register_routes(ServerContext& ctx, const std::string& model_path) {
    tona::server::register_gate(ctx);
    tona::server::register_status_routes(ctx);
    tona::server::register_tona_v1_routes(ctx);
    if (!ctx.audio_only) {
        ctx.embedding = is_embedding_file(model_path.c_str());
        if (ctx.embedding) {
            tona::server::register_embeddings_routes(ctx);
        } else {
            tona::server::register_anthropic_routes(ctx);
            tona::server::register_openai_routes(ctx);
        }
    }
    tona::server::register_audio_routes(ctx);
    tona::server::register_forget_routes(ctx);
    tona::server::register_ocr_routes(ctx);
}

// Without a chat model the server still runs for the speech and document routes when one of those models is installed
bool has_installed_side_model(const ServerOptions& opt) {
    if (opt.models_dir.empty()) return false;
    return !tona::audio::resolve_default_audio_model("parakeet-ultra", opt.models_dir).empty() ||
           tona::server::find_ocr_model(opt.models_dir).has_value();
}

const char* route_summary(const ServerContext& ctx) {
    if (ctx.audio_only) return "OpenAI: /v1/audio/transcriptions, /v1/ocr";
    if (ctx.embedding) return "OpenAI: /v1/embeddings";
    return "Anthropic: /v1/messages, OpenAI: /v1/chat/completions";
}

// Returns >= 0 to exit immediately with that code, or -1 to proceed with starting the server.
int handle_cli_action(int argc, char** argv) {
    switch (tona::server::classify_cli_action(argc, argv)) {
        case CliAction::Help:
            tona::server::print_server_usage(stdout);
            return 0;
        case CliAction::Version:
            fprintf(stdout, "tona-server %s\n", tona::server::detect_server_version(argv[0]).c_str());
            return 0;
        case CliAction::ListBackends:
            std::fputs(tona::backend::registry::support_matrix().c_str(), stdout);
            return 0;
        case CliAction::UsageError:
            tona::server::print_server_usage(stderr);
            return 2;
        case CliAction::Run:
            return -1;
    }
    return 2;
}

void init_server_config(ServerContext& ctx) {
    const ServerOptions& opt = ctx.opt;
    ctx.config = {{"model", ctx.audio_only ? std::string{} : std::filesystem::path(opt.model_path).filename().string()},
                  {"drafter", !opt.dflash_path.empty() ? "dflash"
                              : !opt.mtp_path.empty()  ? "mtp"
                                                       : "none"},
                  {"host", opt.host},
                  {"port", opt.port},
                  {"n_ctx", ctx.audio_only ? int64_t{0} : opt.ctx},
#ifdef _WIN32
                  {"pid", (int64_t)_getpid()}};
#else
                  {"pid", (int64_t)getpid()}};
#endif
    if (ctx.audio_only) {
        ctx.config["purpose"] = "audio";
        ctx.ready = true;
    } else {
        auto idle_exited = std::make_shared<std::atomic<bool>>(false);
        tona::server::setup_server_pool(ctx, opt.model_path, [&ctx, idle_exited](ModelSlot& s, bool lazy) {
            attach_lifecycle(ctx, s, lazy, idle_exited);
        });
        tona::server::refresh_scheduler_co_residency(ctx);
    }
}

void log_server_banner(const ServerContext& ctx) {
    const ServerOptions& opt = ctx.opt;
    const size_t n_models = ctx.audio_only ? 0 : ctx.pool.size();
    const char* mode_label = ctx.audio_only  ? "speech and documents only"
                             : opt.lazy_load ? "ready on demand (model unloaded)"
                                             : "loading ...";
    fprintf(stderr, "Tona (tona-server) on http://%s:%d (%s), %s, %s (%zu model%s)\n", opt.host.c_str(), opt.port,
            route_summary(ctx), opt.api_key.empty() ? "without key" : "with key", mode_label, n_models,
            n_models == 1 ? "" : "s");
}

}  // namespace

static int run(int argc, char** argv) {
    if (const int early = handle_cli_action(argc, argv); early >= 0) return early;
    ServerContext ctx;
    if (const int rc = tona::server::parse_server_options(argc, argv, ctx.opt)) return rc;
    tona::env::report_unknown(stderr);
    ctx.opt.server_version = tona::server::detect_server_version(argv[0]);
    const ServerOptions& opt = ctx.opt;
    if (opt.model_path.empty()) {
        if (!has_installed_side_model(opt)) {
            fprintf(stderr, "Error: no model configured; run tona setup\n");
            return 2;
        }
        ctx.audio_only = true;
    }
    // HTTP first, loading follows on the main thread; until then only /status answers (and /health with 503)
    init_server_config(ctx);
    register_routes(ctx, opt.model_path);
    if (!ctx.embedding && !ctx.audio_only) {
        if (const auto cs = tona::server::ContextSettings::from_env(opt.ctx); cs.enabled()) {
            ctx.context = std::make_unique<tona::server::ContextHook>(ctx, cs);
        }
    }
    if (const int rc = check_bind_auth(opt)) return rc;
    if (!ctx.svr.bind_to_port(opt.host, opt.port)) {
        fprintf(stderr, "Error: cannot listen on %s:%d\n", opt.host.c_str(), opt.port);
        return 1;
    }
    int rc = 0;
    {
        tona::server::SignalStopGuard sig_guard([&ctx] { tona::server::stop_server(ctx); },
                                                [&ctx] { ctx.stop_abort.store(true, std::memory_order_release); });
#ifndef _WIN32
        // Started by the supervisor of `tona start --foreground`: stop the same way when it ends without a stop request
        std::optional<tona::base::ParentWatch> parent_watch;
        if (const int fd = tona::base::parent_pipe_from_env(); fd >= 0)
            parent_watch.emplace(fd, [&ctx] {
                fprintf(stderr, "tona: the supervisor of the server ended; stopping\n");
                tona::server::stop_server(ctx);
            });
#endif
        std::thread http([&] { ctx.svr.listen_after_bind(); });
        log_server_banner(ctx);
        if (!ctx.audio_only && !opt.lazy_load) {
            if (const std::string err = ctx.active()->lifecycle->load_now(); !err.empty()) {
                fprintf(stderr, "Error: %s\n", err.c_str());
                {
                    std::lock_guard lk(ctx.load_mu);
                    ctx.load_error = err;
                }
                // Give tona time to pick up the error
                std::this_thread::sleep_for(std::chrono::seconds(tona::env::integer("TONA_ERROR_LINGER_S", 3)));
                tona::server::stop_server(ctx);
                rc = 1;
            }
        }
        http.join();
    }
    tona::server::shutdown_server(ctx);
    // The last line of a stop that ran its teardown; a server that was ended at once never writes it
    // (tools/e2e_lifecycle.py)
    fprintf(stderr, "Stopped: the server finished its shutdown\n");
    return rc;
}

int main(int argc, char** argv) {
    tona::runtime_env::set_defaults(argv);
    try {
        tona::backend::register_builtin();
        return run(argc, argv);
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
    } catch (...) {
        fprintf(stderr, "Error: unknown exception\n");
    }
    return 1;
}
