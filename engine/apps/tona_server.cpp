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
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>

#include "backends/builtin.h"
#include "base/env.h"
#include "base/progress.h"
#include "base/runtime_env.h"
#include "core/registry.h"
#include "media/image/image_encoder.h"
#include "models/model_registry.h"
#include "models/qwen3_embed/model.h"
#include "server/drafter_factory.h"
#include "server/drafter_options.h"
#include "server/http_util.h"
#include "server/request_guard.h"
#include "server/server_context.h"
#include "server/warm_up.h"
#include "watermark/detect.h"

using tona::server::LifecycleConfig;
using tona::server::ModelSlot;
using tona::server::ServerContext;
using tona::server::ServerOptions;

namespace {

// 0: ok, otherwise the exit code
int read_api_key(const std::string& path, std::string& key) {
    std::ifstream f(path);
    std::getline(f, key);
    while (!key.empty() && std::isspace((unsigned char)key.back())) key.pop_back();
    if (key.size() < 16) {
        fprintf(stderr, "Key in %s is missing or shorter than 16 characters\n", path.c_str());
        return 2;
    }
    return 0;
}

template <class T>
bool parse_number(const std::string& text, T& out) {
    const auto r = std::from_chars(text.data(), text.data() + text.size(), out);
    return r.ec == std::errc() && r.ptr == text.data() + text.size();
}

int bad_value(const std::string& option, const std::string& value) {
    fprintf(stderr, "%s: \"%s\" is not a number\n", option.c_str(), value.c_str());
    return 2;
}

// Options that take their value as it is; false if a is none of them
bool text_option(const std::string& a, const std::string& v, ServerOptions& opt) {
    struct Entry {
        const char* flag;
        std::string* target;
    };
    const Entry map[] = {{"--host", &opt.host},
                         {"--dflash", &opt.dflash_path},
                         {"--mtp", &opt.mtp_path},
                         {"--backend", &opt.backend},
                         {"--mmproj", &opt.mmproj_path},
                         {"--profile", &opt.profile_path},
                         {"--models-catalog", &opt.models_catalog_path},
                         {"--models-dir", &opt.models_dir}};
    for (const Entry& e : map) {
        if (a == e.flag) {
            *e.target = v;
            return true;
        }
    }
    return false;
}

// Numeric options into opt; returns -1 if a is none of them, 0 on success, else exit code
int numeric_option(const std::string& a, const std::string& v, ServerOptions& opt) {
    if (a == "--port") return parse_number(v, opt.port) ? 0 : bad_value(a, v);
    if (a == "--ctx") return parse_number(v, opt.ctx) ? 0 : bad_value(a, v);
    if (a == "--idle-unload") return parse_number(v, opt.idle_unload_s) && opt.idle_unload_s >= 0 ? 0 : bad_value(a, v);
    if (a == "--idle-exit") return parse_number(v, opt.idle_exit_s) && opt.idle_exit_s >= -1 ? 0 : bad_value(a, v);
    return -1;
}

// One option with its value into opt; returns the exit code (0: continue)
int apply_option(const std::string& a, const std::string& v, ServerOptions& opt) {
    if (text_option(a, v, opt)) return 0;
    if (const int rc = numeric_option(a, v, opt); rc >= 0) return rc;
    if (a == "--thinking")
        opt.think_default = v == "on";
    else if (a == "--api-key-file") {
        if (const int rc = read_api_key(v, opt.api_key)) return rc;
    } else {
        fprintf(stderr, "unknown option %s\n", a.c_str());
        return 2;
    }
    return 0;
}

// Parses the options after the model path into opt; returns the exit code (0: continue)
int parse_options(int argc, char** argv, ServerOptions& opt) {
    const char* env_backend = tona::env::text("TONA_BACKEND");
    opt.backend = env_backend ? env_backend : "auto";
    if (const char* cat = tona::env::text("TONA_MODELS_CATALOG")) opt.models_catalog_path = cat;
    if (const char* dir = tona::env::text("TONA_MODELS_DIR")) opt.models_dir = dir;
    opt.idle_unload_s = std::max<int64_t>(0, tona::env::integer("TONA_IDLE_UNLOAD_S", 0));
    opt.idle_exit_s = std::max<int64_t>(-1, tona::env::integer("TONA_IDLE_EXIT_S", -1));
    opt.lazy_load = tona::env::flag("TONA_LAZY_LOAD");
    for (int i = 2; i < argc;) {
        const std::string a = argv[i];
        if (a == "--no-vision") {
            opt.vision = false, i++;
            continue;
        }
        if (a == "--lazy-load") {
            opt.lazy_load = true, i++;
            continue;
        }
        if (a == "--allow-no-auth") {
            opt.allow_no_auth = true, i++;
            continue;
        }
        if (i + 1 >= argc) break;  // a last argument without a value is ignored, as before
        if (const int rc = apply_option(a, argv[i + 1], opt)) return rc;
        i += 2;
    }
    return 0;
}

// The tower of the model: explicit mmproj, else the one mmproj*.gguf next to the model file. A tower that fails to load
// turns vision off with a warning, except when the user named it (then the error stops the start).
void load_tower(const ServerOptions& opt, ModelSlot& c) {
    if (!opt.vision) return;
    const std::string explicit_path = !c.spec.mmproj_path.empty() ? c.spec.mmproj_path : opt.mmproj_path;
    std::string path = explicit_path;
    if (path.empty()) {
        std::vector<std::string> found;
        std::error_code ec;
        for (const auto& f :
             std::filesystem::directory_iterator(std::filesystem::path(c.spec.model_path).parent_path(), ec)) {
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
        c.tower = std::move(tower);
        fprintf(stderr, "Vision tower: %s (%.0f MB, patch %d)\n", path.c_str(), c.tower->weight_bytes() / 1e6, d.patch);
    } catch (const std::exception& e) {
        if (!explicit_path.empty()) throw;
        fprintf(stderr, "Warning: vision off: %s: %s\n", path.c_str(), e.what());
    }
}

// Attaches the backend-registered GPU image encoder (if any). Weights stream layer by layer by default so the text
// path's VRAM budget stays free between images; TONA_VISION_TOWER=resident keeps the tower in VRAM instead.
void attach_encoder(ModelSlot& c, const std::string& backend_name) {
    if (!c.tower) return;
    try {
        const char* where = std::getenv("TONA_VISION_TOWER");
        const bool resident = where && std::string(where) == "resident";
        auto enc = tona::backend::registry::create_vision(backend_name, *c.tower, resident);
        if (!enc) return;
        c.engine->set_image_encoder(std::move(enc), c.tower->dims().proj_dim);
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
    auto model = std::make_unique<tona::qwen3_embed::Model>(slot.spec.model_path);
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

void publish_loaded_config(ServerContext& ctx, const ModelSlot& c, double load_s, double warm_s, int64_t slot_ctx) {
    const auto& info = c.backend->info();
    const std::string drafter = c.spec.drafter_flag == "--dflash" ? "dflash"
                                : c.spec.drafter_flag == "--mtp"  ? "mtp"
                                                                  : "none";
    {
        std::lock_guard lk(ctx.load_mu);
        ctx.load_error.clear();
        ctx.config["model"] = std::filesystem::path(c.spec.model_path).filename().string();
        ctx.config["drafter"] = drafter;
        ctx.config["n_ctx"] = slot_ctx;
        ctx.config["kv_gb"] = info.kv_bytes / 1e9;
        ctx.config["kv_in"] = info.kv_host ? "RAM" : "VRAM";
        ctx.config["vram_gb"] = info.vram_bytes / 1e9;
        ctx.config["pinned_gb"] = info.pinned_bytes / 1e9;
        ctx.config["slots"] = info.expert_slots;
        ctx.config["load_s"] = load_s;
        ctx.config["warmup_s"] = warm_s;
        ctx.config["warmup_stashed"] = c.gen->stashed();  // 0: the warm-up leaves nothing in the prompt cache
    }
    fprintf(stderr,
            "loaded %s in %.1f s: context %lld (KV int8 %.2f GB in %s), VRAM %.2f GB, %d expert slots per layer, "
            "%.1f GB pinned\n",
            ctx.pool.identity_of(c).id.c_str(), load_s, (long long)slot_ctx, info.kv_bytes / 1e9,
            info.kv_host ? "RAM" : "VRAM", info.vram_bytes / 1e9, info.expert_slots, info.pinned_bytes / 1e9);
}

// Loads the model, drafter, backend, generator and engine into slot c, then publishes the numbers for /status
void load_all(ServerContext& ctx, ModelSlot& c) {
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
    const std::string dflash_path = c.spec.drafter_flag == "--dflash" ? c.spec.drafter_path : std::string{};
    const std::string mtp_path = c.spec.drafter_flag == "--mtp" ? c.spec.drafter_path : std::string{};
    const int64_t slot_ctx = c.spec.n_ctx > 0 ? c.spec.n_ctx : opt.ctx;
    c.model = tona::load_model(c.spec.model_path.c_str());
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
    else if (c.model->arch() == tona::ArchId::GraniteDocling)
        ctx.pool.set_slot_task(c, "documents");
    c.chat = &tona::server::chat_format(c.model->chat_family());
    c.tok = std::make_unique<tona::Tokenizer>(c.model->gguf());
    c.wm_gates = tona::watermark::gate_tables(*c.tok);
    load_tower(opt, c);
    tona::server::Drafters dr = tona::server::make_drafters(*c.model, dflash_path, mtp_path);
    c.dg = std::move(dr.dflash_file), c.dfl = std::move(dr.dflash), c.mtp = std::move(dr.mtp);
    tona::backend::CreateOptions bo;
    bo.max_ctx = slot_ctx;
    bo.feat_layers = c.dfl ? c.dfl->target_layers() : std::vector<int64_t>{};
    bo.drafter = c.dg.get();
    bo.mtp = c.mtp.get();
    bo.profile_path = !c.spec.profile_path.empty() ? c.spec.profile_path : opt.profile_path;
    c.backend = tona::backend::registry::create(opt.backend, *c.model, bo);
    c.gen = std::make_unique<tona::server::Generator>(*c.model, *c.backend, c.dfl.get(), *c.tok, *c.chat);
    const double warm_s = tona::server::warm_up(
        *c.gen, *c.tok, c.backend->needs_warm_up());  // before the engine thread: nothing else uses the generator
    c.engine = std::make_unique<tona::server::Engine>(*c.gen, *c.tok);
    if (c.lifecycle) c.engine->set_pressure_unload([lc = c.lifecycle.get()] { lc->schedule_unload(); });
    attach_encoder(c, opt.backend);
    tona::progress::finish();
    fprintf(stderr, "warm-up: %.2f s, stashed conversations %d\n", warm_s, c.gen->stashed());
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    publish_loaded_config(ctx, c, load_s, warm_s, slot_ctx);
    tona::server::refresh_scheduler_co_residency(ctx);
    guard.armed = false;
    ctx.ready = true;
}

// Tears down the engine, backend and model in reverse order so VRAM and pinned host memory drop to zero (#291)
void unload_all(ServerContext& c, ModelSlot& slot) {
    if (c.context) c.context->cancel_background();
    c.ready = false;
    slot.reset_runtime();
    {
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

void attach_lifecycle(ServerContext& ctx, ModelSlot& slot, bool lazy) {
    LifecycleConfig lcfg;
    lcfg.idle_unload = std::chrono::seconds(ctx.opt.idle_unload_s);
    lcfg.idle_exit =
        ctx.opt.idle_exit_s < 0 ? std::chrono::milliseconds(-1) : std::chrono::seconds(ctx.opt.idle_exit_s);
    lcfg.lazy_load = lazy;
    slot.lifecycle = std::make_unique<tona::server::ModelLifecycle>(
        lcfg, [&ctx, &slot] { load_all(ctx, slot); }, [&ctx, &slot] { unload_all(ctx, slot); },
        [&ctx] {
            fprintf(stderr, "idle exit: stopping tona-server\n");
            ctx.scheduler.shutdown();
            ctx.svr.stop();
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

std::string detect_server_version(const char* argv0) {
    if (!argv0 || !*argv0) return "dev";
    const std::string g = std::filesystem::path(argv0).generic_string();
    const std::string marker = "/versions/";
    const size_t at = g.rfind(marker);
    if (at == std::string::npos) return "dev";
    const size_t start = at + marker.size(), end = g.find('/', start);
    return end == std::string::npos ? "dev" : g.substr(start, end - start);
}

void register_routes(ServerContext& ctx, const char* model_path) {
    tona::server::register_gate(ctx);
    tona::server::register_status_routes(ctx);
    tona::server::register_tona_v1_routes(ctx);
    ctx.embedding = is_embedding_file(model_path);
    if (ctx.embedding) {
        tona::server::register_embeddings_routes(ctx);
    } else {
        tona::server::register_anthropic_routes(ctx);
        tona::server::register_openai_routes(ctx);
    }
    tona::server::register_audio_routes(ctx);
}

void print_usage(FILE* out) {
    fprintf(out,
            "Tona. Usage: tona-server MODEL.gguf [--dflash DRAFTER.gguf | --mtp MTP.gguf] [--host H] [--port P] "
            "[--ctx N] [--thinking on|off] [--profile FILE] [--api-key-file FILE] [--backend NAME|auto] [--mmproj "
            "FILE] [--no-vision] [--models-catalog FILE] [--models-dir DIR] [--lazy-load] [--idle-unload S] "
            "[--idle-exit S] [--allow-no-auth]\n"
            "       tona-server --list-backends\n"
            "       tona-server --help\n");
}

}  // namespace

static int run(int argc, char** argv) {
    if (argc >= 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        print_usage(stdout);
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--list-backends") {
        std::fputs(tona::backend::registry::support_matrix().c_str(), stdout);
        return 0;
    }
    if (argc < 2) {
        print_usage(stderr);
        return 2;
    }
    ServerContext ctx;
    if (const int rc = parse_options(argc, argv, ctx.opt)) return rc;
    ctx.opt.server_version = detect_server_version(argv[0]);
    const ServerOptions& opt = ctx.opt;
    // HTTP first, loading follows on the main thread; until then only /status answers (and /health with 503)
    ctx.config = {{"model", std::filesystem::path(argv[1]).filename().string()},
                  {"drafter", !opt.dflash_path.empty() ? "dflash"
                              : !opt.mtp_path.empty()  ? "mtp"
                                                       : "none"},
                  {"host", opt.host},
                  {"port", opt.port},
                  {"n_ctx", opt.ctx},
#ifdef _WIN32
                  {"pid", (int64_t)_getpid()}};
#else
                  {"pid", (int64_t)getpid()}};
#endif
    tona::server::setup_server_pool(ctx, argv[1], [&ctx](ModelSlot& s, bool lazy) { attach_lifecycle(ctx, s, lazy); });
    tona::server::refresh_scheduler_co_residency(ctx);
    register_routes(ctx, argv[1]);
    if (!ctx.embedding) {
        if (const auto cs = tona::server::ContextSettings::from_env(opt.ctx); cs.enabled()) {
            ctx.context = std::make_unique<tona::server::ContextHook>(ctx, cs);
        }
    }
    if (const int rc = check_bind_auth(opt)) return rc;
    if (!ctx.svr.bind_to_port(opt.host, opt.port)) {
        fprintf(stderr, "Error: cannot listen on %s:%d\n", opt.host.c_str(), opt.port);
        return 1;
    }
    tona::server::SignalStopGuard sig_guard([&ctx] {
        ctx.scheduler.shutdown();
        ctx.svr.stop();
    });
    std::thread http([&] { ctx.svr.listen_after_bind(); });
    fprintf(stderr, "Tona (tona-server) on http://%s:%d (%s), %s, %s (%zu model%s)\n", opt.host.c_str(), opt.port,
            ctx.embedding ? "OpenAI: /v1/embeddings" : "Anthropic: /v1/messages, OpenAI: /v1/chat/completions",
            opt.api_key.empty() ? "without key" : "with key",
            opt.lazy_load ? "ready on demand (model unloaded)" : "loading ...", ctx.pool.size(),
            ctx.pool.size() == 1 ? "" : "s");
    if (!opt.lazy_load) {
        if (const std::string err = ctx.active()->lifecycle->load_now(); !err.empty()) {
            fprintf(stderr, "Error: %s\n", err.c_str());
            {
                std::lock_guard lk(ctx.load_mu);
                ctx.load_error = err;
            }
            // Give tona time to pick up the error
            std::this_thread::sleep_for(std::chrono::seconds(tona::env::integer("TONA_ERROR_LINGER_S", 3)));
            ctx.scheduler.shutdown();
            ctx.svr.stop();
            http.join();
            ctx.pool.shutdown_all();
            return 1;
        }
    }
    http.join();
    ctx.scheduler.shutdown();
    ctx.pool.shutdown_all();
    return 0;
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
