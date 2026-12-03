// Routes that carry no generation: gate, /status, /health, /v1/models, error handling and the request log
#include <cstdio>
#include <cstdlib>

#include "base/progress.h"
#include "server/http_util.h"
#include "server/request_guard.h"
#include "server/server_context.h"
#include "server/system_status.h"
#include "watermark/detect.h"

namespace tona::server {

namespace {

// Constant-time comparison of the presented key with the configured one
bool authorized(const ServerContext& ctx, const httplib::Request& req) {
    const std::string& api_key = ctx.opt.api_key;
    if (api_key.empty() || (!req.path.starts_with("/v1/") && !req.path.starts_with("/admin/"))) return true;
    std::string got = req.get_header_value("x-api-key");
    if (got.empty()) {
        const std::string a = req.get_header_value("Authorization");
        if (a.starts_with("Bearer ")) got = a.substr(7);
    }
    if (got.size() != api_key.size()) return false;
    unsigned char d = 0;
    for (size_t i = 0; i < got.size(); i++) d |= (unsigned char)(got[i] ^ api_key[i]);
    return d == 0;
}

json lifecycle_json(const ServerContext& ctx, const LifecycleSnapshot& snap) {
    return {{"state", model_state_name(snap.state)},
            {"active_requests", snap.active_leases},
            {"loads", snap.loads},
            {"unloads", snap.unloads},
            {"unload_pending", snap.unload_pending},
            {"idle_unload_s", ctx.opt.idle_unload_s},
            {"idle_exit_s", ctx.opt.idle_exit_s}};
}

json status_body(ServerContext& ctx) {
    json ph = json::array();
    for (const auto& p : tona::progress::phases())
        ph.push_back({{"name", p.name},
                      {"done", p.done},
                      {"total", p.total},
                      {"t0", p.t0},
                      {"t1", p.t1 < 0 ? json(nullptr) : json(p.t1)}});
    const auto lease = ctx.lifecycle ? ctx.lifecycle->try_lease() : ModelLifecycle::Lease{};
    const bool loaded = ctx.lifecycle ? static_cast<bool>(lease) : ctx.ready.load();
    json out = {{"ready", loaded}, {"uptime", tona::progress::now()}, {"phases", ph}, {"system", system_status()}};
    if (ctx.lifecycle) {
        const LifecycleSnapshot snap = ctx.lifecycle->snapshot();
        out["state"] = model_state_name(snap.state);
        out["lifecycle"] = lifecycle_json(ctx, snap);
    }
    {
        std::lock_guard lk(ctx.load_mu);
        out["config"] = ctx.config;
        if (!ctx.load_error.empty()) out["error"] = ctx.load_error;
    }
    if (loaded && ctx.engine) out.update(ctx.engine->status());
    out["vision"] = loaded ? vision_json(ctx) : json{{"loaded", false}};
    return out;
}

// Host (only on a loopback bind: there every client names 127.0.0.1, localhost or [::1]) and Origin, before the key:
// a page the user visits must neither drive nor, after DNS rebinding, read the server (server/request_guard.h)
bool browser_guard(const ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    static const std::vector<std::string> extra = parse_origin_list(std::getenv("TONA_ALLOWED_ORIGINS"));
    const bool host_ok = !is_loopback_bind(ctx.opt.host) || host_allowed(req.get_header_value("Host"), ctx.opt.port);
    const bool origin_ok = origin_allowed(req.get_header_value("Origin"), ctx.opt.port, extra);
    if (host_ok && origin_ok) return true;
    fprintf(stderr, "[%s] refused %s %s: %s not allowed (TONA_ALLOWED_ORIGINS adds origins)\n", hms().c_str(),
            req.method.c_str(), req.path.c_str(), host_ok ? "Origin" : "Host");
    res.status = 403;
    res.set_content(
        json({{"type", "error"},
              {"error", {{"type", "permission_error"}, {"message", "request from a foreign site refused"}}}})
            .dump(),
        "application/json");
    return false;
}

void handle_health(ServerContext& ctx, httplib::Response& res) {
    const auto lease = ctx.lifecycle ? ctx.lifecycle->try_lease() : ModelLifecycle::Lease{};
    if (ctx.lifecycle && !lease) {
        const ModelState st = ctx.lifecycle->state();
        if (st == ModelState::Unloaded) {
            res.set_content(json({{"status", "idle"}, {"state", "unloaded"}, {"n_ctx", ctx.opt.ctx}}).dump(),
                            "application/json");
            return;
        }
        res.status = 503;
        res.set_header("Retry-After", "5");
        res.set_content(json({{"status", model_state_name(st)}}).dump(), "application/json");
        return;
    }
    const int64_t n_ctx = ctx.engine ? ctx.engine->max_ctx() : ctx.opt.ctx;
    res.set_content(json({{"status", "ok"}, {"n_ctx", n_ctx}}).dump(), "application/json");
}

void handle_models(ServerContext& ctx, httplib::Response& res) {
    const auto lease = ctx.lifecycle ? ctx.lifecycle->try_lease() : ModelLifecycle::Lease{};
    if (ctx.lifecycle && !lease && ctx.lifecycle->state() != ModelState::Unloaded) {
        res.status = 503;
        res.set_header("Retry-After", "5");
        res.set_content(json({{"status", model_state_name(ctx.lifecycle->state())}}).dump(), "application/json");
        return;
    }
    const bool loaded = !ctx.lifecycle || static_cast<bool>(lease);
    const int64_t n_ctx = loaded && ctx.engine ? ctx.engine->max_ctx() : ctx.opt.ctx;
    const bool has_vision = loaded && ctx.tower && ctx.vision_encoder;
    // Both shapes in one: OpenAI (object) and Anthropic (type, display_name)
    const json mdl = {{"id", model_id()},
                      {"object", "model"},
                      {"type", "model"},
                      {"owned_by", "local"},
                      {"display_name", model_display_name()},
                      {"created_at", "2026-10-23T00:00:00Z"},
                      {"meta", {{"n_ctx", n_ctx}}},
                      // llama.cpp's and OpenRouter's way of saying what a model reads, for clients that detect it
                      {"architecture",
                       {{"input_modalities", has_vision ? json::array({"text", "image"}) : json::array({"text"})},
                        {"output_modalities", json::array({"text"})}}},
                      {"vision", loaded ? vision_json(ctx) : json{{"loaded", false}}}};
    res.set_content(json({{"object", "list"}, {"data", {mdl}}, {"has_more", false}}).dump(), "application/json");
}

void handle_admin_load(ServerContext& ctx, httplib::Response& res) {
    if (!ctx.lifecycle) return send_error(res, 501, {{"error", "lifecycle disabled"}});
    if (const std::string err = ctx.lifecycle->load_now(); !err.empty())
        return send_error(res, 503, {{"status", "error"}, {"error", err}});
    res.set_content(json({{"status", "loaded"}}).dump(), "application/json");
}

void handle_admin_unload(ServerContext& ctx, httplib::Response& res) {
    if (!ctx.lifecycle) return send_error(res, 501, {{"error", "lifecycle disabled"}});
    const bool done = ctx.lifecycle->request_unload();
    res.status = done ? 200 : 202;
    res.set_content(json({{"status", done ? "unloaded" : "unloading_when_idle"}}).dump(), "application/json");
}

}  // namespace

// /status and /health stay open to local clients (no content, only numbers and project names)
void register_gate(ServerContext& ctx) {
    ctx.svr.set_pre_routing_handler([&ctx](const httplib::Request& req, httplib::Response& res) {
        if (!browser_guard(ctx, req, res)) return httplib::Server::HandlerResponse::Handled;
        if (!authorized(ctx, req)) {
            res.status = 401;
            res.set_content(json({{"type", "error"},
                                  {"error", {{"type", "authentication_error"}, {"message", "invalid x-api-key"}}}})
                                .dump(),
                            "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }
        const bool bypass = req.path == "/status" || req.path.starts_with("/admin/") ||
                            (ctx.lifecycle && ctx.lifecycle->on_demand_enabled() &&
                             (req.path == "/health" || req.path.starts_with("/v1/")));
        if (ctx.ready || bypass) return httplib::Server::HandlerResponse::Unhandled;
        res.status = 503;
        res.set_header("Retry-After", "5");
        res.set_content(
            json({{"status", "loading"},
                  {"error", {{"type", "overloaded_error"}, {"message", "tona-server is still loading the model"}}}})
                .dump(),
            "application/json");
        return httplib::Server::HandlerResponse::Handled;
    });
}

// POST /v1/watermark/detect {"text": ...}: the same count as `tona detect`, with the tokenizer of the loaded model.
// The text goes through the tokenizer only; nothing is stored or logged.
namespace {

void detect_route(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    static constexpr size_t kMaxBytes = 1 << 20;
    const json body = json::parse(req.body, nullptr, false);
    if (!body.is_object() || !body.contains("text") || !body["text"].is_string()) {
        res.status = 400;
        res.set_content(
            anthropic_error("invalid_request_error", R"(POST {"text": "..."} when the model is loaded)").dump(),
            "application/json");
        return;
    }
    const std::string text = body["text"].get<std::string>();
    if (text.size() > kMaxBytes) {
        res.status = 413;
        res.set_content(anthropic_error("invalid_request_error", "text over 1 MB").dump(), "application/json");
        return;
    }
    std::shared_ptr<ModelLifecycle::Lease> lease;
    if (ctx.lifecycle) {
        lease = acquire_request_lease(ctx, res, false);
        if (!lease) return;
    }
    if (!ctx.ready || !ctx.tok) {
        res.status = 503;
        res.set_content(
            anthropic_error("invalid_request_error", R"(POST {"text": "..."} when the model is loaded)").dump(),
            "application/json");
        return;
    }
    const tona::watermark::Result r =
        tona::watermark::detect(ctx.tok->encode(text, tona::Tokenizer::Special::none), ctx.wm_gates);
    res.set_content(json({{"score", r.mean},
                          {"tokens", r.tokens},
                          {"counted", r.scored},
                          {"p_value", r.p_value},
                          {"false_positive_rate", tona::watermark::kAlpha},
                          {"verdict", tona::watermark::verdict_text(tona::watermark::verdict(r))}})
                        .dump(),
                    "application/json");
}

}  // namespace

void register_status_routes(ServerContext& ctx) {
    ctx.svr.Post("/v1/watermark/detect",
                 [&ctx](const httplib::Request& req, httplib::Response& res) { detect_route(ctx, req, res); });
    ctx.svr.Get("/status", [&ctx](const httplib::Request&, httplib::Response& res) {
        res.set_content(status_body(ctx).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });
    // n_ctx: context size for clients (just claude derives CLAUDE_CODE_MAX_CONTEXT_TOKENS from it)
    ctx.svr.Get("/health", [&ctx](const httplib::Request&, httplib::Response& res) { handle_health(ctx, res); });
    ctx.svr.Get("/v1/models", [&ctx](const httplib::Request&, httplib::Response& res) { handle_models(ctx, res); });
    ctx.svr.Post("/admin/load",
                 [&ctx](const httplib::Request&, httplib::Response& res) { handle_admin_load(ctx, res); });
    ctx.svr.Post("/admin/unload",
                 [&ctx](const httplib::Request&, httplib::Response& res) { handle_admin_unload(ctx, res); });
    // An exception in a handler goes to the log and to the client as an error in the API's format, instead of an empty
    // 500
    ctx.svr.set_exception_handler([](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
        std::string what;
        try {
            std::rethrow_exception(std::move(ep));
        } catch (const std::exception& e) {
            what = e.what();
        } catch (...) {
            what = "unknown";
        }
        fprintf(stderr, "%s Exception in %s: %s\n", hms().c_str(), req.path.c_str(), what.c_str());
        res.status = 500;
        res.set_content(anthropic_error("api_error", what).dump(), "application/json");
    });
    ctx.svr.set_logger([](const httplib::Request& req, const httplib::Response& res) {
        if (req.path != "/health" && req.path != "/status")
            fprintf(stderr, "%s %s %s → %d\n", hms().c_str(), req.method.c_str(), req.path.c_str(), res.status);
    });
}

}  // namespace tona::server
