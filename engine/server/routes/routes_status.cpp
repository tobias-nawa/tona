// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Routes that carry no generation: gate, /status, /health, /v1/models, /admin/*, error handling and the request log
#include <charconv>
#include <cstdio>
#include <cstdlib>

#include "base/progress.h"
#include "base/sha256.h"
#include "models/qwen3_embed/service.h"
#include "server/engine.h"
#include "server/routes/http_util.h"
#include "server/routes/request_guard.h"
#include "server/routes/system_status.h"
#include "server/server_context.h"
#include "watermark/detect.h"

namespace tona::server {

namespace {

// Constant-time comparison via SHA-256 digests so neither length nor early byte mismatches leak timing.
bool has_valid_api_key(const ServerContext& ctx, const httplib::Request& req) {
    const std::string& api_key = ctx.opt.api_key;
    if (api_key.empty()) return false;
    std::string got = req.get_header_value("x-api-key");
    if (got.empty()) {
        if (const std::string a = req.get_header_value("Authorization"); a.starts_with("Bearer ")) got = a.substr(7);
    }
    const tona::Sha256Digest da = tona::sha256(got.data(), got.size());
    const tona::Sha256Digest db = tona::sha256(api_key.data(), api_key.size());
    volatile uint8_t d = 0;
    for (size_t i = 0; i < da.size(); i++) d = static_cast<uint8_t>(d | (da[i] ^ db[i]));
    return d == 0;
}

bool authorized(const ServerContext& ctx, const httplib::Request& req) {
    const bool status_like =
        req.path == "/status" || req.path == "/tona/v1/status" || req.path == "/tona/v1/capabilities";
    const bool needs_auth = req.path.starts_with("/v1/") || req.path.starts_with("/admin/") ||
                            (req.path.starts_with("/tona/v1/") && !status_like) ||
                            (status_like && !is_loopback_bind(ctx.opt.host));
    if (ctx.opt.api_key.empty() || !needs_auth) return true;
    return has_valid_api_key(ctx, req);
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

bool json_bool(const json& obj, const char* key) {
    return obj.is_object() && obj.contains(key) && obj[key].is_boolean() && obj[key].get<bool>();
}

std::string json_str(const json& obj, const char* key) {
    return obj.is_object() && obj.contains(key) && obj[key].is_string() ? obj[key].get<std::string>() : std::string{};
}

void add_coding_fields(const ServerContext& ctx, const std::string& fallback_model, json& out) {
    const bool coding = ctx.coding.active();
    out["coding_active"] = coding;
    if (coding) {
        const std::string cm = ctx.coding.model();
        out["coding_model"] = cm.empty() ? fallback_model : cm;
        const std::string proj = ctx.coding.project();
        if (!proj.empty()) out["coding_project"] = proj;
    }
    out["scheduler"] = scheduler_json(ctx.scheduler.snapshot(coding));
}

json status_body(ServerContext& ctx) {
    json ph = json::array();
    for (const auto& p : tona::progress::phases())
        ph.push_back({{"name", p.name},
                      {"done", p.done},
                      {"total", p.total},
                      {"t0", p.t0},
                      {"t1", p.t1 < 0 ? json(nullptr) : json(p.t1)}});
    const auto slot_ptr = ctx.active();
    const ModelSlot& slot = *slot_ptr;
    const auto lease = slot.lifecycle ? slot.lifecycle->try_lease() : ModelLifecycle::Lease{};
    const bool loaded = slot.lifecycle ? static_cast<bool>(lease) : ctx.ready.load();
    json out = {{"ready", loaded},
                {"model_id", slot_model_id(ctx, slot)},
                {"uptime", tona::progress::now()},
                {"phases", ph},
                {"system", system_status()}};
    if (slot.lifecycle) {
        const LifecycleSnapshot snap = slot.lifecycle->snapshot();
        out["state"] = model_state_name(snap.state);
        out["lifecycle"] = lifecycle_json(ctx, snap);
    }
    {
        std::lock_guard lk(ctx.load_mu);
        out["config"] = ctx.config;
        if (!ctx.load_error.empty()) out["error"] = ctx.load_error;
    }
    if (loaded && slot.engine) out.update(slot.engine->status());
    out["lookback"] = ctx.context ? ctx.context->status() : json{{"mode", "off"}, {"enabled", false}};
    out["vision"] = loaded ? vision_json(slot) : json{{"loaded", false}};
    add_coding_fields(ctx, slot_model_id(ctx, slot), out);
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
            .dump(-1, ' ', false, json::error_handler_t::replace),
        "application/json");
    return false;
}

int64_t slot_n_ctx(const ServerContext& ctx, const ModelSlot& slot, bool loaded) {
    if (ctx.audio_only) return 0;
    if (loaded && slot.engine) return slot.engine->max_ctx();
    if (ctx.embedding) return (int64_t)tona::qwen3_embed::kMaxSeqTokens;
    const ModelSlotSpec spec = ctx.pool.spec_of(slot);
    return spec.n_ctx > 0 ? spec.n_ctx : ctx.opt.ctx;
}

// Positions at full speed; the rest of n_ctx sits in pinned RAM behind the PCIe link
int64_t slot_kv_fast_ctx(const ServerContext& ctx, const ModelSlot& slot, bool loaded) {
    return loaded && slot.engine ? slot.engine->kv_fast_ctx() : slot_n_ctx(ctx, slot, loaded);
}

void handle_health(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    const auto slot_ptr = ctx.active();
    const ModelSlot& slot = *slot_ptr;
    const std::string active_id = slot_model_id(ctx, slot);
    const auto lease = slot.lifecycle ? slot.lifecycle->try_lease() : ModelLifecycle::Lease{};
    if (slot.lifecycle && !lease) {
        const ModelState st = slot.lifecycle->state();
        const int64_t n_ctx = slot_n_ctx(ctx, slot, false);
        if (st == ModelState::Unloaded) {
            res.set_content(json({{"status", "idle"}, {"state", "unloaded"}, {"model", active_id}, {"n_ctx", n_ctx}})
                                .dump(-1, ' ', false, json::error_handler_t::replace),
                            "application/json");
            return;
        }
        res.status = 503;
        res.set_header("Retry-After", "5");
        res.set_content(json({{"status", model_state_name(st)}, {"state", model_state_name(st)}, {"model", active_id}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
    }
    const int64_t n_ctx = slot_n_ctx(ctx, slot, true);
    json body = {{"status", "ok"}, {"state", "loaded"}, {"model", active_id}, {"n_ctx", n_ctx}};
    // Omit local workspace project name and coding activity on unauthenticated non-loopback /health requests.
    if (is_loopback_bind(ctx.opt.host) || has_valid_api_key(ctx, req)) add_coding_fields(ctx, active_id, body);
    res.set_content(body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

json model_entry_json(const ServerContext& ctx, const ModelSlot& slot, bool loaded, const char* state_name) {
    const int64_t n_ctx = slot_n_ctx(ctx, slot, loaded);
    const bool has_vision = loaded && slot.tower && slot.vision_encoder;
    const SlotIdentity ident = ctx.pool.identity_of(slot);
    const std::string id = (ident.id.empty() || ident.id == "default") ? model_id() : ident.id;
    const std::string display = ident.display_name.empty()
                                    ? (ident.id.empty() || ident.id == "default" ? model_display_name() : id)
                                    : ident.display_name;
    // Both shapes in one: OpenAI (object) and Anthropic (type, display_name)
    return {{"id", id},
            {"object", "model"},
            {"type", "model"},
            {"owned_by", "local"},
            {"display_name", display},
            {"created_at", "2026-10-23T00:00:00Z"},
            {"loaded", loaded},
            {"active", ctx.pool.is_active(slot)},
            {"state", state_name},
            {"meta", {{"n_ctx", n_ctx}, {"kv_fast_ctx", slot_kv_fast_ctx(ctx, slot, loaded)}}},
            // llama.cpp's and OpenRouter's way of saying what a model reads, for clients that detect it
            {"architecture",
             {{"input_modalities", has_vision ? json::array({"text", "image"}) : json::array({"text"})},
              {"output_modalities", ctx.embedding ? json::array({"embedding"}) : json::array({"text"})}}},
            {"vision", loaded ? vision_json(slot) : json{{"loaded", false}}}};
}

void handle_models(ServerContext& ctx, httplib::Response& res) {
    if (ctx.audio_only) {
        res.set_content(json({{"object", "list"}, {"data", json::array()}, {"has_more", false}})
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
    }
    const std::vector<std::shared_ptr<ModelSlot>> slots = ctx.pool.all();
    json list = json::array();
    for (const auto& slot : slots) {
        const auto lease = slot->lifecycle ? slot->lifecycle->try_lease() : ModelLifecycle::Lease{};
        const ModelState st = slot->lifecycle ? slot->lifecycle->state() : ModelState::Loaded;
        if (slots.size() == 1 && slot->lifecycle && !lease && st != ModelState::Unloaded) {
            res.status = 503;
            res.set_header("Retry-After", "5");
            res.set_content(
                json({{"status", model_state_name(st)}}).dump(-1, ' ', false, json::error_handler_t::replace),
                "application/json");
            return;
        }
        const bool loaded = !slot->lifecycle || static_cast<bool>(lease);
        list.push_back(model_entry_json(ctx, *slot, loaded, model_state_name(loaded ? ModelState::Loaded : st)));
    }
    res.set_content(json({{"object", "list"}, {"data", list}, {"has_more", false}})
                        .dump(-1, ' ', false, json::error_handler_t::replace),
                    "application/json");
}

void cancel_lookback(ServerContext& ctx) {
    if (ctx.context) ctx.context->cancel_background();
}

bool is_openai_json_path(const std::string& path) { return path == "/v1/chat/completions" || path == "/v1/embeddings"; }

// The error has the shape of the route's API family, so each client finds the message where its API puts it.
// /v1/models is in both families: Anthropic clients send the anthropic-version header.
json auth_error(const httplib::Request& req) {
    const bool openai = req.path == "/v1/models" ? !req.has_header("anthropic-version")
                                                 : is_openai_json_path(req.path) || req.path.starts_with("/v1/audio/");
    if (!openai) return anthropic_error("authentication_error", "invalid x-api-key");
    return {{"error",
             {{"message", "Incorrect API key provided. `tona api` prints the key of this server."},
              {"type", "invalid_request_error"},
              {"code", "invalid_api_key"}}}};
}

bool exceeds_json_content_length(const ServerContext& ctx, const httplib::Request& req) {
    if (req.path == "/v1/audio/transcriptions") return false;
    if (!req.has_header("Content-Length")) return false;
    const std::string raw = req.get_header_value("Content-Length");
    uint64_t len = 0;
    const auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), len);
    if (ec == std::errc::result_out_of_range) return true;
    return ec == std::errc() && ptr == raw.data() + raw.size() && len > ctx.opt.max_json_body_bytes;
}

// Only POST routes read a request body (through the bounded content reader or the audio multipart parser). A framed
// body on any other method would be buffered by the HTTP layer up to its global payload limit, which the audio route
// raises to the upload size, before a handler runs. The memory routes take a small JSON body on PUT and PATCH only.
bool has_unexpected_body(const httplib::Request& req) {
    if (req.method == "POST") return false;
    if ((req.method == "PUT" || req.method == "PATCH") && req.path.starts_with("/tona/v1/memory/"))
        return req.has_header("Transfer-Encoding");
    if (req.has_header("Transfer-Encoding")) return true;
    return req.has_header("Content-Length") && req.get_header_value("Content-Length") != "0";
}

}  // namespace

json build_lifecycle_json(const ServerContext& ctx, const LifecycleSnapshot& snap) { return lifecycle_json(ctx, snap); }

void add_coding_status_fields(const ServerContext& ctx, const std::string& fallback_model, json& out) {
    add_coding_fields(ctx, fallback_model, out);
}

ControlResponse exec_model_load(ServerContext& ctx) {
    cancel_lookback(ctx);
    const LoadResult lr = ctx.pool.load_active(!ctx.scheduler.co_resident());
    if (!lr.has_lifecycle) return {501, {{"error", "lifecycle disabled"}}, {}};
    if (!lr.ok) return {503, {{"status", "error"}, {"error", lr.error}}, {}};
    return {200, {{"status", "loaded"}}, {}};
}

ControlResponse exec_model_unload(ServerContext& ctx) {
    cancel_lookback(ctx);
    const auto slot_ptr = ctx.active();
    const ModelSlot& slot = *slot_ptr;
    if (!slot.lifecycle) return {501, {{"error", "lifecycle disabled"}}, {}};
    const bool done = slot.lifecycle->request_unload();
    return {done ? 200 : 202, {{"status", done ? "unloaded" : "unloading_when_idle"}}, {}};
}

ControlResponse exec_scheduler_yield(ServerContext& ctx) {
    const int woken = ctx.scheduler.yield_to_coding();
    if (woken == 0 && !ctx.scheduler.co_resident()) {
        const std::string cm = ctx.scheduler.last_coding_model();
        if (!cm.empty()) {
            const auto target = ctx.pool.find(cm);
            if (target && !ctx.pool.is_active(*target)) {
                cancel_lookback(ctx);
                ctx.pool.switch_to(cm, true);
            }
        }
    }
    return {200,
            {{"status", "yielded"},
             {"woken", woken},
             {"scheduler", scheduler_json(ctx.scheduler.snapshot(ctx.coding.active()))}},
            {}};
}

ControlResponse coding_active_switch_conflict(ServerContext& ctx) {
    const std::string cm = ctx.coding.model();
    const auto active_slot = ctx.active();
    const std::string active_id = cm.empty() ? slot_model_id(ctx, *active_slot) : cm;
    const std::string proj = ctx.coding.project();
    json err = {{"error", "coding_active"}, {"coding_active", true}, {"model", active_id}, {"coding_model", active_id}};
    if (!proj.empty()) err["coding_project"] = proj;
    return {409, std::move(err), {{"X-Tona-Error-Code", "coding_active"}}};
}

ControlResponse exec_model_switch(ServerContext& ctx, const json& body) {
    if (json_str(body, "target") == "coding") return exec_scheduler_yield(ctx);
    const std::string want = json_str(body, "model");
    if (want.empty()) return {400, {{"error", R"(POST {"model": "<id>"})"}}, {}};
    if (json_bool(body, "if_idle") && ctx.scheduler.should_block_app(ctx.coding.active(), json_bool(body, "force")))
        return coding_active_switch_conflict(ctx);
    cancel_lookback(ctx);
    const SwitchResult sw = ctx.pool.switch_to(want, !ctx.scheduler.co_resident());
    if (!sw.found) return {404, {{"error", sw.error}}, {}};
    if (!sw.ok) return {503, {{"status", "error"}, {"error", sw.error}}, {}};
    const ModelSlot& slot = *sw.slot;
    const auto lease = slot.lifecycle ? slot.lifecycle->try_lease() : ModelLifecycle::Lease{};
    const bool loaded = !slot.lifecycle || static_cast<bool>(lease);
    const SlotIdentity ident = ctx.pool.identity_of(slot);
    const std::string id = slot_model_id(ctx, slot);
    const std::string display = ident.display_name.empty() ? id : ident.display_name;
    return {200,
            {{"status", "switched"},
             {"model", id},
             {"display_name", display},
             {"loaded", loaded},
             {"state", loaded ? "loaded" : "unloaded"},
             {"n_ctx", slot_n_ctx(ctx, slot, loaded)}},
            {}};
}

ControlResponse exec_models_refresh(ServerContext& ctx) {
    if (!ctx.refresh_models) return {501, {{"error", "model catalog not configured"}}, {}};
    size_t added = 0;
    {
        std::lock_guard<std::mutex> lk(ctx.refresh_mu);
        added = ctx.refresh_models();
    }
    if (added > 0) refresh_scheduler_co_residency(ctx);
    return {200, {{"status", "ok"}, {"added", added}, {"total", ctx.pool.size()}}, {}};
}

void send_control_response(httplib::Response& res, ControlResponse r, const char* api_version) {
    if (api_version && r.body.is_object()) r.body["api_version"] = api_version;
    for (const auto& [k, v] : r.headers) res.set_header(k, v);
    res.status = r.status;
    res.set_content(r.body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

// /status and /health stay open to local clients (no content, only numbers and project names)
void register_gate(ServerContext& ctx) {
    ctx.svr.set_payload_max_length(ctx.opt.max_json_body_bytes);
    ctx.svr.set_pre_routing_handler([&ctx](const httplib::Request& req, httplib::Response& res) {
        if (!browser_guard(ctx, req, res)) return httplib::Server::HandlerResponse::Handled;
        if (!authorized(ctx, req)) {
            send_error(res, 401, auth_error(req));
            return httplib::Server::HandlerResponse::Handled;
        }
        if (has_unexpected_body(req)) {
            res.status = 400;
            res.set_content(
                json({{"type", "error"},
                      {"error", {{"type", "invalid_request_error"}, {"message", "request body not allowed"}}}})
                    .dump(-1, ' ', false, json::error_handler_t::replace),
                "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }
        if (exceeds_json_content_length(ctx, req)) {
            send_payload_too_large(res, is_openai_json_path(req.path));
            return httplib::Server::HandlerResponse::Handled;
        }
        const auto slot_ptr = ctx.active();
        const ModelSlot& slot = *slot_ptr;
        const bool bypass = req.path == "/status" || req.path.starts_with("/admin/") ||
                            req.path.starts_with("/tona/v1/") || req.path == "/v1/audio/transcriptions" ||
                            req.path == "/v1/ocr" ||
                            (slot.lifecycle && (req.path == "/health" || req.path.starts_with("/v1/")));
        if (ctx.ready || bypass) return httplib::Server::HandlerResponse::Unhandled;
        res.status = 503;
        res.set_header("Retry-After", "5");
        res.set_content(
            json({{"status", "loading"},
                  {"error", {{"type", "overloaded_error"}, {"message", "tona-server is still loading the model"}}}})
                .dump(-1, ' ', false, json::error_handler_t::replace),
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
        res.set_content(anthropic_error("invalid_request_error", R"(POST {"text": "..."} when the model is loaded)")
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
    }
    const std::string text = body["text"].get<std::string>();
    if (text.size() > kMaxBytes) {
        res.status = 413;
        res.set_content(anthropic_error("invalid_request_error", "text over 1 MB")
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
    }
    const auto slot_ptr = ctx.active();
    const ModelSlot& slot = *slot_ptr;
    std::shared_ptr<ModelLifecycle::Lease> lease;
    if (slot.lifecycle) {
        lease = acquire_request_lease(ctx, slot_ptr, res, false);
        if (!lease) return;
    }
    const bool ready = slot.lifecycle ? static_cast<bool>(lease) : ctx.ready.load();
    if (!ready || !slot.tok) {
        res.status = 503;
        res.set_content(anthropic_error("invalid_request_error", R"(POST {"text": "..."} when the model is loaded)")
                            .dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
        return;
    }
    const tona::watermark::Result r =
        tona::watermark::detect(slot.tok->encode(text, tona::Tokenizer::Special::none), slot.wm_gates);
    res.set_content(json({{"score", r.mean},
                          {"tokens", r.tokens},
                          {"counted", r.scored},
                          {"p_value", r.p_value},
                          {"false_positive_rate", tona::watermark::kAlpha},
                          {"verdict", tona::watermark::verdict_text(tona::watermark::verdict(r))}})
                        .dump(-1, ' ', false, json::error_handler_t::replace),
                    "application/json");
}

}  // namespace

void register_status_routes(ServerContext& ctx) {
    register_json_post(ctx, "/v1/watermark/detect", false,
                       [&ctx](const httplib::Request& req, httplib::Response& res) { detect_route(ctx, req, res); });
    ctx.svr.Get("/status", [&ctx](const httplib::Request&, httplib::Response& res) {
        res.set_content(status_body(ctx).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });
    // n_ctx: context size for clients (just claude derives CLAUDE_CODE_MAX_CONTEXT_TOKENS from it)
    ctx.svr.Get("/health",
                [&ctx](const httplib::Request& req, httplib::Response& res) { handle_health(ctx, req, res); });
    ctx.svr.Get("/v1/models", [&ctx](const httplib::Request&, httplib::Response& res) { handle_models(ctx, res); });
    // Backward-compatible /admin/* aliases sharing the same typed control handlers as /tona/v1/*.
    register_json_post(ctx, "/admin/load", false, [&ctx](const httplib::Request&, httplib::Response& res) {
        send_control_response(res, exec_model_load(ctx));
    });
    register_json_post(ctx, "/admin/unload", false, [&ctx](const httplib::Request&, httplib::Response& res) {
        send_control_response(res, exec_model_unload(ctx));
    });
    register_json_post(ctx, "/admin/switch", false, [&ctx](const httplib::Request& req, httplib::Response& res) {
        send_control_response(res, exec_model_switch(ctx, json::parse(req.body, nullptr, false)));
    });
    register_json_post(ctx, "/admin/yield", false, [&ctx](const httplib::Request&, httplib::Response& res) {
        send_control_response(res, exec_scheduler_yield(ctx));
    });
    register_json_post(ctx, "/admin/models/refresh", false, [&ctx](const httplib::Request&, httplib::Response& res) {
        send_control_response(res, exec_models_refresh(ctx));
    });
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
        res.set_content(anthropic_error("api_error", what).dump(-1, ' ', false, json::error_handler_t::replace),
                        "application/json");
    });
    ctx.svr.set_logger([](const httplib::Request& req, const httplib::Response& res) {
        if (req.path != "/health" && req.path != "/status")
            fprintf(stderr, "%s %s %s → %d\n", hms().c_str(), req.method.c_str(), req.path.c_str(), res.status);
    });
}

}  // namespace tona::server
