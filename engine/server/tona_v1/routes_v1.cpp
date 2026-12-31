// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/tona_v1/routes_v1.h"

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

#include "base/io/httplib_include.h"
#include "base/progress.h"
#include "media/audio/service.h"
#include "server/http_util.h"
#include "server/system_status.h"
#include "server/tona_v1/ledger_export.h"
#include "server/tona_v1/memory_routes.h"

namespace tona::server {

namespace {

constexpr const char* kApiVersion = "1";

std::string lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool truthy(const std::string& raw) {
    const std::string v = lower_copy(raw);
    return v == "1" || v == "true" || v == "yes";
}

bool require_admin_confirm(const httplib::Request& req, httplib::Response& res) {
    if (truthy(req.get_header_value("X-Tona-Admin-Confirm"))) return true;
    send_error(res, 403,
               {{"api_version", kApiVersion},
                {"error", "admin_confirmation_required"},
                {"message", "This action requires the X-Tona-Admin-Confirm: 1 header."}});
    return false;
}

#if __cplusplus >= 202302L
bool has_sub(std::string_view s, std::string_view sub) { return s.contains(sub); }
#else
bool has_sub(std::string_view s, std::string_view sub) { return s.find(sub) != std::string_view::npos; }
#endif

// Fallback task inference used only for raw --model paths without explicit catalog or model metadata.
std::string infer_fallback_task_from_id(const std::string& id) {
    const std::string low = lower_copy(id);
    if (has_sub(low, "embed")) return "embeddings";
    if (has_sub(low, "docling") || has_sub(low, "ocr")) return "documents";
    if (has_sub(low, "coder") || has_sub(low, "inkling")) return "coding";
    if (has_sub(low, "ornith") || has_sub(low, "qwen4") || has_sub(low, "kolibri") || has_sub(low, "bienenelfe") ||
        has_sub(low, "nemotron") || has_sub(low, "ministral"))
        return "knowledge";
    return "chat";
}

std::string resolve_slot_task(const ServerContext& ctx, const ModelSlot& slot, const SlotIdentity& ident,
                              const std::string& id, bool loaded) {
    if (ctx.audio_only) return "transcription";
    if (!ident.task.empty()) return ident.task;
    if (ctx.embedding || (loaded && slot.embed != nullptr)) return "embeddings";
    if (loaded && slot.model) {
        if (slot.model->gguf().has("tona.task")) {
            const std::string meta_task = slot.model->gguf().get_string("tona.task");
            if (!meta_task.empty()) return meta_task;
        }
        if (slot.model->arch() == tona::ArchId::GraniteDocling) return "documents";
    }
    return infer_fallback_task_from_id(id);
}

int64_t effective_n_ctx(const ServerContext& ctx, const ModelSlot& slot, bool loaded) {
    if (ctx.audio_only) return 0;
    if (loaded && slot.engine) return slot.engine->max_ctx();
    if (ctx.embedding) return static_cast<int64_t>(tona::qwen3_embed::kMaxSeqTokens);
    const ModelSlotSpec spec = ctx.pool.spec_of(slot);
    return spec.n_ctx > 0 ? spec.n_ctx : ctx.opt.ctx;
}

bool slot_has_vision(const ServerContext& ctx, const ModelSlot& slot, bool loaded) {
    if (!ctx.opt.vision) return false;
    if (loaded && slot.tower && slot.vision_encoder) return true;
    const ModelSlotSpec spec = ctx.pool.spec_of(slot);
    return !spec.mmproj_path.empty() || !ctx.opt.mmproj_path.empty();
}

json v1_model_json(const ServerContext& ctx, const ModelSlot& slot, bool loaded, const char* state_name) {
    const SlotIdentity ident = ctx.pool.identity_of(slot);
    const std::string id = slot_model_id(ctx, slot);
    const std::string display = ident.display_name.empty() ? id : ident.display_name;
    return {{"id", id},
            {"display_name", display},
            {"task", resolve_slot_task(ctx, slot, ident, id, loaded)},
            {"loaded", loaded},
            {"active", ctx.pool.is_active(slot)},
            {"state", state_name},
            {"n_ctx", effective_n_ctx(ctx, slot, loaded)},
            {"vision", slot_has_vision(ctx, slot, loaded)}};
}

json build_models_array(ServerContext& ctx, bool& any_chat, bool& any_docs, bool& any_vision, bool& any_embed) {
    json list = json::array();
    if (ctx.audio_only) return list;
    for (const auto& slot : ctx.pool.all()) {
        const auto lease = slot->lifecycle ? slot->lifecycle->try_lease() : ModelLifecycle::Lease{};
        const ModelState st = slot->lifecycle ? slot->lifecycle->state() : ModelState::Loaded;
        const bool loaded = !slot->lifecycle || static_cast<bool>(lease);
        const char* state_name = model_state_name(loaded ? ModelState::Loaded : st);
        json entry = v1_model_json(ctx, *slot, loaded, state_name);
        const std::string task = entry["task"].get<std::string>();
        if (task == "embeddings")
            any_embed = true;
        else
            any_chat = true;
        if (task == "documents") any_docs = true;
        if (entry["vision"].get<bool>()) any_vision = true;
        list.push_back(std::move(entry));
    }
    return list;
}

json skill_entry(bool available, const char* reason = nullptr) {
    if (available) return {{"available", true}};
    return {{"available", false}, {"reason", reason ? reason : "unavailable"}};
}

void probe_audio_skills(const ServerContext& ctx, json& skills) {
    if (ctx.audio && ctx.audio->has_injected_backend()) {
        skills["transcription"] = skill_entry(true);
        skills["diarization"] = skill_entry(true);
        return;
    }
    const tona::audio::ServiceConfig cfg = ctx.audio ? ctx.audio->config() : tona::audio::ServiceConfig{};
    const std::string models_dir = cfg.models_dir.empty() ? ctx.opt.models_dir : cfg.models_dir;
    const std::string asr = !cfg.asr_model_path.empty()
                                ? cfg.asr_model_path
                                : tona::audio::resolve_default_audio_model(cfg.default_model, models_dir);
    if (asr.empty()) {
        skills["transcription"] = skill_entry(false, "no speech model installed");
        skills["diarization"] = skill_entry(false, "no speech model installed");
        return;
    }
    skills["transcription"] = skill_entry(true);
    const std::string diar = !cfg.diarization_model_path.empty()
                                 ? cfg.diarization_model_path
                                 : tona::audio::resolve_audio_model_path(cfg.diarization_model, models_dir);
    skills["diarization"] = skill_entry(!diar.empty(), "diarization model not installed");
}

std::string active_backend_name(ServerContext& ctx) {
    const auto slot = ctx.active();
    const auto lease = slot->lifecycle ? slot->lifecycle->try_lease() : ModelLifecycle::Lease{};
    const bool loaded = !slot->lifecycle || static_cast<bool>(lease);
    if (loaded && slot->backend) return slot->backend->info().name;
    if (loaded && slot->embed) return slot->embed->backend();
    std::lock_guard lk(ctx.load_mu);
    if (ctx.config.is_object() && ctx.config.contains("backend") && ctx.config["backend"].is_string()) {
        return ctx.config["backend"].get<std::string>();
    }
    return ctx.opt.backend;
}

json hardware_json(const json& sys) {
    const HardwareBudget hw = hardware_budget_from_status(sys);
    int64_t vram_used = 0;
    if (sys.contains("gpu") && sys["gpu"].is_object() && sys["gpu"].contains("vram_used") &&
        sys["gpu"]["vram_used"].is_number()) {
        const double v = sys["gpu"]["vram_used"].get<double>();
        if (v > 0.0) vram_used = static_cast<int64_t>(v);
    }
    int64_t ram_avail = 0;
    if (sys.contains("ram") && sys["ram"].is_object() && sys["ram"].contains("available") &&
        sys["ram"]["available"].is_number()) {
        const double r = sys["ram"]["available"].get<double>();
        if (r > 0.0) ram_avail = static_cast<int64_t>(r);
    }
    return {{"vram_total_bytes", hw.vram_total_bytes},
            {"vram_used_bytes", vram_used},
            {"ram_total_bytes", hw.ram_total_bytes},
            {"ram_available_bytes", ram_avail},
            {"unified", hw.unified}};
}

void handle_v1_status(ServerContext& ctx, httplib::Response& res) {
    const auto slot_ptr = ctx.active();
    const ModelSlot& slot = *slot_ptr;
    const auto lease = slot.lifecycle ? slot.lifecycle->try_lease() : ModelLifecycle::Lease{};
    const bool loaded = slot.lifecycle ? static_cast<bool>(lease) : ctx.ready.load();
    const char* state_name = "loaded";
    json lifecycle = nullptr;
    if (slot.lifecycle) {
        const LifecycleSnapshot snap = slot.lifecycle->snapshot();
        state_name = model_state_name(loaded ? ModelState::Loaded : snap.state);
        lifecycle = build_lifecycle_json(ctx, snap);
    } else if (!loaded) {
        state_name = "loading";
    }
    const std::string active_id = slot_model_id(ctx, slot);
    json out = {{"api_version", kApiVersion},
                {"version", ctx.opt.server_version},
                {"state", state_name},
                {"ready", loaded},
                {"model", v1_model_json(ctx, slot, loaded, state_name)},
                {"lookback", ctx.context ? ctx.context->status() : json{{"mode", "off"}, {"enabled", false}}},
                {"lifecycle", std::move(lifecycle)},
                {"jobs_active", ctx.jobs.active_count()},
                {"uptime", tona::progress::now()}};
    add_coding_status_fields(ctx, active_id, out);
    {
        std::lock_guard lk(ctx.load_mu);
        if (!ctx.load_error.empty()) out["error"] = ctx.load_error;
    }
    res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

void handle_v1_capabilities(ServerContext& ctx, httplib::Response& res) {
    bool any_chat = false, any_docs = false, any_vision = false, any_embed = false;
    json models = build_models_array(ctx, any_chat, any_docs, any_vision, any_embed);
    const bool lookback_ok = ctx.context != nullptr && ctx.context->enabled();
    const bool chat_mode = !ctx.embedding && !ctx.audio_only && any_chat;
    const char* no_chat_reason =
        ctx.audio_only ? "server is running in audio-only mode" : "server is running in embeddings-only mode";
    const char* no_sched_reason =
        ctx.audio_only ? "scheduler is inactive in audio-only mode" : "scheduler is inactive in embeddings-only mode";
    json skills = {{"coding", skill_entry(chat_mode, no_chat_reason)},
                   {"knowledge", skill_entry(chat_mode, no_chat_reason)},
                   {"documents", skill_entry(any_docs || any_vision, "no document or vision model installed")},
                   {"vision", skill_entry(any_vision,
                                          ctx.opt.vision ? "no vision tower loaded or configured" : "vision disabled")},
                   {"embeddings", skill_entry(ctx.embedding || any_embed, "no embedding model loaded")},
                   {"lookback", skill_entry(lookback_ok, "lookback is disabled")},
                   {"scheduler", skill_entry(!ctx.embedding && !ctx.audio_only, no_sched_reason)}};
    probe_audio_skills(ctx, skills);

    const json out = {{"api_version", kApiVersion},          {"version", ctx.opt.server_version},
                      {"backend", active_backend_name(ctx)}, {"hardware", hardware_json(system_status())},
                      {"models", std::move(models)},         {"skills", std::move(skills)}};
    res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

void handle_v1_models_list(ServerContext& ctx, httplib::Response& res) {
    bool any_chat = false, any_docs = false, any_vision = false, any_embed = false;
    json models = build_models_array(ctx, any_chat, any_docs, any_vision, any_embed);
    const auto active_slot = ctx.active();
    const json out = {{"api_version", kApiVersion},
                      {"active_model", slot_model_id(ctx, *active_slot)},
                      {"models", std::move(models)}};
    res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

void handle_v1_model_delete(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    if (!require_admin_confirm(req, res)) return;
    const std::string id = req.matches[1];
    if (ctx.context) ctx.context->cancel_background();
    const RemoveResult r = ctx.pool.remove(id);
    if (!r.found)
        return send_error(res, 404, {{"api_version", kApiVersion}, {"error", "model_not_found"}, {"model", id}});
    if (r.last_slot) {
        return send_error(res, 409,
                          {{"api_version", kApiVersion}, {"error", "cannot_remove_last_model"}, {"message", r.error}});
    }
    refresh_scheduler_co_residency(ctx);
    res.set_content(json({{"api_version", kApiVersion}, {"status", "removed"}, {"model", id}})
                        .dump(-1, ' ', false, json::error_handler_t::replace),
                    "application/json");
}

void handle_v1_job_create(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    const json body = req.body.empty() ? json::object() : json::parse(req.body, nullptr, false);
    if (!body.is_object()) {
        return send_error(res, 400, {{"api_version", kApiVersion}, {"error", "invalid_json"}});
    }
    const std::string kind =
        body.contains("kind") && body["kind"].is_string() ? body["kind"].get<std::string>() : std::string("custom");
    if (!is_valid_job_kind(kind)) {
        return send_error(res, 400,
                          {{"api_version", kApiVersion},
                           {"error", "invalid_job_kind"},
                           {"message", "kind must be transcription, document_ingest, vision, index_build, or custom"}});
    }
    const std::string label =
        body.contains("label") && body["label"].is_string() ? body["label"].get<std::string>() : std::string{};
    const std::string msg =
        body.contains("message") && body["message"].is_string() ? body["message"].get<std::string>() : std::string{};
    if (label.size() > JobStore::kMaxLabelBytes || msg.size() > JobStore::kMaxMessageBytes) {
        return send_error(res, 400,
                          {{"api_version", kApiVersion},
                           {"error", "field_too_large"},
                           {"message", "label must be at most 256 bytes and message at most 4096 bytes"}});
    }
    const std::string id = ctx.jobs.create(kind, label, msg);
    if (id.empty()) {
        return send_error(
            res, 429,
            {{"api_version", kApiVersion}, {"error", "too_many_jobs"}, {"message", "active job limit reached"}});
    }
    const auto snap = ctx.jobs.get(id);
    if (!snap) return send_error(res, 500, {{"api_version", kApiVersion}, {"error", "job_create_failed"}});
    res.status = 201;
    res.set_content(json({{"api_version", kApiVersion}, {"job", bg_job_json(*snap)}})
                        .dump(-1, ' ', false, json::error_handler_t::replace),
                    "application/json");
}

void handle_v1_jobs_list(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    const std::string status_f = req.has_param("status") ? req.get_param_value("status") : std::string{};
    const std::string kind_f = req.has_param("kind") ? req.get_param_value("kind") : std::string{};
    json items = json::array();
    for (const auto& j : ctx.jobs.list(status_f, kind_f)) items.push_back(bg_job_json(j));
    res.set_content(
        json({{"api_version", kApiVersion}, {"active", ctx.jobs.active_count()}, {"jobs", std::move(items)}})
            .dump(-1, ' ', false, json::error_handler_t::replace),
        "application/json");
}

void handle_v1_job_get(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches[1];
    const auto snap = ctx.jobs.get(id);
    if (!snap) return send_error(res, 404, {{"api_version", kApiVersion}, {"error", "job_not_found"}, {"id", id}});
    res.set_content(json({{"api_version", kApiVersion}, {"job", bg_job_json(*snap)}})
                        .dump(-1, ' ', false, json::error_handler_t::replace),
                    "application/json");
}

void handle_v1_job_cancel(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    const std::string id = req.matches[1];
    BgJobSnapshot snap;
    const CancelJobResult r = ctx.jobs.cancel(id, &snap);
    if (r == CancelJobResult::NotFound) {
        return send_error(res, 404, {{"api_version", kApiVersion}, {"error", "job_not_found"}, {"id", id}});
    }
    res.set_content(
        json({{"api_version", kApiVersion}, {"cancelled", r == CancelJobResult::Cancelled}, {"job", bg_job_json(snap)}})
            .dump(-1, ' ', false, json::error_handler_t::replace),
        "application/json");
}

void handle_v1_context_ledger(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    const bool include_persisted =
        req.has_param("include_persisted") && truthy(req.get_param_value("include_persisted"));
    const std::string status_f = req.has_param("status") ? req.get_param_value("status") : std::string{};
    const std::string user_id = req.has_param("user") ? req.get_param_value("user") : std::string{};
    const uint64_t caller_tenant = tenant_hash_for_request(req, user_id);
    const json out = export_ledger_json(ctx.context.get(), include_persisted, status_f, caller_tenant);
    res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

bool parse_ledger_action(const std::string& raw, context::LedgerAction& out) {
    const std::string v = lower_copy(raw);
    if (v == "pin") {
        out = context::LedgerAction::Pin;
        return true;
    }
    if (v == "unpin") {
        out = context::LedgerAction::Unpin;
        return true;
    }
    if (v == "forget") {
        out = context::LedgerAction::Forget;
        return true;
    }
    return false;
}

std::string json_string_field(const json& obj, const char* key) {
    if (!obj.contains(key) || !obj[key].is_string()) return "";
    return obj[key].get<std::string>();
}

void handle_v1_context_ledger_item(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    if (!ctx.context || !ctx.context->enabled()) {
        return send_error(res, 409, {{"api_version", kApiVersion}, {"error", "lookback_disabled"}});
    }
    const json body = req.body.empty() ? json::object() : json::parse(req.body, nullptr, false);
    if (!body.is_object()) {
        return send_error(res, 400, {{"api_version", kApiVersion}, {"error", "invalid_json"}});
    }
    const std::string session = json_string_field(body, "session");
    const std::string id = json_string_field(body, "id");
    const std::string action_raw = json_string_field(body, "action");
    context::LedgerAction action = context::LedgerAction::Pin;
    if (session.empty() || id.empty() || !parse_ledger_action(action_raw, action)) {
        return send_error(res, 400,
                          {{"api_version", kApiVersion},
                           {"error", "invalid_request"},
                           {"message", "session, id, and action (pin, unpin, or forget) are required"}});
    }
    const std::string user_id = json_string_field(body, "user");
    const uint64_t caller_tenant = tenant_hash_for_request(req, user_id);
    const context::MutateResult mr = ctx.context->store().mutate_ledger_item(session, id, action, caller_tenant);
    if (!mr.session_found) {
        return send_error(res, 404,
                          {{"api_version", kApiVersion}, {"error", "session_not_found"}, {"session", session}});
    }
    if (!mr.item_found) {
        return send_error(res, 404, {{"api_version", kApiVersion}, {"error", "item_not_found"}, {"id", id}});
    }
    if (!mr.ok) {
        return send_error(res, 409, {{"api_version", kApiVersion}, {"error", "item_not_active"}, {"id", id}});
    }
    const json out = {{"api_version", kApiVersion},
                      {"status", "ok"},
                      {"session", session},
                      {"action", lower_copy(action_raw)},
                      {"entry",
                       {{"id", mr.item.id},
                        {"status", context::ledger_status_name(mr.item.status)},
                        {"pinned", mr.item.pinned},
                        {"reason", mr.item.reason}}}};
    res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

}  // namespace

void register_tona_v1_routes(ServerContext& ctx) {
    ctx.svr.Get("/tona/v1/status",
                [&ctx](const httplib::Request&, httplib::Response& res) { handle_v1_status(ctx, res); });
    ctx.svr.Get("/tona/v1/capabilities",
                [&ctx](const httplib::Request&, httplib::Response& res) { handle_v1_capabilities(ctx, res); });
    ctx.svr.Get("/tona/v1/models",
                [&ctx](const httplib::Request&, httplib::Response& res) { handle_v1_models_list(ctx, res); });
    register_json_post(ctx, "/tona/v1/models/load", false, [&ctx](const httplib::Request&, httplib::Response& res) {
        send_control_response(res, exec_model_load(ctx), kApiVersion);
    });
    register_json_post(
        ctx, "/tona/v1/models/switch", false, [&ctx](const httplib::Request& req, httplib::Response& res) {
            send_control_response(res, exec_model_switch(ctx, json::parse(req.body, nullptr, false)), kApiVersion);
        });
    register_json_post(ctx, "/tona/v1/models/unload", false, [&ctx](const httplib::Request&, httplib::Response& res) {
        send_control_response(res, exec_model_unload(ctx), kApiVersion);
    });
    register_json_post(ctx, "/tona/v1/models/refresh", false, [&ctx](const httplib::Request&, httplib::Response& res) {
        send_control_response(res, exec_models_refresh(ctx), kApiVersion);
    });
    ctx.svr.Delete(R"(/tona/v1/models/([^/]+))", [&ctx](const httplib::Request& req, httplib::Response& res) {
        handle_v1_model_delete(ctx, req, res);
    });
    register_json_post(ctx, "/tona/v1/scheduler/yield", false, [&ctx](const httplib::Request&, httplib::Response& res) {
        send_control_response(res, exec_scheduler_yield(ctx), kApiVersion);
    });
    register_json_post(ctx, "/tona/v1/jobs", false, [&ctx](const httplib::Request& req, httplib::Response& res) {
        handle_v1_job_create(ctx, req, res);
    });
    ctx.svr.Get("/tona/v1/jobs",
                [&ctx](const httplib::Request& req, httplib::Response& res) { handle_v1_jobs_list(ctx, req, res); });
    ctx.svr.Get(R"(/tona/v1/jobs/([^/]+))",
                [&ctx](const httplib::Request& req, httplib::Response& res) { handle_v1_job_get(ctx, req, res); });
    ctx.svr.Delete(R"(/tona/v1/jobs/([^/]+))", [&ctx](const httplib::Request& req, httplib::Response& res) {
        handle_v1_job_cancel(ctx, req, res);
    });
    ctx.svr.Get("/tona/v1/context/ledger", [&ctx](const httplib::Request& req, httplib::Response& res) {
        handle_v1_context_ledger(ctx, req, res);
    });
    register_json_post(
        ctx, "/tona/v1/context/ledger/item", false,
        [&ctx](const httplib::Request& req, httplib::Response& res) { handle_v1_context_ledger_item(ctx, req, res); });
    register_memory_routes(ctx);
}

}  // namespace tona::server
