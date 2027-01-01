// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/tona_v1/memory_routes.h"

#include <filesystem>

#include "base/io/httplib_include.h"
#include "base/project_key.h"
#include "context/memory/memory_filters.h"
#include "server/context/context_hook.h"
#include "server/routes/request_guard.h"
#include "server/schema/json_schema.h"

namespace tona::server {

namespace {

constexpr const char* kKeyPattern = "([0-9a-f]{16})";
constexpr size_t kFallbackWindow = 32768;

struct Call {
    ServerContext& ctx;
    const httplib::Request& req;
    httplib::Response& res;
    uint64_t tenant = 0;
    context::ProjectMemory* memory = nullptr;
};

void reply(httplib::Response& res, int status, const json& body) {
    res.status = status;
    res.set_content(body.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

void fail(httplib::Response& res, int status, const std::string& error, const std::string& reason = {}) {
    json b = {{"error", error}};
    if (!reason.empty()) b["reason"] = reason;
    reply(res, status, b);
}

// Fills the call; answers 404 and returns false when there is no Lookback hook (so no project memory)
bool open_call(ServerContext& ctx, const httplib::Request& req, httplib::Response& res, Call& c) {
    if (!ctx.context) {
        fail(res, 404, "memory_unavailable");
        return false;
    }
    const std::string user = req.has_param("user") ? req.get_param_value("user") : std::string{};
    c.tenant = tenant_hash_for_request(req, user);
    c.memory = &ctx.context->memory();
    if (!c.memory->store().active()) {
        fail(res, 404, "memory_unavailable");
        return false;
    }
    return true;
}

bool read_body(const httplib::Request& req, httplib::Response& res, json& out) {
    if (!schema::check_json_depth(req.body)) {
        fail(res, 400, "bad_request");
        return false;
    }
    out = json::parse(req.body, nullptr, false);
    if (!out.is_object()) {
        fail(res, 400, "bad_request");
        return false;
    }
    return true;
}

json entry_json(const context::MemoryEntry& e) {
    return {{"id", e.id},
            {"kind", context::memory_kind_name(e.kind)},
            {"text", e.text},
            {"date", e.date},
            {"strength", context::memory_strength_name(e.strength)},
            {"source_session", e.session},
            {"status", context::memory_status_name(e.status)},
            {"replaced", e.replaced}};
}

// Project memory works through Lookback: with Lookback off nothing is read or written, and the answer says so
bool lookback_on(const Call& c) { return c.ctx.context && c.ctx.context->enabled(); }

json project_json(const Call& c, const context::MemoryProject& p, bool enabled) {
    json entries = json::array();
    for (const auto& e : p.entries) entries.push_back(entry_json(e));
    return {{"key", p.key},       {"name", p.name},     {"path", p.path},
            {"enabled", enabled}, {"entries", entries}, {"lookback_enabled", lookback_on(c)}};
}

int status_of(context::StoreResult r) {
    switch (r) {
        case context::StoreResult::Ok:
            return 200;
        case context::StoreResult::NotFound:
            return 404;
        case context::StoreResult::Disabled:
        case context::StoreResult::StillThere:
            return 409;
        case context::StoreResult::BadKey:
            return 400;
        case context::StoreResult::Failed:
            return 500;
        default:
            return 422;  // empty, too long, secret, hidden characters, erased, full
    }
}

void refuse(httplib::Response& res, context::StoreResult r) {
    fail(res, status_of(r), r == context::StoreResult::NotFound ? "not_found" : "refused",
         context::store_result_reason(r));
}

// 200 with the changed project, as GET /tona/v1/memory/{key} answers it
void answer_project(const Call& c, const std::string& key, context::StoreResult r) {
    if (r != context::StoreResult::Ok) return refuse(c.res, r);
    const auto p = c.memory->store().get(c.tenant, key);
    if (!p) return fail(c.res, 404, "not_found");
    reply(c.res, 200, project_json(c, *p, p->enabled));
}

// 204 with no body
void answer_empty(httplib::Response& res, context::StoreResult r) {
    if (r != context::StoreResult::Ok) return refuse(res, r);
    res.status = 204;
}

void list_projects(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    Call c{ctx, req, res};
    if (!open_call(ctx, req, res, c)) return;
    json projects = json::array();
    for (const auto& v : c.memory->projects(c.tenant)) {
        projects.push_back({{"key", v.key},
                            {"name", v.name},
                            {"path", v.path},
                            {"enabled", v.enabled},
                            {"entries", v.sure + v.noted},
                            {"sure", v.sure},
                            {"noted", v.noted}});
    }
    reply(res, 200,
          {{"default_enabled", c.memory->store().default_enabled(c.tenant)},
           {"lookback_enabled", lookback_on(c)},
           {"projects", projects}});
}

void put_default(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    Call c{ctx, req, res};
    json body;
    if (!open_call(ctx, req, res, c) || !read_body(req, res, body)) return;
    if (!body.contains("enabled") || !body["enabled"].is_boolean()) return fail(res, 400, "bad_request");
    const context::StoreResult r = c.memory->store().set_default(c.tenant, body["enabled"].get<bool>());
    if (r != context::StoreResult::Ok) return refuse(res, r);
    reply(res, 200, {{"default_enabled", c.memory->store().default_enabled(c.tenant)}});
}

void get_project(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    Call c{ctx, req, res};
    if (!open_call(ctx, req, res, c)) return;
    const std::string key = req.matches[1];
    if (const auto p = c.memory->store().get(c.tenant, key)) return reply(res, 200, project_json(c, *p, p->enabled));
    context::MemoryProject empty;  // no file: listed from the running server only, or unknown
    const context::ProjectLabel label = c.memory->label_of(c.tenant, key);
    empty.key = key;
    empty.name = label.name;
    empty.path = label.path;
    reply(res, 200, project_json(c, empty, c.memory->store().default_enabled(c.tenant)));
}

void put_project(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    Call c{ctx, req, res};
    json body;
    if (!open_call(ctx, req, res, c) || !read_body(req, res, body)) return;
    if (!body.contains("enabled") || !body["enabled"].is_boolean()) return fail(res, 400, "bad_request");
    const std::string key = req.matches[1];
    // The CLI names the folder it runs in; what a body says is cleaned like a header
    context::ProjectLabel label = c.memory->label_of(c.tenant, key);
    if (body.contains("path") && body["path"].is_string())
        label.path = context::clean_label(body["path"].get<std::string>(), context::kMemoryMaxPath);
    if (body.contains("name") && body["name"].is_string())
        label.name = context::clean_label(body["name"].get<std::string>(), context::kMemoryMaxName);
    const context::StoreResult r = c.memory->store().set_enabled(c.tenant, key, body["enabled"].get<bool>(), label);
    if (r != context::StoreResult::Ok) return refuse(res, r);
    // Off and never written: nothing on disk, so the answer is built from what the server knows
    if (const auto p = c.memory->store().get(c.tenant, key)) return reply(res, 200, project_json(c, *p, p->enabled));
    context::MemoryProject empty;
    empty.key = key, empty.name = label.name, empty.path = label.path;
    reply(res, 200, project_json(c, empty, c.memory->store().effective_enabled(c.tenant, key)));
}

void delete_project(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    Call c{ctx, req, res};
    if (!open_call(ctx, req, res, c)) return;
    answer_empty(res, c.memory->store().erase_project(c.tenant, req.matches[1]));
}

void post_entry(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    Call c{ctx, req, res};
    json body;
    if (!open_call(ctx, req, res, c) || !read_body(req, res, body)) return;
    context::NewEntry e;
    if (!body.contains("kind") || !body["kind"].is_string() || !body.contains("text") || !body["text"].is_string() ||
        !context::parse_memory_kind(body["kind"].get<std::string>(), e.kind))
        return fail(res, 400, "bad_request");
    e.text = body["text"].get<std::string>();
    e.by_hand = true;
    const std::string key = req.matches[1];
    if (!c.memory->store().get(c.tenant, key) && c.memory->store().default_enabled(c.tenant)) {
        const context::StoreResult en =
            c.memory->store().set_enabled(c.tenant, key, true, c.memory->label_of(c.tenant, key));
        if (en != context::StoreResult::Ok) return refuse(res, en);
    }
    std::string id;
    const context::StoreResult r = c.memory->store().add(c.tenant, key, e, &id);
    if (r != context::StoreResult::Ok) return refuse(res, r);
    const auto p = c.memory->store().get(c.tenant, key);
    for (const auto& entry : p ? p->entries : std::vector<context::MemoryEntry>{})
        if (entry.id == id) return reply(res, 201, entry_json(entry));
    fail(res, 500, "internal");
}

void patch_entry(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    Call c{ctx, req, res};
    json body;
    if (!open_call(ctx, req, res, c) || !read_body(req, res, body)) return;
    const std::string key = req.matches[1], id = req.matches[2];
    if (body.contains("text") && body["text"].is_string())
        return answer_project(c, key, c.memory->store().edit(c.tenant, key, id, body["text"].get<std::string>()));
    if (body.contains("strength") && body["strength"] == "sure")
        return answer_project(c, key, c.memory->store().make_sure(c.tenant, key, id));
    fail(res, 400, "bad_request");
}

void delete_entry(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    Call c{ctx, req, res};
    if (!open_call(ctx, req, res, c)) return;
    const std::string key = req.matches[1];
    answer_project(c, key, c.memory->store().erase(c.tenant, key, req.matches[2]));
}

void post_preview(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    Call c{ctx, req, res};
    json body;
    if (!open_call(ctx, req, res, c) || !read_body(req, res, body)) return;
    if (!body.contains("text") || !body["text"].is_string()) return fail(res, 400, "bad_request");
    size_t window = kFallbackWindow;
    context::TokenCounter count = [](const std::string& s) { return s.size() / 4 + 1; };
    std::shared_ptr<ModelSlot> slot = ctx.active();
    ModelLifecycle::Lease lease;
    if (slot) {
        if (slot->lifecycle) lease = slot->lifecycle->try_lease();
        if (!slot->lifecycle || lease) {
            if (const size_t w = ctx.context->memory_window(*slot); w > 0) window = w;
            count = ctx.context->memory_counter(*slot);
        }
    }
    const context::MemoryBlock b =
        c.memory->preview(c.tenant, req.matches[1], body["text"].get<std::string>(), window, count);
    json entries = json::array();
    for (const auto& pick : b.picks) entries.push_back({{"id", pick.id}, {"why", pick.always ? "always" : "match"}});
    reply(res, 200, {{"entries", entries}, {"tokens", b.tokens}});
}

void post_adopt(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    Call c{ctx, req, res};
    json body;
    if (!open_call(ctx, req, res, c) || !read_body(req, res, body)) return;
    if (!body.contains("from") || !body["from"].is_string()) return fail(res, 400, "bad_request");
    const bool loopback = req.remote_addr.empty() ? is_loopback_bind(ctx.opt.host) : is_loopback_bind(req.remote_addr);
    if (!loopback) return fail(res, 403, "forbidden");
    // The only thing the server does with a stored path: ask whether the folder is still there
    const auto exists = [](const std::string& path) {
        std::error_code ec;
        return !path.empty() && std::filesystem::exists(std::filesystem::path(path), ec);
    };
    const std::string key = req.matches[1];
    if (!c.memory->store().get(c.tenant, key) && c.memory->store().default_enabled(c.tenant)) {
        const context::StoreResult en =
            c.memory->store().set_enabled(c.tenant, key, true, c.memory->label_of(c.tenant, key));
        if (en != context::StoreResult::Ok) return refuse(res, en);
    }
    answer_project(c, key, c.memory->store().adopt(c.tenant, key, body["from"].get<std::string>(), exists));
}

bool read_bounded_json_body(const httplib::ContentReader& reader, size_t limit, std::string& body, bool& too_large) {
    return reader([&](const char* data, size_t len) {
        if (len > limit || body.size() > limit - len) {
            too_large = true;
            return false;
        }
        body.append(data, len);
        return true;
    });
}

auto bind_json_body(ServerContext& ctx, void (*fn)(ServerContext&, const httplib::Request&, httplib::Response&)) {
    return [&ctx, fn](const httplib::Request& req, httplib::Response& res, const httplib::ContentReader& reader) {
        if (req.is_multipart_form_data()) return fail(res, 400, "bad_request");
        std::string body;
        bool too_large = false;
        const bool ok = read_bounded_json_body(reader, ctx.opt.max_json_body_bytes, body, too_large);
        if (too_large || res.status == 413) return send_payload_too_large(res, false);
        if (!ok) {
            if (res.status < 400) res.status = 400;
            return;
        }
        if (!schema::check_json_depth(body)) return fail(res, 400, "bad_request");
        httplib::Request copy = req;
        copy.body = std::move(body);
        fn(ctx, copy, res);
    };
}

}  // namespace

void register_memory_routes(ServerContext& ctx) {
    const std::string base = "/tona/v1/memory/";
    const std::string key = base + kKeyPattern;
    const auto bind = [&ctx](void (*fn)(ServerContext&, const httplib::Request&, httplib::Response&)) {
        return [&ctx, fn](const httplib::Request& req, httplib::Response& res) { fn(ctx, req, res); };
    };
    ctx.svr.Get(base + "projects", bind(list_projects));
    ctx.svr.Put(base + "default", bind_json_body(ctx, put_default));
    ctx.svr.Get(key, bind(get_project));
    ctx.svr.Put(key, bind_json_body(ctx, put_project));
    ctx.svr.Delete(key, bind(delete_project));
    register_json_post(ctx, key + "/entries", false, bind(post_entry));
    ctx.svr.Patch(key + "/entries/(M[0-9]+)", bind_json_body(ctx, patch_entry));
    ctx.svr.Delete(key + "/entries/(M[0-9]+)", bind(delete_entry));
    register_json_post(ctx, key + "/preview", false, bind(post_preview));
    register_json_post(ctx, key + "/adopt", false, bind(post_adopt));
}

}  // namespace tona::server
