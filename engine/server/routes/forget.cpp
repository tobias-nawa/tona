// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// POST /admin/forget: removes what the prompt cache kept of a deleted chat, or of all chats (#1644)
#include <chrono>

#include "base/env.h"
#include "server/cache/chat_tags.h"
#include "server/cache/forget_files.h"
#include "server/checkpoint_file.h"
#include "server/context/context_hook.h"
#include "server/engine.h"
#include "server/server_context.h"

namespace tona::server {

namespace {

constexpr size_t kMaxSessionBytes = 128;              // as log_label (server/job.h): the longest name a client may give
constexpr std::chrono::seconds kWaitForRequests{20};  // for the requests of the chat to end (a pass is milliseconds)

void forget_error(httplib::Response& res, int status, const char* code, const std::string& msg) {
    send_error(res, status, {{"error", {{"code", code}, {"message", msg}}}});
}

struct Target {
    std::string name;  // the session name; empty for all
    uint64_t tag = 0;
    bool all = false;
};

// {"session": "<name>"} or {"all": true}; nullopt after an error answer
std::optional<Target> parse_target(const httplib::Request& req, httplib::Response& res) {
    const json body = json::parse(req.body, nullptr, false);
    const bool has_session = body.is_object() && body.contains("session"),
               has_all = body.is_object() && body.contains("all");
    if (!body.is_object() || has_session == has_all)
        return forget_error(res, 400, "invalid_request", R"(give either "session" or "all": true)"), std::nullopt;
    if (has_all) {
        if (body["all"] != true)
            return forget_error(res, 400, "invalid_request", R"("all" must be true)"), std::nullopt;
        return Target{"", 0, true};
    }
    if (!body["session"].is_string())
        return forget_error(res, 400, "invalid_request", "\"session\" must be a string"), std::nullopt;
    const std::string name = body["session"].get<std::string>();
    if (name.empty() || name.size() > kMaxSessionBytes)
        return forget_error(res, 400, "invalid_request", "\"session\" must hold 1 to 128 bytes"), std::nullopt;
    return Target{name, chat_tag(name), false};
}

// The loaded models: what each keeps of the chat. false: a chat that is still running did not end in time (answered)
bool forget_in_slots(ServerContext& ctx, const Target& t, ForgetCounts& sum, httplib::Response& res) {
    for (const auto& slot : ctx.pool.all()) {
        ModelLifecycle::Lease lease;  // a slot without a lifecycle is always loaded
        if (slot->lifecycle) {
            lease = slot->lifecycle->try_lease();
            if (!lease) continue;
        }
        if (!slot->engine) continue;  // not loaded: only its files are left, below
        const auto n = slot->engine->forget(t.tag, t.all, kWaitForRequests);
        if (!n) {
            forget_error(res, 503, "busy", "the requests of this chat have not ended yet, try again");
            return false;
        }
        sum.stash += n->stash, sum.slots += n->slots, sum.files += n->files, sum.failed += n->failed;
        sum.bytes += n->bytes;
    }
    return true;
}

// The files of models that are not loaded
void forget_unloaded_files(const Target& t, ForgetCounts& sum) {
    const char* dir = tona::env::text("TONA_PROMPT_CACHE");
    if (!dir || !*dir) return;
    const auto index = tag_index(dir);
    const ForgetStats st =
        t.all ? forget_all_files(*index, dir, DISK_MAGIC, SEG_MAGIC) : forget_tag_files(*index, dir, t.tag);
    sum.files += st.files, sum.failed += st.failed, sum.bytes += st.bytes;
}
}  // namespace

void register_forget_routes(ServerContext& ctx) {
    register_json_post(ctx, "/admin/forget", false, [&ctx](const httplib::Request& req, httplib::Response& res) {
        const std::optional<Target> t = parse_target(req, res);
        if (!t) return;
        ForgetCounts sum;
        if (!forget_in_slots(ctx, *t, sum, res)) return;
        // Lookback summaries, ledger and project memory of the chat (engine/context)
        ContextHook::Forgotten lb;
        if (ctx.context) {
            // The server has one key and /admin needs it: the route acts for every user id, like it does for the files
            lb = t->all ? ctx.context->forget_all(std::nullopt) : ctx.context->forget_session(std::nullopt, t->name);
        }
        forget_unloaded_files(*t, sum);
        const json answer = {
            {"files", sum.files}, {"stash", sum.stash},      {"bytes", sum.bytes},  {"slot", sum.slots > 0},
            {"slots", sum.slots}, {"lookback", lb.lookback}, {"memory", lb.memory}, {"memory_kept", lb.memory_kept},
            {"all", t->all}};
        if (sum.failed > 0) {
            json err = {
                {"error", {{"code", "partial"}, {"message", std::format("{} files could not be removed", sum.failed)}}},
                {"removed", answer}};
            return send_error(res, 500, err);
        }
        res.set_content(answer.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    });
}

}  // namespace tona::server
