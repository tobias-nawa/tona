// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// OpenAI API: POST /v1/chat/completions (plain and streamed)
#include <chrono>
#include <format>

#include "server/engine.h"
#include "server/routes/http_util.h"
#include "server/routes/request_options.h"
#include "server/server_context.h"

namespace tona::server {

namespace {

void openai_error(httplib::Response& res, int status, const std::string& msg) {
    send_error(res, status, {{"error", {{"message", msg}, {"type", "invalid_request_error"}}}});
}

std::string finish_reason(const Job& j, bool tools) {
    if ((j.why == Stop::length || j.why == Stop::loop) && j.stop_seq.empty())
        return "length";  // a cut-off call is missing
    return tools ? "tool_calls" : "stop";
}

json usage_of(const Job& j) {
    return {{"prompt_tokens", j.prompt.size()},
            {"completion_tokens", j.out_tokens},
            {"total_tokens", j.prompt.size() + j.out_tokens},
            {"prompt_tokens_details", {{"cached_tokens", j.info.reused}}}};
}

// Timings in the format of llama.cpp (scripts/bench-openai.py reads predicted_per_second)
json timings_of(const Job& j) {
    return {{"cache_n", j.info.reused},          {"prompt_n", j.info.computed},
            {"prompt_ms", j.info.seconds * 1e3}, {"predicted_n", j.out_tokens},
            {"predicted_ms", j.gen_s * 1e3},     {"predicted_per_second", j.out_tokens / std::max(j.gen_s, 1e-9)}};
}

json bytes_of(const std::string& s) {
    json b = json::array();
    for (const unsigned char c : s) b.push_back(static_cast<int>(c));
    return b;
}

// choices[0].logprobs of a request with `logprobs: true`: one entry per generated token in order, thinking and tool
// call tokens included. Text that is not valid UTF-8 alone (half a character) is shown replaced; `bytes` is exact.
// `from` is the first entry not shown yet; entries are taken up to the end of the list as it is now and `from` moves
// there, so a stream sends every token once, with the first chunk after the engine logged it. Null: nothing new.
json logprobs_since(Job& j, size_t& from) {
    std::lock_guard lk(j.mu);
    if (from >= j.logged.size()) return nullptr;
    json content = json::array();
    for (; from < j.logged.size(); from++) {
        const LoggedToken& t = j.logged[from];
        json top = json::array();
        for (const auto& [text, lp] : t.top)
            top.push_back({{"token", text}, {"logprob", lp}, {"bytes", bytes_of(text)}});
        content.push_back(
            {{"token", t.text}, {"logprob", t.logprob}, {"bytes", bytes_of(t.text)}, {"top_logprobs", top}});
    }
    return {{"content", content}, {"refusal", nullptr}};
}

// All entries of a finished answer; an answer without a token still has the (empty) list
json all_logprobs(Job& j) {
    size_t from = 0;
    json lp = logprobs_since(j, from);
    return lp.is_null() ? json{{"content", json::array()}, {"refusal", nullptr}} : lp;
}

json call_json(const ToolCall& c, int index, bool with_index) {
    json t = {
        {"id", rand_id("call_")},
        {"type", "function"},
        {"function",
         {{"name", c.name}, {"arguments", c.object_args().dump(-1, ' ', false, json::error_handler_t::replace)}}}};
    if (with_index) t["index"] = index;
    return t;
}

struct ParsedHttp {
    const httplib::Request& req;
    const json& body;
};

bool parse_request(const ServerContext& ctx, const ModelSlot& slot, const ParsedHttp& in, httplib::Response& res,
                   Request& q, Job& job) {
    try {
        if (in.body.is_discarded()) throw std::invalid_argument("invalid JSON request");
        q = from_openai(in.body, ctx.opt.think_default);
        check_request_fields(slot, q);
        tag_origin(job, in.req, in.body);
        q.effort = role_effort(job.role, q.effort);
        if (ctx.context) ctx.context->rewrite(slot, q, session_scope_from_request(in.req, in.body, true));
        fill_prompt(slot, q, job);
        return true;
    } catch (const ImageEncoderMissing& e) {
        openai_error(res, 501, e.what());
        return false;
    } catch (const std::exception& e) {
        openai_error(res, 400, e.what());
        return false;
    }
}

struct Identity {
    std::string id;
    int64_t created;
    std::string model;
    std::shared_ptr<CodingActivity::Guard> coding;
    std::shared_ptr<ModelScheduler::AppGuard> app;
};

struct JobCancelGuard {
    explicit JobCancelGuard(Job* j) : job(j) {}
    ~JobCancelGuard() {
        if (!job) return;
        job->cancel.store(true, std::memory_order_relaxed);
        job->cv.notify_all();
    }
    JobCancelGuard(const JobCancelGuard&) = delete;
    JobCancelGuard& operator=(const JobCancelGuard&) = delete;
    void disarm() { job = nullptr; }
    Job* job = nullptr;
};

void respond_plain(Job& job, const Request& q, const Identity& who, const ChatFormat& fmt, const httplib::Request& req,
                   httplib::Response& res) {
    JobCancelGuard cancel_guard(&job);
    const auto parser = fmt.make_parser(q.thinking, q.tools);
    OutputParser& p = *parser;
    prime(p, q, &fmt);
    std::string thinking, text;
    json calls = json::array();
    auto take = [&](const std::vector<OutputParser::Event>& ev) {
        for (const auto& e : ev) {
            if (e.kind == OutputParser::Event::thinking)
                thinking += e.delta;
            else if (e.kind == OutputParser::Event::text)
                text += e.delta;
            else
                calls.push_back(call_json(e.call, (int)calls.size(), false));
        }
    };
    drain(
        job,
        [&](const std::string& s) {
            take(p.feed(s));
            return true;
        },
        [&] { return !req.is_connection_closed(); });
    if (job.cancel.load()) return;
    take(p.finish());
    cancel_guard.disarm();
    if (!job.error.empty()) return openai_error(res, 500, job.error);
    json msg = {{"role", "assistant"}, {"content", text.empty() && !calls.empty() ? json(nullptr) : json(text)}};
    if (!thinking.empty()) msg["reasoning_content"] = thinking;
    if (!calls.empty()) msg["tool_calls"] = calls;
    if (!calls.empty() && who.coding) who.coding->mark_tool_use();
    json choice = {{"index", 0}, {"message", msg}, {"finish_reason", finish_reason(job, !calls.empty())}};
    if (q.logprobs >= 0) choice["logprobs"] = all_logprobs(job);
    json out = {{"id", who.id},        {"object", "chat.completion"}, {"created", who.created},    {"model", who.model},
                {"choices", {choice}}, {"usage", usage_of(job)},      {"timings", timings_of(job)}};
    if (job.warm) out["tona_warm"] = warm_json(job);
    if (ended_by_loop(job)) out["tona_stop"] = "loop";
    res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

struct ChunkStream {
    ChunkStream(httplib::DataSink& s, const Identity& w) : sink(s), who(w) {}
    httplib::DataSink& sink;
    const Identity& who;
    bool ok = true;
    int ncalls = 0;
    Job* lp_job = nullptr;  // with logprobs: the tokens logged since the last chunk ride on the next one
    size_t lp_from = 0;

    bool chunk(const json& delta, const json& fin) {
        json choice = {{"index", 0}, {"delta", delta}, {"finish_reason", fin}};
        if (lp_job)
            if (json lp = logprobs_since(*lp_job, lp_from); !lp.is_null()) choice["logprobs"] = std::move(lp);
        const json c = {{"id", who.id},
                        {"object", "chat.completion.chunk"},
                        {"created", who.created},
                        {"model", who.model},
                        {"choices", {choice}}};
        const std::string s = sse("", c);
        return sink.write(s.data(), s.size());
    }
    void emit(const std::vector<OutputParser::Event>& ev) {
        for (const auto& e : ev) {
            if (e.kind == OutputParser::Event::thinking)
                ok = ok && chunk({{"reasoning_content", e.delta}}, nullptr);
            else if (e.kind == OutputParser::Event::text)
                ok = ok && chunk({{"content", e.delta}}, nullptr);
            else
                ok = ok && chunk({{"tool_calls", {call_json(e.call, ncalls++, true)}}}, nullptr);
        }
    }
};

void finish_stream(httplib::DataSink& sink, const std::shared_ptr<CodingActivity::Guard>& coding,
                   const std::shared_ptr<ModelScheduler::AppGuard>& app) {
    if (coding) coding->release();
    if (app) app->release();
    sink.done();
}

void stream_completion(Job& job, const Request& q, const Identity& who, const ChatFormat& fmt, httplib::DataSink& sink,
                       const std::function<bool()>& alive) {
    JobCancelGuard cancel_guard(&job);
    ChunkStream cs(sink, who);
    if (q.logprobs >= 0) cs.lp_job = &job;
    cs.ok = cs.chunk({{"role", "assistant"}, {"content", ""}}, nullptr);
    // Empty chunks during the prefill (SSE comments are ignored by some clients, e.g. Qwen Code)
    if (!cs.ok || !wait_started(job, [&] { return cs.chunk({{"content", ""}}, nullptr); }, alive)) {
        finish_stream(sink, who.coding, who.app);
        return;
    }
    std::string early;  // error before the first token; job.error is only final once done, and read under mu
    {
        std::lock_guard lk(job.mu);
        if (job.done) early = job.error;
    }
    if (!early.empty()) {
        const std::string s = sse("", {{"error", {{"message", early}, {"type", "server_error"}}}});
        sink.write(s.data(), s.size());
        finish_stream(sink, who.coding, who.app);
        return;
    }
    const auto parser = fmt.make_parser(q.thinking, q.tools);
    OutputParser& p = *parser;
    prime(p, q, &fmt);
    drain(
        job,
        [&](const std::string& s) {
            cs.emit(p.feed(s));
            return cs.ok;
        },
        [&] { return sink.is_writable(); }, [&] { return sink.write(kParkedSse.data(), kParkedSse.size()); });
    if (job.cancel.load()) {
        finish_stream(sink, who.coding, who.app);
        return;
    }
    cs.emit(p.finish());
    cancel_guard.disarm();
    if (cs.ncalls > 0 && who.coding) who.coding->mark_tool_use();
    if (!job.error.empty()) {
        const std::string s = sse("", {{"error", {{"message", job.error}, {"type", "server_error"}}}});
        sink.write(s.data(), s.size());
    }
    json last = {{"index", 0}, {"delta", json::object()}, {"finish_reason", finish_reason(job, cs.ncalls > 0)}};
    if (cs.lp_job)
        if (json lp = logprobs_since(job, cs.lp_from); !lp.is_null()) last["logprobs"] = std::move(lp);
    json c = {{"id", who.id},
              {"object", "chat.completion.chunk"},
              {"created", who.created},
              {"model", who.model},
              {"choices", {last}},
              {"usage", usage_of(job)},
              {"timings", timings_of(job)}};
    if (ended_by_loop(job)) c["tona_stop"] = "loop";
    const std::string s = sse("", c) + "data: [DONE]\n\n";
    sink.write(s.data(), s.size());
    finish_stream(sink, who.coding, who.app);
}

void write_sse_error(httplib::DataSink& sink, const std::string& msg) {
    const std::string s = sse("", {{"error", {{"message", msg}, {"type", "server_error"}}}});
    sink.write(s.data(), s.size());
    sink.done();
}

void run_queued_openai_stream(ServerContext& ctx, const std::shared_ptr<ModelSlot>& slot, const ParsedHttp& in,
                              httplib::DataSink& sink) {
    if (!slot) return write_sse_error(sink, "model unavailable");
    const std::string smodel = slot_model_id(ctx, *slot);
    const auto wait_res = ctx.scheduler.wait_coding_turn(
        smodel, [&] { return sink.is_writable() && sink.write(kParkedSse.data(), kParkedSse.size()); });
    if (wait_res != ModelScheduler::WaitResult::Acquired) {
        sink.done();
        return;
    }
    auto lease_res = slot->lifecycle ? ctx.pool.acquire_lease(slot, !ctx.scheduler.co_resident())
                                     : ModelLifecycle::LeaseResult{ModelLifecycle::Lease{}, ModelState::Loaded, {}};
    if (slot->lifecycle && !lease_res)
        return write_sse_error(sink, lease_res.error.empty() ? "model unavailable" : lease_res.error);
    if (!slot->engine || !slot->tok || !slot->chat) return write_sse_error(sink, "model engine not ready");
    Request q;
    auto job = std::make_shared<Job>();
    httplib::Response dummy;
    if (!parse_request(ctx, *slot, in, dummy, q, *job)) return write_sse_error(sink, "invalid request");
    if ((int64_t)job->prompt.size() + 8 > slot->engine->max_ctx()) {
        log_refused(*job, job->prompt.size() + 8, slot->engine->max_ctx());
        return write_sse_error(sink, "prompt exceeds maximum context length");
    }
    configure_job(*job, q, slot->chat);
    slot->engine->submit(job);
    JobCancelGuard cancel_guard(job.get());
    const auto coding =
        std::make_shared<CodingActivity::Guard>(ctx.coding.enter(smodel, in.req.get_header_value("X-Tona-Project")));
    const Identity who{
        rand_id("chatcmpl-"),
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count(),
        smodel, coding, nullptr};
    stream_completion(*job, q, who, *slot->chat, sink, client_alive(in.req));
    cancel_guard.disarm();
}

// Handles coding-agent ownership and waiting queue before lease acquisition; returns false when response is handled.
bool prepare_openai_coding_turn(ServerContext& ctx, const std::shared_ptr<ModelSlot>& slot, const ParsedHttp& in,
                                httplib::Response& res, const std::string& smodel,
                                const std::shared_ptr<ContextHook::ForegroundGuard>& fg) {
    if (!is_coding_agent_request(in.req)) return true;
    if (ctx.scheduler.should_hold_coding()) {
        if (peek_request_stream(in.body)) {
            res.set_header("Cache-Control", "no-cache");
            auto body_ptr = std::make_shared<json>(in.body);
            res.set_chunked_content_provider("text/event-stream",
                                             [&ctx, slot, req = in.req, body_ptr, fg](size_t, httplib::DataSink& sink) {
                                                 run_queued_openai_stream(ctx, slot, ParsedHttp{req, *body_ptr}, sink);
                                                 return true;
                                             });
            return false;
        }
        if (ctx.scheduler.wait_coding_turn(smodel, [&] { return !in.req.is_connection_closed(); }) !=
            ModelScheduler::WaitResult::Acquired) {
            send_error(res, 503, {{"error", {{"message", "coding request cancelled"}, {"type", "server_error"}}}});
            return false;
        }
    }
    ctx.scheduler.record_coding_model(smodel);
    if (!ctx.scheduler.co_resident()) ctx.scheduler.set_owner(GpuOwner::Coding, smodel);
    return true;
}

void handle_completions(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    dump_request(req);
    if (!check_app_scheduler_guard(ctx, req, res, true)) return;
    auto fg = ctx.context ? std::make_shared<ContextHook::ForegroundGuard>(ctx.context->enter_foreground())
                          : std::shared_ptr<ContextHook::ForegroundGuard>{};
    const json body = json::parse(req.body, nullptr, false);
    const ParsedHttp in{req, body};
    note_ignored_fields(req, res, body, true);
    const auto slot = resolve_request_slot(ctx, body, res, true);
    if (!slot) return;
    const std::string smodel = slot_model_id(ctx, *slot);
    if (!prepare_openai_coding_turn(ctx, slot, in, res, smodel, fg)) return;
    std::shared_ptr<ModelScheduler::AppGuard> app;
    if (is_app_request(req)) app = std::make_shared<ModelScheduler::AppGuard>(ctx.scheduler.enter_app(smodel));
    const auto lease = acquire_request_lease(ctx, slot, res, true);
    if (!lease) return;
    if (!slot->engine || !slot->tok || !slot->chat)
        return send_error(res, 503, {{"error", {{"message", "model engine not ready"}, {"type", "server_error"}}}});
    Request q;
    auto job = std::make_shared<Job>();
    if (!parse_request(ctx, *slot, in, res, q, *job)) return;
    if ((int64_t)job->prompt.size() + 8 > slot->engine->max_ctx()) {
        log_refused(*job, job->prompt.size() + 8, slot->engine->max_ctx());
        // OpenAI's wording (context_length_exceeded)
        return openai_error(res, 400,
                            std::format("This model's maximum context length is {} tokens. However, your "
                                        "messages resulted in {} tokens.",
                                        slot->engine->max_ctx(), job->prompt.size() + 8));
    }
    configure_job(*job, q, slot->chat);
    slot->engine->submit(job);
    JobCancelGuard cancel_guard(job.get());
    std::shared_ptr<CodingActivity::Guard> coding;
    if (is_coding_agent_request(req))
        coding =
            std::make_shared<CodingActivity::Guard>(ctx.coding.enter(smodel, req.get_header_value("X-Tona-Project")));
    const Identity who{
        rand_id("chatcmpl-"),
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count(),
        smodel, std::move(coding), std::move(app)};
    if (!q.stream) {
        respond_plain(*job, q, who, *slot->chat, req, res);
        cancel_guard.disarm();
        return;
    }
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [slot, job, lease, fg, q = q, who = who, fmt = slot->chat, alive = client_alive(req)](size_t,
                                                                                              httplib::DataSink& sink) {
            stream_completion(*job, q, who, *fmt, sink, alive);
            return true;
        },
        [job](bool) {
            job->cancel.store(true, std::memory_order_relaxed);
            job->cv.notify_all();
        });
    cancel_guard.disarm();
}

}  // namespace

void register_openai_routes(ServerContext& ctx) {
    register_json_post(ctx, "/v1/chat/completions", true, [&ctx](const httplib::Request& req, httplib::Response& res) {
        handle_completions(ctx, req, res);
    });
}

}  // namespace tona::server
