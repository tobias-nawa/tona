// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Anthropic API: POST /v1/messages (plain and streamed) and /v1/messages/count_tokens
#include <format>

#include "models/chat/chat_tokens.h"
#include "server/engine.h"
#include "server/routes/http_util.h"
#include "server/routes/request_options.h"
#include "server/server_context.h"

namespace tona::server {

namespace {

json stop_reason(const Job& j, bool tools) {
    if (!j.stop_seq.empty()) return "stop_sequence";
    if (j.why == Stop::length || j.why == Stop::loop)
        return "max_tokens";  // also with tool calls: the last one was cut off
    return tools ? "tool_use" : "end_turn";
}

json stop_sequence(const Job& j) { return j.stop_seq.empty() ? json(nullptr) : json(j.stop_seq); }

json tool_use_block(const OutputParser::Event& e) {
    return {{"type", "tool_use"}, {"id", rand_id("toolu_")}, {"name", e.call.name}, {"input", e.call.object_args()}};
}

struct ParsedHttp {
    const httplib::Request& req;
    const json& body;
};

// Parse the body into q and the job's origin and prompt; on an invalid request answers 400 and returns false
bool parse_request(const ServerContext& ctx, const ModelSlot& slot, const ParsedHttp& in, httplib::Response& res,
                   Request& q, Job& job) {
    try {
        if (in.body.is_discarded()) throw std::invalid_argument("invalid JSON request");
        q = from_anthropic(in.body, ctx.opt.think_default);
        check_request_fields(slot, q);
        tag_origin(job, in.req, in.body);
        q.effort = role_effort(job.role, q.effort);
        if (ctx.context) ctx.context->rewrite(slot, q, session_scope_from_request(in.req, in.body, false));
        fill_prompt(slot, q, job);
        return true;
    } catch (const ImageEncoderMissing& e) {
        send_error(res, 501, anthropic_error("api_error", e.what()));
        return false;
    } catch (const std::exception& e) {
        send_error(res, 400, anthropic_error("invalid_request_error", e.what()));
        return false;
    }
}

// Non-streaming answer: content blocks in the order thinking, text / tool calls
struct Collector {
    std::unique_ptr<OutputParser> parser;
    json content = json::array();
    std::string thinking, text;

    Collector(const ChatFormat& fmt, const Request& q) : parser(fmt.make_parser(q.thinking, q.tools)) {
        prime(*parser, q, &fmt);
    }

    void take(const std::vector<OutputParser::Event>& ev) {
        for (const auto& e : ev) {
            if (e.kind == OutputParser::Event::thinking)
                thinking += e.delta;
            else if (e.kind == OutputParser::Event::text)
                text += e.delta;
            else {
                if (!text.empty()) content.push_back({{"type", "text"}, {"text", text}}), text.clear();
                content.push_back(tool_use_block(e));
            }
        }
    }
};

struct ReplyMeta {
    std::string id;
    std::string model;
    std::shared_ptr<CodingActivity::Guard> coding;
    std::shared_ptr<ModelScheduler::AppGuard> app;
};

void respond_plain(Job& job, const Request& q, const ReplyMeta& meta, const ChatFormat& fmt,
                   const httplib::Request& req, httplib::Response& res) {
    Collector col(fmt, q);
    drain(
        job,
        [&](const std::string& s) {
            col.take(col.parser->feed(s));
            return true;
        },
        [&] { return !req.is_connection_closed(); });
    if (job.cancel.load()) return;
    col.take(col.parser->finish());
    if (!job.error.empty()) return send_error(res, 500, anthropic_error("api_error", job.error));
    json& content = col.content;
    if (!col.text.empty()) content.push_back({{"type", "text"}, {"text", col.text}});
    if (!col.thinking.empty())
        content.insert(content.begin(), json{{"type", "thinking"}, {"thinking", col.thinking}, {"signature", "tona"}});
    bool tools = false;
    for (const auto& b : content) tools = tools || b["type"] == "tool_use";
    if (tools && meta.coding) meta.coding->mark_tool_use();
    json out = {{"id", meta.id},
                {"type", "message"},
                {"role", "assistant"},
                {"model", meta.model},
                {"content", content},
                {"stop_reason", stop_reason(job, tools)},
                {"stop_sequence", stop_sequence(job)},
                {"usage",
                 {{"input_tokens", job.info.computed},
                  {"cache_read_input_tokens", job.info.reused},
                  {"cache_creation_input_tokens", 0},
                  {"output_tokens", job.out_tokens}}}};
    if (job.warm) out["tona_warm"] = warm_json(job);
    if (ended_by_loop(job)) out["tona_stop"] = "loop";
    res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

// Streaming answer as server-sent events: content blocks opened and closed as the parser delivers events
struct EventStream {
    explicit EventStream(httplib::DataSink& s) : sink(s) {}
    httplib::DataSink& sink;
    int idx = -1;
    std::string open;  // kind of the open block
    bool tools = false, ok = true;

    bool put(const std::string& ev, const json& d) const {
        const std::string s = sse(ev, d);
        return sink.write(s.data(), s.size());
    }
    void block_stop() { ok = ok && put("content_block_stop", {{"type", "content_block_stop"}, {"index", idx}}); }
    void close() {
        if (open.empty()) return;
        if (open == "thinking")
            ok = ok && put("content_block_delta", {{"type", "content_block_delta"},
                                                   {"index", idx},
                                                   {"delta", {{"type", "signature_delta"}, {"signature", "tona"}}}});
        block_stop();
        open.clear();
    }
    void tool_call(const OutputParser::Event& e) {
        close();
        tools = true;
        idx++;
        ok = ok && put("content_block_start", {{"type", "content_block_start"},
                                               {"index", idx},
                                               {"content_block",
                                                {{"type", "tool_use"},
                                                 {"id", rand_id("toolu_")},
                                                 {"name", e.call.name},
                                                 {"input", json::object()}}}});
        ok = ok &&
             put("content_block_delta",
                 {{"type", "content_block_delta"},
                  {"index", idx},
                  {"delta",
                   {{"type", "input_json_delta"},
                    {"partial_json", e.call.object_args().dump(-1, ' ', false, json::error_handler_t::replace)}}}});
        block_stop();
    }
    void text_delta(const OutputParser::Event& e) {
        const std::string kind = e.kind == OutputParser::Event::thinking ? "thinking" : "text";
        if (open != kind) {
            close();
            idx++;
            open = kind;
            ok = ok && put("content_block_start",
                           {{"type", "content_block_start"},
                            {"index", idx},
                            {"content_block", kind == "thinking" ? json{{"type", "thinking"}, {"thinking", ""}}
                                                                 : json{{"type", "text"}, {"text", ""}}}});
        }
        ok = ok && put("content_block_delta",
                       {{"type", "content_block_delta"},
                        {"index", idx},
                        {"delta", kind == "thinking" ? json{{"type", "thinking_delta"}, {"thinking", e.delta}}
                                                     : json{{"type", "text_delta"}, {"text", e.delta}}}});
    }
    void emit(const std::vector<OutputParser::Event>& ev) {
        for (const auto& e : ev) {
            if (e.kind == OutputParser::Event::tool_call)
                tool_call(e);
            else
                text_delta(e);
        }
    }
};

void finish_stream(httplib::DataSink& sink, const std::shared_ptr<CodingActivity::Guard>& coding,
                   const std::shared_ptr<ModelScheduler::AppGuard>& app) {
    if (coding) coding->release();
    if (app) app->release();
    sink.done();
}

void stream_message(Job& job, const Request& q, const ReplyMeta& meta, const ChatFormat& fmt, httplib::DataSink& sink,
                    const std::function<bool()>& alive) {
    EventStream es(sink);
    // message_start right away, so the client sees bytes during the prefill; the split into computed and reused
    // tokens follows in message_delta
    es.put("message_start", {{"type", "message_start"},
                             {"message",
                              {{"id", meta.id},
                               {"type", "message"},
                               {"role", "assistant"},
                               {"model", meta.model},
                               {"content", json::array()},
                               {"stop_reason", nullptr},
                               {"stop_sequence", nullptr},
                               {"usage",
                                {{"input_tokens", job.prompt.size()},
                                 {"cache_read_input_tokens", 0},
                                 {"cache_creation_input_tokens", 0},
                                 {"output_tokens", 0}}}}}});
    if (!wait_started(job, [&] { return es.put("ping", {{"type", "ping"}}); }, alive)) {
        finish_stream(sink, meta.coding, meta.app);
        return;
    }
    std::string early;  // error before the first token; job.error is only final once done, and read under mu
    {
        std::lock_guard lk(job.mu);
        if (job.done) early = job.error;
    }
    if (!early.empty()) {
        es.put("error", anthropic_error("api_error", early));
        finish_stream(sink, meta.coding, meta.app);
        return;
    }
    const auto parser = fmt.make_parser(q.thinking, q.tools);
    OutputParser& p = *parser;
    prime(p, q, &fmt);
    drain(
        job,
        [&](const std::string& s) {
            es.emit(p.feed(s));
            return es.ok;
        },
        [&] { return sink.is_writable(); }, [&] { return sink.write(kParkedSse.data(), kParkedSse.size()); });
    if (job.cancel.load()) {
        finish_stream(sink, meta.coding, meta.app);
        return;
    }
    es.emit(p.finish());
    es.close();
    if (es.tools && meta.coding) meta.coding->mark_tool_use();
    if (!job.error.empty()) es.put("error", anthropic_error("api_error", job.error));
    json delta = {{"stop_reason", stop_reason(job, es.tools)}, {"stop_sequence", stop_sequence(job)}};
    if (ended_by_loop(job))
        delta["tona_stop"] = "loop";  // inside delta, next to stop_reason: parsers ignore extras there
    es.put("message_delta", {{"type", "message_delta"},
                             {"delta", delta},
                             {"usage",
                              {{"input_tokens", job.info.computed},
                               {"cache_read_input_tokens", job.info.reused},
                               {"output_tokens", job.out_tokens}}}});
    es.put("message_stop", {{"type", "message_stop"}});
    finish_stream(sink, meta.coding, meta.app);
}

void write_anthropic_sse_error(httplib::DataSink& sink, const std::string& msg) {
    const std::string s = sse("error", anthropic_error("api_error", msg));
    sink.write(s.data(), s.size());
    sink.done();
}

void run_queued_anthropic_stream(ServerContext& ctx, const std::shared_ptr<ModelSlot>& slot, const ParsedHttp& in,
                                 httplib::DataSink& sink) {
    if (!slot) return write_anthropic_sse_error(sink, "model unavailable");
    const std::string smodel = slot_model_id(ctx, *slot);
    const std::string ping = sse("ping", {{"type", "ping"}});
    const auto wait_res = ctx.scheduler.wait_coding_turn(
        smodel, [&] { return sink.is_writable() && sink.write(ping.data(), ping.size()); });
    if (wait_res != ModelScheduler::WaitResult::Acquired) {
        sink.done();
        return;
    }
    auto lease_res = slot->lifecycle ? ctx.pool.acquire_lease(slot, !ctx.scheduler.co_resident())
                                     : ModelLifecycle::LeaseResult{ModelLifecycle::Lease{}, ModelState::Loaded, {}};
    if (slot->lifecycle && !lease_res)
        return write_anthropic_sse_error(sink, lease_res.error.empty() ? "model unavailable" : lease_res.error);
    if (!slot->engine || !slot->tok || !slot->chat) return write_anthropic_sse_error(sink, "model engine not ready");
    Request q;
    auto job = std::make_shared<Job>();
    httplib::Response dummy;
    if (!parse_request(ctx, *slot, in, dummy, q, *job)) return write_anthropic_sse_error(sink, "invalid request");
    if ((int64_t)job->prompt.size() + 8 > slot->engine->max_ctx())
        return write_anthropic_sse_error(sink, "prompt exceeds maximum context length");
    configure_job(*job, q, slot->chat);
    slot->engine->submit(job);
    const auto coding =
        std::make_shared<CodingActivity::Guard>(ctx.coding.enter(smodel, in.req.get_header_value("X-Tona-Project")));
    const ReplyMeta meta{rand_id("msg_"), smodel, coding, nullptr};
    stream_message(*job, q, meta, *slot->chat, sink, client_alive(in.req));
}

bool wait_sync_coding_turn(ServerContext& ctx, const httplib::Request& req, httplib::Response& res,
                           const std::string& smodel) {
    if (ctx.scheduler.wait_coding_turn(smodel, [&] { return !req.is_connection_closed(); }) !=
        ModelScheduler::WaitResult::Acquired) {
        send_error(res, 503, anthropic_error("overloaded_error", "coding request cancelled"));
        return false;
    }
    return true;
}

// Handles coding-agent ownership and waiting queue before lease acquisition; returns false when response is handled.
bool prepare_anthropic_coding_turn(ServerContext& ctx, const std::shared_ptr<ModelSlot>& slot, const ParsedHttp& in,
                                   httplib::Response& res, const std::string& smodel,
                                   const std::shared_ptr<ContextHook::ForegroundGuard>& fg) {
    if (!is_coding_agent_request(in.req)) return true;
    if (ctx.scheduler.should_hold_coding()) {
        if (peek_request_stream(in.body)) {
            res.set_header("Cache-Control", "no-cache");
            auto body_ptr = std::make_shared<json>(in.body);
            res.set_chunked_content_provider(
                "text/event-stream", [&ctx, slot, req = in.req, body_ptr, fg](size_t, httplib::DataSink& sink) {
                    run_queued_anthropic_stream(ctx, slot, ParsedHttp{req, *body_ptr}, sink);
                    return true;
                });
            return false;
        }
        if (!wait_sync_coding_turn(ctx, in.req, res, smodel)) return false;
    }
    ctx.scheduler.record_coding_model(smodel);
    if (!ctx.scheduler.co_resident()) ctx.scheduler.set_owner(GpuOwner::Coding, smodel);
    return true;
}

void handle_count_tokens(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    if (!check_app_scheduler_guard(ctx, req, res, false)) return;
    const json body = json::parse(req.body, nullptr, false);
    if (body.is_discarded()) {
        send_error(res, 400, anthropic_error("invalid_request_error", "invalid JSON request"));
        return;
    }
    const auto slot = resolve_request_slot(ctx, body, res, false);
    if (!slot) return;
    const std::string smodel = slot_model_id(ctx, *slot);
    if (is_coding_agent_request(req)) {
        if (ctx.scheduler.should_hold_coding() && !wait_sync_coding_turn(ctx, req, res, smodel)) return;
        ctx.scheduler.record_coding_model(smodel);
        if (!ctx.scheduler.co_resident()) ctx.scheduler.set_owner(GpuOwner::Coding, smodel);
    }
    ModelScheduler::AppGuard app;
    if (is_app_request(req)) app = ctx.scheduler.enter_app(smodel);
    const auto lease = acquire_request_lease(ctx, slot, res, false);
    if (!lease) return;
    try {
        Request q = from_anthropic(body, ctx.opt.think_default);
        if (ctx.context) ctx.context->preview(*slot, q, session_scope_from_request(req, body, false));
        if (!slot->tok || !slot->chat)
            return send_error(res, 503, anthropic_error("overloaded_error", "model engine not ready"));
        res.set_content(
            json({{"input_tokens", prompt_of(*slot, q).size()}}).dump(-1, ' ', false, json::error_handler_t::replace),
            "application/json");
    } catch (const std::exception& e) {
        send_error(res, 400, anthropic_error("invalid_request_error", e.what()));
    }
}

void handle_messages(ServerContext& ctx, const httplib::Request& req, httplib::Response& res) {
    dump_request(req);
    if (!check_app_scheduler_guard(ctx, req, res, false)) return;
    auto fg = ctx.context ? std::make_shared<ContextHook::ForegroundGuard>(ctx.context->enter_foreground())
                          : std::shared_ptr<ContextHook::ForegroundGuard>{};
    const json body = json::parse(req.body, nullptr, false);
    const ParsedHttp in{req, body};
    note_ignored_fields(req, res, body, false);
    const auto slot = resolve_request_slot(ctx, body, res, false);
    if (!slot) return;
    const std::string smodel = slot_model_id(ctx, *slot);
    if (!prepare_anthropic_coding_turn(ctx, slot, in, res, smodel, fg)) return;
    std::shared_ptr<ModelScheduler::AppGuard> app;
    if (is_app_request(req)) app = std::make_shared<ModelScheduler::AppGuard>(ctx.scheduler.enter_app(smodel));
    const auto lease = acquire_request_lease(ctx, slot, res, false);
    if (!lease) return;
    if (!slot->engine || !slot->tok || !slot->chat)
        return send_error(res, 503, anthropic_error("overloaded_error", "model engine not ready"));
    Request q;
    auto job = std::make_shared<Job>();
    if (!parse_request(ctx, *slot, in, res, q, *job)) return;
    // The Anthropic API's wording: Claude Code recognizes the overflow by it (auto-compact)
    if ((int64_t)job->prompt.size() + 8 > slot->engine->max_ctx()) {
        log_refused(*job, job->prompt.size() + 8, slot->engine->max_ctx());
        return send_error(
            res, 400,
            anthropic_error("invalid_request_error", std::format("prompt is too long: {} tokens > {} maximum",
                                                                 job->prompt.size() + 8, slot->engine->max_ctx())));
    }
    configure_job(*job, q, slot->chat);
    slot->engine->submit(job);
    std::shared_ptr<CodingActivity::Guard> coding;
    if (is_coding_agent_request(req))
        coding =
            std::make_shared<CodingActivity::Guard>(ctx.coding.enter(smodel, req.get_header_value("X-Tona-Project")));
    const ReplyMeta meta{rand_id("msg_"), smodel, std::move(coding), std::move(app)};
    if (!q.stream) return respond_plain(*job, q, meta, *slot->chat, req, res);
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [slot, job, lease, fg, q = q, meta = meta, fmt = slot->chat, alive = client_alive(req)](
            size_t, httplib::DataSink& sink) {
            stream_message(*job, q, meta, *fmt, sink, alive);
            return true;
        },
        [job](bool) { job->cancel.store(true, std::memory_order_relaxed); });
}

}  // namespace

void register_anthropic_routes(ServerContext& ctx) {
    register_json_post(
        ctx, "/v1/messages/count_tokens", false,
        [&ctx](const httplib::Request& req, httplib::Response& res) { handle_count_tokens(ctx, req, res); });
    register_json_post(ctx, "/v1/messages", false,
                       [&ctx](const httplib::Request& req, httplib::Response& res) { handle_messages(ctx, req, res); });
}

}  // namespace tona::server
