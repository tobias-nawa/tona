// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HTTP-level test of the request fields on a scripted model behind the real routes of both APIs: the header
// X-Tona-Ignored-Fields (plain, streaming, and a request that waits for the app and then streams), and a JSON schema
// through response_format (OpenAI) and output_config.format (Anthropic) with thinking on, streaming or not.
#include <chrono>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/scheduler/model_scheduler.h"
#include "server/server_context.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::server;

namespace {

// Special tokens of the tiny vocabulary (id 11 is the end of sequence): thinking text, the end of thinking, and an
// object that satisfies the schema in one token
constexpr int32_t THOUGHT = 12, THINK_END = 13, ANSWER = 14, END = 11;

// The scripted model thinks, closes the block and then writes a token that is no JSON (t15); only the schema mask can
// turn that into the object, so a valid answer shows that the schema was enforced after the thinking
constexpr int32_t JUNK = 15;

int32_t script(const std::vector<int32_t>& h, uint64_t) {
    switch (h.back()) {
        case THOUGHT:
            return THINK_END;
        case THINK_END:
            return JUNK;
        case JUNK:
        case ANSWER:
            return END;
        default:
            return THOUGHT;
    }
}

struct LoadedServer {
    tona::test::TempDir dir{"request_http"};
    ServerContext ctx;
    int port = 0;
    std::thread th;

    LoadedServer() {
        const std::string path = tona::test::lc::write_tiny_bolt(
            dir, "tiny.gguf", {}, {{THOUGHT, "plan"}, {THINK_END, "</think>"}, {ANSWER, R"({"a":"x"})"}});
        ModelSlot& slot = *ctx.active();
        slot.model = tona::load_model(path);
        slot.chat = &chat_format(tona::ChatFamily::Qwen35);
        slot.tok = std::make_unique<tona::Tokenizer>(slot.model->gguf());
        auto be = std::make_unique<tona::test::preempt::PreemptBackend>(2, tona::test::lc::VOCAB, 256, false);
        be->token_rule = script;
        slot.backend = std::move(be);
        slot.gen = std::make_unique<Generator>(*slot.model, *slot.backend, nullptr, *slot.tok, *slot.chat);
        slot.engine = std::make_unique<Engine>(*slot.gen, *slot.tok);
        ctx.ready = true;
        port = ctx.svr.bind_to_any_port("127.0.0.1");
        ctx.opt.port = port;
        register_gate(ctx);
        register_openai_routes(ctx);
        register_anthropic_routes(ctx);
        th = std::thread([this] { ctx.svr.listen_after_bind(); });
        ctx.svr.wait_until_ready();
    }

    ~LoadedServer() {
        ctx.svr.stop();
        if (th.joinable()) th.join();
        ctx.active()->reset_runtime();
    }
};

struct Reply {
    std::string text, ignored;
    int status = 0;
};

constexpr const char* kSchema =
    R"({"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false})";

std::string request_body(bool anthropic, bool stream, bool schema) {
    std::string body = R"({"model":"default","max_tokens":64,"messages":[{"role":"user","content":"hi"}],)";
    body += anthropic ? R"("thinking":{"type":"enabled","budget_tokens":32},"context_management":{"edits":[]})"
                      : R"("chat_template_kwargs":{"enable_thinking":true},"store":false)";
    if (stream) body += R"(,"stream":true)";
    if (schema)
        body += anthropic
                    ? std::string(R"(,"output_config":{"format":{"type":"json_schema","schema":)") + kSchema + "}}"
                    : std::string(R"(,"response_format":{"type":"json_schema","json_schema":{"name":"o","schema":)") +
                          kSchema + "}}";
    return body + "}";
}

void take(std::string& out, const json& j) {
    if (j.is_string()) out += j.get<std::string>();
}

// The answer text of a finished response body (not streaming)
std::string text_of(const json& j, bool anthropic) {
    std::string out;
    if (!anthropic) {
        take(out, j["choices"][0]["message"].value("content", json()));
        return out;
    }
    for (const json& b : j["content"])
        if (b["type"] == "text") take(out, b["text"]);
    return out;
}

// The answer text of the SSE events of either API
std::string text_of_events(const std::string& body, bool anthropic) {
    std::string out;
    size_t at = 0;
    while ((at = body.find("data: {", at)) != std::string::npos) {
        const size_t end = body.find('\n', at);
        const json ev = json::parse(body.substr(at + 6, end - at - 6), nullptr, false);
        at = end;
        if (ev.is_discarded()) continue;
        if (anthropic && ev.value("type", "") == "content_block_delta" && ev["delta"].value("type", "") == "text_delta")
            take(out, ev["delta"]["text"]);
        else if (!anthropic && ev.contains("choices") && !ev["choices"].empty())
            take(out, ev["choices"][0]["delta"].value("content", json()));
    }
    return out;
}

Reply post(int port, bool anthropic, bool stream, bool schema, const httplib::Headers& headers = {}) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(30, 0);
    const auto res = cli.Post(anthropic ? "/v1/messages" : "/v1/chat/completions", headers,
                              request_body(anthropic, stream, schema), "application/json");
    Reply r;
    EXPECT(res != nullptr);
    if (!res) return r;
    r.status = res->status, r.ignored = res->get_header_value("X-Tona-Ignored-Fields");
    if (res->status == 200)
        r.text = stream ? text_of_events(res->body, anthropic) : text_of(json::parse(res->body), anthropic);
    return r;
}

void test_header_and_schema() {
    LoadedServer srv;
    for (const bool anthropic : {false, true})
        for (const bool stream : {false, true}) {
            const Reply plain = post(srv.port, anthropic, stream, false);
            EXPECT(plain.status == 200 && plain.text == "t15");  // without a schema the model's own token stays
            EXPECT(plain.ignored == (anthropic ? "context_management" : "store"));
            // A JSON schema with thinking on: valid JSON that follows the schema, the thinking stays out of it
            const Reply js = post(srv.port, anthropic, stream, true);
            EXPECT(js.status == 200 && js.ignored == plain.ignored);
            const json parsed = json::parse(js.text, nullptr, false);
            EXPECT(parsed.is_object() && parsed.size() == 1 && parsed.value("a", "") == "x");
        }
}

// A coding agent request waits while the app owns the model and then streams: the header is already on the response
void test_header_when_queued() {
    LoadedServer srv;
    const std::string model = slot_model_id(srv.ctx, *srv.ctx.active());
    for (const bool anthropic : {false, true}) {
        std::optional<ModelScheduler::AppGuard> app = srv.ctx.scheduler.enter_app(model);
        Reply r;
        std::thread client([&] { r = post(srv.port, anthropic, true, false, {{"X-Tona-Project", "demo"}}); });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (srv.ctx.scheduler.snapshot(false).coding_waiting != 1 && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        EXPECT(srv.ctx.scheduler.snapshot(false).coding_waiting == 1);  // it really is queued behind the app
        app.reset();
        srv.ctx.scheduler.yield_to_coding();
        client.join();
        EXPECT(r.status == 200 && r.ignored == (anthropic ? "context_management" : "store"));
        EXPECT(r.text == "t15");
    }
}

}  // namespace

int main() {
    return tona::test::run("test_request_http", [] {
        test_header_and_schema();
        test_header_when_queued();
    });
}
