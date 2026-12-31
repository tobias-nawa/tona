// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HTTP-level test of the "tona_stop": "loop" field on a scripted model that repeats one token for ever: the loop guard
// ends the reply (finish reason length, stop reason max_tokens, as before) and every answer form (OpenAI and Anthropic,
// streaming or not) carries the extra field; a reply that reaches its token limit or ends on its own carries none.
#include <string>
#include <thread>
#include <vector>

#include "models/inkling/chat/chat_inkling.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/server_context.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::server;

namespace {

constexpr int32_t USER = 3, HEADER = 4, TEXT = 5, THINK = 6, END = 7, SYSTEM = 8, STOP = 9, CALL = 10;
constexpr int32_t ANSWER_A = 14;

bool g_endless = true;  // false: the model answers one token and stops on its own

int32_t script(const std::vector<int32_t>& h, uint64_t) {
    switch (h.back()) {
        case HEADER:
            return TEXT;
        case TEXT:
            return ANSWER_A;
        case ANSWER_A:
            return g_endless ? ANSWER_A : END;
        case END: {  // the end of the user turn opens the reply; the end of the reply stops
            size_t from = 0;
            for (size_t i = 0; i < h.size(); i++)
                if (h[i] == USER) from = i;
            for (size_t i = from; i < h.size(); i++)
                if (h[i] == HEADER) return STOP;
            return HEADER;
        }
        default:
            return -1;
    }
}

struct LoadedServer {
    tona::test::TempDir dir{"loop_stop_http"};
    ServerContext ctx;
    InklingFormat chat;
    int port = 0;
    std::thread th;

    LoadedServer() {
        const std::string path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf", {},
                                                                 {{USER, "<|message_user|>"},
                                                                  {HEADER, "<|message_model|>"},
                                                                  {TEXT, "<|content_text|>"},
                                                                  {THINK, "<|content_thinking|>"},
                                                                  {END, "<|end_message|>"},
                                                                  {SYSTEM, "<|message_system|>"},
                                                                  {STOP, "<|content_model_end_sampling|>"},
                                                                  {CALL, "<|content_invoke_tool_json|>"}});
        ModelSlot& slot = *ctx.active();
        slot.model = tona::load_model(path);
        slot.chat = &chat;
        slot.tok = std::make_unique<tona::Tokenizer>(slot.model->gguf());
        auto be = std::make_unique<tona::test::preempt::PreemptBackend>(2, tona::test::lc::VOCAB, 8192, false);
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

// What one request returned: the finish or stop reason and whether the extra field was there (and its value)
struct Reply {
    std::string reason, extra;
    json keys;
};

Reply from_body(const json& j, bool anthropic) {
    Reply r;
    r.reason = anthropic ? j["stop_reason"].get<std::string>() : j["choices"][0]["finish_reason"].get<std::string>();
    if (j.contains("tona_stop")) r.extra = j["tona_stop"];
    for (const auto& [k, v] : j.items()) r.keys.push_back(k);
    return r;
}

// The last data event of a stream that has the reason, which is where the field sits
Reply from_stream(const std::string& body, bool anthropic) {
    Reply r;
    size_t at = 0;
    while ((at = body.find("data: {", at)) != std::string::npos) {
        const size_t end = body.find('\n', at);
        const json j = json::parse(body.substr(at + 6, end - at - 6));
        at = end;
        if (anthropic) {
            if (j.value("type", "") != "message_delta") continue;
            const json& holder = j["delta"];
            if (holder.contains("tona_stop")) r.extra = holder["tona_stop"];
            r.reason = holder["stop_reason"].get<std::string>();
        } else if (j.contains("choices") && !j["choices"].empty() && j["choices"][0].contains("finish_reason") &&
                   j["choices"][0]["finish_reason"].is_string()) {
            r.reason = j["choices"][0]["finish_reason"];
            if (j.contains("tona_stop")) r.extra = j["tona_stop"];
        }
    }
    return r;
}

Reply ask(int port, bool anthropic, bool stream, int max_tokens) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(120, 0);
    const std::string body = R"({"model":"default","max_tokens":)" + std::to_string(max_tokens) +
                             (stream ? R"(,"stream":true)" : "") + R"(,"messages":[{"role":"user","content":"hi"}]})";
    const auto res = cli.Post(anthropic ? "/v1/messages" : "/v1/chat/completions", body, "application/json");
    EXPECT(res && res->status == 200);
    if (!res || res->status != 200) return {};
    return stream ? from_stream(res->body, anthropic) : from_body(json::parse(res->body), anthropic);
}

void check(LoadedServer& srv, bool anthropic, bool stream) {
    const char* limit = anthropic ? "max_tokens" : "length";
    // The loop guard ends it far below the token limit: the old reason, plus the extra field
    g_endless = true;
    const Reply loop = ask(srv.port, anthropic, stream, 20000);
    EXPECT(loop.reason == limit && loop.extra == "loop");
    // The limit of the request ends it first: the same reason, and no field
    const Reply cut = ask(srv.port, anthropic, stream, 50);
    EXPECT(cut.reason == limit && cut.extra.empty());
    // It ends on its own: the ordinary reason, and no field
    g_endless = false;
    const Reply done = ask(srv.port, anthropic, stream, 50);
    EXPECT(done.reason == (anthropic ? "end_turn" : "stop") && done.extra.empty());
    if (!stream) {
        // Nothing else in a non-streaming answer changes: the loop answer has the keys of the others plus the field
        json plain = cut.keys;
        plain.push_back("tona_stop");
        EXPECT(loop.keys == plain);
    }
}

}  // namespace

int main() {
    return tona::test::run("test_loop_stop_http", [] {
        LoadedServer srv;
        for (bool anthropic : {false, true})
            for (bool stream : {false, true}) check(srv, anthropic, stream);
    });
}
