// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HTTP-level test of TONA_THINK_RESERVE with the Inkling chat format on a scripted model: thinking that never ends is
// closed at the answer room and the model answers (streaming and not), by default and with TONA_THINK_RESERVE=1, and
// with TONA_THINK_RESERVE=0 the reply still ends at the limit.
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

// Ids of the special tokens in the tiny vocabulary (see write_tiny_bolt, id 11 is the end of sequence)
constexpr int32_t USER = 3, HEADER = 4, TEXT = 5, THINK = 6, END = 7, SYSTEM = 8, STOP = 9, CALL = 10;
constexpr int32_t THINKING_A = 12, THINKING_B = 13, ANSWER_A = 14, ANSWER_B = 15;

// The scripted model: opens a thinking block and never ends it; after the block was closed from outside (or when the
// prompt ends with a text start) it answers ANSWER_A ANSWER_B and stops.
// What the reply of the current turn has shown so far (everything after the last user header)
struct Seen {
    int headers = 0;
    bool thought = false, answered = false;
};

Seen scan(const std::vector<int32_t>& h) {
    size_t from = 0;
    for (size_t i = 0; i < h.size(); i++)
        if (h[i] == USER) from = i;
    Seen s;
    for (size_t i = from; i < h.size(); i++)
        s.headers += h[i] == HEADER, s.thought |= h[i] == THINK, s.answered |= h[i] == ANSWER_A;
    return s;
}

int32_t after_end(const Seen& s) { return s.headers == 0 || (s.thought && !s.answered) ? HEADER : STOP; }

int32_t script(const std::vector<int32_t>& h, uint64_t) {
    const Seen s = scan(h);
    switch (h.back()) {
        case END:
            return after_end(s);
        case HEADER:
            return s.headers == 1 ? THINK : TEXT;
        case THINK:
        case THINKING_B:
            return THINKING_A;
        case THINKING_A:
            return THINKING_B;
        case TEXT:
            return ANSWER_A;
        case ANSWER_A:
            return ANSWER_B;
        case ANSWER_B:
            return END;
        default:
            return -1;
    }
}

struct LoadedServer {
    tona::test::TempDir dir{"think_http"};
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
    std::string content, reasoning, finish;
};

Reply ask(int port, bool stream, int max_tokens) {
    httplib::Client cli("127.0.0.1", port);
    const std::string body = R"({"model":"default","max_tokens":)" + std::to_string(max_tokens) +
                             (stream ? R"(,"stream":true)" : "") + R"(,"messages":[{"role":"user","content":"hi"}]})";
    const auto res = cli.Post("/v1/chat/completions", body, "application/json");
    Reply r;
    EXPECT(res && res->status == 200);
    if (!res || res->status != 200) return r;
    auto take = [&r](const json& ch, const char* field) {
        const json& d = ch.contains(field) ? ch[field] : json::object();
        if (d.contains("content") && d["content"].is_string()) r.content += d["content"].get<std::string>();
        if (d.contains("reasoning_content") && d["reasoning_content"].is_string())
            r.reasoning += d["reasoning_content"].get<std::string>();
        if (ch.contains("finish_reason") && ch["finish_reason"].is_string()) r.finish = ch["finish_reason"];
    };
    if (!stream) {
        take(json::parse(res->body)["choices"][0], "message");
        return r;
    }
    EXPECT(res->body.contains("[DONE]"));
    size_t at = 0;
    while ((at = res->body.find("data: {", at)) != std::string::npos) {
        const size_t end = res->body.find('\n', at);
        take(json::parse(res->body.substr(at + 6, end - at - 6))["choices"][0], "delta");
        at = end;
    }
    return r;
}

void check(bool stream) {
    const int cap = 40;
    // Switched off: the model thinks until the limit and never answers
    tona::test::set_env("TONA_THINK_RESERVE", "0");
    {
        LoadedServer srv;
        const Reply r = ask(srv.port, stream, cap);
        EXPECT(r.finish == "length" && r.content.empty() && !r.reasoning.empty());
    }
    // Default and =1: thinking is closed at max_tokens - max_tokens / 4 plus at most one pass, and the model answers
    for (const char* value : {static_cast<const char*>(nullptr), "1"}) {
        if (value)
            tona::test::set_env("TONA_THINK_RESERVE", value);
        else
            tona::test::unset_env("TONA_THINK_RESERVE");
        LoadedServer srv;
        const Reply r = ask(srv.port, stream, cap);
        EXPECT(r.finish == "stop" && r.content == "t14t15" && !r.reasoning.empty());
        EXPECT(r.reasoning.size() < (size_t)(cap + 8) * 3);
    }
    tona::test::unset_env("TONA_THINK_RESERVE");
}

}  // namespace

int main() {
    return tona::test::run("test_think_http", [] {
        check(false);
        check(true);
    });
}
