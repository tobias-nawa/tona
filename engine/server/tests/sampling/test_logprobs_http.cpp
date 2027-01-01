// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HTTP-level test of `logprobs` on a scripted model: one entry per generated token with the alternatives asked for,
// no key without the request, and a clear 400 for the combinations that are not served.
#include <cmath>
#include <string>
#include <thread>
#include <vector>

#include "models/inkling/chat/chat_inkling.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/sample/token_logprob.h"
#include "server/server_context.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::server;

namespace {

constexpr int32_t USER = 3, HEADER = 4, TEXT = 5, THINK = 6, END = 7, SYSTEM = 8, STOP = 9, CALL = 10;
constexpr int32_t ANSWER_A = 14;

int32_t script(const std::vector<int32_t>& h, uint64_t) {
    switch (h.back()) {
        case HEADER:
            return TEXT;
        case TEXT:
            return ANSWER_A;
        case ANSWER_A:
            return END;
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
    tona::test::TempDir dir{"logprobs_http"};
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
        th = std::thread([this] { ctx.svr.listen_after_bind(); });
        ctx.svr.wait_until_ready();
    }

    ~LoadedServer() {
        ctx.svr.stop();
        if (th.joinable()) th.join();
        ctx.active()->reset_runtime();
    }
};

httplib::Result post(int port, const std::string& extra) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(120, 0);
    const std::string body = R"({"model":"default","max_tokens":50,"temperature":0)" + extra +
                             R"(,"messages":[{"role":"user","content":"hi"}]})";
    return cli.Post("/v1/chat/completions", body, "application/json");
}

void served(LoadedServer& srv) {
    const auto none = post(srv.port, "");
    EXPECT(none && none->status == 200);
    EXPECT(!json::parse(none->body)["choices"][0].contains("logprobs"));
    const auto off = post(srv.port, R"(,"logprobs":false,"top_logprobs":0)");
    EXPECT(off && off->status == 200 && !json::parse(off->body)["choices"][0].contains("logprobs"));

    const auto res = post(srv.port, R"(,"logprobs":true,"top_logprobs":3)");
    EXPECT(res && res->status == 200);
    if (!res || res->status != 200) return;
    const json j = json::parse(res->body);
    const json& content = j["choices"][0]["logprobs"]["content"];
    EXPECT(content.size() == j["usage"]["completion_tokens"].get<size_t>() && !content.empty());
    for (const json& t : content) {
        EXPECT(t["logprob"].get<double>() <= 1e-9 && std::isfinite(t["logprob"].get<double>()));
        EXPECT(t["top_logprobs"].size() == 3 && t["bytes"].is_array());
        // Greedy: the drawn token is the best alternative, with the same value
        EXPECT(std::fabs(t["top_logprobs"][0]["logprob"].get<double>() - t["logprob"].get<double>()) < 1e-9);
    }
    const auto plain = post(srv.port, R"(,"logprobs":true)");
    EXPECT(plain && plain->status == 200);
    EXPECT(json::parse(plain->body)["choices"][0]["logprobs"]["content"][0]["top_logprobs"].empty());
}

void refused(LoadedServer& srv) {
    for (const char* extra : {R"(,"top_logprobs":2)", R"(,"logprobs":true,"top_logprobs":21)", R"(,"logprobs":2)"}) {
        const auto r = post(srv.port, extra);
        EXPECT(r && r->status == 400);
    }
}

// A stream carries every token once, in order, in the chunks (with the last chunk taking what is left)
void streamed(LoadedServer& srv) {
    const auto whole = post(srv.port, R"(,"logprobs":true,"top_logprobs":2)");
    const auto res = post(srv.port, R"(,"logprobs":true,"top_logprobs":2,"stream":true)");
    EXPECT(whole && res && res->status == 200);
    if (!whole || !res || res->status != 200) return;
    std::vector<std::string> got;
    size_t at = 0;
    while ((at = res->body.find("data: {", at)) != std::string::npos) {
        const size_t end = res->body.find('\n', at);
        const json j = json::parse(res->body.substr(at + 6, end - at - 6));
        at = end;
        if (!j.contains("choices") || j["choices"].empty() || !j["choices"][0].contains("logprobs")) continue;
        for (const json& t : j["choices"][0]["logprobs"]["content"]) got.push_back(t["token"].get<std::string>());
    }
    std::vector<std::string> want;
    const json full = json::parse(whole->body);
    for (const json& t : full["choices"][0]["logprobs"]["content"]) want.push_back(t["token"]);
    EXPECT(!want.empty() && got == want);
}

// The values themselves: a row of known logits
void numbers() {
    const float row[5] = {1.0f, 3.0f, 2.0f, 3.0f, -1.0f};
    const TokenLogprob t = token_logprob(row, 5, 2, 2);
    double sum = 0;
    for (float v : row) sum += std::exp(static_cast<double>(v));
    EXPECT(std::fabs(t.logprob - (2.0 - std::log(sum))) < 1e-12);
    EXPECT(t.top.size() == 2 && t.top[0].first == 1 && t.top[1].first == 3);  // equal values: the lower id first
    EXPECT(std::fabs(t.top[0].second - (3.0 - std::log(sum))) < 1e-12);
    EXPECT(token_logprob(row, 5, 0, 0).top.empty());
    const float bad[3] = {NAN, 0.0f, 0.0f};
    EXPECT(std::isfinite(token_logprob(bad, 3, 1, 1).logprob));
}

}  // namespace

int main() {
    return tona::test::run("test_logprobs_http", [] {
        numbers();
        LoadedServer srv;
        served(srv);
        streamed(srv);
        refused(srv);
    });
}
