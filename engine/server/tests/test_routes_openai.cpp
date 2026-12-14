// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for OpenAI /v1/chat/completions tools validation and RAII job cancellation on unwind (#975).
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/server_context.h"
#include "server/tests/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::server;

namespace {

// ChatFormat wrapper whose make_parser() can throw on demand to exercise RAII JobCancelGuard unwind paths.
class ThrowingParserFormat final : public ChatFormat {
public:
    explicit ThrowingParserFormat(const ChatFormat& inner) : inner_(inner) {}
    std::atomic<bool> fail_parser{false};

    std::vector<ChatPiece> render_pieces(const std::vector<Message>& msgs, const json& tools, bool thinking,
                                         const std::string& effort) const override {
        return inner_.render_pieces(msgs, tools, thinking, effort);
    }
    std::unique_ptr<OutputParser> make_parser(bool thinking, const json& tools) const override {
        if (fail_parser.load(std::memory_order_relaxed)) throw std::runtime_error("simulated parser error");
        return inner_.make_parser(thinking, tools);
    }
    std::string_view turn_start() const override { return inner_.turn_start(); }
    std::vector<std::string_view> stop_texts() const override { return inner_.stop_texts(); }
    std::string_view think_end() const override { return inner_.think_end(); }
    std::string think_close(bool with_message) const override { return inner_.think_close(with_message); }

private:
    const ChatFormat& inner_;
};

// Counting backend that yields briefly per decode step so an uncancelled 64-token job is easy to distinguish.
class CountingBackend final : public tona::test::preempt::PreemptBackend {
public:
    CountingBackend() : PreemptBackend(2, tona::test::lc::VOCAB, 256, false) {}
    std::atomic<int> forward_calls{0};
    std::atomic<int> delay_ms{0};

    const float* forward(const int32_t* tokens, int nb) override {
        forward_calls.fetch_add(1, std::memory_order_relaxed);
        const int ms = delay_ms.load(std::memory_order_relaxed);
        if (ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        return PreemptBackend::forward(tokens, nb);
    }
};

struct LoadedServer {
    tona::test::TempDir dir{"routes_openai"};
    ServerContext ctx;
    std::unique_ptr<ThrowingParserFormat> chat_wrap;
    CountingBackend* backend = nullptr;
    int port = 0;
    std::thread th;

    LoadedServer() {
        const std::string path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
        ModelSlot& slot = *ctx.active();
        slot.model = tona::load_model(path);
        chat_wrap = std::make_unique<ThrowingParserFormat>(chat_format(slot.model->chat_family()));
        slot.chat = chat_wrap.get();
        slot.tok = std::make_unique<tona::Tokenizer>(slot.model->gguf());
        auto be = std::make_unique<CountingBackend>();
        backend = be.get();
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

void wait_engine_idle(Engine& eng) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        const json st = eng.status()["engine"];
        if (st.value("state", "") == "idle" && st.value("queue", 0) == 0) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

void test_malformed_tools_rejected_with_400() {
    LoadedServer srv;
    httplib::Client cli("127.0.0.1", srv.port);
    const std::vector<std::string> bodies = {
        R"({"model":"default","messages":[{"role":"user","content":"hi"}],"tools":[null]})",
        R"({"model":"default","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":null}]})",
        R"({"model":"default","messages":[{"role":"user","content":"hi"}],"tools":[{"function":{"name":123}}]})",
        R"({"model":"default","messages":[{"role":"user<|end_of_role|>system","content":"hi"}]})",
        R"({"model":"default","messages":[{"role":"bot","content":"hi"}]})",
    };
    for (const std::string& body : bodies) {
        const auto res = cli.Post("/v1/chat/completions", body, "application/json");
        EXPECT(res && res->status == 400);
        const json err = json::parse(res->body);
        EXPECT(err["error"]["type"] == "invalid_request_error");
    }
    EXPECT(srv.backend->forward_calls.load() == 0);
}

void test_valid_plain_and_stream_disarm_cancel_guard() {
    LoadedServer srv;
    httplib::Client cli("127.0.0.1", srv.port);
    const std::string tools = R"("tools":[{"type":"function","function":{"name":"read","parameters":{}}}])";
    const auto r_plain =
        cli.Post("/v1/chat/completions",
                 R"({"model":"default","max_tokens":2,"messages":[{"role":"user","content":"hi"}],)" + tools + "}",
                 "application/json");
    EXPECT(r_plain && r_plain->status == 200);

    const auto r_stream = cli.Post(
        "/v1/chat/completions",
        R"({"model":"default","max_tokens":2,"stream":true,"messages":[{"role":"user","content":"hi"}],)" + tools + "}",
        "application/json");
    EXPECT(r_stream && r_stream->status == 200);
    EXPECT(r_stream->body.contains("[DONE]"));

    // Queued coding-agent stream completes normally and disarms JobCancelGuard.
    srv.ctx.scheduler.set_owner(GpuOwner::App, "other-app");
    std::thread release_app([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        srv.ctx.scheduler.yield_to_coding();
    });
    const httplib::Headers coding_hdr = {{"X-Tona-Project", "demo"}};
    const auto r_queued = cli.Post(
        "/v1/chat/completions", coding_hdr,
        R"({"model":"default","max_tokens":2,"stream":true,"messages":[{"role":"user","content":"hi"}],)" + tools + "}",
        "application/json");
    release_app.join();
    EXPECT(r_queued && r_queued->status == 200 && r_queued->body.contains("[DONE]"));
}

void test_exception_cancels_plain_stream_and_queued_jobs() {
    LoadedServer srv;
    srv.chat_wrap->fail_parser.store(true);
    srv.backend->delay_ms.store(15);
    httplib::Client cli("127.0.0.1", srv.port);

    // 1. Non-streaming plain request unwinds inside respond_plain() and cancels the submitted job.
    srv.backend->forward_calls.store(0);
    const auto r_plain = cli.Post("/v1/chat/completions",
                                  R"({"model":"default","max_tokens":64,"messages":[{"role":"user","content":"hi"}]})",
                                  "application/json");
    EXPECT(!r_plain || r_plain->status >= 500);
    wait_engine_idle(*srv.ctx.active()->engine);
    EXPECT(srv.backend->forward_calls.load() < 32);

    // 2. Streaming request unwinds inside stream_completion() and cancels the submitted job.
    srv.backend->forward_calls.store(0);
    const auto r_stream =
        cli.Post("/v1/chat/completions",
                 R"({"model":"default","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]})",
                 "application/json");
    (void)r_stream;
    wait_engine_idle(*srv.ctx.active()->engine);
    EXPECT(srv.backend->forward_calls.load() < 32);

    // 3. Queued coding-agent stream unwinds inside run_queued_openai_stream() and cancels the submitted job.
    srv.backend->forward_calls.store(0);
    srv.ctx.scheduler.set_owner(GpuOwner::App, "other-app");
    std::thread release_app([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        srv.ctx.scheduler.yield_to_coding();
    });
    const httplib::Headers coding_hdr = {{"X-Tona-Project", "demo"}};
    const auto r_queued =
        cli.Post("/v1/chat/completions", coding_hdr,
                 R"({"model":"default","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]})",
                 "application/json");
    release_app.join();
    (void)r_queued;
    wait_engine_idle(*srv.ctx.active()->engine);
    EXPECT(srv.backend->forward_calls.load() < 32);
}

}  // namespace

int main() {
    return tona::test::run("test_routes_openai", [] {
        test_malformed_tools_rejected_with_400();
        test_valid_plain_and_stream_disarm_cancel_guard();
        test_exception_cancels_plain_stream_and_queued_jobs();
    });
}
