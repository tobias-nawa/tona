// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// POST /admin/forget over HTTP: the gate (key, origin), the body checks, an unknown chat, and a chat that is running
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "base/env.h"
#include "context/chat_tag.h"
#include "context/session/persist.h"
#include "context/session/session.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/context/context_hook.h"
#include "server/engine.h"
#include "server/server_context.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/gate_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::server;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("failed: %s\n", what);
        fails++;
    }
}

constexpr const char* kKey = "forget-route-key-1111";

struct TestServer {
    ServerContext ctx;
    int port = 0;
    std::thread th;

    void start() {
        port = ctx.svr.bind_to_any_port("127.0.0.1");
        ctx.opt.port = port;
        ctx.opt.api_key = kKey;
        register_gate(ctx);
        register_status_routes(ctx);
        register_anthropic_routes(ctx);
        register_openai_routes(ctx);
        register_forget_routes(ctx);
        th = std::thread([this] { ctx.svr.listen_after_bind(); });
        ctx.svr.wait_until_ready();
    }
    ~TestServer() {
        ctx.svr.stop();
        if (th.joinable()) th.join();
    }
};

// A loaded slot (mock backend, two sequences) without a lifecycle: the usual state of a server that does not unload
struct Loaded {
    tona::test::TempDir dir{"forget_routes"};
    tona::test::Gate gate;
    std::atomic<bool> hold{false};
    TestServer ts;
    tona::test::preempt::PreemptBackend* be = nullptr;

    Loaded() {
        const std::string path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
        ModelSlot& slot = *ts.ctx.active();
        slot.model = tona::load_model(path);
        slot.chat = &tona::server::chat_format(slot.model->chat_family());
        slot.tok = std::make_unique<tona::Tokenizer>(slot.model->gguf());
        auto backend = std::make_unique<tona::test::preempt::PreemptBackend>(2, tona::test::lc::VOCAB, 128, false);
        be = backend.get();
        slot.backend = std::move(backend);
        slot.gen = std::make_unique<Generator>(*slot.model, *slot.backend, nullptr, *slot.tok, *slot.chat);
        slot.engine = std::make_unique<Engine>(*slot.gen, *slot.tok);
        ts.ctx.ready = true;
        ts.start();
    }
    ~Loaded() { ts.ctx.active()->reset_runtime(); }
};

httplib::Headers auth() { return {{"x-api-key", kKey}}; }

std::string chat_body(int max_tokens) {
    return R"({"model":"default","max_tokens":)" + std::to_string(max_tokens) +
           R"(,"messages":[{"role":"user","content":"hi"}]})";
}

void test_gate_like_the_sibling_routes() {
    Loaded l;
    httplib::Client cli("127.0.0.1", l.ts.port);
    const std::string body = R"({"session":"tona-chat-1"})";
    for (const char* path : {"/admin/forget", "/admin/unload"}) {
        auto none = cli.Post(path, body, "application/json");
        check(none && none->status == 401, "no key is refused");
        auto wrong = cli.Post(path, httplib::Headers{{"x-api-key", "wrong"}}, body, "application/json");
        check(wrong && wrong->status == 401, "a wrong key is refused");
        httplib::Headers foreign = auth();
        foreign.emplace("Origin", "https://evil.example");
        auto site = cli.Post(path, foreign, body, "application/json");
        check(site && site->status == 403, "a request from another origin is refused");
    }
    auto ok = cli.Post("/admin/forget", auth(), body, "application/json");
    check(ok && ok->status == 200, "the right key is accepted");
}

void test_bodies() {
    Loaded l;
    httplib::Client cli("127.0.0.1", l.ts.port);
    auto post = [&](const std::string& body) { return cli.Post("/admin/forget", auth(), body, "application/json"); };
    for (const char* bad : {"", "not json", "[]", "{}", R"({"session":""})", R"({"session":5})", R"({"all":false})",
                            R"({"all":"yes"})", R"({"session":"a","all":true})", R"({"all":true,"session":"a"})"}) {
        const auto r = post(bad);
        check(r && r->status == 400 && json::parse(r->body, nullptr, false)["error"]["code"] == "invalid_request", bad);
    }
    check(post(R"({"session":")" + std::string(129, 'x') + R"("})")->status == 400, "129 bytes are refused");
    check(post(R"({"session":")" + std::string(128, 'x') + R"("})")->status == 200, "128 bytes are accepted");
    auto unknown = post(R"({"session":"tona-chat-never-seen"})");
    const json j = json::parse(unknown->body);
    check(unknown->status == 200 && j["files"] == 0 && j["stash"] == 0 && j["slots"] == 0 && j["bytes"] == 0 &&
              j["slot"] == false && j["all"] == false,
          "an unknown chat answers with zero counts");
    auto all = post(R"({"all":true})");
    check(all->status == 200 && json::parse(all->body)["all"] == true, "forget all answers");
}

// A request of the chat is inside a pass: the route cancels it, the caller of the route hears 200, and the slot is free
void test_a_running_chat() {
    Loaded l;
    l.be->on_forward = [&](int, int64_t) {
        if (l.hold) l.gate.enter_and_wait();
    };
    l.hold = true;
    httplib::Client cli("127.0.0.1", l.ts.port);
    cli.set_read_timeout(30);
    httplib::Headers mine = auth();
    mine.emplace("X-Tona-Chat", "tona-chat-running");
    std::atomic<int> chat_status{-1};
    std::thread request([&] {
        httplib::Client c("127.0.0.1", l.ts.port);
        c.set_read_timeout(30);
        const auto r = c.Post("/v1/messages", mine, chat_body(100), "application/json");
        chat_status = r ? r->status : 0;
    });
    l.gate.wait_entered();
    // Another chat is deleted while this one runs: it is not cancelled
    std::atomic<int> other_status{-1};
    std::thread other([&] {
        httplib::Client c("127.0.0.1", l.ts.port);
        c.set_read_timeout(30);
        const auto r = c.Post("/admin/forget", auth(), R"({"session":"tona-chat-other"})", "application/json");
        other_status = r ? r->status : 0;
    });
    std::atomic<int> forget_status{-1};
    std::string forget_body;
    std::thread forget([&] {
        httplib::Client c("127.0.0.1", l.ts.port);
        c.set_read_timeout(30);
        const auto r = c.Post("/admin/forget", auth(), R"({"session":"tona-chat-running"})", "application/json");
        forget_status = r ? r->status : 0;
        if (r) forget_body = r->body;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    check(forget_status == -1, "the route waits for the pass of the chat to end");
    l.hold = false;
    l.gate.release();
    request.join();
    forget.join();
    other.join();
    const json answer = json::parse(forget_body, nullptr, false);
    check(answer.is_object() && answer["slots"] == 1 && answer["slot"] == true,
          "the slot of the running chat is dropped (a slot without a lifecycle is still reached)");
    std::printf("running chat: request %d, forget %d, other chat's forget %d\n", chat_status.load(),
                forget_status.load(), other_status.load());
    check(forget_status == 200, "the route answers 200 once the chat has ended");
    check(other_status == 200, "an unrelated deletion is answered");
    httplib::Client again("127.0.0.1", l.ts.port);
    const auto next = again.Post("/v1/messages", auth(), chat_body(2), "application/json");
    check(next && next->status == 200, "the server answers the next request");
}

std::vector<Message> talk(const std::string& file) {
    return {{"system", "System.", "", {}},
            {"user", "Build the exporter.", "", {}},
            {"assistant", "Decision: keep the amounts in " + file + ".", "", {}},
            {"user", "Now the last step.", "", {}},
            {"assistant", "Done.", "", {}}};
}

bool anywhere_below(const std::filesystem::path& dir, const std::string& needle) {
    std::error_code ec;
    for (const auto& f : std::filesystem::recursive_directory_iterator(dir, ec)) {
        std::ifstream in(f.path(), std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (bytes.contains(needle)) return true;
    }
    return false;
}

// The server has one key: the route removes the chat's Lookback data under every user id, and only that chat's
void test_every_user_id_of_the_chat() {
    Loaded l;
    const std::filesystem::path cache = l.dir.path() / "lookback";
    ContextSettings set;
    set.mode = LookbackMode::On;
    set.summaries = false;
    set.persist = true;
    set.cache_dir = cache.string();
    set.params.n_ctx = 8000;
    l.ts.ctx.context = std::make_unique<ContextHook>(l.ts.ctx, set);
    auto& store = l.ts.ctx.context->store();
    auto rough = [](const std::string& s) { return (s.size() + 3) / 4; };
    auto scope = [](uint64_t tenant, const std::string& chat) {
        tona::context::SessionScope s;
        s.tenant_hash = tenant;
        s.session_key = chat;
        s.chat_tag = tona::context::chat_tag_of(chat);
        return s;
    };
    (void)store.observe(talk("named_by_user_one.csv"), rough, scope(1, "tona-chat-x"));
    (void)store.observe(talk("named_by_user_two.csv"), rough, scope(2, "tona-chat-x"));  // same name, another user id
    (void)store.observe(talk("named_without_user.csv"), rough, scope(3, "tona-chat-x"));
    (void)store.observe(talk("other_chat_of_user_one.csv"), rough, scope(1, "tona-chat-y"));
    check(anywhere_below(cache, "named_by_user_two.csv"), "the summaries are on disk before the deletion");
    httplib::Client cli("127.0.0.1", l.ts.port);
    const auto r = cli.Post("/admin/forget", auth(), R"({"session":"tona-chat-x"})", "application/json");
    check(r && r->status == 200 && json::parse(r->body)["lookback"] == 3, "the route counts the sessions of 3 users");
    check(!anywhere_below(cache, "named_by_user_one.csv") && !anywhere_below(cache, "named_by_user_two.csv") &&
              !anywhere_below(cache, "named_without_user.csv"),
          "nothing of the chat stays under any user id");
    check(anywhere_below(cache, "other_chat_of_user_one.csv"), "another session of the same user stays");
    const auto all = cli.Post("/admin/forget", auth(), R"({"all":true})", "application/json");
    check(all && all->status == 200 && json::parse(all->body)["lookback"] == 1 &&
              !anywhere_below(cache, "other_chat_of_user_one.csv"),
          "forget all removes every user's sessions");
}

}  // namespace

int main() {
    return tona::test::guard("forget_routes", [] {
        test_every_user_id_of_the_chat();
        test_gate_like_the_sibling_routes();
        test_bodies();
        test_a_running_chat();
        if (fails == 0) std::printf("forget_routes tests passed\n");
        return fails == 0 ? 0 : 1;
    });
}
