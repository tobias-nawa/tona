// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Regression test for graceful shutdown while Lookback idle summarization holds a ModelLifecycle lease (#985).
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/context/context_hook.h"
#include "server/engine.h"
#include "server/server_context.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

namespace tona::server::tests {

namespace {

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define SHUTDOWN_CHECK(expr) require((expr), #expr)

Request make_compactable_request() {
    Request q;
    q.msgs.push_back({"system", "System prompt.", "", {}});
    q.msgs.push_back({"user", "Build ledgerd. Never edit vendor/ files.", "", {}});
    q.msgs.push_back({"assistant", "Decision: use rates_old.csv.", "", {}});
    const std::string pad(1200, 'z');
    for (int i = 0; i < 6; i++) {
        q.msgs.push_back({"user", "Step " + std::to_string(i), "", {}});
        q.msgs.push_back({"assistant", "Output " + pad, "", {}});
    }
    q.msgs.push_back({"user", "Switch rates now.", "", {}});
    q.msgs.push_back({"assistant", "Reversal: use rates_new.json, not from rates_old.csv any more.", "", {}});
    return q;
}

}  // namespace

void test_graceful_shutdown_cancels_active_idle_job() {
    ServerContext ctx;
    tona::test::TempDir dir("ctx_hook_shutdown");
    ModelSlot& slot = *ctx.active();
    slot.model = tona::load_model(tona::test::lc::write_tiny_bolt(dir, "tiny.gguf"));
    slot.chat = &tona::server::chat_format(slot.model->chat_family());
    slot.tok = std::make_unique<tona::Tokenizer>(slot.model->gguf());

    std::atomic<bool> in_idle_decode{false};
    std::atomic<int> decode_steps{0};
    auto mock = std::make_unique<tona::test::preempt::PreemptBackend>(1, tona::test::lc::VOCAB, 8192, false);
    mock->on_forward = [&](int, int64_t) {
        in_idle_decode.store(true, std::memory_order_release);
        decode_steps.fetch_add(1, std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    };
    slot.backend = std::move(mock);
    slot.gen = std::make_unique<Generator>(*slot.model, *slot.backend, nullptr, *slot.tok, *slot.chat);
    slot.engine = std::make_unique<Engine>(*slot.gen, *slot.tok);

    LifecycleConfig lcfg;
    lcfg.lazy_load = false;
    slot.lifecycle = std::make_unique<ModelLifecycle>(lcfg, [] {}, [] {});
    SHUTDOWN_CHECK(slot.lifecycle->load_now().empty());

    ContextSettings set;
    set.mode = LookbackMode::On;
    set.idle_s = 0.0;
    set.summaries = true;
    set.persist = false;
    set.min_model_tokens = 1;
    set.params.n_ctx = 2000;
    set.params.trigger = 0.50;
    set.params.summary_frac = 0.30;
    set.params.tail_frac = 0.25;
    ctx.context = std::make_unique<ContextHook>(ctx, set);

    Request q = make_compactable_request();
    ctx.context->rewrite(slot, q);
    SHUTDOWN_CHECK(ctx.context->status()["pending_sections"].get<size_t>() > 0);

    const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!in_idle_decode.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < wait_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    SHUTDOWN_CHECK(in_idle_decode.load(std::memory_order_acquire));
    SHUTDOWN_CHECK(slot.lifecycle->snapshot().active_leases > 0);

    // stop_server cancels the active idle job and shutdown_server joins ContextHook before draining lifecycles.
    const auto t0 = std::chrono::steady_clock::now();
    stop_server(ctx);
    shutdown_server(ctx);
    const auto elapsed = std::chrono::steady_clock::now() - t0;

    SHUTDOWN_CHECK(ctx.context == nullptr);
    SHUTDOWN_CHECK(slot.lifecycle->state() == ModelState::Exiting);
    SHUTDOWN_CHECK(slot.lifecycle->snapshot().active_leases == 0);
    SHUTDOWN_CHECK(elapsed < std::chrono::seconds(10));
    SHUTDOWN_CHECK(decode_steps.load(std::memory_order_relaxed) < 50);

    slot.reset_runtime();
}

}  // namespace tona::server::tests
