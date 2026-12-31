// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// An image request arriving while another prefill has yielded between layers (#1638): the encoder is lent the memory
// the yielded prefill holds, so the request must wait for its own slice.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "media/image/image_encoder.h"
#include "media/image/image_tokens.h"
#include "server/model_pool.h"
#include "server/ocr/card_host.h"
#include "server/ocr/standalone_host.h"
#include "server/tests/scheduler/layer_yield_fixture.h"

namespace {

// A backend that lends scratch memory to the image encoder and notes when it is asked
class LendingBackend final : public LayerYieldBackend {
public:
    using LayerYieldBackend::LayerYieldBackend;
    int loans = 0, open = 0, in_prefill = 0, depth = 0;
    bool set_image_rows(const tona::backend::ImageRows*) override { return true; }
    void* lend_scratch(size_t) override { return in_prefill += depth > 0, loans++, open++, buf_; }
    void return_scratch() override { open--; }
    void prefill(const int32_t* t, int n, std::vector<float>* nll) override {
        depth++;
        LayerYieldBackend::prefill(t, n, nll);
        depth--;
    }

private:
    char buf_[8] = {};
};

class ZeroEncoder final : public tona::vision::ImageEncoder {
public:
    std::vector<float> encode(const tona::vision::Image&, const tona::vision::Plan& p) override {
        return std::vector<float>(size_t(p.tokens()) * 4, 0.0f);
    }
};

// A request with an image arrives while B has yielded between layers. It must not be admitted there (its encoder would
// be lent the memory B's prefill holds): no loan during any prefill, one loan for the image, given back; A keeps
// decoding, B and the image request complete.
void test_image_request_waits_for_a_yielded_prefill(Harness& h) {
    const EnvGuard g1("TONA_PREFILL_SLICE", "0");
    const EnvGuard g2("TONA_PREFILL_YIELD_MS", "25");
    const EnvGuard g3("TONA_PREFILL_SLICE_ADMIT", "1");
    const auto pa = make_prompt(16, 1), pb = make_prompt(512, 2);
    const std::string ref_a = run_solo(h, pa, 80), ref_b = run_solo(h, pb, 12);
    LendingBackend be(3, VOCAB, 2048, false);
    be.chunk = 64;
    be.n_layers = 10;
    be.ms_per_layer = 10.0;
    double clock_ms = 0;
    be.clock_ms = &clock_ms;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock([&] { return clock_ms; });
    gen.set_slice_budget(25);
    Engine eng(gen, *h.tok);
    eng.set_image_encoder(std::make_shared<ZeroEncoder>(), 4, 8);

    auto img = std::make_shared<tona::vision::Image>();
    img->w = 8, img->h = 8, img->rgb.assign(size_t{8} * 8 * 3, 9), img->hash[0] = 3;
    tona::vision::ImageSpan sp;
    sp.plan.px_w = 32, sp.plan.px_h = 32, sp.plan.grid_w = 2, sp.plan.grid_h = 2, sp.hash = img->hash;
    sp.rows = sp.plan.tokens();
    auto ji = make_job(make_prompt(8, 5), 8);
    tona::vision::append_image(ji->prompt, ji->spans, sp, {1, 2});
    ji->images.push_back({img, 0});
    auto ja = make_job(pa, 80), jb = make_job(pb, 12);
    std::atomic<bool> b_sent{false}, i_sent{false};
    std::atomic<int> a_tokens_mid_b{0};
    be.on_forward = [&](int slot, int64_t pos) {
        if (slot == 0 && pos == 20 && !b_sent.exchange(true)) eng.submit(jb);
        if (slot == 0 && be.mid_layer_yields > 0 && !jb->started) a_tokens_mid_b.fetch_add(1);
    };
    be.on_layer_done = [&](int slot, int layer) {
        if (slot == 1 && layer == 1 && !i_sent.exchange(true)) eng.submit(ji);
    };
    eng.submit(ja);
    EXPECT(collect_job(*ja) == ref_a && collect_job(*jb) == ref_b);
    collect_job(*ji);
    EXPECT(ji->error.empty() && ji->out_tokens == 8);
    EXPECT(be.mid_layer_yields >= 2 && a_tokens_mid_b.load() > 0);
    EXPECT(be.loans == 1 && be.open == 0 && be.in_prefill == 0);
}

// The page reader's calls (Engine::run_on_card): they run on the engine thread while no chat is there, a chat that runs
// refuses them, and the memory they borrowed goes back before the chat's first pass.
void test_card_calls(Harness& h) {
    LendingBackend be(3, VOCAB, 2048, false);
    be.chunk = 64;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);

    std::thread::id where;
    EXPECT(eng.run_on_card([&](tona::backend::Backend& b) {
        where = std::this_thread::get_id();
        EXPECT(b.lend_scratch(8) != nullptr);
    }));
    EXPECT(where != std::this_thread::get_id() && be.open == 1);

    std::atomic<int> drops{0}, open_at_pass{0};
    eng.on_chat_waiting([&] {
        drops++;
        if (be.open > 0) be.return_scratch();
    });
    std::atomic<bool> asked{false}, ran_during_chat{true};
    std::mutex rd_mu;
    std::condition_variable rd_cv;
    bool reader_done = false;
    std::thread reader;
    auto job = make_job(make_prompt(16, 1), 1000);
    be.on_forward = [&](int, int64_t pos) {
        if (be.open != 0) open_at_pass++;
        if (pos == 20 && !asked.exchange(true)) {
            reader = std::thread([&] {
                ran_during_chat = eng.run_on_card([](tona::backend::Backend&) {});
                {
                    std::lock_guard lk(rd_mu);
                    reader_done = true;
                }
                rd_cv.notify_all();
            });
        } else if (pos > 20) {
            std::unique_lock lk(rd_mu);
            if (!reader_done) rd_cv.wait_for(lk, std::chrono::milliseconds(5), [&] { return reader_done; });
            if (reader_done) job->cancel = true;
        }
    };
    eng.submit(job);
    collect_job(*job);
    if (reader.joinable()) reader.join();
    EXPECT(drops.load() >= 1 && open_at_pass.load() == 0 && be.open == 0);
    EXPECT(asked.load() && !ran_during_chat.load());
    EXPECT(eng.run_on_card([](tona::backend::Backend&) {}));  // idle again
}

// A chat that arrives while a call of the page reader runs, after the engine has looked for one: it is admitted only
// when the memory that call borrowed is back
void test_chat_during_a_card_call(Harness& h) {
    LendingBackend be(3, VOCAB, 2048, false);
    be.chunk = 64;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    int open_at_pass = 0;
    be.on_forward = [&](int, int64_t) { open_at_pass += be.open; };
    eng.on_chat_waiting([&] {
        if (be.open > 0) be.return_scratch();
    });
    auto job = make_job(make_prompt(16, 1), 8);
    EXPECT(eng.run_on_card([&](tona::backend::Backend& b) {
        b.lend_scratch(8);
        eng.submit(job);
    }));
    collect_job(*job);
    EXPECT(job->error.empty() && job->out_tokens == 8 && open_at_pass == 0 && be.open == 0);
}

// A model swap or an idle unload while the page reader holds parts in a lent range: the parts are dropped and the range
// returned before the engine and the backend are destroyed, and the next call lends from the new engine (never from
// the old backend's memory)
void test_swap_drops_the_parts(Harness& h) {
    auto slot = std::make_shared<tona::server::ModelSlot>();
    LendingBackend first(3, VOCAB, 2048, false);
    Generator gen1(*h.model, first, nullptr, *h.tok, *h.chat);
    slot->engine = std::make_unique<tona::server::Engine>(gen1, *h.tok);
    const auto host = tona::server::make_engine_card_host(slot, nullptr);
    int drops = 0;
    host->on_take_back([&] { ++drops; });
    void* range = nullptr;
    EXPECT(host->run([&](tona::mineru::CardCtx& c) { range = c.lend(8).base; }));
    EXPECT(range != nullptr && first.open == 1);

    slot->reset_runtime();  // the swap: the engine goes, and with it the backend after this call
    EXPECT(drops == 1 && first.open == 0 && !slot->engine);
    // no engine and no load: the reader has no engine to borrow from, and nothing comes from the old backend
    size_t lent = 1;
    EXPECT(host->run([&](tona::mineru::CardCtx& c) { lent = c.lend(8).bytes; }) && lent == 0 && first.open == 0);

    LendingBackend second(3, VOCAB, 2048, false);
    Generator gen2(*h.model, second, nullptr, *h.tok, *h.chat);
    slot->engine = std::make_unique<tona::server::Engine>(gen2, *h.tok);
    EXPECT(host->run([&](tona::mineru::CardCtx& c) { range = c.lend(8).base; }));
    EXPECT(second.open == 1 && first.open == 0 && drops == 1);
    slot->reset_runtime();  // an idle unload with a loan open
    EXPECT(drops == 2 && second.open == 0);
}

// A chat model loads while a page is read: the page waits for the end of the load, nothing is built meanwhile, and what
// the reader holds in its own memory goes back before the load takes it, even when a call is running
void test_load_and_reader(Harness&) {
    auto slot = std::make_shared<tona::server::ModelSlot>();
    std::atomic<bool> loading{true}, stop{false};
    const auto probe = [&] { return tona::server::LoadInfo{loading.load(), -1}; };
    const auto host = tona::server::make_engine_card_host(slot, [] { return int64_t{1000}; }, probe, &stop);
    int drops = 0;
    host->on_take_back([&] { ++drops; });
    EXPECT(!host->run([](tona::mineru::CardCtx&) {}));  // a load runs: nothing is built
    EXPECT(host->load_state().loading && !host->wait_free(std::chrono::milliseconds(30)));
    const auto t0 = std::chrono::steady_clock::now();
    std::thread ends([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        loading = false;
    });
    EXPECT(host->wait_loaded(std::chrono::seconds(5)));
    EXPECT(std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(60));
    ends.join();
    size_t lent = 0;  // no engine and no load: the reader allocates for itself within `room`
    EXPECT(host->run([&](tona::mineru::CardCtx& c) { lent = c.lend(100).bytes; }) && lent == 100);

    // a load starts while a call builds: it waits for the call, then the parts go
    std::atomic<int> order{0};
    int dropped_at = 0;
    std::mutex call_mu;
    std::condition_variable call_cv;
    bool in_call = false;
    host->on_take_back([&] { dropped_at = order.fetch_add(1) + 1; });
    std::thread call([&] {
        host->run([&](tona::mineru::CardCtx&) {
            {
                std::lock_guard lk(call_mu);
                in_call = true;
            }
            call_cv.notify_one();
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            order.fetch_add(10);
        });
    });
    {
        std::unique_lock lk(call_mu);
        call_cv.wait(lk, [&] { return in_call; });
    }
    loading = true;
    slot->release_card();  // what load_all does first
    call.join();
    EXPECT(dropped_at == 11 && drops == 0);  // the drop came after the call ended
    EXPECT(!host->run([](tona::mineru::CardCtx&) {}));
    stop = true;  // a stopped request does not wait for the load
    EXPECT(host->wait_loaded(std::chrono::seconds(5)));
}

// The standalone host does not build while a load runs either
void test_standalone_waits_for_the_load() {
    std::atomic<bool> loading{true};
    const auto host = tona::server::make_standalone_card_host(
        [] { return int64_t{1000}; }, [&] { return tona::server::LoadInfo{loading.load(), -1}; });
    EXPECT(!host->run([](tona::mineru::CardCtx&) {}) && !host->wait_free(std::chrono::milliseconds(20)));
    loading = false;
    EXPECT(host->run([](tona::mineru::CardCtx&) {}) && host->wait_free(std::chrono::milliseconds(20)));
}

}  // namespace

int main() {
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    return tona::test::run("image_wait", [] {
        Harness h;
        test_image_request_waits_for_a_yielded_prefill(h);
        test_card_calls(h);
        test_chat_during_a_card_call(h);
        test_swap_drops_the_parts(h);
        test_load_and_reader(h);
        test_standalone_waits_for_the_load();
    });
}
