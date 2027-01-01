// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Two conversations in the rows of one KV buffer (core/memory/kv_regions.h) under the engine: when one needs rows the
// other holds, the one with the lower priority waits or is parked, and no conversation loses a token or reads rows of
// the other.
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "core/memory/kv_regions.h"
#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/routes/http_util.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

namespace {

using tona::server::Engine;
using tona::server::Generator;
using tona::server::Job;
using tona::test::lc::VOCAB;
using tona::test::preempt::PreemptBackend;

// The mock of a backend with two conversations in one buffer of `rows` rows, handed out by KvRegions as the real
// backends do; a pass that would cross the end of its region throws, like the bound check of the HIP backend
class RegionBackend : public PreemptBackend {
public:
    explicit RegionBackend(int64_t rows) : PreemptBackend(2, VOCAB, rows, false), regions_(rows) {}

    bool kv_reserve(int64_t positions) override {
        const int s = slot();
        if (!regions_.find(s) && !regions_.place(s)) return block(s);
        for (;;) {
            const tona::backend::KvGrow g = regions_.grow(s, positions);
            if (g.kind == tona::backend::KvGrow::Ok) return true;
            if (g.kind == tona::backend::KvGrow::Evict) return blocker_ = g.victim, false;
            if (g.kind == tona::backend::KvGrow::Full) return false;
        }
    }
    int kv_blocker() const override { return blocker_; }
    bool kv_fits(int slot, int64_t positions) const override { return !no_fit_ && regions_.fits(slot, positions); }
    bool no_fit_ = false;  // the room check always says no: only an idle engine brings a parked chat back
    bool slot_active(int s) const override { return PreemptBackend::slot_active(s) && (s == 0 || regions_.find(s)); }

    bool deactivate_slot(int s) override {
        const bool ok = PreemptBackend::deactivate_slot(s);
        if (ok) regions_.release(s);
        return ok;
    }
    void reset() override {
        regions_.release(slot());
        PreemptBackend::reset();
    }
    void commit(int m) override {
        PreemptBackend::commit(m);
        regions_.note_used(slot(), pos());
    }
    void prefill(const int32_t* tok, int n, std::vector<float>* nll) override {
        regions_.check_span(slot(), pos(), n);
        PreemptBackend::prefill(tok, n, nll);
        regions_.note_used(slot(), pos());
    }
    const float* forward(const int32_t* tok, int nb) override {
        regions_.check_span(slot(), pos(), nb);
        return PreemptBackend::forward(tok, nb);
    }

private:
    bool block(int s) {
        for (int o = 0; o < 2; o++)
            if (o != s && regions_.find(o)) blocker_ = o;
        return false;
    }
    tona::backend::KvRegions regions_;
    int blocker_ = -1;
};

// The same buffer on a backend whose slots swap their device state (slot_state_swap): counts how often a pass runs on
// another slot than the one before
class SwapBackend : public RegionBackend {
public:
    using RegionBackend::RegionBackend;
    bool slot_state_swap() const override { return swap_; }
    void keep_one_device_state(bool on) { swap_ = on; }
    // The second swap fails before anything moved, as a stalled copy does
    void load_slot() override {
        loads_++;
        if (fail_second_ && loads_ == 2) throw std::runtime_error("swap failed");
    }
    bool fail_second_ = false;
    const float* forward(const int32_t* tok, int nb) override {
        if (slot() != last_) swaps++, last_ = slot();
        return RegionBackend::forward(tok, nb);
    }
    std::atomic<int> swaps{0}, loads_{0};

private:
    bool swap_ = true;
    int last_ = 0;
};

// A backend whose rows never grow past `limit_` and whose blocker is always the other slot, as when the other slot is
// reset but keeps its first step and so gives nothing back: the engine must end the asker and not drop it again and
// again
class StuckBackend : public PreemptBackend {
public:
    explicit StuckBackend(int64_t limit) : PreemptBackend(2, VOCAB, 512, false), limit_(limit) {}
    bool kv_reserve(int64_t positions) override { return positions <= limit_; }
    int kv_blocker() const override { return 1 - slot(); }

private:
    int64_t limit_;
};

struct Harness {
    tona::test::TempDir dir{"room"};
    std::unique_ptr<tona::ModelBase> model;
    std::unique_ptr<tona::Tokenizer> tok;
    const tona::server::ChatFormat* chat = nullptr;
    Harness() {
        model = tona::load_model(tona::test::lc::write_tiny_bolt(dir, "tiny.gguf"));
        tok = std::make_unique<tona::Tokenizer>(model->gguf());
        chat = &tona::server::chat_format(model->chat_family());
    }
};

std::shared_ptr<Job> make_job(std::vector<int32_t> prompt, int max_tok, const std::string& role) {
    auto j = std::make_shared<Job>();
    j->prompt = std::move(prompt);
    j->max_tokens = max_tok;
    j->smp.temperature = 0;
    j->role = role;
    return j;
}

std::string collect(Job& j) {
    std::string out;
    tona::server::drain(
        j, [&](const std::string& s) { return out += s, true; }, [] { return true; }, [] { return true; });
    return out;
}

std::string solo(Harness& h, const std::vector<int32_t>& prompt, int max_tok) {
    tona::test::set_env("TONA_AUTO_PREEMPT", "0");
    PreemptBackend be(1, VOCAB, 512, false);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto j = make_job(prompt, max_tok, "main");
    eng.submit(j);
    return collect(*j);
}

// Two conversations of 94 positions in a buffer of 128 rows: they do not fit side by side, so each one that grows into
// the rows of the other makes it wait or parks it, and every answer equals the answer it has alone
void test_two_long_conversations_share_a_small_buffer(Harness& h) {
    const std::vector<std::vector<int32_t>> prompts = {{1, 2, 3, 4}, {4, 1, 8, 2}};
    const std::string want0 = solo(h, prompts[0], 90), want1 = solo(h, prompts[1], 90);
    tona::test::set_env("TONA_AUTO_PREEMPT", "1");
    tona::test::set_env("TONA_PREEMPT_QUANTUM_MS", "0");
    tona::test::set_env("TONA_PARKED_PING_MS", "10");
    RegionBackend be(128);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto a = make_job(prompts[0], 90, "main"), b = make_job(prompts[1], 90, "main");
    eng.submit(a);
    eng.submit(b);
    std::string got[2];
    std::thread ta([&] { got[0] = collect(*a); }), tb([&] { got[1] = collect(*b); });
    ta.join(), tb.join();
    EXPECT(a->error.empty() && b->error.empty());
    EXPECT(got[0] == want0 && got[1] == want1);
    EXPECT(be.stash_calls.load() > 0 && be.unstash_calls.load() > 0);  // the rows were handed over by parking
}

// A role with a higher priority keeps its rows: the conversation of a sub-agent is the one that waits
void test_the_lower_priority_waits(Harness& h) {
    const std::vector<int32_t> pm = {2, 3, 4, 5}, ps = {7, 7, 1, 1};
    const std::string want_main = solo(h, pm, 90), want_sub = solo(h, ps, 90);
    tona::test::set_env("TONA_AUTO_PREEMPT", "1");
    tona::test::set_env("TONA_PREEMPT_QUANTUM_MS", "0");
    tona::test::set_env("TONA_PARKED_PING_MS", "10");
    RegionBackend be(128);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto m = make_job(pm, 90, "main"), s = make_job(ps, 90, "subagent");
    eng.submit(s);
    eng.submit(m);
    std::string got_m, got_s;
    std::thread tm([&] { got_m = collect(*m); }), ts([&] { got_s = collect(*s); });
    tm.join(), ts.join();
    EXPECT(m->error.empty() && s->error.empty());
    EXPECT(got_m == want_main && got_s == want_sub);
}

// The chat of the lower role runs first and reaches the border of its region while the main chat, that came later,
// holds the rows behind it: it parks itself and comes back when the main chat has left the rows. Both answers equal the
// answers they have alone, and the parks are counted: it does not come back to fail again and again.
void test_a_background_asker_parks_and_comes_back(Harness& h) {
    const std::vector<int32_t> pm = {2, 3, 4, 5}, ps = {1, 2, 3, 4};
    const std::string want_main = solo(h, pm, 80), want_sub = solo(h, ps, 90);
    tona::test::set_env("TONA_AUTO_PREEMPT", "1");
    tona::test::set_env("TONA_PREEMPT_QUANTUM_MS", "0");
    tona::test::set_env("TONA_PARKED_PING_MS", "10");
    RegionBackend be(128);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto m = make_job(pm, 80, "main"), s = make_job(ps, 90, "subagent");
    std::atomic<bool> sent{false};
    be.on_forward = [&](int, int64_t pos) {  // the main chat arrives while the background chat answers
        if (pos >= 8 && !sent.exchange(true)) eng.submit(m);
    };
    eng.submit(s);
    std::string got_m, got_s;
    std::thread ts([&] { got_s = collect(*s); });
    while (!sent.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::thread tm([&] { got_m = collect(*m); });
    tm.join(), ts.join();
    EXPECT(m->error.empty() && s->error.empty());
    EXPECT(got_m == want_main && got_s == want_sub);
    EXPECT(be.stash_calls.load() >= 1 && be.stash_calls.load() <= 4);  // parked, not parked again and again
}

// The same with a room check that never says yes: the background chat comes back only because nothing runs any more
void test_a_parked_chat_comes_back_when_the_engine_is_idle(Harness& h) {
    const std::vector<int32_t> pm = {2, 3, 4, 5}, ps = {1, 2, 3, 4};
    const std::string want_main = solo(h, pm, 80), want_sub = solo(h, ps, 90);
    tona::test::set_env("TONA_AUTO_PREEMPT", "1");
    tona::test::set_env("TONA_PREEMPT_QUANTUM_MS", "0");
    tona::test::set_env("TONA_PARKED_PING_MS", "10");
    RegionBackend be(128);
    be.no_fit_ = true;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto m = make_job(pm, 80, "main"), s = make_job(ps, 90, "subagent");
    std::atomic<bool> sent{false};
    be.on_forward = [&](int, int64_t pos) {
        if (pos >= 8 && !sent.exchange(true)) eng.submit(m);
    };
    eng.submit(s);
    auto done = std::async(std::launch::async, [&] {
        while (!sent.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return std::make_pair(collect(*m), collect(*s));
    });
    if (done.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
        EXPECT(false);  // a parked chat waits for ever while nothing runs
        std::_Exit(1);
    }
    const auto got = done.get();
    EXPECT(m->error.empty() && s->error.empty());
    EXPECT(got.first == want_main && got.second == want_sub);
    EXPECT(be.stash_calls.load() >= 1);  // it really was parked
}

// A chat cancelled while it is parked ends, and the chat that held the rows still gives its own answer
void test_a_chat_cancelled_while_parked_ends(Harness& h) {
    const std::vector<int32_t> pm = {2, 3, 4, 5}, ps = {1, 2, 3, 4};
    const std::string want_main = solo(h, pm, 80);
    tona::test::set_env("TONA_AUTO_PREEMPT", "1");
    tona::test::set_env("TONA_PREEMPT_QUANTUM_MS", "0");
    tona::test::set_env("TONA_PARKED_PING_MS", "10");
    RegionBackend be(128);
    be.no_fit_ = true;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto m = make_job(pm, 80, "main"), s = make_job(ps, 90, "subagent");
    std::atomic<bool> sent{false};
    be.on_forward = [&](int slot, int64_t pos) {
        if (pos >= 8 && !sent.exchange(true)) eng.submit(m);
        if (slot == 1 && pos >= 40) s->cancel = true;  // the main chat is at 40: the background chat sits parked
    };
    eng.submit(s);
    auto done = std::async(std::launch::async, [&] {
        while (!sent.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return std::make_pair(collect(*m), collect(*s));
    });
    if (done.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
        EXPECT(false);
        std::_Exit(1);
    }
    const auto got = done.get();
    EXPECT(m->error.empty() && got.first == want_main);
}

// Two answers on a swapping backend take turns by the turn time, not pass by pass: the shorter answer than a turn ends
// without a swap in between, and a request of a better role takes the turn at once
void test_turns_on_a_swapping_backend(Harness& h) {
    const std::vector<int32_t> pa = {1, 2, 3, 4}, pb = {5, 4, 3, 2};
    const std::string want_a = solo(h, pa, 60), want_b = solo(h, pb, 60);
    tona::test::set_env("TONA_AUTO_PREEMPT", "1");
    tona::test::unset_env("TONA_PREEMPT_QUANTUM_MS");
    SwapBackend be(512);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto a = make_job(pa, 60, "main"), b = make_job(pb, 60, "main");
    eng.submit(a);
    eng.submit(b);
    std::string got_a, got_b;
    std::thread ta([&] { got_a = collect(*a); }), tb([&] { got_b = collect(*b); });
    ta.join(), tb.join();
    EXPECT(a->error.empty() && b->error.empty());
    EXPECT(got_a == want_a && got_b == want_b);
    EXPECT(be.swaps.load() <= 3);  // one per answer and one back, not one per pass (about 120)

    SwapBackend be2(512);
    Generator gen2(*h.model, be2, nullptr, *h.tok, *h.chat);
    Engine eng2(gen2, *h.tok);
    auto sj = make_job(pa, 60, "subagent"), mj = make_job(pb, 60, "main");
    std::atomic<bool> sent{false};
    be2.on_forward = [&](int, int64_t pos) {
        if (pos >= 8 && !sent.exchange(true)) eng2.submit(mj);
    };
    eng2.submit(sj);
    std::string got_sub, got_main;
    std::thread ts([&] { got_sub = collect(*sj); });
    while (!sent.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    got_main = collect(*mj);
    ts.join();
    EXPECT(sj->error.empty() && mj->error.empty());
    EXPECT(got_sub == want_a && got_main == want_b);
}

// A backend that runs both chats in one step (no state swap): the turn scheduler stays out of it, the chats still
// alternate pass by pass as before, and each answer equals its own
void test_no_turns_without_a_swap(Harness& h) {
    const std::vector<int32_t> pa = {1, 2, 3, 4}, pb = {5, 4, 3, 2};
    const std::string want_a = solo(h, pa, 60), want_b = solo(h, pb, 60);
    tona::test::set_env("TONA_AUTO_PREEMPT", "1");
    tona::test::unset_env("TONA_PREEMPT_QUANTUM_MS");
    SwapBackend be(512);
    be.keep_one_device_state(false);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto a = make_job(pa, 60, "main"), b = make_job(pb, 60, "main");
    eng.submit(a);
    eng.submit(b);
    std::string got_a, got_b;
    std::thread ta([&] { got_a = collect(*a); }), tb([&] { got_b = collect(*b); });
    ta.join(), tb.join();
    EXPECT(a->error.empty() && b->error.empty());
    EXPECT(got_a == want_a && got_b == want_b);
    EXPECT(be.loads_.load() == 0);  // the turn scheduler never touched this backend
}

// A swap that fails: that chat ends without output, so it starts over, and both answers equal their own
void test_a_failed_swap_leaves_a_defined_state(Harness& h) {
    const std::vector<int32_t> pa = {1, 2, 3, 4}, pb = {5, 4, 3, 2};
    const std::string want_a = solo(h, pa, 60), want_b = solo(h, pb, 60);
    tona::test::set_env("TONA_AUTO_PREEMPT", "1");
    tona::test::unset_env("TONA_PREEMPT_QUANTUM_MS");
    SwapBackend be(512);
    be.fail_second_ = true;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto a = make_job(pa, 60, "main"), b = make_job(pb, 60, "main");
    eng.submit(a);
    eng.submit(b);
    std::string got_a, got_b;
    std::thread ta([&] { got_a = collect(*a); }), tb([&] { got_b = collect(*b); });
    ta.join(), tb.join();
    EXPECT(a->error.empty() && b->error.empty());
    EXPECT(got_a == want_a && got_b == want_b);
}

// A conversation that cannot grow and whose named blocker gives nothing back ends at its rows ("length") and the engine
// goes on; without the bound of one drop per (asker, victim) pair the engine thread never leaves make_room
void test_a_blocker_that_gives_nothing_back_ends_the_asker(Harness& h) {
    tona::test::set_env("TONA_AUTO_PREEMPT", "1");
    StuckBackend be(12);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto j = make_job({1, 2, 3, 4}, 60, "main");
    eng.submit(j);
    auto done = std::async(std::launch::async, [&] { return collect(*j); });
    if (done.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
        EXPECT(false);  // make_room never returned: the same victim is dropped again and again
        std::_Exit(1);
    }
    EXPECT(j->error.empty());
    EXPECT(done.get().size() < 200);  // it ended long before 60 tokens of text
}

// P1-4: a background job choosing empty slot 1 must not drop an unkeepable idle conversation on slot 0.
void test_background_does_not_drop_unkept_blocker(Harness& h) {
    tona::test::set_env("TONA_PROMPT_RAM_GB", "0.000001");
    tona::test::unset_env("TONA_PROMPT_CACHE");
    RegionBackend be(1400);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    std::vector<int32_t> chat_p(1300);
    for (size_t i = 0; i < chat_p.size(); ++i) chat_p[i] = 3 + static_cast<int32_t>((i * 7) % 5);
    auto chat = make_job(chat_p, 4, "main");
    eng.submit(chat);
    (void)collect(*chat);
    std::vector<int32_t> bg_p(400, 9);
    auto bg = make_job(bg_p, 4, "idle");
    bg->idle = true;
    eng.submit(bg);
    {
        std::unique_lock lk(bg->mu);
        bg->cv.wait_for(lk, std::chrono::seconds(30), [&] { return bg->done; });
    }
    EXPECT(bg->done && bg->held);
    auto again = make_job(chat_p, 4, "main");
    eng.submit(again);
    (void)collect(*again);
    EXPECT(again->info.reused >= 1292);
    tona::test::unset_env("TONA_PROMPT_RAM_GB");
}

// P1-8: RoomBusy during interleaved prefill admission waits for room instead of failing the request.
void test_interleaved_prefill_waits_for_room(Harness& h) {
    tona::test::set_env("TONA_PREFILL_INTERLEAVE", "1");
    tona::test::set_env("TONA_AUTO_PREEMPT", "0");
    struct BusyOnceBackend : PreemptBackend {
        std::atomic<bool> block_next{false};
        std::atomic<int> blocked{0};
        using PreemptBackend::PreemptBackend;
        bool kv_reserve(int64_t) override {
            if (block_next.exchange(false)) return blocked++, false;
            return true;
        }
        int kv_blocker() const override { return 0; }
    };
    BusyOnceBackend be(2, VOCAB, 4096, false);
    be.chunk = 64;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    std::vector<int32_t> p1(400, 5), p2(400, 7), p3(400, 11);
    auto j1 = make_job(p1, 16, "main"), j2 = make_job(p2, 8, "main"), j3 = make_job(p3, 8, "main");
    std::atomic<bool> wave{false};
    be.on_forward = [&](int, int64_t) {
        if (!wave.exchange(true)) {
            be.block_next.store(true);
            eng.submit(j2), eng.submit(j3);
        }
    };
    eng.submit(j1);
    EXPECT(!collect(*j1).empty() && j1->error.empty());
    EXPECT(!collect(*j2).empty() && j2->error.empty());
    EXPECT(!collect(*j3).empty() && j3->error.empty());
    EXPECT(be.blocked.load() == 1);
    tona::test::unset_env("TONA_PREFILL_INTERLEAVE");
}

}  // namespace

int main() {
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    return tona::test::run("room", [] {
        Harness h;
        test_two_long_conversations_share_a_small_buffer(h);
        test_the_lower_priority_waits(h);
        test_turns_on_a_swapping_backend(h);
        test_no_turns_without_a_swap(h);
        test_a_failed_swap_leaves_a_defined_state(h);
        test_a_background_asker_parks_and_comes_back(h);
        test_a_parked_chat_comes_back_when_the_engine_is_idle(h);
        test_a_chat_cancelled_while_parked_ends(h);
        test_a_blocker_that_gives_nothing_back_ends_the_asker(h);
        test_background_does_not_drop_unkept_blocker(h);
        test_interleaved_prefill_waits_for_room(h);
    });
}
