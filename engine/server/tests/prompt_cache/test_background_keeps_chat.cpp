// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A background job (Lookback summary, title, memory) never costs the live conversation its state: with a RAM stash
// that refuses the conversation and no SSD it does not take the slot, and the next request of the chat reuses all of
// its prompt. Mock backend on the CPU, for every platform.
#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::server::Engine;
using tona::server::Generator;
using tona::server::Job;
using tona::test::TempDir;
using tona::test::lc::VOCAB;
using tona::test::lc::write_tiny_bolt;
using tona::test::preempt::PreemptBackend;

namespace {

struct EnvGuard {
    std::string key, old_val;
    bool had = false;
    EnvGuard(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) had = true, old_val = cur;
        if (v)
            tona::test::set_env(k, v);
        else
            tona::test::unset_env(k);
    }
    ~EnvGuard() {
        if (had)
            tona::test::set_env(key.c_str(), old_val.c_str());
        else
            tona::test::unset_env(key.c_str());
    }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
};

struct Harness {
    TempDir dir{"background-keeps-chat"};
    std::unique_ptr<tona::ModelBase> model;
    std::unique_ptr<tona::Tokenizer> tok;
    const tona::server::ChatFormat* chat = nullptr;
    Harness() {
        model = tona::load_model(write_tiny_bolt(dir, "tiny.gguf"));
        tok = std::make_unique<tona::Tokenizer>(model->gguf());
        chat = &tona::server::chat_format(model->chat_family());
    }
};

// A conversation longer than the smallest one worth stashing (CheckpointThresholds::stash_min)
std::vector<int32_t> conversation(size_t n, int32_t base) {
    std::vector<int32_t> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = base + static_cast<int32_t>((i * 7) % 5);
    return p;
}

std::shared_ptr<Job> job(std::vector<int32_t> prompt, bool idle) {
    auto j = std::make_shared<Job>();
    j->prompt = std::move(prompt);
    j->max_tokens = 4;
    j->smp.temperature = 0;
    j->idle = idle;
    j->role = idle ? "idle" : "main";
    return j;
}

// Submits and waits; the job is done (run, held or failed) when this returns
void run(Engine& eng, const std::shared_ptr<Job>& j) {
    eng.submit(j);
    std::unique_lock lk(j->mu);
    j->cv.wait_for(lk, std::chrono::seconds(30), [&] { return j->done; });
    EXPECT(j->done);
}

constexpr size_t kLong = 1300;

struct Result {
    size_t reused_by_repeat = 0;
    bool idle_held = false, idle_ran = false;
};

// The chat asks twice with the same prompt, with a background job between the two requests (or not)
Result chat_with_background(Harness& h, bool background, int n_seqs = 1) {
    PreemptBackend be(n_seqs, VOCAB, 4096, false);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    const std::vector<int32_t> chat_prompt = conversation(kLong, 3);
    auto first = job(chat_prompt, false);
    run(eng, first);
    Result r;
    if (background) {
        auto bg = job(conversation(400, 9), true);
        run(eng, bg);
        r.idle_held = bg->held;
        r.idle_ran = !bg->held && bg->error.empty();
    }
    auto again = job(chat_prompt, false);
    run(eng, again);
    r.reused_by_repeat = again->info.reused;
    return r;
}

// The RAM stash refuses everything (a budget of one kilobyte) and no SSD cache is on: the background job does not take
// the slot of the live conversation, and the repeat of the request reuses what the first one reused when no background
// job ran
void test_tiny_budget_keeps_the_conversation(Harness& h) {
    const EnvGuard ram("TONA_PROMPT_RAM_GB", "0.000001"), cache("TONA_PROMPT_CACHE", nullptr);
    const Result control = chat_with_background(h, false);
    const Result with_bg = chat_with_background(h, true);
    EXPECT(control.reused_by_repeat >= kLong - 8);
    EXPECT(with_bg.idle_held && !with_bg.idle_ran);
    EXPECT(with_bg.reused_by_repeat == control.reused_by_repeat);
}

// The default budget: the background job runs and the conversation comes back from the stash with the whole prompt
void test_default_budget_reuses_everything(Harness& h) {
    const EnvGuard ram("TONA_PROMPT_RAM_GB", nullptr), cache("TONA_PROMPT_CACHE", nullptr);
    const Result control = chat_with_background(h, false);
    const Result with_bg = chat_with_background(h, true);
    EXPECT(with_bg.idle_ran && !with_bg.idle_held);
    EXPECT(with_bg.reused_by_repeat >= control.reused_by_repeat);
}

// Another free slot takes the job, whatever the budget: Lookback keeps working
void test_free_slot_takes_the_job(Harness& h) {
    const EnvGuard ram("TONA_PROMPT_RAM_GB", "0.000001"), cache("TONA_PROMPT_CACHE", nullptr);
    const Result control = chat_with_background(h, false, 2);
    const Result with_bg = chat_with_background(h, true, 2);
    EXPECT(with_bg.idle_ran && !with_bg.idle_held);
    EXPECT(with_bg.reused_by_repeat == control.reused_by_repeat);
}

// The SSD cache takes the conversation when the RAM stash cannot: the job runs (the conversation goes to the file
// first, as the log line says)
void test_ssd_takes_the_conversation(Harness& h) {
    TempDir cache_dir("background-keeps-chat-ssd");
    const EnvGuard ram("TONA_PROMPT_RAM_GB", "0.000001"), cache("TONA_PROMPT_CACHE", cache_dir.path().string().c_str());
    const Result with_bg = chat_with_background(h, true);
    EXPECT(with_bg.idle_ran && !with_bg.idle_held);
}

// A held job runs later: once the conversation in the slot is gone (replaced by a short one that is not worth keeping),
// the same job runs
void test_held_job_runs_later(Harness& h) {
    const EnvGuard ram("TONA_PROMPT_RAM_GB", "0.000001"), cache("TONA_PROMPT_CACHE", nullptr);
    PreemptBackend be(1, VOCAB, 4096, false);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    run(eng, job(conversation(kLong, 3), false));
    auto held = job(conversation(400, 9), true);
    run(eng, held);
    EXPECT(held->held);
    run(eng, job(conversation(60, 11), false));  // the chat goes on with a short request in the same slot
    auto later = job(conversation(400, 9), true);
    run(eng, later);
    EXPECT(!later->held && later->error.empty());
}

int active_slots(const PreemptBackend& be, int n) {
    int c = 0;
    for (int i = 0; i < n; ++i) c += be.slot_active(i) ? 1 : 0;
    return c;
}

// With room for four chats, a chat and two side requests use two sequences, not three, and the chat keeps its slot
void test_side_requests_share_one_slot(Harness& h) {
    const EnvGuard ram("TONA_PROMPT_RAM_GB", nullptr), cache("TONA_PROMPT_CACHE", nullptr);
    PreemptBackend be(4, VOCAB, 4096, false);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    run(eng, job(conversation(kLong, 3), false));
    run(eng, job(conversation(60, 9), false));
    run(eng, job(conversation(70, 11), false));
    EXPECT(active_slots(be, 4) == 2);
    auto again = job(conversation(kLong, 3), false);
    run(eng, again);
    EXPECT(again->info.reused >= kLong - 8);
}

// A second chat of the same size still gets a slot of its own, and both come back whole
void test_second_chat_gets_its_own_slot(Harness& h) {
    const EnvGuard ram("TONA_PROMPT_RAM_GB", "0.000001"), cache("TONA_PROMPT_CACHE", nullptr);
    PreemptBackend be(4, VOCAB, 4096, false);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    run(eng, job(conversation(kLong, 3), false));
    run(eng, job(conversation(kLong, 9), false));
    EXPECT(active_slots(be, 4) == 2);
    auto a = job(conversation(kLong, 3), false), b = job(conversation(kLong, 9), false);
    run(eng, a);
    run(eng, b);
    EXPECT(a->info.reused >= kLong - 8 && b->info.reused >= kLong - 8);
}

// P1-1: two queued idle Lookback jobs longer than slice_floor must not bypass KeepRule via interleaved admission.
void test_idle_interleave_keeps_conversation(Harness& h) {
    const EnvGuard ram("TONA_PROMPT_RAM_GB", "0.000001"), cache("TONA_PROMPT_CACHE", nullptr);
    const EnvGuard interleave("TONA_PREFILL_INTERLEAVE", "1");
    PreemptBackend be(2, VOCAB, 4096, false);
    be.chunk = 64;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    const std::vector<int32_t> chat_prompt = conversation(kLong, 3);
    run(eng, job(chat_prompt, false));
    auto bg1 = job(conversation(400, 9), true);
    auto bg2 = job(conversation(420, 12), true);
    eng.submit(bg1);
    eng.submit(bg2);
    for (const auto& j : {bg1, bg2}) {
        std::unique_lock lk(j->mu);
        j->cv.wait_for(lk, std::chrono::seconds(30), [&] { return j->done; });
        EXPECT(j->done);
    }
    auto again = job(chat_prompt, false);
    run(eng, again);
    EXPECT(again->info.reused >= kLong - 8);
}

// P1-5: a conversation marked tona_store: false cannot be kept via SSD displacement, so background jobs hold back.
void test_nostore_blocks_ssd_keep(Harness& h) {
    TempDir cache_dir("background-keeps-chat-nostore");
    const EnvGuard ram("TONA_PROMPT_RAM_GB", "0.000001"), cache("TONA_PROMPT_CACHE", cache_dir.path().string().c_str());
    PreemptBackend be(1, VOCAB, 4096, false);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    const std::vector<int32_t> chat_prompt = conversation(kLong, 3);
    auto first = job(chat_prompt, false);
    first->mark.nostore = true;
    run(eng, first);
    auto bg = job(conversation(400, 9), true);
    run(eng, bg);
    EXPECT(bg->held && !bg->error.empty());
    auto again = job(chat_prompt, false);
    again->mark.nostore = true;
    run(eng, again);
    EXPECT(again->info.reused >= kLong - 8);
}

}  // namespace

int main() {
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    return tona::test::run("background_keeps_chat", [] {
        Harness h;
        test_tiny_budget_keeps_the_conversation(h);
        test_default_budget_reuses_everything(h);
        test_free_slot_takes_the_job(h);
        test_ssd_takes_the_conversation(h);
        test_held_job_runs_later(h);
        test_side_requests_share_one_slot(h);
        test_second_chat_gets_its_own_slot(h);
        test_idle_interleave_keeps_conversation(h);
        test_nostore_blocks_ssd_keep(h);
    });
}
