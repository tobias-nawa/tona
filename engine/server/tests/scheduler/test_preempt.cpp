// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Stage 2c (#32) unit tests: auto-preemption stash/SSD, MTP drain, SuffixIndex, SSE parked keepalive, kill-switch.
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/engine.h"
#include "server/routes/http_util.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace std::chrono_literals;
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
};

struct Harness {
    TempDir dir;
    std::unique_ptr<tona::ModelBase> model;
    std::unique_ptr<tona::Tokenizer> tok;
    const tona::server::ChatFormat* chat = nullptr;

    Harness() : dir("preempt") {
        const std::string path = write_tiny_bolt(dir, "tiny.gguf");
        model = tona::load_model(path);
        tok = std::make_unique<tona::Tokenizer>(model->gguf());
        chat = &tona::server::chat_format(model->chat_family());
    }
};

std::shared_ptr<Job> make_job(std::vector<int32_t> prompt, int max_tok, const std::string& role = "main") {
    auto j = std::make_shared<Job>();
    j->prompt = std::move(prompt);
    j->max_tokens = max_tok;
    j->smp.temperature = 0;
    j->role = role;
    return j;
}

bool job_done(Job& j) {
    std::lock_guard lk(j.mu);
    return j.done;
}

std::string collect_job(Job& j, std::atomic<int>* parked_pings = nullptr) {
    std::string out;
    tona::server::drain(
        j, [&](const std::string& s) { return out += s, true; }, [] { return true; },
        [&] {
            if (parked_pings) parked_pings->fetch_add(1);
            return true;
        });
    return out;
}

std::string run_solo(Harness& h, const std::vector<int32_t>& prompt, int max_tok, bool mtp = true) {
    EnvGuard g_pre("TONA_AUTO_PREEMPT", "0");
    PreemptBackend be(1, VOCAB, 128, mtp);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto j = make_job(prompt, max_tok);
    eng.submit(j);
    const std::string out = collect_job(*j);
    EXPECT(j->error.empty());
    return out;
}

// 1. N > n_seqs concurrent jobs round-robin preempt and produce 100% bit-identical output vs unparked solo runs
void test_round_robin_bit_identical(Harness& h) {
    const std::vector<std::vector<int32_t>> prompts = {
        {1, 2, 3, 4},
        {2, 4, 6, 8},
        {3, 5, 7, 9},
        {4, 1, 8, 2},
    };
    std::vector<std::string> expected;
    expected.reserve(prompts.size());
    for (const auto& p : prompts) expected.push_back(run_solo(h, p, 24));

    EnvGuard g_pre("TONA_AUTO_PREEMPT", "1");
    EnvGuard g_q("TONA_PREEMPT_QUANTUM_MS", "0");
    EnvGuard g_ping("TONA_PARKED_PING_MS", "10");
    PreemptBackend be(2, VOCAB, 128, true);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);

    std::vector<std::shared_ptr<Job>> jobs;
    jobs.reserve(prompts.size());
    for (const auto& p : prompts) jobs.push_back(make_job(p, 24, "main"));
    for (const auto& j : jobs) eng.submit(j);

    std::vector<std::string> got(jobs.size());
    std::vector<std::thread> readers;
    readers.reserve(jobs.size());
    for (size_t i = 0; i < jobs.size(); i++) readers.emplace_back([&, i] { got[i] = collect_job(*jobs[i]); });
    for (auto& t : readers) t.join();

    for (size_t i = 0; i < jobs.size(); i++) {
        EXPECT(jobs[i]->error.empty());
        EXPECT(got[i] == expected[i]);
    }
    EXPECT(be.stash_calls.load() > 0);
    EXPECT(be.unstash_calls.load() > 0);
    EXPECT(be.deactivate_calls.load() > 0);
    EXPECT(be.mtp_drain_calls.load() > 0);
    EXPECT(be.mtp_dirty_on_stash.load() == 0);
    EXPECT(eng.status()["engine"]["parked"] == 0);
}

// 2. Higher-priority auxiliary request immediately preempts subagent even with large quantum
void test_priority_preemption(Harness& h) {
    const std::vector<int32_t> p_sub = {1, 3, 5, 7};
    const std::vector<int32_t> p_aux = {9, 8, 7, 6};
    const std::string exp_sub = run_solo(h, p_sub, 20);
    const std::string exp_aux = run_solo(h, p_aux, 10);

    EnvGuard g_pre("TONA_AUTO_PREEMPT", "1");
    EnvGuard g_q("TONA_PREEMPT_QUANTUM_MS", "60000");
    EnvGuard g_ping("TONA_PARKED_PING_MS", "10");
    PreemptBackend be(1, VOCAB, 128, true);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);

    auto j_sub = make_job(p_sub, 20, "subagent");
    auto j_aux = make_job(p_aux, 10, "auxiliary");
    std::atomic<bool> submitted_aux{false};
    std::atomic<bool> saw_parked_status{false};
    std::atomic<bool> aux_done_before_sub_resumed{false};
    std::atomic<int> sub_pings{0};

    be.on_forward = [&](int, int64_t pos) {
        if (!submitted_aux.load() && pos >= 6) {
            submitted_aux = true;
            eng.submit(j_aux);
        } else if (submitted_aux.load() && !saw_parked_status.load()) {
            const auto st = eng.status();
            if (st["engine"]["parked"].get<int>() > 0) {
                saw_parked_status = true;
                for (int i = 0; i < 400 && sub_pings.load() < 1; i++) std::this_thread::sleep_for(5ms);
            }
        } else if (be.unstash_calls.load() >= 1 && job_done(*j_aux)) {
            aux_done_before_sub_resumed = true;
        }
    };

    eng.submit(j_sub);
    std::string out_sub, out_aux;
    std::thread t_sub([&] { out_sub = collect_job(*j_sub, &sub_pings); });
    std::thread t_aux([&] { out_aux = collect_job(*j_aux); });
    t_sub.join();
    t_aux.join();

    EXPECT(out_sub == exp_sub);
    EXPECT(out_aux == exp_aux);
    EXPECT(aux_done_before_sub_resumed.load());
    EXPECT(be.stash_calls.load() >= 1);
    EXPECT(be.unstash_calls.load() >= 1);
    EXPECT(be.mtp_dirty_on_stash.load() == 0);
    EXPECT(saw_parked_status.load());
    EXPECT(sub_pings.load() >= 1);
}

// 3. SuffixIndex moves with Stream across park/resume and slot change
void test_suffix_preserved_across_park(Harness& h) {
    // Prompt ends with the same 8-token pattern that appeared earlier, followed by tokens {7, 8, 9}
    const std::vector<int32_t> pattern = {1, 2, 3, 4, 5, 6, 1, 2};
    std::vector<int32_t> prompt = pattern;
    prompt.insert(prompt.end(), {7, 8, 9, 0});
    prompt.insert(prompt.end(), pattern.begin(), pattern.end());
    // Rule emits 7, 8, 9 whenever history ends with pattern, matching the suffix draft
    auto rule = [&](const std::vector<int32_t>& hist, uint64_t) -> int32_t {
        if (hist.size() >= 8 && std::equal(pattern.begin(), pattern.end(), hist.end() - 8)) return 7;
        if (!hist.empty() && hist.back() == 7) return 8;
        if (!hist.empty() && hist.back() == 8) return 9;
        return 1;
    };

    EnvGuard g_sfx("TONA_SUFFIX_MIN", "4");
    PreemptBackend be(2, VOCAB, 128, false);
    be.token_rule = rule;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);

    // Run on slot 1, park from slot 1, overwrite slot 1 with another prompt, resume on slot 0
    gen.select_slot(prompt, {0});
    EXPECT(be.slot() == 1);
    gen.prefill(prompt);
    std::vector<int32_t> out_parked;
    auto st = gen.begin(8, [&](int32_t t) {
        out_parked.push_back(t);
        return true;
    });
    gen.advance({st.get()});
    tona::server::ParkedSnap snap;
    EXPECT(gen.park_stream(*st, snap));
    EXPECT(st->slot == -1);
    EXPECT(!be.slot_active(1));

    // Occupy slot 1 with unrelated tokens so resume must land on slot 0
    gen.select_slot({9, 9, 9, 9}, {0});
    gen.prefill({9, 9, 9, 9});
    EXPECT(gen.resume_stream(*st, snap, {1}));
    EXPECT(st->slot == 0);
    while (!st->done) gen.advance({st.get()});

    // Compare against unparked run with the same rule
    PreemptBackend be_ref(1, VOCAB, 128, false);
    be_ref.token_rule = rule;
    Generator gen_ref(*h.model, be_ref, nullptr, *h.tok, *h.chat);
    gen_ref.select_slot(prompt, {});
    gen_ref.prefill(prompt);
    std::vector<int32_t> out_ref;
    gen_ref.generate(8, [&](int32_t t) {
        out_ref.push_back(t);
        return true;
    });

    EXPECT(out_parked == out_ref);
    EXPECT(gen.suffix_passes() > 0);
}

// 4a. SSD spill fallback (TONA_PROMPT_RAM_GB=0) + resume is bit-identical and deletes temp .park file
void test_ssd_spill_and_resume(Harness& h) {
    TempDir cache_dir("preempt-ssd");
    EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0");
    EnvGuard g_disk("TONA_PROMPT_CACHE", cache_dir.path().string().c_str());

    const std::vector<int32_t> p_a = {2, 3, 4, 5};
    const std::string exp_a = run_solo(h, p_a, 14);
    PreemptBackend be(2, VOCAB, 128, true);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.select_slot(p_a, {0});
    gen.prefill(p_a);
    std::string got;
    auto st = gen.begin(14, [&](int32_t t) {
        got += h.tok->decode(t);
        return true;
    });
    gen.advance({st.get()});
    tona::server::ParkedSnap snap;
    EXPECT(gen.park_stream(*st, snap));
    EXPECT(snap.on_disk());
    const std::string park_file = snap.disk_path;
    EXPECT(std::filesystem::exists(park_file));
    EXPECT(gen.resume_stream(*st, snap, {}));
    EXPECT(!std::filesystem::exists(park_file));
    while (!st->done) gen.advance({st.get()});
    EXPECT(got == exp_a);
}

// 4b. Parked client disconnect cancels cleanly and removes SSD .park file without leaking stash buffers
void test_parked_disconnect_cleanup(Harness& h) {
    TempDir cache_dir("preempt-disc");
    EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0");
    EnvGuard g_disk("TONA_PROMPT_CACHE", cache_dir.path().string().c_str());
    EnvGuard g_pre("TONA_AUTO_PREEMPT", "1");
    EnvGuard g_q("TONA_PREEMPT_QUANTUM_MS", "60000");

    PreemptBackend be(1, VOCAB, 128, true);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);

    auto j_sub = make_job({1, 2, 3, 4}, 24, "subagent");
    auto j_aux = make_job({5, 6, 7, 8}, 16, "auxiliary");
    std::atomic<bool> sent_aux{false};
    std::atomic<bool> cancelled_sub{false};
    be.on_forward = [&](int, int64_t pos) {
        if (!sent_aux.load() && pos >= 6) {
            sent_aux = true;
            eng.submit(j_aux);
        } else if (sent_aux.load() && !cancelled_sub.load() && j_sub->live_state.load() == 3) {
            cancelled_sub = true;
            j_sub->cancel = true;
        }
    };
    eng.submit(j_sub);
    const std::string out_aux = collect_job(*j_aux);
    (void)collect_job(*j_sub);
    EXPECT(!out_aux.empty());
    EXPECT(j_sub->done);
    EXPECT(j_sub->cancel);
    EXPECT(eng.status()["engine"]["parked"] == 0);
    int park_files = 0;
    for (const auto& entry : std::filesystem::directory_iterator(cache_dir.path()))
        if (entry.path().extension() == ".park") park_files++;
    EXPECT(park_files == 0);
}

// 4c. CopyStalled during park_stream leaves active stream intact and returns false
void test_park_copy_stalled(Harness& h) {
    const std::vector<int32_t> p_a = {2, 3, 4, 5};
    const std::string exp_a = run_solo(h, p_a, 14);
    PreemptBackend be(1, VOCAB, 128, true);
    be.fail_next_stash = true;
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.select_slot(p_a, {});
    gen.prefill(p_a);
    std::string got;
    auto st = gen.begin(14, [&](int32_t t) {
        got += h.tok->decode(t);
        return true;
    });
    gen.advance({st.get()});
    tona::server::ParkedSnap snap;
    EXPECT(!gen.park_stream(*st, snap));
    EXPECT(st->slot == 0);
    while (!st->done) gen.advance({st.get()});
    EXPECT(got == exp_a);
}

// 5. Kill-switch TONA_AUTO_PREEMPT=0 disables preemption completely
void test_kill_switch_off(Harness& h) {
    EnvGuard g_pre("TONA_AUTO_PREEMPT", "0");
    EnvGuard g_q("TONA_PREEMPT_QUANTUM_MS", "0");
    PreemptBackend be(1, VOCAB, 128, true);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);

    auto j_sub = make_job({1, 3, 5, 7}, 16, "subagent");
    auto j_aux = make_job({9, 8, 7, 6}, 8, "auxiliary");
    std::atomic<bool> sent_aux{false};
    std::atomic<bool> aux_started_after_sub{false};
    be.on_forward = [&](int, int64_t pos) {
        if (!sent_aux.load() && pos >= 6) {
            sent_aux = true;
            eng.submit(j_aux);
        } else if (j_aux->live_state.load() == 2 && job_done(*j_sub)) {
            aux_started_after_sub = true;
        }
    };
    eng.submit(j_sub);
    std::thread t1([&] { (void)collect_job(*j_sub); });
    std::thread t2([&] { (void)collect_job(*j_aux); });
    t1.join();
    t2.join();

    EXPECT(be.stash_calls.load() == 0);
    EXPECT(aux_started_after_sub.load());
}

// 6. Corrupt SSD .park file and unstash stall fail cleanly without leaving parked residue
void test_resume_failures(Harness& h) {
    TempDir cache_dir("preempt-bad");
    EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0");
    EnvGuard g_disk("TONA_PROMPT_CACHE", cache_dir.path().string().c_str());

    PreemptBackend be_disk(2, VOCAB, 128, true);
    Generator gen_disk(*h.model, be_disk, nullptr, *h.tok, *h.chat);
    gen_disk.select_slot({2, 3, 4, 5}, {0});
    gen_disk.prefill({2, 3, 4, 5});
    auto st = gen_disk.begin(8, [](int32_t) { return true; });
    gen_disk.advance({st.get()});
    tona::server::ParkedSnap snap;
    EXPECT(gen_disk.park_stream(*st, snap));
    EXPECT(snap.on_disk());
    {
        std::ofstream corrupt(snap.disk_path, std::ios::binary | std::ios::trunc);
        corrupt << "bad";
    }
    bool threw = false;
    try {
        (void)gen_disk.resume_stream(*st, snap, {});
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT(threw && snap.empty());

    // Engine resume stall reports error to parked job
    EnvGuard g_ram1("TONA_PROMPT_RAM_GB", "1");
    EnvGuard g_pre("TONA_AUTO_PREEMPT", "1");
    EnvGuard g_q("TONA_PREEMPT_QUANTUM_MS", "60000");
    PreemptBackend be(1, VOCAB, 128, true);
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    Engine eng(gen, *h.tok);
    auto j_sub = make_job({1, 3, 5, 7}, 16, "subagent");
    auto j_aux = make_job({9, 8, 7, 6}, 8, "auxiliary");
    std::atomic<bool> sent_aux{false};
    be.on_forward = [&](int, int64_t pos) {
        if (!sent_aux.load() && pos >= 6) {
            sent_aux = true;
            be.fail_next_unstash = true;
            eng.submit(j_aux);
        }
    };
    eng.submit(j_sub);
    (void)collect_job(*j_aux);
    (void)collect_job(*j_sub);
    EXPECT(j_aux->error.empty());
    EXPECT(j_sub->error == "injected unstash stall");
}

// Ephemeral trailing generation-prompt suffix (e.g. Kolibri thinking-off <think>\n\n</think>\n\n):
// Generator saves its restore point right before the suffix so turns 2 and 3 reuse the cached prefix bit-identically.
void test_ephemeral_suffix_prefix_reuse(Harness& h) {
    const std::string suf_text = "<|im_end|><|im_end|>";
    struct EphemeralFormat final : tona::server::ChatFormat {
        const tona::server::ChatFormat& base;
        std::string suf;
        EphemeralFormat(const tona::server::ChatFormat& b, std::string s) : base(b), suf(std::move(s)) {}
        std::vector<tona::server::ChatPiece> render_pieces(const std::vector<tona::server::Message>& m,
                                                           const tona::server::json& t, bool th,
                                                           const std::string& e) const override {
            return base.render_pieces(m, t, th, e);
        }
        std::unique_ptr<tona::server::OutputParser> make_parser(bool th, const tona::server::json& t) const override {
            return base.make_parser(th, t);
        }
        std::string_view turn_start() const override { return base.turn_start(); }
        std::vector<std::string_view> stop_texts() const override { return base.stop_texts(); }
        std::string_view think_end() const override { return base.think_end(); }
        std::string think_close(bool w) const override { return base.think_close(w); }
        std::string_view ephemeral_suffix() const override { return suf; }
    } fmt(*h.chat, suf_text);

    const std::vector<int32_t> suf = h.tok->encode(suf_text, true);
    EXPECT(suf.size() == 2);
    std::vector<int32_t> t1 = {1, 2, 3, 4, 5, 6, 7, 8};
    const size_t p1 = t1.size();
    t1.insert(t1.end(), suf.begin(), suf.end());
    std::vector<int32_t> t2(t1.begin(), t1.begin() + (ptrdiff_t)p1);
    t2.insert(t2.end(), {9, 1, 2, 3, 4});
    const size_t p2 = t2.size();
    t2.insert(t2.end(), suf.begin(), suf.end());
    std::vector<int32_t> t3(t2.begin(), t2.begin() + (ptrdiff_t)p2);
    t3.insert(t3.end(), {5, 6, 7, 8});
    t3.insert(t3.end(), suf.begin(), suf.end());

    PreemptBackend be(1, VOCAB, 128, false);
    Generator gen(*h.model, be, nullptr, *h.tok, fmt);
    const auto i1 = gen.prefill(t1);
    EXPECT(i1.reused == 0 && be.snap_tokens().size() == p1);
    std::vector<int32_t> out1;
    gen.generate(4, [&](int32_t tok) { return out1.push_back(tok), true; });
    const auto i2 = gen.prefill(t2);
    EXPECT(i2.reused == p1 && be.snap_tokens().size() == p2);
    const auto i3 = gen.prefill(t3);
    EXPECT(i3.reused == p2);
    std::vector<int32_t> cached_out;
    gen.generate(6, [&](int32_t tok) { return cached_out.push_back(tok), true; });

    PreemptBackend fresh_be(1, VOCAB, 128, false);
    Generator fresh_gen(*h.model, fresh_be, nullptr, *h.tok, fmt);
    const auto i_fresh = fresh_gen.prefill(t3);
    EXPECT(i_fresh.reused == 0);
    std::vector<int32_t> fresh_out;
    fresh_gen.generate(6, [&](int32_t tok) { return fresh_out.push_back(tok), true; });
    EXPECT(cached_out == fresh_out);
}

}  // namespace

int main() {
    // CI runners (e.g. macOS 14 GB) often have < 8 GB free RAM; disable production reserve for mock stash tests
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "0");
    return tona::test::run("test_preempt", [] {
        Harness h;
        test_round_robin_bit_identical(h);
        test_priority_preemption(h);
        test_suffix_preserved_across_park(h);
        test_ssd_spill_and_resume(h);
        test_parked_disconnect_cleanup(h);
        test_park_copy_stalled(h);
        test_kill_switch_off(h);
        test_resume_failures(h);
        test_ephemeral_suffix_prefix_reuse(h);
    });
}
