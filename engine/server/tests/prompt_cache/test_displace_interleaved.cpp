// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Issue #1644: a conversation that leaves its slot while the RAM stash refuses it is written to the SSD in pieces
// between the passes of the other running streams; only the request that needs the slot waits.
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/cache/chat_tags.h"
#include "server/engine.h"
#include "server/tests/prompt_cache/pieces_fixture.h"
#include "server/tests/scheduler/preempt_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using namespace tona::server;
using tona::test::lc::VOCAB;
using tona::test::preempt::PreemptBackend;
namespace fs = std::filesystem;

namespace {

struct EnvGuard {
    std::string key, old_val;
    bool had = false;
    EnvGuard(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) had = true, old_val = cur;
        tona::test::set_env(k, v);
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

// stderr of the scope as text
struct StderrCapture {
#ifdef _WIN32
    static int fd_dup(int fd) { return _dup(fd); }
    static int fd_dup2(int a, int b) { return _dup2(a, b); }
    static int fd_close(int fd) { return _close(fd); }
    static int file_fd(FILE* f) { return _fileno(f); }
#else
    static int fd_dup(int fd) { return ::dup(fd); }
    static int fd_dup2(int a, int b) { return ::dup2(a, b); }
    static int fd_close(int fd) { return ::close(fd); }
    static int file_fd(FILE* f) { return ::fileno(f); }
#endif
    int saved = fd_dup(2);
    std::string path;
    explicit StderrCapture(std::string p) : path(std::move(p)) {
        fflush(stderr);
        FILE* f = fopen(path.c_str(), "w");
        if (f != nullptr) {
            fd_dup2(file_fd(f), 2);
            fclose(f);
        }
    }
    std::string finish() const {
        fflush(stderr);
        fd_dup2(saved, 2);
        fd_close(saved);
        std::ifstream in(path);
        return {std::istreambuf_iterator<char>(in), {}};
    }
};

size_t count_files(const fs::path& dir, const char* ext) {
    size_t n = 0;
    for (const auto& f : fs::directory_iterator(dir))
        if (f.path().extension() == ext) ++n;
    return n;
}

// The largest file of `dir`: the file of the whole displaced conversation, not a checkpoint of its prefill
uintmax_t largest_file(const fs::path& dir) {
    uintmax_t n = 0;
    for (const auto& f : fs::directory_iterator(dir))
        if (f.path().extension() == ".bin") n = std::max(n, fs::file_size(f.path()));
    return n;
}

bool has(const std::string& text, const char* what) { return text.contains(what); }

// Tokens of a conversation: `base` tells them apart, the first token is the mark of the request in the order tests
std::vector<int32_t> prompt_of(size_t n, int32_t base) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = base + static_cast<int32_t>((i * 7) % 3);
    return out;
}

constexpr size_t kC = 30000, kD = 20000;  // the requests that follow; C is long enough to be kept itself
constexpr size_t kChat = 100000;          // rows of the displaced conversation: many pieces

std::shared_ptr<Job> make_job(std::vector<int32_t> prompt, int max_tok, const char* chat, bool nostore = false) {
    auto j = std::make_shared<Job>();
    j->prompt = std::move(prompt);
    j->max_tokens = max_tok;
    j->smp.temperature = 0;
    j->mark = ChatMark{{chat_tag(chat)}, nostore};
    return j;
}

bool wait_done(Job& j, double seconds = 30) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (std::chrono::steady_clock::now() < until) {
        {
            std::lock_guard lk(j.mu);
            if (j.done) return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

bool wait_until(const std::function<bool()>& f, double seconds = 30) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    while (std::chrono::steady_clock::now() < until && !f()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return f();
}

struct Harness {
    tona::test::TempDir tmp{"displace-interleaved"};
    std::unique_ptr<tona::ModelBase> model;
    std::unique_ptr<tona::Tokenizer> tok;
    const ChatFormat* chat = nullptr;
    Harness() {
        model = tona::load_model(tona::test::lc::write_tiny_bolt(tmp, "tiny.gguf"));
        tok = std::make_unique<tona::Tokenizer>(model->gguf());
        chat = &chat_format(model->chat_family());
    }
};

enum class Mode { plain, cancel_c, halt, nostore, two_waiters, slow };

struct Outcome {
    std::string log;
    size_t files = 0, tmp = 0, pieces = 0, passes_between = 0, reused = 0;
    uintmax_t largest = 0;
    bool c_done = false, c_ok = false, s_ok = true, c_before_d = true;
    std::string c_error;
};

// Stream S decodes in one slot, chat A sits in the other one. C needs a slot: A is displaced, the RAM stash refuses it
// (TONA_PROMPT_SLOTS=1) and the file goes in pieces. Events: 'R' a piece was read, 'F' a pass of any stream ended.
class EngineCase {
public:
    EngineCase(Harness& h, const char* name, Mode mode)
        : h_(h),
          name_(name),
          mode_(mode),
          dir_(h.tmp.path() / name),
          be_(2, VOCAB, 1 << 20, false),
          c_(make_job(prompt_of(kC, 200), 2, "chat-c")) {
        fs::create_directories(dir_);
        be_.chunk = 4096;
        be_.enable_pieces();
        be_.on_forward = [this](int, int64_t) {
            ++passes_;
            if (recording_) events_.push_back('F');
        };
        be_.on_prefill = [this](int, int n) {
            if (mode_ == Mode::slow)  // a measured prefill rate of 375,000 tokens/s: 100,000 tokens take 0.267 s
                slow_clock_ms_.store(
                    slow_clock_ms_.load(std::memory_order_relaxed) + static_cast<double>(n) * (1000.0 / 375000.0),
                    std::memory_order_relaxed);
        };
        be_.on_piece = [this] { on_piece(); };
    }

    Outcome run() {
        const EnvGuard g_disk("TONA_PROMPT_CACHE", dir_.string().c_str());
        const EnvGuard g_free("TONA_TEST_FREE_RAM_GB", std::to_string(tona::backend::transient_floor_gb() + 4).c_str());
        const EnvGuard g_slots("TONA_PROMPT_SLOTS", "1");
        const EnvGuard g_prio("TONA_PRIORITY", "balanced");
        const EnvGuard g_pre("TONA_AUTO_PREEMPT", "0");
        StderrCapture cap(dir_.string() + ".log");
        {
            Generator gen(*h_.model, be_, nullptr, *h_.tok, *h_.chat);
            gen_ = &gen;
            if (mode_ == Mode::slow)
                gen.set_slice_clock([this] { return slow_clock_ms_.load(std::memory_order_relaxed); });
            else
                gen.set_slice_clock(pieces_fixture::unmeasured_clock());
            eng_ = std::make_unique<Engine>(gen, *h_.tok);
            drive();
            eng_.reset();
            gen.flush_disk();
            gen_ = nullptr;
            out_.log = cap.finish();
        }
        return analyze();
    }

private:
    void on_piece() {
        if (!recording_) return;
        events_.push_back('R');
        if (mode_ == Mode::slow) std::this_thread::sleep_for(std::chrono::milliseconds(300));
        if (mode_ == Mode::cancel_c && be_.piece_reads == 3) c_->cancel = true;
        if (mode_ != Mode::halt) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if (be_.piece_reads != 3) return;
        {
            std::lock_guard lk(halt_mu_);
            hit_ = true;  // the test thread stops the engine while this piece is read
        }
        halt_cv_.notify_all();
        std::unique_lock lk(halt_mu_);
        halt_cv_.wait_for(lk, std::chrono::milliseconds(2000), [this] { return halt_requested_; });
    }

    void drive() {
        auto a = make_job(prompt_of(kChat, 100), 2, "chat-a", mode_ == Mode::nostore);
        eng_->submit(a);
        EXPECT(wait_done(*a));
        auto s = make_job(prompt_of(40, 400), 1 << 30, "chat-s");
        eng_->submit(s);
        EXPECT(wait_until([&] { return passes_ > 20; }));  // S decodes (counted on the engine thread, read here)
        recording_ = true;
        auto d = make_job(prompt_of(kD, 300), 2, "chat-d");
        eng_->submit(c_);
        if (mode_ == Mode::two_waiters) eng_->submit(d);
        if (mode_ == Mode::halt) {
            {
                std::unique_lock lk(halt_mu_);
                EXPECT(halt_cv_.wait_for(lk, std::chrono::seconds(30), [this] { return hit_; }));
                gen_->halt();
                halt_requested_ = true;
            }
            halt_cv_.notify_all();
            (void)eng_->halt();
            recording_ = false;
            return;
        }
        out_.c_done = wait_done(*c_);
        out_.c_ok = c_->error.empty() && c_->out_tokens == 2;
        out_.c_error = c_->error;
        if (mode_ == Mode::two_waiters) EXPECT(wait_done(*d));
        recording_ = false;
        s->cancel = true;
        EXPECT(wait_done(*s));
        out_.s_ok = s->error.empty();
        if (mode_ == Mode::cancel_c) EXPECT(wait_until([&] { return largest_file(dir_) >= kChat * 8; }));  // finished
        if (mode_ == Mode::plain) next_turn_of_a();
    }

    void next_turn_of_a() {
        auto a2 = make_job(prompt_of(kChat, 100), 2, "chat-a");
        a2->prompt.insert(a2->prompt.end(), 20, 11);
        eng_->submit(a2);
        EXPECT(wait_done(*a2));
        out_.reused = a2->info.reused;
    }

    Outcome analyze() {
        out_.pieces = static_cast<size_t>(be_.piece_reads.load());
        // The Request lines come in the order the requests ended: C before D
        const size_t at_c = out_.log.find("Request: 30000 prompt"), at_d = out_.log.find("Request: 20000 prompt");
        out_.c_before_d = at_c != std::string::npos && at_d != std::string::npos && at_c < at_d;
        size_t first = events_.size(), last = 0, reads = 0;
        for (size_t i = 0; i < events_.size(); ++i)
            if (events_[i] == 'R') first = std::min(first, i), last = i, ++reads;
        for (size_t i = first; reads > 0 && i < last; ++i) out_.passes_between += events_[i] == 'F';
        out_.files = count_files(dir_, ".bin"), out_.tmp = count_files(dir_, ".tmp"), out_.largest = largest_file(dir_);
        std::fprintf(stderr,
                     "[%s] piece reads %zu, passes between the first and the last %zu, files %zu tmp %zu largest %ju\n",
                     name_, reads, out_.passes_between, out_.files, out_.tmp, out_.largest);
        if (std::getenv("DISPLACE_LOG")) std::fputs(out_.log.c_str(), stderr);
        out_.pieces = reads;
        return out_;
    }

    Harness& h_;
    const char* name_;
    Mode mode_;
    fs::path dir_;
    PreemptBackend be_;
    std::shared_ptr<Job> c_;
    Generator* gen_ = nullptr;
    std::unique_ptr<Engine> eng_;
    std::vector<char> events_;
    std::mutex halt_mu_;
    std::condition_variable halt_cv_;
    bool hit_ = false, halt_requested_ = false;
    std::atomic<double> slow_clock_ms_{0.0};
    std::atomic<int> passes_{0};
    std::atomic<bool> recording_{false};
    Outcome out_;
};

Outcome run_case(Harness& h, const char* name, Mode mode) { return EngineCase(h, name, mode).run(); }

// Without an engine: chat A and chat B hold both slots, a stream is parked, C waits for the slot of A (file open, one
// piece per round). (1) A parked stream that resumes into A's slot: resume_stream's keep_current() finishes the file
// there, it is not given up and not lost. (2) A warm-up that ends on another slot does not drop the file.
void test_generator_level(Harness& h, bool resume) {
    const fs::path dir = h.tmp.path() / (resume ? "gen-resume" : "gen-warm");
    fs::create_directories(dir);
    const EnvGuard g_disk("TONA_PROMPT_CACHE", dir.string().c_str());
    const EnvGuard g_free("TONA_TEST_FREE_RAM_GB", std::to_string(tona::backend::transient_floor_gb() + 4).c_str());
    const EnvGuard g_slots("TONA_PROMPT_SLOTS", "1");
    const EnvGuard g_prio("TONA_PRIORITY", "balanced");
    constexpr size_t kA = 50000;
    PreemptBackend be(2, VOCAB, 1 << 20, false);
    be.chunk = 4096;
    be.enable_pieces();
    StderrCapture cap(dir.string() + ".log");
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock(pieces_fixture::unmeasured_clock());
    const auto answer = [&](const std::vector<int32_t>& p, const char* chat, const std::vector<int>& busy) {
        gen.chat.next = ChatMark{{chat_tag(chat)}, false};
        gen.select_slot(p, busy);
        gen.prefill(p);
        gen.generate(2, [](int32_t) { return true; });
    };
    const std::vector<int32_t> pa = prompt_of(kA, 100), pb = prompt_of(kA, 150), pc = prompt_of(5000, 200);
    answer(pa, "chat-a", {});
    gen.select_slot(prompt_of(40, 400), {0});
    gen.prefill(prompt_of(40, 400));
    auto st = gen.begin(100, [](int32_t) { return true; });
    gen.advance({st.get()});
    ParkedSnap parked;
    EXPECT(gen.park_stream(*st, parked));
    answer(pb, "chat-b", {0});  // the slot the stream left
    EXPECT(gen.wait_for_displacement(pc, {}) == Generator::Displace::Wait);
    EXPECT(gen.pieces_open());
    if (resume) {
        EXPECT(gen.resume_stream(*st, parked, {}));
        EXPECT(st->slot == 0 && !gen.pieces_open());  // the file ended inside resume_stream, before the rows went
    } else {
        gen.select_slot(prompt_of(3000, 500), {0});  // a warm-up on the other slot while C waits
        (void)gen.prefill_warm(prompt_of(3000, 500), [] { return false; });
        while (gen.pieces_open()) gen.pieces_pump(true);  // the file of the waiting request is finished, not replaced
    }
    gen.flush_disk();
    const std::string log = cap.finish();
    // The warm-up displaces chat B on the other slot: A's file ends first, then B's is written (never lost)
    EXPECT(largest_file(dir) >= kA * 8 && count_files(dir, ".tmp") == 0);
    EXPECT(!resume || has(log, "saved to the SSD instead"));
    auto next = pa;
    next.insert(next.end(), 20, 11);
    gen.chat.next = ChatMark{{chat_tag("chat-a")}, false};
    gen.select_slot(next, {});
    EXPECT(gen.prefill(next).reused == kA);  // A comes back from its file
    if (resume) return;
    next = pb;
    next.insert(next.end(), 20, 11);
    gen.chat.next = ChatMark{{chat_tag("chat-b")}, false};
    gen.select_slot(next, {});
    EXPECT(gen.prefill(next).reused == kA);  // and B, which the warm-up displaced
}

// Both slots hold a chat (A, B) and the RAM refuses both. C1 waits for A's file; C2 would displace B meanwhile: it
// waits until A's file is complete (`blocking` = false), or takes B's slot on the blocking path, which finishes A's
// file first (`blocking` = true). Either way both chats come back from their files.
void test_second_displacement(Harness& h, bool blocking) {
    const fs::path dir = h.tmp.path() / (blocking ? "second-blocking" : "second-waits");
    fs::create_directories(dir);
    const EnvGuard g_disk("TONA_PROMPT_CACHE", dir.string().c_str());
    const EnvGuard g_free("TONA_TEST_FREE_RAM_GB", std::to_string(tona::backend::transient_floor_gb() + 4).c_str());
    const EnvGuard g_slots("TONA_PROMPT_SLOTS", "1");
    const EnvGuard g_prio("TONA_PRIORITY", "balanced");
    constexpr size_t kA = 50000;
    PreemptBackend be(2, VOCAB, 1 << 20, false);
    be.chunk = 4096;
    be.enable_pieces();
    Generator gen(*h.model, be, nullptr, *h.tok, *h.chat);
    gen.set_slice_clock(pieces_fixture::unmeasured_clock());
    const auto answer = [&](const std::vector<int32_t>& p, const char* chat, const std::vector<int>& busy) {
        gen.chat.next = ChatMark{{chat_tag(chat)}, false};
        gen.select_slot(p, busy);
        gen.prefill(p);
        gen.generate(2, [](int32_t) { return true; });
    };
    const std::vector<int32_t> pa = prompt_of(kA, 100), pb = prompt_of(kA, 150), pc = prompt_of(5000, 200);
    answer(pa, "chat-a", {});
    answer(pb, "chat-b", {0});
    EXPECT(gen.wait_for_displacement(pc, {}) == Generator::Displace::Wait);   // A's file is open
    EXPECT(gen.wait_for_displacement(pc, {0}) == Generator::Displace::Wait);  // B waits for it, no second file
    if (blocking) {
        gen.chat.next = ChatMark{{chat_tag("chat-c")}, false};
        gen.select_slot(pc, {0});  // takes B's slot: A's file ends first, then B is written
        gen.prefill(pc);
    } else {
        while (gen.pieces_open()) gen.pieces_pump(true);
        EXPECT(gen.wait_for_displacement(pc, {0}) == Generator::Displace::Wait);  // now B's file
        while (gen.pieces_open()) gen.pieces_pump(true);
        EXPECT(gen.wait_for_displacement(pc, {0}) == Generator::Displace::Go);
    }
    gen.flush_disk();
    EXPECT(count_files(dir, ".bin") >= 2 && count_files(dir, ".tmp") == 0);
    for (const auto& [base, chat] : {std::pair{&pa, "chat-a"}, std::pair{&pb, "chat-b"}}) {
        auto next = *base;
        next.insert(next.end(), 20, 11);
        gen.chat.next = ChatMark{{chat_tag(chat)}, false};
        gen.select_slot(next, {});
        EXPECT(gen.prefill(next).reused == kA);  // each chat comes back from its file
    }
}

void test_plain_and_cancel(Harness& h) {
    // Stream S decodes between the pieces, C is answered after the file, the next turn of A comes from the file
    const Outcome p = run_case(h, "plain", Mode::plain);
    EXPECT(p.c_done && p.c_ok && p.s_ok);
    EXPECT(p.pieces >= 3);
    EXPECT(p.passes_between + 1 >= p.pieces);  // at least one pass of S between two pieces
    EXPECT(p.largest >= kChat * 8 && p.tmp == 0);
    EXPECT(p.reused == kChat);
    // C is cancelled while it waits: the file is still finished, S goes on, nothing half is left
    const Outcome c = run_case(h, "cancel", Mode::cancel_c);
    EXPECT(c.c_done && c.c_error == "cancelled" && c.s_ok);
    EXPECT(c.largest >= kChat * 8 && c.tmp == 0);
}

void test_halt_and_nostore(Harness& h) {
    // The engine stops during the write: no file and no .tmp
    const Outcome t = run_case(h, "halt", Mode::halt);
    EXPECT(t.files == 0 && t.tmp == 0);
    // Saving is switched off for A: no file, and C does not wait for one
    const Outcome n = run_case(h, "nostore", Mode::nostore);
    EXPECT(n.c_done && n.c_ok && n.files == 0 && n.tmp == 0 && n.pieces == 0);
}

void test_order_and_slow(Harness& h) {
    // Two requests wait: they run in the order they came
    const Outcome w = run_case(h, "two", Mode::two_waiters);
    EXPECT(w.c_done && w.c_ok && w.s_ok && w.c_before_d && w.tmp == 0);
    // A slow writer: the request waits no longer than computing the tokens again, then goes without the file
    const Outcome sl = run_case(h, "slow", Mode::slow);
    EXPECT(sl.c_done && sl.c_ok && sl.s_ok && sl.files == 0 && sl.tmp == 0);
    EXPECT(has(sl.log, "not saved") || has(sl.log, "not written"));
}

}  // namespace

int main() {
    // The stash reserve is min(policy, 20% of the RAM) and read once per process: on a machine under about 25 GB it is
    // below the free RAM the cases set (transient floor + 4 GB), the stash would take the conversation whole and no
    // piece would be written. A reserve no machine has makes the stash refuse on every machine
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "100");
    return tona::test::run("test_displace_interleaved", [] {
        Harness h;
        test_plain_and_cancel(h);
        test_halt_and_nostore(h);
        test_order_and_slow(h);
        test_generator_level(h, true);
        test_generator_level(h, false);
        test_second_displacement(h, false);
        test_second_displacement(h, true);
    });
}
