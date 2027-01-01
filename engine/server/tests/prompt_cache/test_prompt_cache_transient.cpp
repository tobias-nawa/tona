// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Issue #1644: a conversation that does not fit the RAM stash still reaches the SSD through a transient snapshot.
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/cache/chat_tags.h"
#include "server/cache/checkpoint_policy.h"
#include "server/engine.h"
#include "server/tests/prompt_cache/pieces_fixture.h"
#include "testing/lilicorr_fixture.h"
#include "testing/recovery_backend.h"
#include "testing/test_support.h"

using tona::test::RecoveryBackend;
using namespace tona::server;
namespace fs = std::filesystem;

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

size_t count_of(const std::string& text, const std::string& what) {
    size_t n = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) ++n;
    return n;
}

size_t count_files(const fs::path& dir, const char* ext) {
    size_t n = 0;
    for (const auto& f : fs::directory_iterator(dir))
        if (f.path().extension() == ext) ++n;
    return n;
}

std::vector<int32_t> make_prompt(size_t n) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = 10 + static_cast<int32_t>((i * 5) % 4);
    return out;
}

// Free RAM as the test machine's floor plus `extra_gb`: the floor is a formula of its total RAM
std::string free_gb_text(double extra_gb) { return std::to_string(tona::backend::transient_floor_gb() + extra_gb); }

struct Setup {
    EnvGuard priority{"TONA_PRIORITY", "balanced"};
};

void warm_once(const tona::ModelBase& model, const tona::Tokenizer& tok, const tona::server::ChatFormat& chat,
               const std::vector<int32_t>& prompt) {
    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    Generator gen(model, be, nullptr, tok, chat);
    gen.set_slice_clock(pieces_fixture::unmeasured_clock());
    gen.prefill_warm(prompt, [] { return false; });
    gen.flush_disk();
}

struct Env {
    const tona::ModelBase& model;
    const tona::Tokenizer& tok;
    const tona::server::ChatFormat& chat;
};

// The stash does not fit but the floor allows it: one file, nothing in the stash, no temp file; restart reuses it;
// a file of another KV format is refused
void test_floor_allows_and_restart(const fs::path& base, const Env& e) {
    const fs::path dir = base / "floor";
    fs::create_directories(dir);
    const Setup setup;
    const EnvGuard g_disk("TONA_PROMPT_CACHE", dir.string().c_str());
    const EnvGuard g_free("TONA_TEST_FREE_RAM_GB", free_gb_text(0.5).c_str());
    const auto prompt = make_prompt(3000);
    {
        RecoveryBackend be(tona::test::lc::VOCAB, 4096);
        Generator gen(e.model, be, nullptr, e.tok, e.chat);
        gen.set_slice_clock(pieces_fixture::unmeasured_clock());
        gen.prefill_warm(prompt, [] { return false; });
        gen.flush_disk();
        EXPECT(gen.stashed() == 0 && gen.on_disk() == 1);
    }
    EXPECT(count_files(dir, ".bin") == 1 && count_files(dir, ".tmp") == 0);
    auto longer = prompt;
    longer.insert(longer.end(), 20, 11);
    {
        RecoveryBackend be(tona::test::lc::VOCAB, 4096, 128);  // another KV row size
        Generator gen(e.model, be, nullptr, e.tok, e.chat);
        gen.set_slice_clock(pieces_fixture::unmeasured_clock());
        const PrefillInfo info = gen.prefill(longer);
        EXPECT(info.reused == 0 && info.disk_ms == 0.0);
    }
    warm_once(e.model, e.tok, e.chat, prompt);  // the refused file was deleted: written again
    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    Generator gen(e.model, be, nullptr, e.tok, e.chat);
    gen.set_slice_clock(pieces_fixture::unmeasured_clock());
    EXPECT(gen.on_disk() == 1);
    const PrefillInfo info = gen.prefill(longer);
    EXPECT(info.reused == prompt.size() && info.disk_ms > 0.0);
}

// Neither the stash nor the floor: no file, one log line however many conversations follow
void test_nothing_fits(const fs::path& base, const Env& e) {
    const fs::path dir = base / "none";
    fs::create_directories(dir);
    const Setup setup;
    const EnvGuard g_disk("TONA_PROMPT_CACHE", dir.string().c_str());
    const EnvGuard g_free("TONA_TEST_FREE_RAM_GB", std::to_string(tona::backend::transient_floor_gb() * 0.5).c_str());
    StderrCapture cap((base / "none.log").string());
    {
        RecoveryBackend be(tona::test::lc::VOCAB, 4096);
        Generator gen(e.model, be, nullptr, e.tok, e.chat);
        gen.set_slice_clock(pieces_fixture::unmeasured_clock());
        gen.prefill_warm(make_prompt(3000), [] { return false; });
        gen.prefill_warm(make_prompt(3400), [] { return false; });
        gen.flush_disk();
    }
    const std::string log = cap.finish();
    EXPECT(count_files(dir, ".bin") == 0 && count_files(dir, ".tmp") == 0);
    EXPECT(count_of(log, "not written to the SSD") == 1);
}

// A write that fails leaves no file and no temp file, and frees the single place for the next one
void test_failed_write_leaves_nothing(const fs::path& base) {
#ifdef _WIN32
    // The failure comes from taking write permission off the folder; on Windows fs::permissions only sets the
    // read-only attribute of the folder, which does not stop a file from being created inside it
    (void)base;
    return;
#endif
    const fs::path dir = base / "failed";
    fs::create_directories(dir);
    DiskCacheWriter writer;
    writer.start(dir.string(), 7, 1.0, {});
    // The folder disappears after the start scan, so creating the temp file fails on every OS and for root
    // (permission bits do not stop root, and fs::permissions only sets the read-only attribute on Windows)
    fs::remove_all(dir);
    tona::backend::HostSnap snap;
    snap.tokens = make_prompt(3000);
    snap.pos = 3000;
    snap.state.assign(64, 1);
    snap.kv.assign(size_t{3000} * 256, 2);
    EXPECT(writer.transient_free());
    EXPECT(writer.enqueue_transient(snap, {}));
    writer.flush();
    EXPECT(!fs::exists(dir));
    fs::create_directories(dir);
    EXPECT(count_files(dir, ".bin") == 0 && count_files(dir, ".tmp") == 0);
    EXPECT(writer.transient_free());
    EXPECT(writer.enqueue_transient(snap, {}));  // the place is free again and the write works now
    writer.flush();
    EXPECT(count_files(dir, ".bin") == 1 && count_files(dir, ".tmp") == 0 && writer.count() == 1);
}

// stop() drops a queued transient job and start() begins with the place free
void test_stop_and_start_again(const fs::path& base) {
    const fs::path dir = base / "restart";
    fs::create_directories(dir);
    DiskCacheWriter writer;
    writer.start(dir.string(), 7, 1.0, {});
    tona::backend::HostSnap snap;
    snap.tokens = make_prompt(3000);
    snap.pos = 3000;
    snap.state.assign(64, 1);
    snap.kv.assign(size_t{3000} * 256, 2);
    (void)writer.enqueue_transient(snap, {});
    writer.stop(false);
    writer.start(dir.string(), 7, 1.0, {});
    EXPECT(writer.transient_free());
    snap.tokens = make_prompt(3100);
    snap.pos = 3100;
    snap.kv.assign(size_t{3100} * 256, 2);
    EXPECT(writer.enqueue_transient(snap, {}));
    writer.flush();
    EXPECT(count_files(dir, ".tmp") == 0 && writer.transient_free());
}

// A new conversation takes the slot while the RAM stash refuses the running one: the running one reaches the SSD
// before its rows are overwritten, carries its chat so that forgetting the chat removes it, and comes back from the
// file. Saving switched off for that chat: no file.
struct Displaced {
    size_t files = 0, reused = 0, gone = 0;
    std::string log;
};

std::vector<int32_t> other_prompt(size_t n) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = 20 + static_cast<int32_t>((i * 7) % 3);
    return out;
}

Displaced displace(const fs::path& dir, const Env& e, bool pieces, bool nostore, bool halted = false,
                   bool replays = false) {
    fs::create_directories(dir);
    const Setup setup;
    const EnvGuard g_disk("TONA_PROMPT_CACHE", dir.string().c_str());
    const EnvGuard g_free("TONA_TEST_FREE_RAM_GB", free_gb_text(0.5).c_str());
    const uint64_t a = chat_tag("tona-chat-A"), b = chat_tag("tona-chat-B");
    const auto first = make_prompt(3000);
    Displaced out;
    StderrCapture cap((dir.string() + ".log"));
    {
        RecoveryBackend be(tona::test::lc::VOCAB, 8192);
        if (pieces) be.enable_pieces();
        be.set_replays(replays);
        Generator gen(e.model, be, nullptr, e.tok, e.chat);
        gen.set_slice_clock(pieces_fixture::unmeasured_clock());
        gen.chat.incoming[0] = ChatMark{{a}, nostore};
        (void)gen.prefill(first);
        gen.chat.incoming[0] = ChatMark{{b}, false};
        if (halted) gen.halt();                 // the engine stops while the first conversation would be written
        (void)gen.prefill(other_prompt(3000));  // takes the slot of the first conversation
        gen.flush_disk();
        out.files = count_files(dir, ".bin");
        auto longer = first;
        longer.insert(longer.end(), 20, 11);
        gen.chat.incoming[0] = ChatMark{{a}, false};
        out.reused = gen.prefill(longer).reused;
        gen.flush_disk();
        const size_t before = count_files(dir, ".bin");
        (void)gen.forget(a, false, {});
        out.gone = before - count_files(dir, ".bin");
    }
    out.log = cap.finish();
    EXPECT(count_files(dir, ".tmp") == 0);
    return out;
}

void test_displaced_reaches_ssd(const fs::path& base, const Env& e) {
    for (const bool pieces : {false, true}) {
        const Displaced d = displace(base / (pieces ? "displaced-pieces" : "displaced-whole"), e, pieces, false);
        EXPECT(d.files == 1);      // the first conversation, written before the second one computed
        EXPECT(d.reused == 3000);  // and read back from that file
        EXPECT(d.gone >= 1);       // the file carries chat A: deleting the chat removes it
        EXPECT(count_of(d.log, "saved to the SSD instead") >= 1);
    }
    const Displaced off = displace(base / "displaced-nostore", e, true, true);
    EXPECT(off.files == 0 && off.reused == 0);
    EXPECT(count_of(off.log, "not saved") >= 1);
    {
        // No RAM stash by setting: the SSD still takes the conversation
        const EnvGuard one_slot("TONA_PROMPT_SLOTS", "1");
        const Displaced d = displace(base / "displaced-no-stash", e, true, false);
        EXPECT(d.files == 1 && d.reused == 3000);
    }
    // A backend that computes a restored conversation again gets no file: reading it back would cost the prefill
    const Displaced replays = displace(base / "displaced-replays", e, true, false, false, true);
    EXPECT(replays.files == 0);
    EXPECT(count_of(replays.log, "replays a restored conversation") >= 1);
    EXPECT(count_of(replays.log, "saved to the SSD instead") == 0);
    // A stop during the write in pieces ends it: no file, no half file (displace checks the .tmp files)
    const Displaced stopped = displace(base / "displaced-halt", e, true, false, true);
    EXPECT(stopped.files == 0 && count_of(stopped.log, "did not start or end in time") >= 1);
}

// The rule of the write: only the tokens no file holds decide, against the measured rates; unmeasured, the write is
// the measurement
void test_write_pays() {
    const CheckpointPolicy p;
    EXPECT(p.write_pays(1e9, 10, 0));      // no disk rate yet
    EXPECT(!p.write_pays(1e9, 10, 1e9));   // 1 s of writing against 10 tokens at the prior prefill rate
    EXPECT(p.write_pays(1e6, 3000, 1e9));  // 1 ms against 3000 tokens
}

}  // namespace

int main() {
    // stash_reserve_gb() is read once per process: a reserve no machine has, so that no lasting stash fits. The case
    // that fits the stash (files and log as before) is covered by test_prompt_cache_recovery and test_prompt_cache
    const EnvGuard reserve("TONA_TEST_STASH_RESERVE_GB", "100");
    return tona::test::run("test_prompt_cache_transient", [] {
        const tona::test::TempDir tmp("prompt-cache-transient");
        const std::string model_path = tona::test::lc::write_tiny_bolt(tmp, "tiny.gguf");
        const auto model = tona::load_model(model_path);
        const tona::Tokenizer tok(model->gguf());
        const Env env{*model, tok, tona::server::chat_format(model->chat_family())};
        test_floor_allows_and_restart(tmp.path(), env);
        test_nothing_fits(tmp.path(), env);
        test_failed_write_leaves_nothing(tmp.path());
        test_stop_and_start_again(tmp.path());
        test_displaced_reaches_ssd(tmp.path(), env);
        test_write_pays();
    });
}
