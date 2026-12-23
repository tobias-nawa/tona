// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Issue #1644: a conversation that does not fit the RAM stash still reaches the SSD through a transient snapshot.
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
#include "server/engine.h"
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
    int saved = dup(2);
    std::string path;
    explicit StderrCapture(std::string p) : path(std::move(p)) {
        fflush(stderr);
        FILE* f = fopen(path.c_str(), "w");
        dup2(fileno(f), 2);
        fclose(f);
    }
    std::string finish() {
        fflush(stderr);
        dup2(saved, 2);
        close(saved);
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
        const PrefillInfo info = gen.prefill(longer);
        EXPECT(info.reused == 0 && info.disk_ms == 0.0);
    }
    warm_once(e.model, e.tok, e.chat, prompt);  // the refused file was deleted: written again
    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    Generator gen(e.model, be, nullptr, e.tok, e.chat);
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
    snap.kv.assign(3000 * 256, 2);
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
    snap.kv.assign(3000 * 256, 2);
    (void)writer.enqueue_transient(snap, {});
    writer.stop(false);
    writer.start(dir.string(), 7, 1.0, {});
    EXPECT(writer.transient_free());
    snap.tokens = make_prompt(3100);
    snap.pos = 3100;
    snap.kv.assign(3100 * 256, 2);
    EXPECT(writer.enqueue_transient(snap, {}));
    writer.flush();
    EXPECT(count_files(dir, ".tmp") == 0 && writer.transient_free());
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
    });
}
