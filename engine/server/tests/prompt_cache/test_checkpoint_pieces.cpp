// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Issue #1644: a checkpoint written in pieces has the bytes of the whole-snapshot file, and a failed or cancelled
// write leaves no file.
#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/checkpoint_file.h"
#include "server/disk_writer.h"
#include "server/engine.h"
#include "testing/lilicorr_fixture.h"
#include "testing/recovery_backend.h"
#include "testing/test_support.h"

using tona::test::RecoveryBackend;
using namespace tona::server;
namespace fs = std::filesystem;

namespace {

constexpr size_t kPos = 1000, kPlaneRow = 128;

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

size_t count_ext(const fs::path& dir, const char* ext) {
    size_t n = 0;
    for (const auto& f : fs::directory_iterator(dir))
        if (f.path().extension() == ext) ++n;
    return n;
}

tona::backend::HostSnap make_snap() {
    tona::backend::HostSnap h;
    for (size_t i = 0; i < kPos; ++i) h.tokens.push_back(static_cast<int32_t>(10 + (i * 5) % 4));
    h.pos = kPos, h.commit = 2, h.parity = 1, h.rope_delta = -3;
    h.state.assign(64, 1), h.dring.assign(16, 5);
    h.kv.resize(2 * kPos * kPlaneRow);
    for (size_t i = 0; i < h.kv.size(); ++i) h.kv[i] = static_cast<uint8_t>(i * 13 + i / 251);
    h.image_tags = {{3, 4, 5, 6, {}}};
    return h;
}

// The rows of the snapshot's own KV, copied into scratch like a backend with device memory does
KvPieces pieces_of(const tona::backend::HostSnap& h, size_t piece_bytes, int* reads) {
    KvPieces kv;
    kv.piece_bytes = piece_bytes;
    kv.planes = {{kPlaneRow, kPos}, {kPlaneRow, kPos}};
    kv.rows = [&h, reads](size_t plane, size_t row0, size_t rows, uint8_t* scratch) {
        ++*reads;
        std::memcpy(scratch, h.kv.data() + (plane * kPos + row0) * kPlaneRow, rows * kPlaneRow);
        return scratch;
    };
    return kv;
}

// The same bytes for every piece size: one row, a size that does not divide the plane, a whole plane, more than the
// file
void test_same_bytes_for_every_piece_size(const fs::path& base) {
    const auto h = make_snap();
    const std::vector<float> logits{1.5f, -2.0f, 3.0f};
    const fs::path whole = base / "whole.bin";
    EXPECT(write_checkpoint(whole.string(), 7, logits, h));
    const std::string want = slurp(whole);
    for (const size_t piece : {size_t{1}, kPlaneRow, kPlaneRow * 7 + 5, kPlaneRow * kPos, size_t{1} << 30}) {
        int reads = 0;
        const fs::path p = base / ("piece-" + std::to_string(piece) + ".bin");
        EXPECT(write_checkpoint_pieces(p.string(), 7, logits, h, pieces_of(h, piece, &reads)));
        EXPECT(slurp(p) == want);
        EXPECT(piece >= kPlaneRow * kPos || reads > 2);
    }
}

// A write error and a cancel in the middle leave no file (the writer removes the temp file and never publishes)
void test_failed_write_leaves_no_file(const fs::path& base) {
    const fs::path dir = base / "fail";
    fs::create_directories(dir);
    const auto h = make_snap();
    DiskCacheWriter writer;
    writer.start(dir.string(), 7, 1.0, {});
    int reads = 0;
    auto write_with = [&](const std::function<bool()>& cancel, size_t limit_bytes) {
#ifndef _WIN32
        std::signal(SIGXFSZ, SIG_IGN);
        rlimit old{};
        getrlimit(RLIMIT_FSIZE, &old);
        if (limit_bytes) {
            const rlimit lim{limit_bytes, old.rlim_max};
            setrlimit(RLIMIT_FSIZE, &lim);
        }
#endif
        const bool ok = writer.write_now(h.tokens, h.image_tags, false, [&](const std::string& tmp) {
            return write_checkpoint_pieces(tmp, 7, {}, h, pieces_of(h, 4096, &reads), cancel);
        });
#ifndef _WIN32
        setrlimit(RLIMIT_FSIZE, &old);
#endif
        return ok;
    };
#ifndef _WIN32
    EXPECT(!write_with([] { return false; }, 100 * 1024));  // the disk refuses after 100 KB
    EXPECT(count_ext(dir, ".bin") == 0 && count_ext(dir, ".tmp") == 0 && writer.count() == 0);
#endif
    int calls = 0;
    EXPECT(!write_with([&] { return ++calls == 3; }, 0));  // cancelled before the third piece
    EXPECT(count_ext(dir, ".bin") == 0 && count_ext(dir, ".tmp") == 0 && writer.count() == 0);
    EXPECT(write_with({}, 0));
    EXPECT(count_ext(dir, ".bin") == 1 && count_ext(dir, ".tmp") == 0 && writer.count() == 1);
}

struct Env {
    const tona::ModelBase& model;
    const tona::Tokenizer& tok;
    const tona::server::ChatFormat& chat;
};

struct EnvVar {
    std::string key;
    EnvVar(const char* k, const char* v) : key(k) { tona::test::set_env(k, v); }
    ~EnvVar() { tona::test::unset_env(key.c_str()); }
};

std::vector<int32_t> prompt_of(size_t n) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = 10 + static_cast<int32_t>((i * 5) % 4);
    return out;
}

// A backend that reads in pieces and a stash that does not fit: the file is written without a whole copy, equals the
// file of the whole snapshot, and a restart reuses it
void test_generator_writes_in_pieces(const fs::path& base, const Env& e) {
    const fs::path dir = base / "gen";
    fs::create_directories(dir);
    const EnvVar prompt_cache("TONA_PROMPT_CACHE", dir.c_str());
    const EnvVar free_ram("TONA_TEST_FREE_RAM_GB", std::to_string(tona::backend::transient_floor_gb() + 0.5).c_str());
    const auto prompt = prompt_of(3000);
    {
        RecoveryBackend be(tona::test::lc::VOCAB, 4096);
        be.enable_pieces();
        Generator gen(e.model, be, nullptr, e.tok, e.chat);
        gen.prefill_warm(prompt, [] { return false; });
        gen.flush_disk();
        EXPECT(gen.on_disk() == 1 && gen.stashed() == 0);
        EXPECT(be.stash_calls() == 0 && be.row_reads() >= 2);  // no whole copy, the rows came in pieces
        tona::backend::HostSnap h;
        RecoveryBackend ref(tona::test::lc::VOCAB, 4096);
        ref.enable_pieces();
        ref.prefill(prompt.data(), static_cast<int>(prompt.size()), nullptr);
        ref.save_state();
        ref.stash(h);
        const fs::path want = base / "gen-whole.bin";
        EXPECT(write_checkpoint(want.string(), 0, {}, h));
        std::string got;
        for (const auto& f : fs::directory_iterator(dir))
            if (f.path().extension() == ".bin") got = slurp(f.path());
        // after the head and the logits (the file has them, the reference none) the bytes are the same
        DiskHead hd{};
        std::memcpy(&hd, got.data(), sizeof hd);
        const size_t tokens_end = sizeof hd + hd.ntok * sizeof(int32_t);
        const std::string ref_bytes = slurp(want);
        EXPECT(hd.n_logits > 0 && got.size() == ref_bytes.size() + hd.n_logits * sizeof(float));
        EXPECT(got.substr(tokens_end + hd.n_logits * sizeof(float)) == ref_bytes.substr(tokens_end));
    }
    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    be.enable_pieces();
    Generator gen(e.model, be, nullptr, e.tok, e.chat);
    EXPECT(gen.on_disk() == 1);
    auto longer = prompt;
    longer.insert(longer.end(), 20, 11);
    const PrefillInfo info = gen.prefill(longer);
    EXPECT(info.reused == prompt.size() && info.disk_ms > 0.0);
}

// A read that fails leaves no file and nothing queued
void test_failed_read_leaves_no_file(const fs::path& base, const Env& e) {
    const fs::path dir = base / "read-fail";
    fs::create_directories(dir);
    const EnvVar prompt_cache("TONA_PROMPT_CACHE", dir.c_str());
    const EnvVar free_ram("TONA_TEST_FREE_RAM_GB", std::to_string(tona::backend::transient_floor_gb() + 0.5).c_str());
    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    be.enable_pieces();
    be.fail_reads();
    Generator gen(e.model, be, nullptr, e.tok, e.chat);
    gen.prefill_warm(prompt_of(3000), [] { return false; });
    gen.flush_disk();
    EXPECT(count_ext(dir, ".bin") == 0 && count_ext(dir, ".tmp") == 0 && gen.on_disk() == 0);
}

}  // namespace

int main() {
    // stash_reserve_gb() is read once per process: a reserve no machine has, so that no lasting stash fits
    tona::test::set_env("TONA_TEST_STASH_RESERVE_GB", "100");
    return tona::test::run("test_checkpoint_pieces", [] {
        const tona::test::TempDir tmp("checkpoint-pieces");
        const std::string model_path = tona::test::lc::write_tiny_bolt(tmp, "tiny.gguf");
        const auto model = tona::load_model(model_path);
        const tona::Tokenizer tok(model->gguf());
        const Env env{*model, tok, tona::server::chat_format(model->chat_family())};
        test_same_bytes_for_every_piece_size(tmp.path());
        test_failed_write_leaves_no_file(tmp.path());
        test_generator_writes_in_pieces(tmp.path(), env);
        test_failed_read_leaves_no_file(tmp.path(), env);
    });
}
