// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Issue #1644: a checkpoint written in pieces has the bytes of the whole-snapshot file, and a failed or cancelled
// write leaves no file.
#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <thread>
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

// The adaptive size: pause x rate between one row of every plane and the room, whatever disk. 12.5 ms is one token of a
// model that decodes 80 tokens per second.
void test_piece_size_formula() {
    const tona::server::PieceLimits l{0.0125, 2 * kPlaneRow, size_t{1} << 28};
    EXPECT(tona::server::next_piece_bytes(100e6, l) == static_cast<size_t>(100e6 * 0.0125));  // slow disk: 1.25 MB
    EXPECT(tona::server::next_piece_bytes(5e9, l) == static_cast<size_t>(5e9 * 0.0125));      // fast disk: 62.5 MB
    EXPECT(tona::server::next_piece_bytes(1e15, l) == l.max_bytes);                           // room is the ceiling
    EXPECT(tona::server::next_piece_bytes(1.0, l) == l.min_bytes);                            // never below one row
    EXPECT(tona::server::next_piece_bytes(0.0, l) == l.min_bytes);                            // not measured yet
}

// The file is the same for every pause: the piece sizes only change how it is read
void test_adaptive_pieces_same_bytes(const fs::path& base) {
    const auto h = make_snap();
    const std::vector<float> logits{1.5f, -2.0f, 3.0f};
    const fs::path whole = base / "whole-a.bin";
    EXPECT(write_checkpoint(whole.string(), 7, logits, h));
    const std::string want = slurp(whole);
    for (const double pause : {std::numeric_limits<double>::min(), 1e-4, 1.0}) {
        int reads = 0;
        KvPieces kv = pieces_of(h, 0, &reads);
        kv.adaptive = {pause, 2 * kPlaneRow, kPlaneRow * kPos};
        const fs::path p = base / ("adaptive-" + std::to_string(pause) + ".bin");
        EXPECT(write_checkpoint_pieces(p.string(), 7, logits, h, kv));
        EXPECT(slurp(p) == want);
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

// A file that would take longer to write than the tokens take to compute again is not written: the running mean rate
// of the pieces so far decides (a fake slow disk: every read takes 2 ms), and no file stays
void test_slow_disk_cancels_by_budget(const fs::path& base) {
    const fs::path dir = base / "budget";
    fs::create_directories(dir);
    const auto h = make_snap();
    DiskCacheWriter writer;
    writer.start(dir.string(), 7, 1.0, {});
    int reads = 0;
    auto write_with = [&](double budget_s) {
        KvPieces kv = pieces_of(h, 0, &reads);
        kv.adaptive = {std::numeric_limits<double>::min(), kPlaneRow, kPlaneRow};
        kv.budget_s = budget_s;
        const auto slow = kv.rows;
        kv.rows = [slow](size_t plane, size_t row0, size_t rows, uint8_t* scratch) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            return slow(plane, row0, rows, scratch);
        };
        return writer.write_now(h.tokens, h.image_tags, false,
                                [&](const std::string& tmp) { return write_checkpoint_pieces(tmp, 7, {}, h, kv); });
    };
    EXPECT(!write_with(0.001));  // 2 planes x kPos pieces of 2 ms each against a budget of 1 ms
    EXPECT(count_ext(dir, ".bin") == 0 && count_ext(dir, ".tmp") == 0 && reads == 1);
    EXPECT(write_with(60.0));  // the same disk, a budget that holds
    EXPECT(count_ext(dir, ".bin") == 1 && count_ext(dir, ".tmp") == 0);
}

// A snapshot of `n` tokens that shares its first 1000 tokens with the others and has its own rest
tona::backend::HostSnap shared_head_snap(size_t n, int variant) {
    tona::backend::HostSnap h;
    for (size_t i = 0; i < n; ++i)
        h.tokens.push_back(static_cast<int32_t>(i < 1000 ? 10 + i % 7 : 100 + variant * 3 + i % 5));
    h.pos = static_cast<int64_t>(n);
    h.state.assign(64, 1);
    h.kv.resize(2 * n * kPlaneRow);
    for (size_t i = 0; i < h.kv.size(); ++i)
        h.kv[i] = static_cast<uint8_t>(i * 7 + i / 131 + (i % (n * kPlaneRow) >= 1000 * kPlaneRow ? variant : 0));
    return h;
}

// A queued write with shared segments and write_now at the same time, the disk limit reached: every file left reads
// back (a segment written for a file whose .bin is not there yet must not be pruned as an orphan)
void test_queued_and_direct_writes_do_not_race(const fs::path& base) {
    const fs::path dir = base / "race";
    fs::create_directories(dir);
    const tona::backend::SnapLayout layout{{kPlaneRow, kPlaneRow}, 0, 0, 0};
    DiskCacheWriter writer;
    writer.start(dir.string(), 7, 0.02, {}, layout);
    // The queued file is large (its segments take a while to write), the direct ones small and quick: each of their
    // prunes runs while the queued file has its segments but no .bin yet
    constexpr size_t kBig = 24000, kSmall = 1500;
    for (int i = 0; i < 6; ++i) {
        writer.enqueue(shared_head_snap(kBig, 100 + i), {});
        for (int k = 0; k < 30; ++k) {
            const auto h = shared_head_snap(kSmall, i * 100 + k);
            KvPieces kv;
            kv.piece_bytes = 4096;
            kv.planes = {{kPlaneRow, kSmall}, {kPlaneRow, kSmall}};
            kv.rows = [&](size_t plane, size_t row0, size_t rows, uint8_t* scratch) {
                std::memcpy(scratch, h.kv.data() + (plane * kSmall + row0) * kPlaneRow, rows * kPlaneRow);
                return scratch;
            };
            writer.write_now(h.tokens, {}, false,
                             [&](const std::string& tmp) { return write_checkpoint_pieces(tmp, 7, {}, h, kv); });
        }
    }
    writer.flush();
    size_t bins = 0;
    for (const auto& f : fs::directory_iterator(dir)) {
        if (f.path().extension() != ".bin") continue;
        ++bins;
        std::vector<int32_t> tokens;
        std::vector<float> logits;
        bool has_logits = false;
        EXPECT(read_checkpoint_tokens(f.path().string(), 7, tokens, has_logits));
        tona::backend::HostSnap got;
        EXPECT(read_checkpoint(f.path().string(), {7, tokens, 16, 64, &layout}, logits, got));
    }
    EXPECT(bins >= 1 && count_ext(dir, ".tmp") == 0);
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

// Another stream or a queued request (Generator::set_others_wait): the write does not start, and one that arrives
// between two pieces stops it; no file stays either way, and the same prompt is written once nobody waits
void test_others_wait_cancels_write(const fs::path& base, const Env& e) {
    const fs::path dir = base / "others";
    fs::create_directories(dir);
    const EnvVar prompt_cache("TONA_PROMPT_CACHE", dir.c_str());
    const EnvVar free_ram("TONA_TEST_FREE_RAM_GB", std::to_string(tona::backend::transient_floor_gb() + 0.5).c_str());
    const auto prompt = prompt_of(3000);
    RecoveryBackend be(tona::test::lc::VOCAB, 4096);
    be.enable_pieces();
    Generator gen(e.model, be, nullptr, e.tok, e.chat);
    gen.set_others_wait([] { return true; });  // a stream decodes: not even the first piece
    gen.prefill_warm(prompt, [] { return false; });
    gen.flush_disk();
    EXPECT(be.row_reads() == 0 && count_ext(dir, ".bin") == 0 && count_ext(dir, ".tmp") == 0);
    const int before = be.row_reads();
    gen.set_others_wait([&] { return be.row_reads() >= before + 2; });  // a request arrives after the second piece
    gen.prefill_warm(prompt, [] { return false; });
    gen.flush_disk();
    EXPECT(be.row_reads() == before + 2 && gen.on_disk() == 0);
    EXPECT(count_ext(dir, ".bin") == 0 && count_ext(dir, ".tmp") == 0);
    gen.set_others_wait(nullptr);
    gen.prefill_warm(prompt, [] { return false; });
    gen.flush_disk();
    EXPECT(gen.on_disk() == 1 && count_ext(dir, ".bin") == 1);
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
        test_piece_size_formula();
        test_adaptive_pieces_same_bytes(tmp.path());
        test_failed_write_leaves_no_file(tmp.path());
        test_queued_and_direct_writes_do_not_race(tmp.path());
        test_generator_writes_in_pieces(tmp.path(), env);
        test_failed_read_leaves_no_file(tmp.path(), env);
        test_slow_disk_cancels_by_budget(tmp.path());
        test_others_wait_cancels_write(tmp.path(), env);
    });
}
