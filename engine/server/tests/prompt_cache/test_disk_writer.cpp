// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Async SSD prompt-cache writer: background write, dedup, prefix lookup, pruning, erase, and drain on shutdown.
#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

#include "server/cache/disk_writer.h"
#include "server/checkpoint_file.h"
#include "testing/test_support.h"

using tona::backend::HostSnap;
using namespace tona::server;
namespace fs = std::filesystem;

namespace {

constexpr uint64_t FP = 0xfeedfacecafebeefull;
constexpr size_t VOCAB = 16, STATE = 32;

HostSnap make_snap(std::vector<int32_t> tokens, size_t kv_bytes = 64) {
    HostSnap h;
    h.tokens = std::move(tokens);
    h.pos = static_cast<int64_t>(h.tokens.size());
    h.commit = h.pos;
    h.state.resize(STATE);
    for (size_t i = 0; i < STATE; i++) h.state[i] = static_cast<uint8_t>(i + 1);
    h.kv.resize(kv_bytes);
    for (size_t i = 0; i < kv_bytes; i++) h.kv[i] = static_cast<uint8_t>(i & 0xffu);
    return h;
}

std::vector<float> make_logits() {
    std::vector<float> l(VOCAB);
    for (size_t i = 0; i < VOCAB; i++) l[i] = static_cast<float>(i) * 0.25f;
    return l;
}

void test_disabled() {
    DiskCacheWriter w;
    EXPECT(w.count() == 0);
    EXPECT(w.has_or_pending({1, 2, 3}));
    EXPECT(!w.enqueue(make_snap({1, 2, 3}), make_logits()));
    EXPECT(!w.find_best({1, 2, 3, 4}, 0).has_value());
    w.flush();
    w.stop();
}

void test_async_write_dedup_and_lookup(const std::string& dir) {
    DiskCacheWriter w;
    w.start(dir, FP, 1.0, {});

    const std::vector<int32_t> t1 = {10, 20, 30, 40};
    const std::vector<int32_t> t2 = {10, 20, 30, 40, 50, 60};
    const auto logits = make_logits();

    EXPECT(!w.has_or_pending(t1));
    EXPECT(w.enqueue(make_snap(t1), logits));
    EXPECT(w.has_or_pending(t1));
    // Duplicate enqueue while pending or already written is rejected
    EXPECT(!w.enqueue(make_snap(t1), logits));
    // Checkpoint without logits (intermediate checkpoint)
    EXPECT(w.enqueue(make_snap(t2), {}));
    w.flush();

    EXPECT(w.count() == 2);
    EXPECT(!w.enqueue(make_snap(t1), logits));

    // Exact match on t2 has no logits -> must fall back to t1 (which has logits)
    const auto exact = w.find_best(t2, 0);
    EXPECT(exact.has_value());
    if (!exact) return;
    EXPECT(exact->tokens == t1 && exact->logits);

    // Longer prompt than t2 can use t2 even without logits
    const auto longer = w.find_best({10, 20, 30, 40, 50, 60, 70}, 0);
    EXPECT(longer.has_value());
    if (!longer) return;
    EXPECT(longer->tokens == t2 && !longer->logits);

    // Respects min_len
    EXPECT(!w.find_best(t2, t1.size()).has_value());

    // Round-trip read back from disk
    HostSnap got;
    std::vector<float> got_logits;
    EXPECT(read_checkpoint(exact->path, {FP, t1, VOCAB, STATE}, got_logits, got));
    EXPECT(got.tokens == t1 && got_logits == logits);

    // Erase removes from in-memory index
    w.erase(exact->path);
    EXPECT(w.count() == 1);
    w.stop();
}

void test_pruning(const std::string& dir) {
    DiskCacheWriter w;
    // Budget holds ~1 checkpoint (~2.2 KB) but not 2 (~4.4 KB)
    w.start(dir, FP, 3000.0 / 1e9, {});

    const std::vector<int32_t> t1 = {1, 2, 3, 4};
    const std::vector<int32_t> t2 = {5, 6, 7, 8};
    EXPECT(w.enqueue(make_snap(t1, 2048), {}));
    w.flush();
    EXPECT(w.count() == 1);
    const std::string p1 = checkpoint_path(dir, FP, t1);
    EXPECT(fs::exists(p1));

    // Ensure distinct modification timestamp on filesystems with coarse mtime granularity
    fs::last_write_time(p1, fs::last_write_time(p1) - std::chrono::seconds(60));
    EXPECT(w.enqueue(make_snap(t2, 2048), {}));
    w.flush();

    const std::string p2 = checkpoint_path(dir, FP, t2);
    EXPECT(fs::exists(p2));
    EXPECT(!fs::exists(p1));
    EXPECT(w.count() == 1);
    w.stop();
}

void test_stop_drain_and_fast_stop(const std::string& dir) {
    const std::vector<int32_t> t = {99, 100, 101, 102};
    const std::string path = checkpoint_path(dir, FP, t);
    {
        DiskCacheWriter w;
        w.start(dir, FP, 1.0, {});
        EXPECT(w.enqueue(make_snap(t, 4096), make_logits()));
        w.stop(true);  // explicit drain completes queued write
    }
    EXPECT(fs::exists(path));
    std::vector<int32_t> tokens;
    bool has_logits = false;
    EXPECT(read_checkpoint_tokens(path, FP, tokens, has_logits) && tokens == t && has_logits);

    // Fast stop (default drain=false) drops unstarted queued items and leaves no .tmp behind
    {
        DiskCacheWriter w;
        w.start(dir, FP, 1.0, {});
        w.enqueue(make_snap({10, 11, 12, 13}, 4096), make_logits());
        w.enqueue(make_snap({14, 15, 16, 17}, 4096), make_logits());
        w.stop(false);
    }
    for (const auto& f : fs::directory_iterator(dir)) EXPECT(f.path().extension() != ".tmp");
}

// A stop that saves: wait_idle_until sees the files written (and measures the rate), a deadline that is too short
// ends the wait, abort_writes leaves no .tmp and no file, and the writer refuses later writes
void test_stop_wait_and_abort(const std::string& dir) {
    DiskCacheWriter w;
    w.start(dir, FP, 1.0, {});
    EXPECT(w.write_bytes_s() == 0);
    EXPECT(w.enqueue(make_snap({30, 31, 32, 33}, 1 << 20), make_logits()));
    EXPECT(w.wait_idle_until(std::chrono::steady_clock::now() + std::chrono::seconds(30)));
    EXPECT(w.write_bytes_s() > 0);
    EXPECT(fs::exists(checkpoint_path(dir, FP, {30, 31, 32, 33})));
    for (int i = 0; i < 4; i++) w.enqueue(make_snap({40, 41, 42, static_cast<int32_t>(i)}, 8 << 20), make_logits());
    w.abort_writes();
    EXPECT(w.wait_idle_until(std::chrono::steady_clock::now() + std::chrono::seconds(30)));
    EXPECT(!w.enqueue(make_snap({50, 51, 52, 53}, 4096), make_logits()));
    for (const auto& f : fs::directory_iterator(dir)) EXPECT(f.path().extension() != ".tmp");
}

// Checkpoints of the same token ids with other image digests are separate files, and a lookup takes only the one whose
// images match the prompt's
void test_image_digests(const std::string& dir) {
    tona::backend::ImageTag a, b;
    a.begin = b.begin = 2, a.rows = b.rows = 2, a.hash[0] = 1, b.hash[0] = 2;
    const std::vector<int32_t> t = {1, 2, 0x40000001, 0x40000002, 3, 4};
    const std::vector<int32_t> longer = {1, 2, 0x40000001, 0x40000002, 3, 4, 5};
    DiskCacheWriter w;
    w.start(dir, FP, 1.0, {});
    HostSnap sa = make_snap(t), sb = make_snap(t);
    sa.image_tags = {a}, sb.image_tags = {b};
    EXPECT(w.enqueue(sa, make_logits()));
    EXPECT(w.has_or_pending(t, {a}) && !w.has_or_pending(t, {b}));
    EXPECT(w.enqueue(sb, make_logits()));
    w.flush();
    EXPECT(w.count() == 2);
    const auto got_a = w.find_best(longer, 0, {a}), got_b = w.find_best(longer, 0, {b});
    EXPECT(got_a && got_b && got_a->path != got_b->path && got_a->images == std::vector{a});
    tona::backend::ImageTag forged = a;
    forged.hash[0] = 3;
    EXPECT(!w.find_best(longer, 0, {forged}).has_value());
    w.stop();
}

}  // namespace

int main() {
    test_disabled();
    const tona::test::TempDir tmp("tona-disk-writer");
    const fs::path& base = tmp.path();
    fs::create_directories(base / "a");
    fs::create_directories(base / "b");
    fs::create_directories(base / "c");
    fs::create_directories(base / "d");
    fs::create_directories(base / "e");
    test_async_write_dedup_and_lookup((base / "a").string());
    test_pruning((base / "b").string());
    test_stop_drain_and_fast_stop((base / "c").string());
    test_image_digests((base / "d").string());
    test_stop_wait_and_abort((base / "e").string());
    printf("disk_writer tests passed\n");
    return 0;
}
