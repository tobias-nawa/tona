// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A prompt-cache folder of an older fingerprint (the cache format of the model changed, for example the KV format of
// Inkling 2 Mini) is cleaned by the size limit: its checkpoints and the segments they name go, nothing of the old
// format stays on the disk. Checkpoints of a model that still uses the folder are not touched without the limit.
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

#include "server/cache/disk_writer.h"
#include "server/cache/prefix_store.h"
#include "server/checkpoint_file.h"
#include "testing/test_support.h"

using tona::backend::HostSnap;
using tona::backend::SnapLayout;
using namespace tona::server;
namespace fs = std::filesystem;

namespace {

constexpr uint64_t kFpOld = 0x1111222233334444ull, kFpNew = 0x5555666677778888ull;
constexpr size_t kVocab = 16;

uint64_t mix64(uint64_t x) {
    x ^= x >> 30, x *= 0xbf58476d1ce4e5b9ull, x ^= x >> 27, x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// A snapshot whose KV of token t and whose pool blocks depend only on the tokens up to t, so that two of them with a
// common start share segments (the layout of the SSD tests in test_prompt_cache.cpp)
HostSnap synth_snap(const std::vector<int32_t>& tokens, const SnapLayout& layout) {
    HostSnap h;
    h.tokens = tokens, h.pos = static_cast<int64_t>(tokens.size()), h.commit = 2, h.parity = 1;
    std::vector<uint64_t> ph(tokens.size());
    uint64_t acc = 0x123456789abcdef0ull;
    for (size_t t = 0; t < tokens.size(); ++t)
        ph[t] = acc = mix64(acc ^ (static_cast<uint64_t>(tokens[t]) + t * 1315423911ull));
    h.state.assign(64, 7), h.dring.assign(16, 3);
    const size_t n = tokens.size();
    h.kv.resize(n * layout.kv_bytes_per_token());
    size_t off = 0;
    for (const size_t w : layout.kv_plane_bytes) {
        for (size_t t = 0; t < n; ++t)
            for (size_t b = 0; b < w; ++b) h.kv[off + t * w + b] = static_cast<uint8_t>(mix64(ph[t] ^ b) & 0xff);
        off += n * w;
    }
    const size_t rows = n / layout.pool_block + 1, w = layout.pool_row_bytes;
    h.pool.resize(layout.pool_planes * rows * w);
    for (size_t p = 0; p < layout.pool_planes; ++p)
        for (size_t r = 0; r < rows; ++r) {
            const size_t last = std::min(n, (r + 1) * layout.pool_block);
            const uint64_t salt = ((r + 1) * layout.pool_block <= n) ? 0ull : (n * 7919ull + 17ull);
            for (size_t b = 0; b < w; ++b)
                h.pool[(p * rows + r) * w + b] =
                    static_cast<uint8_t>(mix64((last ? ph[last - 1] : 5) ^ salt ^ (p * 31 + b)) & 0xff);
        }
    return h;
}

std::vector<int32_t> tokens_of(size_t n, int32_t seed, int32_t tail) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>((i * 17 + static_cast<size_t>(seed) * 101) % 9 + 1);
    for (size_t i = n > 40 ? n - 40 : 0; i < n; ++i) out[i] = tail;
    return out;
}

size_t count_files(const fs::path& dir, const std::string& prefix, const std::string& ext) {
    size_t n = 0;
    for (const auto& f : fs::directory_iterator(dir))
        if (f.path().extension() == ext && f.path().filename().string().starts_with(prefix)) ++n;
    return n;
}

std::string prefix_of(uint64_t fp) {
    char b[24];
    std::snprintf(b, sizeof b, "%016llx-", static_cast<unsigned long long>(fp));
    return b;
}

void test_old_fingerprint_leaves_with_the_limit() {
    const tona::test::TempDir tmp("tona-disk-stale");
    const fs::path& dir = tmp.path();
    const SnapLayout layout{{32, 32}, 2, 16, 4};
    const std::vector<float> logits(kVocab, 0.5f);
    const auto t1 = tokens_of(160, 7, 4), t2 = tokens_of(160, 7, 5);
    const HostSnap r1 = synth_snap(t1, layout), r2 = synth_snap(t2, layout);
    {
        std::vector<SharedSnap> ram;
        ram.reserve(2);
        ram.push_back(dedup_insert(r1, {}, layout, kFpOld, 16));
        std::vector<SharedSnap*> peers = {ram.data()};
        ram.push_back(dedup_insert(r2, peers, layout, kFpOld, 16));
        DiskCacheWriter old_writer;
        old_writer.start(dir.string(), kFpOld, 1.0, {}, layout, 16);
        EXPECT(old_writer.enqueue_shared(ram[0], logits));
        old_writer.flush();
        const std::string p1 = checkpoint_path(dir.string(), kFpOld, t1);
        fs::last_write_time(p1, fs::last_write_time(p1) - std::chrono::seconds(60));
        EXPECT(old_writer.enqueue_shared(ram[1], logits));
        old_writer.flush(), old_writer.stop();
    }
    EXPECT(count_files(dir, prefix_of(kFpOld), ".bin") == 2);
    EXPECT(count_files(dir, prefix_of(kFpOld), ".seg") > 0);

    // The same folder, the new fingerprint, a limit below what is on the disk: the new checkpoint stays, the old go
    const std::string p2 = checkpoint_path(dir.string(), kFpOld, t2);
    fs::last_write_time(p2, fs::last_write_time(p2) - std::chrono::seconds(30));
    DiskCacheWriter w;
    w.start(dir.string(), kFpNew, 1.0 / 1e9, {}, layout, 16);
    EXPECT(w.enqueue(synth_snap(tokens_of(32, 99, 3), layout), logits));
    w.flush(), w.stop();
    EXPECT(count_files(dir, prefix_of(kFpNew), ".bin") == 1);
    EXPECT(count_files(dir, prefix_of(kFpOld), ".bin") == 0);
    EXPECT(count_files(dir, prefix_of(kFpOld), ".seg") == 0);
}

}  // namespace

int main() {
    test_old_fingerprint_leaves_with_the_limit();
    return tona::test::finish("disk_stale");
}
