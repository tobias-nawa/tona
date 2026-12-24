// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit and integration tests for Issue #167: refcounted KV + pool prefix sharing across RAM and SSD checkpoints.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/cache/prefix_store.h"
#include "server/checkpoint_file.h"
#include "server/disk_writer.h"
#include "server/engine.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::backend::HostSnap;
using tona::backend::SnapLayout;
using namespace tona::server;
namespace fs = std::filesystem;

namespace {

constexpr uint64_t kFp = 0xabcdef0123456789ull;
constexpr size_t kVocab = 16;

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

uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

void fill_synth_kv(const std::vector<uint64_t>& prefix_h, const SnapLayout& layout, tona::backend::Bytes& kv) {
    const size_t n = prefix_h.size();
    kv.resize(n * layout.kv_bytes_per_token());
    size_t plane_off = 0;
    for (size_t p = 0; p < layout.kv_plane_bytes.size(); ++p) {
        const size_t w = layout.kv_plane_bytes[p];
        for (size_t t = 0; t < n; ++t) {
            for (size_t b = 0; b < w; ++b)
                kv[plane_off + t * w + b] = static_cast<uint8_t>(mix64(prefix_h[t] ^ (p * 97 + b)) & 0xffu);
        }
        plane_off += n * w;
    }
}

void fill_synth_pool(const std::vector<uint64_t>& prefix_h, const SnapLayout& layout, bool plus_one,
                     tona::backend::Bytes& pool) {
    if (layout.pool_planes == 0) return;
    const size_t n = prefix_h.size();
    const size_t rows = n / layout.pool_block + (plus_one ? 1u : 0u);
    const size_t w = layout.pool_row_bytes;
    pool.resize(layout.pool_planes * rows * w);
    for (size_t p = 0; p < layout.pool_planes; ++p) {
        for (size_t r = 0; r < rows; ++r) {
            const size_t last_t = std::min(n, (r + 1) * layout.pool_block);
            const uint64_t bh = last_t > 0 ? prefix_h[last_t - 1] : 0x5555ull;
            // Partial/trailing row depends on total length n too (models unfinished block mutations)
            const uint64_t salt = ((r + 1) * layout.pool_block <= n) ? 0ull : (n * 7919ull + 17ull);
            for (size_t b = 0; b < w; ++b)
                pool[(p * rows + r) * w + b] = static_cast<uint8_t>(mix64(bh ^ salt ^ (p * 31 + b)) & 0xffu);
        }
    }
}

// Builds a deterministic HostSnap whose KV[t] and complete pool[block] depend strictly on tokens[0..t].
HostSnap synth_snap(const std::vector<int32_t>& tokens, const SnapLayout& layout, bool plus_one_pool = true) {
    HostSnap h;
    h.tokens = tokens;
    h.pos = static_cast<int64_t>(tokens.size());
    h.commit = 2, h.parity = 1, h.rope_delta = -5;
    std::vector<uint64_t> prefix_h(tokens.size());
    uint64_t acc = 0x123456789abcdef0ull;
    for (size_t t = 0; t < tokens.size(); ++t) {
        acc = mix64(acc ^ (static_cast<uint64_t>(tokens[t]) + t * 1315423911ull));
        prefix_h[t] = acc;
    }
    h.state.resize(64);
    for (size_t i = 0; i < h.state.size(); ++i) h.state[i] = static_cast<uint8_t>(mix64(acc + i) & 0xffu);
    h.dring.resize(16);
    for (size_t i = 0; i < h.dring.size(); ++i) h.dring[i] = static_cast<uint8_t>(mix64(acc + 1000 + i) & 0xffu);
    fill_synth_kv(prefix_h, layout, h.kv);
    fill_synth_pool(prefix_h, layout, plus_one_pool, h.pool);
    return h;
}

bool snaps_equal(const HostSnap& a, const HostSnap& b) {
    return a.tokens == b.tokens && a.pos == b.pos && a.commit == b.commit && a.parity == b.parity &&
           a.rope_delta == b.rope_delta && a.state == b.state && a.kv == b.kv && a.pool == b.pool && a.dring == b.dring;
}

std::vector<int32_t> make_tokens(size_t n, int32_t seed) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>((i * 17 + static_cast<size_t>(seed) * 101) % 9 + 1);
    return out;
}

std::vector<SharedSnap*> mut_peers(std::vector<SharedSnap>& v) {
    std::vector<SharedSnap*> out;
    out.reserve(v.size());
    for (SharedSnap& x : v) out.push_back(&x);
    return out;
}

std::vector<const SharedSnap*> const_peers(const std::vector<SharedSnap>& v) {
    std::vector<const SharedSnap*> out;
    out.reserve(v.size());
    for (const SharedSnap& x : v) out.push_back(&x);
    return out;
}

void test_two_checkpoints_byte_identical_and_dedup() {
    const SnapLayout layout{{24, 36, 16}, 3, 16, 4};  // variable KV planes + pool_block=4
    for (const bool plus_one : {true, false}) {
        const auto pfx = make_tokens(143, 1);  // unaligned to pool_block=4 -> aligned prefix = 140
        auto t_b = pfx, t_c = pfx;
        for (int i = 0; i < 60; ++i) t_b.push_back(2 + (i % 7)), t_c.push_back(3 + (i % 6));
        const HostSnap ref_a = synth_snap(pfx, layout, plus_one);
        const HostSnap ref_b = synth_snap(t_b, layout, plus_one);
        const HostSnap ref_c = synth_snap(t_c, layout, plus_one);

        std::vector<SharedSnap> store;
        store.reserve(3);
        store.push_back(dedup_insert(ref_a, {}, layout, kFp, 16));
        EXPECT(!store[0].shared() && snaps_equal(materialize_snap(store[0], layout), ref_a));
        store.push_back(dedup_insert(ref_b, mut_peers(store), layout, kFp, 16));
        EXPECT(store[0].shared() && store[1].shared() && store[0].prefix_tokens == 140);
        EXPECT(store[0].segments[0].get() == store[1].segments[0].get());
        store.push_back(dedup_insert(ref_c, mut_peers(store), layout, kFp, 16));
        EXPECT(store[2].shared() && store[2].segments[0].get() == store[0].segments[0].get());

        EXPECT(snaps_equal(materialize_snap(store[0], layout), ref_a));
        EXPECT(snaps_equal(materialize_snap(store[1], layout), ref_b));
        EXPECT(snaps_equal(materialize_snap(store[2], layout), ref_c));

        const StashAccounting acc = compute_stash_accounting(const_peers(store), {0, 0, 0}, store.data());
        EXPECT(acc.stats.entries == 3 && acc.stats.shared_segments == 1);
        EXPECT(static_cast<double>(acc.stats.saved_bytes) / static_cast<double>(acc.stats.logical_bytes) >= 0.45);
        EXPECT(acc.evictable_bytes == store[1].private_bytes() + store[2].private_bytes());
    }
}

void test_eviction_refcount_isolation() {
    const SnapLayout layout{{32, 32}, 2, 16, 4};
    const auto pfx = make_tokens(120, 5);
    auto t_a = pfx, t_b = pfx;
    for (int i = 0; i < 40; ++i) t_a.push_back(1), t_b.push_back(2);
    const HostSnap ref_a = synth_snap(t_a, layout);
    const HostSnap ref_b = synth_snap(t_b, layout);

    std::vector<SharedSnap> store;
    store.reserve(2);
    store.push_back(dedup_insert(ref_a, {}, layout, kFp, 16));
    store.push_back(dedup_insert(ref_b, mut_peers(store), layout, kFp, 16));
    const std::weak_ptr<const KvSegment> weak_seg = store[0].segments[0];
    EXPECT(!weak_seg.expired() && weak_seg.use_count() == 2);
    store.erase(store.begin());
    EXPECT(!weak_seg.expired() && weak_seg.use_count() == 1);
    EXPECT(snaps_equal(materialize_snap(store[0], layout), ref_b));
    store.clear();
    EXPECT(weak_seg.expired());
}

void test_three_way_fork_chain_and_segment_split() {
    const SnapLayout layout{{16, 24}, 2, 16, 4};
    auto t1 = make_tokens(100, 11);
    auto t2 = t1;
    for (int i = 0; i < 60; ++i) t2.push_back(4);
    std::vector<int32_t> t3(t1.begin(), t1.begin() + 60);
    for (int i = 0; i < 50; ++i) t3.push_back(7);
    auto t4 = t2;
    for (int i = 0; i < 40; ++i) t4.push_back(9);

    const HostSnap r1 = synth_snap(t1, layout), r2 = synth_snap(t2, layout);
    const HostSnap r3 = synth_snap(t3, layout), r4 = synth_snap(t4, layout);

    std::vector<SharedSnap> s;
    s.reserve(4);
    s.push_back(dedup_insert(r1, {}, layout, kFp, 16));
    s.push_back(dedup_insert(r2, mut_peers(s), layout, kFp, 16));
    s.push_back(dedup_insert(r3, mut_peers(s), layout, kFp, 16));
    s.push_back(dedup_insert(r4, mut_peers(s), layout, kFp, 16));

    // S1a [0..60) ref=4, S1b [60..100) ref=3, S2 [100..160) ref=2
    EXPECT(s[0].segments.size() == 2);
    EXPECT(s[1].segments.size() == 3);
    EXPECT(s[2].segments.size() == 1);
    EXPECT(s[3].segments.size() == 3);
    const std::weak_ptr<const KvSegment> w_a = s[0].segments[0];
    const std::weak_ptr<const KvSegment> w_b = s[0].segments[1];
    const std::weak_ptr<const KvSegment> w_c = s[1].segments[2];
    EXPECT(w_a.use_count() == 4);
    EXPECT(w_b.use_count() == 3);
    EXPECT(w_c.use_count() == 2);

    const std::vector<const HostSnap*> refs = {&r1, &r2, &r3, &r4};
    for (size_t i = 0; i < 4; ++i) EXPECT(snaps_equal(materialize_snap(s[i], layout), *refs[i]));
    const StashAccounting acc = compute_stash_accounting(const_peers(s), {0, 0, 0, 0}, nullptr);
    EXPECT(acc.stats.shared_segments == 3);
    EXPECT(static_cast<double>(acc.stats.saved_bytes) / static_cast<double>(acc.stats.logical_bytes) >= 0.45);

    s[0] = {};
    EXPECT(w_a.use_count() == 3);
    EXPECT(w_b.use_count() == 2);
    EXPECT(w_c.use_count() == 2);
    s[1] = {};
    EXPECT(w_a.use_count() == 2);
    EXPECT(w_b.use_count() == 1);
    EXPECT(w_c.use_count() == 1);
    EXPECT(snaps_equal(materialize_snap(s[3], layout), r4));
    s[3] = {};
    EXPECT(w_a.use_count() == 1);
    EXPECT(w_b.expired());
    EXPECT(w_c.expired());
    EXPECT(snaps_equal(materialize_snap(s[2], layout), r3));
    s[2] = {};
    EXPECT(w_a.expired());
}

void test_edge_cases_empty_short_dup_mismatch_and_opaque() {
    const SnapLayout layout{{16}, 1, 8, 4};
    const auto ta = make_tokens(64, 1);
    const std::vector<int32_t> tb(64, 9);
    SharedSnap sa = dedup_insert(synth_snap(ta, layout), {}, layout, kFp, 16);
    SharedSnap sb = dedup_insert(synth_snap(tb, layout), {&sa}, layout, kFp, 16);
    EXPECT(!sa.shared() && !sb.shared());

    std::vector<int32_t> tc = ta;
    for (size_t i = 8; i < tc.size(); ++i) tc[i] = 8;
    SharedSnap sc = dedup_insert(synth_snap(tc, layout), {&sa}, layout, kFp, 16);
    EXPECT(!sc.shared());

    // Exact duplicate tokens with unaligned length (67 -> aligned 64)
    const auto td = make_tokens(67, 3);
    const HostSnap rd = synth_snap(td, layout);
    SharedSnap sd1 = dedup_insert(rd, {}, layout, kFp, 16);
    SharedSnap sd2 = dedup_insert(rd, {&sd1}, layout, kFp, 16);
    EXPECT(sd1.shared() && sd2.shared() && sd2.prefix_tokens == 64);
    EXPECT(snaps_equal(materialize_snap(sd1, layout), rd) && snaps_equal(materialize_snap(sd2, layout), rd));

    // Intentional KV byte mismatch refuses aliasing and stays byte-exact
    HostSnap rd_alt = rd;
    rd_alt.kv[10] ^= 0xffu;
    SharedSnap sd3 = dedup_insert(rd_alt, {&sd1}, layout, kFp, 16);
    EXPECT(!sd3.shared() && snaps_equal(materialize_snap(sd3, layout), rd_alt));

    SharedSnap sop = dedup_insert(rd, {&sd1}, SnapLayout{}, kFp, 16);
    EXPECT(!sop.shared() && snaps_equal(materialize_snap(sop, SnapLayout{}), rd));
}

uintmax_t dir_total_bytes(const fs::path& dir) {
    uintmax_t sum = 0;
    for (const auto& f : fs::directory_iterator(dir))
        if (f.is_regular_file()) sum += f.file_size();
    return sum;
}

void verify_v5_readback(const fs::path& dir, const std::vector<int32_t>& tok, const HostSnap& ref,
                        const std::vector<float>& logits) {
    const std::string p = checkpoint_path(dir.string(), kFp, tok);
    std::vector<int32_t> read_tok;
    bool has_lg = false;
    EXPECT(read_checkpoint_tokens(p, kFp, read_tok, has_lg) && read_tok == tok && has_lg);
    std::vector<SegHash> seg_ids;
    EXPECT(read_checkpoint_seg_refs(p, kFp, seg_ids) && !seg_ids.empty());
    HostSnap got;
    std::vector<float> got_lg;
    EXPECT(read_checkpoint(p, {kFp, tok, kVocab, ref.state.size()}, got_lg, got));
    EXPECT(snaps_equal(got, ref) && got_lg == logits);
}

void test_ssd_shared_segments_and_pruning(const fs::path& base) {
    const SnapLayout layout{{32, 32}, 2, 16, 4};
    const auto pfx = make_tokens(120, 7);
    auto t1 = pfx, t2 = pfx;
    for (int i = 0; i < 40; ++i) t1.push_back(4), t2.push_back(5);
    const HostSnap r1 = synth_snap(t1, layout), r2 = synth_snap(t2, layout);
    const std::vector<float> logits(kVocab, 0.75f);

    const fs::path d_v4 = base / "v4", d_v5 = base / "v5";
    fs::create_directories(d_v4), fs::create_directories(d_v5);
    {
        DiskCacheWriter w4;
        w4.start(d_v4.string(), kFp, 1.0, {});
        EXPECT(w4.enqueue(r1, logits) && w4.enqueue(r2, logits));
        w4.flush(), w4.stop();
    }
    const uintmax_t v4_bytes = dir_total_bytes(d_v4);
    const double tight_gb = static_cast<double>(v4_bytes) * 0.78 / 1e9;

    std::vector<SharedSnap> ram;
    ram.reserve(2);
    ram.push_back(dedup_insert(r1, {}, layout, kFp, 16));
    ram.push_back(dedup_insert(r2, mut_peers(ram), layout, kFp, 16));

    DiskCacheWriter w5;
    // Trailing slash exercises path-separator / normalization mismatches against directory_iterator (Windows
    // regression)
    w5.start(d_v5.string() + "/", kFp, tight_gb, {}, layout, 16);
    EXPECT(w5.enqueue_shared(ram[0], logits));
    w5.flush();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT(w5.enqueue_shared(ram[1], logits));
    w5.flush();
    EXPECT(w5.count() == 2);
    EXPECT(static_cast<double>(dir_total_bytes(d_v5)) < static_cast<double>(v4_bytes) * 0.75);
    verify_v5_readback(d_v5, t1, r1, logits);
    verify_v5_readback(d_v5, t2, r2, logits);

    // Small disjoint checkpoint evicts t1 ONLY while shared prefix .seg stays intact for t2
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT(w5.enqueue(synth_snap(make_tokens(32, 99), layout), logits));
    w5.flush();
    EXPECT(!fs::exists(checkpoint_path(d_v5.string(), kFp, t1)));
    EXPECT(fs::exists(checkpoint_path(d_v5.string(), kFp, t2)));
    verify_v5_readback(d_v5, t2, r2, logits);

    // Corrupt and missing .seg files are rejected cleanly with an empty HostSnap
    std::vector<SegHash> refs2;
    EXPECT(read_checkpoint_seg_refs(checkpoint_path(d_v5.string(), kFp, t2), kFp, refs2) && !refs2.empty());
    if (!refs2.empty()) {
        const std::string sp = segment_path(d_v5.string(), kFp, refs2[0]);
        std::ofstream(sp, std::ios::binary | std::ios::trunc) << "bad";
        HostSnap bad;
        std::vector<float> lg;
        EXPECT(!read_checkpoint(checkpoint_path(d_v5.string(), kFp, t2), {kFp, t2, kVocab, r2.state.size()}, lg, bad));
        EXPECT(bad.tokens.empty() && bad.kv.empty());
        fs::remove(sp);
        EXPECT(!read_checkpoint(checkpoint_path(d_v5.string(), kFp, t2), {kFp, t2, kVocab, r2.state.size()}, lg, bad));
    }

    // Large checkpoint evicts t2 and garbage-collects its remaining segments (refcount -> 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT(w5.enqueue(synth_snap(make_tokens(180, 123), layout), logits));
    w5.flush();
    EXPECT(!fs::exists(checkpoint_path(d_v5.string(), kFp, t2)));
    if (refs2.size() > 1) EXPECT(!fs::exists(segment_path(d_v5.string(), kFp, refs2[1])));
    w5.stop();
}

// Stateful mock Backend with multi-plane KV + indexer pool to test Generator RAM budget, restore, and /status.
class MultiPlaneBackend final : public tona::backend::Backend {
public:
    MultiPlaneBackend(uint32_t vocab, int64_t max_ctx, SnapLayout layout)
        : vocab_(vocab), max_ctx_(max_ctx), layout_(std::move(layout)) {}

    tona::backend::Info info() const override { return {"mock-multiplane"}; }
    const tona::backend::Stats& stats() const override { return stats_; }
    const float* forward(const int32_t* tok, int nb) override {
        pending_.assign(tok, tok + nb);
        logits_.assign(static_cast<size_t>(nb) * vocab_, -2.0f);
        for (int i = 0; i < nb; ++i) logits_[static_cast<size_t>(i) * vocab_ + 1] = 4.0f;
        return logits_.data();
    }
    const float* forward_multi(const int*, const int*, int, const int32_t*) override {
        throw std::runtime_error("unused");
    }
    void commit(int m) override {
        for (int i = 0; i < m; ++i) tokens_.push_back(pending_[static_cast<size_t>(i)]);
        pending_.clear();
    }
    void prefill(const int32_t* tok, int n, std::vector<float>*) override {
        tokens_.insert(tokens_.end(), tok, tok + n);
    }
    int prefill_chunk() const override { return 64; }
    void reset() override { tokens_.clear(), snap_tokens_.clear(), has_saved_ = false; }
    int64_t pos() const override { return static_cast<int64_t>(tokens_.size()); }
    int64_t max_ctx() const override { return max_ctx_; }
    const std::vector<int32_t>& tokens() const override { return tokens_; }
    void save_state() override { snap_tokens_ = tokens_, has_saved_ = true; }
    void load_state() override { tokens_ = snap_tokens_; }
    bool has_state() const override { return has_saved_; }
    const std::vector<int32_t>& snap_tokens() const override { return snap_tokens_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return snap_tokens_; }
    void stash(HostSnap& out) const override { out = synth_snap(snap_tokens_, layout_); }
    size_t stash_bytes() const override { return has_saved_ ? synth_snap(snap_tokens_, layout_).bytes() : 0; }
    void unstash(const HostSnap& in) override {
        if (!snaps_equal(in, synth_snap(in.tokens, layout_))) throw std::runtime_error("unstash byte mismatch!");
        tokens_ = snap_tokens_ = in.tokens;
        has_saved_ = true;
        unstash_count_++;
    }
    bool snap_fits(const HostSnap& in) const override {
        size_t rows = 0;
        return in.pos >= 0 && in.pos <= max_ctx_ && in.state.size() == 64 && snap_matches_layout(in, layout_, rows);
    }
    SnapLayout snap_layout() const override { return layout_; }
    size_t state_bytes() const override { return 64; }
    size_t dring_bytes() const override { return 16; }
    size_t kv_row_bytes() const override { return layout_.kv_bytes_per_token(); }
    int unstash_count() const { return unstash_count_; }

private:
    uint32_t vocab_;
    int64_t max_ctx_;
    SnapLayout layout_;
    std::vector<int32_t> tokens_, pending_, snap_tokens_;
    std::vector<float> logits_;
    tona::backend::Stats stats_;
    bool has_saved_ = false;
    int unstash_count_ = 0;
};

void test_generator_ram_budget_and_status(const fs::path& base) {
    const tona::test::TempDir dir("prompt-cache-gen");
    const std::string model_path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const auto model = tona::load_model(model_path);
    const tona::Tokenizer tok(model->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(model->chat_family());

    const SnapLayout layout{{64, 64, 64, 64}, 4, 16, 4};
    const fs::path cache_dir = base / "gen-ssd";
    fs::create_directories(cache_dir);
    std::ofstream(cache_dir / "0000000000000000-deadbeef.seg") << "foreign";
    const std::string cache_dir_slash = cache_dir.string() + "/";
    EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.00085");
    EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    EnvGuard g_disk("TONA_PROMPT_CACHE", cache_dir_slash.c_str());

    MultiPlaneBackend be(tona::test::lc::VOCAB, 4096, layout);
    Generator gen(*model, be, nullptr, tok, chat);
    Engine eng(gen, tok);

    const auto shared = make_tokens(1056, 3);
    auto p1 = shared, p2 = shared, p3 = shared, p4 = shared;
    for (int i = 0; i < 444; ++i)
        p1.push_back(1 + (i % 4)), p2.push_back(2 + (i % 4)), p3.push_back(3 + (i % 4)), p4.push_back(4 + (i % 4));
    // Switching stashes p1, p2, p3 plus the auto fork checkpoint at 1040 (4 entries > 1.5 MB logical in 0.85 MB budget)
    gen.prefill(p1);
    gen.prefill(p2);
    gen.prefill(p3);
    gen.prefill(p4);

    const StashStats st = gen.stash_stats();
    EXPECT(st.entries == 4 && st.shared_segments >= 1 && st.saved_bytes > 0);
    EXPECT(st.logical_bytes > 1200000 && st.held_bytes < st.logical_bytes * 60 / 100 && st.held_bytes <= 850000);

    const auto status = eng.status();
    EXPECT(status.contains("prompt_cache") && status["prompt_cache"].is_object());
    const auto& pc = status["prompt_cache"];
    EXPECT(pc["stashed"].get<size_t>() == 4 && pc["shared_segments"].get<size_t>() == st.shared_segments);
    EXPECT(pc["saved_bytes"].get<size_t>() == st.saved_bytes && pc["held_bytes"].get<size_t>() == st.held_bytes);
    const int before = be.unstash_count();
    EXPECT(gen.prefill(p1).reused == p1.size() && gen.prefill(p2).reused == p2.size() &&
           gen.prefill(p3).reused == p3.size());
    EXPECT(be.unstash_count() == before + 3);
    gen.prefill_warm(p1, [] { return false; });
    gen.flush_disk();
    // Fresh Generator scanning the trailing-slash cache dir preserves live .seg files and reloads cleanly
    MultiPlaneBackend be2(tona::test::lc::VOCAB, 4096, layout);
    Generator gen2(*model, be2, nullptr, tok, chat);
    EXPECT(gen2.on_disk() >= 1 && gen2.prefill(p1).reused >= 1040);
}

}  // namespace

int main() {
    return tona::test::run("test_prompt_cache", [] {
        tona::test::TempDir tmp("prompt-cache");
        tona::test::set_env("TONA_TEST_FREE_RAM_GB", "1000");  // fixed: a busy machine must not change the cases
        test_two_checkpoints_byte_identical_and_dedup();
        test_eviction_refcount_isolation();
        test_three_way_fork_chain_and_segment_split();
        test_edge_cases_empty_short_dup_mismatch_and_opaque();
        test_ssd_shared_segments_and_pruning(tmp.path());
        test_generator_ram_budget_and_status(tmp.path());
    });
}
