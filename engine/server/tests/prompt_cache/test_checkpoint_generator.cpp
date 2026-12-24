// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Generator integration tests of the checkpoint thresholds: the mock backend runs on a synthetic clock, so the measured
// prefill and stash rates, and with them the checkpoints a prompt gets, are exact.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf/tokenizer.h"
#include "models/chat/chat_format.h"
#include "models/model_registry.h"
#include "server/cache/checkpoint_policy.h"
#include "server/generator.h"
#include "server/tests/prompt_cache/stash_contract.h"
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::backend::HostSnap;
using tona::backend::SnapLayout;
using tona::server::CheckpointPolicy;
using tona::server::CheckpointThresholds;
using tona::server::Generator;
using tona::server::tail_checkpoint_at;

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

// Deterministic mock Backend with synthetic clock hooks for Generator integration testing.
class RateBackend final : public tona::backend::Backend {
public:
    RateBackend(uint32_t vocab, int64_t max_ctx, SnapLayout layout, double& clock_ms, double ms_per_tok,
                double stash_ms)
        : vocab_(vocab),
          max_ctx_(max_ctx),
          layout_(std::move(layout)),
          clock_ms_(clock_ms),
          ms_per_tok_(ms_per_tok),
          stash_ms_(stash_ms) {}

    void set_stash_ms(double ms) { stash_ms_ = ms; }
    tona::backend::Info info() const override { return {"mock-rate"}; }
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
        clock_ms_ += static_cast<double>(n) * ms_per_tok_;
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
    void stash(HostSnap& out) const override {
        clock_ms_ += stash_ms_;
        out = build_snap(snap_tokens_);
    }
    size_t stash_bytes() const override { return has_saved_ ? build_snap(snap_tokens_).bytes() : 0; }
    void unstash(const HostSnap& in) override {
        const HostSnap want = build_snap(in.tokens);
        if (in.kv != want.kv || in.pool != want.pool || in.state != want.state)
            throw std::runtime_error("unstash byte mismatch");
        tokens_ = snap_tokens_ = in.tokens;
        has_saved_ = true;
    }
    bool snap_fits(const HostSnap& in) const override {
        size_t rows = 0;
        return in.pos >= 0 && in.pos <= max_ctx_ && in.state.size() == 32 &&
               tona::server::snap_matches_layout(in, layout_, rows);
    }
    SnapLayout snap_layout() const override { return layout_; }
    size_t state_bytes() const override { return 32; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return layout_.kv_bytes_per_token(); }

private:
    static void fill_kv(const std::vector<int32_t>& toks, const SnapLayout& layout, tona::backend::Bytes& kv) {
        const size_t n = toks.size();
        kv.resize(n * layout.kv_bytes_per_token());
        size_t off = 0;
        for (size_t p = 0; p < layout.kv_plane_bytes.size(); ++p) {
            const size_t w = layout.kv_plane_bytes[p];
            for (size_t t = 0; t < n; ++t) {
                const size_t tv = static_cast<size_t>(toks[t]);
                for (size_t b = 0; b < w; ++b)
                    kv[off + t * w + b] = static_cast<uint8_t>((tv * 31 + p * 17 + b + t) & 0xffu);
            }
            off += n * w;
        }
    }

    static void fill_pool(size_t n, const SnapLayout& layout, tona::backend::Bytes& pool) {
        if (layout.pool_planes == 0) return;
        const size_t rows = n / layout.pool_block + 1;
        const size_t w = layout.pool_row_bytes;
        pool.resize(layout.pool_planes * rows * w);
        for (size_t p = 0; p < layout.pool_planes; ++p) {
            for (size_t r = 0; r < rows; ++r) {
                for (size_t b = 0; b < w; ++b)
                    pool[(p * rows + r) * w + b] = static_cast<uint8_t>((p * 13 + r * 7 + b) & 0xffu);
            }
        }
    }

    HostSnap build_snap(const std::vector<int32_t>& toks) const {
        HostSnap h;
        h.tokens = toks;
        h.pos = static_cast<int64_t>(toks.size());
        h.state.resize(32);
        for (size_t i = 0; i < 32; ++i) h.state[i] = static_cast<uint8_t>((toks.size() + i) & 0xffu);
        fill_kv(toks, layout_, h.kv);
        fill_pool(toks.size(), layout_, h.pool);
        return h;
    }

    uint32_t vocab_;
    int64_t max_ctx_;
    SnapLayout layout_;
    double& clock_ms_;
    double ms_per_tok_;
    double stash_ms_;
    std::vector<int32_t> tokens_, pending_, snap_tokens_;
    std::vector<float> logits_;
    tona::backend::Stats stats_;
    bool has_saved_ = false;
};

std::vector<int32_t> make_seq(size_t n, int32_t fill) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>((i + static_cast<size_t>(fill)) % 9 + 1);
    return v;
}

void test_generator_adapts_slow_vs_fast() {
    const tona::test::TempDir dir("ckpt-policy-gen");
    const std::string model_path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const auto model = tona::load_model(model_path);
    const tona::Tokenizer tok(model->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(model->chat_family());
    const SnapLayout layout{{16, 16}, 2, 8, 4};

    EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.5");
    EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    EnvGuard g_disk("TONA_PROMPT_CACHE", nullptr);

    // 1. Slow machine (200 tok/s -> 5 ms/tok, 40 ms stash): tail_min drops to 256, fork_min to 512.
    // A 700-token shared prefix (below old hardcoded 1024) now gets an intermediate fork checkpoint AND shares KV!
    {
        double clk = 0.0;
        RateBackend be(tona::test::lc::VOCAB, 8192, layout, clk, 5.0, 40.0);
        Generator gen(*model, be, nullptr, tok, chat);
        gen.set_slice_clock([&] { return clk; });

        const auto pfx = make_seq(700, 1);
        auto p1 = pfx, p2 = pfx;
        for (int i = 0; i < 500; ++i) p1.push_back(2), p2.push_back(3);

        gen.prefill(p1);
        EXPECT(gen.checkpoint_policy().has_prefill());
        const auto info2 = gen.prefill(p2);
        EXPECT(gen.checkpoint_policy().has_stash());
        const CheckpointThresholds th = gen.checkpoint_thresholds();
        EXPECT(th.tail_min == 256 && th.fork_min == 512);
        EXPECT(info2.ckpt == 700 - 16);
        EXPECT(gen.stash_stats().shared_segments >= 1 && gen.stash_stats().saved_bytes > 0);
        // Restoring p1 from shared prefix stash stays byte-exact (checked inside RateBackend::unstash)
        EXPECT(gen.prefill(p1).reused == p1.size());
    }

    // 2. Fast GPU (6000 tok/s -> 0.1667 ms/tok, 100 ms stash): tail_min rises to 3584, fork_min to 7168.
    // A 1400-token shared prefix (above old hardcoded 1024) skips unnecessary intermediate checkpointing!
    {
        double clk = 0.0;
        RateBackend be(tona::test::lc::VOCAB, 8192, layout, clk, 1.0 / 6.0, 100.0);
        Generator gen(*model, be, nullptr, tok, chat);
        gen.set_slice_clock([&] { return clk; });

        // Warm measurement with one stash (switch from a disjoint 1200-token prompt) so both rates are observed
        gen.prefill(make_seq(1200, 5));
        const auto pfx = make_seq(1400, 1);
        auto p1 = pfx, p2 = pfx;
        for (int i = 0; i < 600; ++i) p1.push_back(4), p2.push_back(5);

        gen.prefill(p1);
        const CheckpointThresholds th = gen.checkpoint_thresholds();
        EXPECT(th.tail_min >= 3000 && th.fork_min >= 6000 && th.stash_min == 1024);
        const auto info2 = gen.prefill(p2);
        EXPECT(info2.ckpt == 0);
        EXPECT(gen.stashed() >= 2);
    }
}

// What the thresholds do not do: a checkpoint is written inside a prefill, at a fork with another conversation, at the
// start of the last message or at a hint. A conversation that continues with more tokens than tail_min, all of them in
// the last message, gets none at its end (its displacement write is the SSD file of keep_current instead).
void test_continuation_gets_no_checkpoint() {
    const tona::test::TempDir dir("ckpt-policy-cont");
    const std::string model_path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const auto model = tona::load_model(model_path);
    const tona::Tokenizer tok(model->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(model->chat_family());
    const SnapLayout layout{{16, 16}, 2, 8, 4};
    EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.5");
    EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    EnvGuard g_disk("TONA_PROMPT_CACHE", nullptr);

    double clk = 0.0;
    RateBackend be(tona::test::lc::VOCAB, 8192, layout, clk, 1.0 / 6.0, 100.0);
    Generator gen(*model, be, nullptr, tok, chat);
    gen.set_slice_clock([&] { return clk; });
    auto p1 = make_seq(1400, 1);
    gen.prefill(p1);
    // Only the prefill is measured, no stash: the stash time keeps its prior, so tail_min follows the prefill rate
    EXPECT(gen.checkpoint_policy().has_prefill() && !gen.checkpoint_policy().has_stash());
    const size_t tail_min = gen.checkpoint_thresholds().tail_min;
    EXPECT(tail_min > CheckpointPolicy::kMinTailTokens);
    auto p2 = p1;
    for (size_t i = 0; i < tail_min + 600; ++i) p2.push_back(static_cast<int32_t>(i % 7 + 1));
    const auto info = gen.prefill(p2);
    EXPECT(info.reused == p1.size());
    EXPECT(info.ckpt == 0 && !info.tail);
}

// The log pattern with the numbers scaled down: a 2K-token chat, then a long first prompt that shares a short head with
// it, then its continuation with a changed end. The first stash of the process is slow (memory pressure), the next
// ones are fast. The long prompt gets its tail checkpoint, so the continuation reads only what is new.
void test_slow_first_stash_keeps_the_tail_checkpoint() {
    const tona::test::TempDir dir("ckpt-policy-slow-first");
    const std::string model_path = tona::test::lc::write_tiny_bolt(dir, "tiny.gguf");
    const auto model = tona::load_model(model_path);
    const tona::Tokenizer tok(model->gguf());
    const tona::server::ChatFormat& chat = tona::server::chat_format(model->chat_family());
    const SnapLayout layout{{16, 16}, 2, 8, 4};
    EnvGuard g_ram("TONA_PROMPT_RAM_GB", "0.5");
    EnvGuard g_res("TONA_TEST_STASH_RESERVE_GB", "0");
    EnvGuard g_disk("TONA_PROMPT_CACHE", nullptr);

    double clk = 0.0;
    RateBackend be(tona::test::lc::VOCAB, 32768, layout, clk, 0.25, 630.0);  // 4,000 tok/s, a slow first stash
    Generator gen(*model, be, nullptr, tok, chat);
    gen.set_slice_clock([&] { return clk; });
    const auto end = make_seq(12, 7);
    auto head_chat = make_seq(1900, 1);  // the short chat: 1,900 tokens of head, then its own 12-token end
    head_chat.insert(head_chat.end(), end.begin(), end.end());
    gen.prefill(make_seq(2000, 5));  // the warm request
    gen.prefill(head_chat);          // stashes the warm request: 0.63 s
    be.set_stash_ms(40.0);
    auto long1 = make_seq(1900, 1);  // the same head, then 20,000 tokens of its own, then the same end
    for (size_t i = 0; i < 20000; ++i) long1.push_back(static_cast<int32_t>(i % 11 + 2));
    long1.insert(long1.end(), end.begin(), end.end());
    const auto first = gen.prefill(long1);  // stashes the short chat: 0.04 s, so 0.04 s is the estimate
    EXPECT(gen.checkpoint_policy().stash_s() < 0.05);
    EXPECT(first.tail && first.ckpt == long1.size() - end.size() - 16);
    auto long2 = std::vector<int32_t>(long1.begin(), long1.end() - static_cast<ptrdiff_t>(end.size()));
    for (size_t i = 0; i < 5000; ++i) long2.push_back(static_cast<int32_t>(i % 5 + 2));
    long2.insert(long2.end(), end.begin(), end.end());
    const auto second = gen.prefill(long2);
    EXPECT(second.reused == first.ckpt);
    EXPECT(second.computed == long2.size() - first.ckpt);
}

// What the backend announces is what its stash() makes (also for the file reader: see test_checkpoint_head.cpp)
void test_announced_sizes_are_the_snapshots() {
    double clk = 0;
    SnapLayout layout;
    layout.kv_plane_bytes = {16, 16};
    RateBackend be(tona::test::lc::VOCAB, 8192, layout, clk, 1.0, 1.0);
    const std::vector<int32_t> toks = make_seq(24, 3);
    be.prefill(toks.data(), static_cast<int>(toks.size()), nullptr);
    be.save_state();
    EXPECT(tona::server::synth::stash_contract_problem(be).empty());
}

}  // namespace

int main() {
    return tona::test::run("test_checkpoint_generator", [] {
        test_announced_sizes_are_the_snapshots();
        test_generator_adapts_slow_vs_fast();
        test_continuation_gets_no_checkpoint();
        test_slow_first_stash_keeps_the_tail_checkpoint();
    });
}
