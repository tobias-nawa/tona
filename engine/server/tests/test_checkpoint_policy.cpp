// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit and integration tests for Issue #178: intermediate checkpoint thresholds derived from measured prefill and stash
// rates (cold start, deterministic mode, small/slow vs large/fast hardware, monotonicity, and Generator integration).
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
#include "testing/lilicorr_fixture.h"
#include "testing/test_support.h"

using tona::backend::HostSnap;
using tona::backend::SnapLayout;
using tona::server::CheckpointPolicy;
using tona::server::CheckpointThresholds;
using tona::server::Generator;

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

void expect_ratios(const CheckpointThresholds& t) {
    EXPECT(t.tail_min >= CheckpointPolicy::kMinTailTokens);
    EXPECT(t.tail_min <= CheckpointPolicy::kMaxTailTokens);
    EXPECT(t.tail_min % CheckpointPolicy::kGranule == 0);
    EXPECT(t.fork_min == 2 * t.tail_min);
    EXPECT(t.last_msg_min == 4 * t.tail_min);
    EXPECT(t.tail_max == 8 * t.tail_min);
    EXPECT(t.stash_min == std::min(CheckpointPolicy::kDefaultStashMin, t.tail_min));
    // A prompt that starts cold ends its fixed head at the last message: that head is worth a fork's break-even, not
    // the speculative one of a message in the middle of a conversation
    EXPECT(t.last_msg_floor(true) == t.fork_min);
    EXPECT(t.last_msg_floor(false) == t.last_msg_min);
}

// A head of 2,800 tokens is checkpointed cold. Other heads that start with it are judged on what they add: 400 tokens
// (a 3,200 head) and 1,300 (a 4,100 head) are under the break-even of a fork, 2,200 (a 5,000 head) are over it. Before,
// a head that continued a checkpoint was judged like a message in the middle of a conversation (4,096 more tokens).
void test_head_after_older_head() {
    const CheckpointThresholds th{};  // the canonical thresholds of a cold start
    constexpr size_t kOlder = 2800;
    const auto pays = [&](size_t at, size_t reused, bool after_fork) {
        return at >= reused + head_floor(th, reused, after_fork);
    };
    EXPECT(pays(2800, 0, false));
    EXPECT(!pays(3200, kOlder, true));
    EXPECT(!pays(4100, kOlder, true));
    EXPECT(pays(5000, kOlder, true));
    EXPECT(!pays(5000, kOlder, false));  // continuing a live conversation: speculative, as before
    EXPECT(head_floor(th, kOlder, false) == th.last_msg_min);
    EXPECT(head_floor(th, 0, false) == th.fork_min);
}

void test_cold_start_and_deterministic() {
    CheckpointPolicy p;
    EXPECT(!p.has_prefill());
    EXPECT(!p.has_stash());
    const CheckpointThresholds def{1024, 2048, 4096, 8192, 1024};
    EXPECT(p.thresholds(false) == def);
    EXPECT(p.thresholds(true) == def);

    // Deterministic mode always stays pinned to canonical defaults regardless of measured rates
    p.observe_prefill(1000, 10.0);  // slow 100 tok/s
    p.observe_stash(0.01);          // fast 10 ms stash
    EXPECT(p.thresholds(true) == def);
    EXPECT(p.thresholds(false).tail_min == CheckpointPolicy::kMinTailTokens);

    CheckpointPolicy fast;
    fast.observe_prefill(10000, 0.5);  // fast 20,000 tok/s
    fast.observe_stash(0.5);           // slow 500 ms stash
    EXPECT(fast.thresholds(true) == def);
    EXPECT(fast.thresholds(false).tail_min == CheckpointPolicy::kMaxTailTokens);
}

void test_hardware_regimes() {
    // Reference RX 9060 XT (Coder 30K: ~1422 tok/s, 120 ms stash) reproduces exact 1024/2048/4096/8192
    {
        CheckpointPolicy p;
        p.observe_prefill(1422, 1.0);
        p.observe_stash(0.12);
        const CheckpointThresholds t = p.thresholds();
        EXPECT(t == (CheckpointThresholds{1024, 2048, 4096, 8192, 1024}));
    }
    // Small 8 GB GPU (600 tok/s, 100 ms stash): raw = 360 -> rounds to 384
    {
        CheckpointPolicy p;
        p.observe_prefill(1200, 2.0);
        p.observe_stash(0.10);
        const CheckpointThresholds t = p.thresholds();
        EXPECT(t == (CheckpointThresholds{384, 768, 1536, 3072, 384}));
        expect_ratios(t);
    }
    // Slow Mac / CPU-only (200 tok/s, 40 ms unified stash): clamps to floor 256
    {
        CheckpointPolicy p;
        p.observe_prefill(400, 2.0);
        p.observe_stash(0.04);
        const CheckpointThresholds t = p.thresholds();
        EXPECT(t == (CheckpointThresholds{256, 512, 1024, 2048, 256}));
        expect_ratios(t);
    }
    // Fast 24+ GB GPU (6000 tok/s, 80 ms stash): raw = 2880 -> 2880 (stash_min stays capped at 1024)
    {
        CheckpointPolicy p;
        p.observe_prefill(6000, 1.0);
        p.observe_stash(0.08);
        const CheckpointThresholds t = p.thresholds();
        EXPECT(t == (CheckpointThresholds{2880, 5760, 11520, 23040, 1024}));
        expect_ratios(t);
    }
    // Ultra-fast GPU / slow deep stash (12000 tok/s, 150 ms): clamps to ceiling 4096
    {
        CheckpointPolicy p;
        p.observe_prefill(12000, 1.0);
        p.observe_stash(0.15);
        const CheckpointThresholds t = p.thresholds();
        EXPECT(t == (CheckpointThresholds{4096, 8192, 16384, 32768, 1024}));
        expect_ratios(t);
    }
    // Single-sided observation uses prior for unmeasured side
    {
        CheckpointPolicy only_pf;
        only_pf.observe_prefill(500, 1.0);  // 500 tok/s * 0.12 s * 6 = 360 -> 384
        EXPECT(only_pf.has_prefill() && !only_pf.has_stash());
        EXPECT(only_pf.thresholds().tail_min == 384);

        CheckpointPolicy only_st;
        only_st.observe_stash(0.24);  // 2x prior stash -> 2048
        EXPECT(!only_st.has_prefill() && only_st.has_stash());
        EXPECT(only_st.thresholds().tail_min == 2048);
    }
}

void test_monotonicity_and_bounds() {
    // Non-decreasing in prefill rate
    size_t prev = 0;
    for (const double rate : {20.0, 100.0, 300.0, 600.0, 1000.0, 1500.0, 3000.0, 6000.0, 12000.0, 30000.0}) {
        CheckpointPolicy p;
        p.observe_prefill(1000, 1000.0 / rate);
        p.observe_stash(0.10);
        const CheckpointThresholds t = p.thresholds();
        expect_ratios(t);
        EXPECT(t.tail_min >= prev);
        prev = t.tail_min;
    }
    // Non-decreasing in stash duration
    prev = 0;
    for (const double st : {0.005, 0.02, 0.05, 0.10, 0.15, 0.25, 0.50, 2.0}) {
        CheckpointPolicy p;
        p.observe_prefill(1500, 1.0);
        p.observe_stash(st);
        const CheckpointThresholds t = p.thresholds();
        expect_ratios(t);
        EXPECT(t.tail_min >= prev);
        prev = t.tail_min;
    }
}

void test_ema_and_invalid_samples() {
    CheckpointPolicy p;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    // Invalid or sub-threshold samples are ignored cleanly
    p.observe_prefill(32, 1.0);    // < kMinPrefillSampleTokens
    p.observe_prefill(256, 0.0);   // zero seconds
    p.observe_prefill(256, -1.0);  // negative
    p.observe_prefill(256, 5e-4);  // < 1 ms (timer/mock noise)
    p.observe_prefill(256, nan);
    p.observe_prefill(256, inf);
    p.observe_stash(0.0);
    p.observe_stash(-0.1);
    p.observe_stash(1e-5);  // < 0.1 ms
    p.observe_stash(nan);
    p.observe_stash(inf);
    EXPECT(!p.has_prefill() && !p.has_stash());

    // EMA smooths rate shifts without jumping on one sample
    p.observe_prefill(1600, 1.0);  // init 1600
    EXPECT(std::abs(p.prefill_tok_s() - 1600.0) < 1e-6);
    p.observe_prefill(400, 1.0);  // 0.75 * 1600 + 0.25 * 400 = 1300
    EXPECT(std::abs(p.prefill_tok_s() - 1300.0) < 1e-6);
    for (int i = 0; i < 20; ++i) p.observe_prefill(400, 1.0);
    EXPECT(std::abs(p.prefill_tok_s() - 400.0) < 5.0);

    // Extreme stall sample is clamped to kMaxStashSampleS
    p.observe_stash(0.10);
    p.observe_stash(1000.0);  // clamped to 30.0 -> 0.75 * 0.10 + 0.25 * 30.0 = 7.575
    EXPECT(std::abs(p.stash_s() - 7.575) < 1e-6);
}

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

}  // namespace

int main() {
    return tona::test::run("test_checkpoint_policy", [] {
        test_head_after_older_head();
        test_cold_start_and_deterministic();
        test_hardware_regimes();
        test_monotonicity_and_bounds();
        test_ema_and_invalid_samples();
        test_generator_adapts_slow_vs_fast();
        test_continuation_gets_no_checkpoint();
    });
}
