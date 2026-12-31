// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit and integration tests for Issue #178: intermediate checkpoint thresholds derived from measured prefill and stash
// rates (cold start, deterministic mode, small/slow vs large/fast hardware, monotonicity, the stash estimate and the
// tail position).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "server/cache/checkpoint_policy.h"
#include "testing/test_support.h"

using tona::server::CheckpointPolicy;
using tona::server::CheckpointThresholds;
using tona::server::tail_checkpoint_at;

namespace {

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

    // Extreme stall sample is clamped to kMaxStashSampleS; alone it is the estimate, next to a fast one it is not
    CheckpointPolicy stall;
    stall.observe_stash(1000.0);
    EXPECT(std::abs(stall.stash_s() - CheckpointPolicy::kMaxStashSampleS) < 1e-6);
    stall.observe_stash(0.10);
    EXPECT(std::abs(stall.stash_s() - 0.10) < 1e-6);
}

// One slow stash (a machine under memory pressure: 0.63 s against 0.04 s) must not raise the break-even to the tail
// maximum. The estimate is the fastest of the last kStashWindow stashes, and a machine that stays slow is believed.
void test_one_slow_stash_does_not_decide() {
    CheckpointPolicy p;
    p.observe_prefill(6208, 1.4);  // 4,434 tok/s, the first request of the log pattern
    p.observe_stash(0.63);
    EXPECT(p.thresholds().tail_min == CheckpointPolicy::kMaxTailTokens);  // alone it is all there is
    p.observe_stash(0.04);
    EXPECT(std::abs(p.stash_s() - 0.04) < 1e-9);
    EXPECT(p.thresholds().tail_min < 1200 && p.thresholds().tail_min > 1000);
    for (int i = 0; i < 3; ++i) p.observe_stash(0.5);  // the fast one is still in the window
    EXPECT(std::abs(p.stash_s() - 0.04) < 1e-9);
    p.observe_stash(0.5);  // it leaves: four slow stashes in a row
    EXPECT(std::abs(p.stash_s() - 0.5) < 1e-9);
}

// The tail checkpoint is worth what it saves, its position beyond the best start, not what the prompt shares with an
// older one. The long first prompt of the log pattern (127,970 tokens, 12 of fixed end, a 1,906-token head shared with
// an older chat) gets one at any break-even; a short chat gets none that it did not get before.
void test_tail_checkpoint_position() {
    const CheckpointThresholds slow{4096, 8192, 16384, 32768, 1024};
    const CheckpointThresholds fast{960, 1920, 3840, 7680, 960};
    constexpr size_t margin = 16;
    for (const CheckpointThresholds& th : {slow, fast}) {
        EXPECT(tail_checkpoint_at(1906, 12, 0, 127970, margin, th) == 127970 - 12 - margin);
        EXPECT(tail_checkpoint_at(0, 12, 0, 127970, margin, th) == 0);                  // no older prompt: no evidence
        EXPECT(tail_checkpoint_at(1906, th.tail_max + 1, 0, 127970, margin, th) == 0);  // not a fixed end
    }
    // Everything the checkpoint would save is already there: the best start is as far as the position
    EXPECT(tail_checkpoint_at(1906, 12, 127000, 127970, margin, fast) == 0);
    // Short chats: no more checkpoints than before (before: lcp >= best + tail_min, which only a long enough
    // shared start passes; now the position decides, and a prompt shorter than best + tail_min + tail + margin has
    // none)
    for (size_t size = 100; size < 5000; size += 37)
        for (size_t lcp : {50u, 700u, 1906u})
            for (const CheckpointThresholds& th : {slow, fast})
                if (size < th.tail_min + 12 + margin) EXPECT(tail_checkpoint_at(lcp, 12, 0, size, margin, th) == 0);
}

}  // namespace

int main() {
    return tona::test::run("test_checkpoint_policy", [] {
        test_head_after_older_head();
        test_cold_start_and_deterministic();
        test_hardware_regimes();
        test_monotonicity_and_bounds();
        test_ema_and_invalid_samples();
        test_one_slow_stash_does_not_decide();
        test_tail_checkpoint_position();
    });
}
