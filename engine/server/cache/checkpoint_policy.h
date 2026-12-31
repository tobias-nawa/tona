// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Rate-derived intermediate checkpoint thresholds: replaces hardcoded 1024/2048/4096/8192 token cutoffs with a bounded
// break-even formula from measured prefill throughput (tok/s) and measured stash duration (s).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace tona::server {

struct CheckpointThresholds {
    size_t tail_min = 1024;      // min lost tokens before saving/advancing a RAM tail checkpoint
    size_t fork_min = 2048;      // min lost tokens before saving a RAM+SSD fork checkpoint
    size_t last_msg_min = 4096;  // min computed tokens before last_message_start to checkpoint
    size_t tail_max = 8192;      // max remaining suffix tokens treated as a fixed tail
    size_t stash_min = 1024;     // min conversation length worth stashing into RAM

    // Fewest computed tokens before the start of the last message that justify a checkpoint there. A prompt that is
    // computed from nothing ends its fixed head at that message (system prompt and tools, then the first request), and
    // the next conversation of the same client, or the same one after the client replaced its history, starts from it;
    // that is a fork's break-even. In the middle of a conversation the checkpoint is speculative and needs more.
    size_t last_msg_floor(bool cold_prompt) const { return cold_prompt ? fork_min : last_msg_min; }

    bool operator==(const CheckpointThresholds&) const = default;
};

// Online break-even estimator for intermediate checkpoints (Issue #178, research/90-adaptive-parameters-audit.md).
// A tail checkpoint pays off when recomputing the lost tokens costs at least kTailBreakEven times one stash
// (~3x a stash + restore round trip):
//   tail_min = clamp_round(kTailBreakEven * prefill_tok_s * stash_s, kMinTailTokens, kMaxTailTokens)
// Fork (RAM+SSD), last-message (speculative RAM+SSD), and fixed-tail ceiling preserve the 1:2:4:8 ratios.
// Cold start (neither rate measured) and deterministic mode return the exact canonical defaults (1024/2048/4096/8192).
// With only one rate measured the other keeps its prior (kPriorStashS, kPriorPrefillTokS): a server whose RAM stash is
// always refused never measures a stash, so its tail_min follows 6 * prefill_tok_s * 0.12 s, not the floor.
// These thresholds gate checkpoints inside a prefill (fork, last message, hint, tail), not one at the end of a turn.
// The floor for the checkpoint at the start of the last message, which ends the fixed head of a prompt. `reused` tokens
// of the prompt were found in the cache; `after_fork` says they came from a fork checkpoint (a head), not from a live
// conversation or a moving checkpoint. A prompt that reuses nothing, or only the head of another client, starts a
// conversation as far as the cache knows: what its own head adds is worth the break-even of a fork. In the middle of a
// conversation the checkpoint is speculative and needs more.
inline size_t head_floor(const CheckpointThresholds& th, size_t reused, bool after_fork) {
    return th.last_msg_floor(reused == 0 || after_fork);
}

// Where the tail checkpoint of a prompt goes (0: none). An older prompt shares `lcp` tokens with this one and deviates
// there; the `tail` tokens it has behind that point are the fixed end this prompt has again, so the next request of
// this conversation probably deviates at the same place. A checkpoint `tail + margin` tokens before the end serves
// that request from there on: it saves everything up to its position beyond the best start `best_len` the cache
// offers now, and that, not what this prompt shares with an older one, is what a stash (6 of them in the break-even,
// `th.tail_min`) has to earn. A long first prompt that shares only a short head with an older chat, whose state cannot
// be rewound, would otherwise be read again whole by its continuation.
inline size_t tail_checkpoint_at(size_t lcp, size_t tail, size_t best_len, size_t prompt_size, size_t margin,
                                 const CheckpointThresholds& th) {
    if (lcp == 0 || tail > th.tail_max || prompt_size <= tail + margin) return 0;
    const size_t at = prompt_size - tail - margin;
    return at >= best_len + th.tail_min ? at : 0;
}

class CheckpointPolicy {
public:
    // Dimensionless break-even multiplier: 6x one stash (~3x stash+restore round trip).
    // At the RX 9060 XT reference (1422 tok/s prefill, 0.12 s stash; research/measurements/2026-10-26-auto-mode.md),
    // 6.0 * 1422.2 * 0.12 = 1024 tokens.
    static constexpr double kTailBreakEven = 6.0;
    static constexpr double kPriorStashS = 0.12;  // s, midpoint of 60-180 ms RX 9060 XT stash range
    static constexpr double kPriorPrefillTokS = 1024.0 / (kTailBreakEven * kPriorStashS);
    static constexpr double kEmaAlpha = 0.25;  // smooths noise across ~4 observations
    static constexpr size_t kStashWindow = static_cast<size_t>(1.0 / kEmaAlpha);  // the same ~4 observations

    static constexpr size_t kMinTailTokens = 256;     // aligns with kDefaultMinPrefixTokens (#167)
    static constexpr size_t kMaxTailTokens = 4096;    // bounds recompute loss even on fast GPUs
    static constexpr size_t kGranule = 64;            // token rounding step (multiple of pool_block = 4)
    static constexpr size_t kDefaultStashMin = 1024;  // upper bound on minimum conversation length to stash

    // Sample filters: ignore tiny or sub-millisecond calls (mock backends / timer noise) and clamp outliers.
    static constexpr size_t kMinPrefillSampleTokens = 64;
    static constexpr double kMinPrefillSampleS = 1e-3;  // 1 ms
    static constexpr double kMinStashSampleS = 1e-4;    // 0.1 ms (covers fast unified-memory copies)
    static constexpr double kMinRateTokS = 1.0;
    static constexpr double kMaxRateTokS = 1e6;
    static constexpr double kMaxStashSampleS = 30.0;
    static constexpr double kMinDiskSampleS = 1e-4;

    void observe_prefill(size_t tokens, double seconds) {
        if (tokens < kMinPrefillSampleTokens || !std::isfinite(seconds) || seconds < kMinPrefillSampleS) return;
        const double rate = std::clamp(static_cast<double>(tokens) / seconds, kMinRateTokS, kMaxRateTokS);
        prefill_tok_s_ = has_prefill_ ? (1.0 - kEmaAlpha) * prefill_tok_s_ + kEmaAlpha * rate : rate;
        has_prefill_ = true;
    }

    // The stash estimate is the fastest of the last kStashWindow stashes: the noise of a stash is one-sided (a copy is
    // never faster than the memory it runs on, but swapping or another copy makes it slower), and one slow sample
    // (0.63 s against 0.04 to 0.10 s, a machine under memory pressure) must not raise the break-even above the tail
    // maximum and switch the checkpoints off for the next requests.
    void observe_stash(double seconds) {
        if (!std::isfinite(seconds) || seconds < kMinStashSampleS) return;
        recent_stash_[stash_seen_++ % kStashWindow] = std::clamp(seconds, kMinStashSampleS, kMaxStashSampleS);
        const size_t n = std::min(stash_seen_, kStashWindow);
        stash_s_ = *std::min_element(recent_stash_.begin(), recent_stash_.begin() + static_cast<ptrdiff_t>(n));
        has_stash_ = true;
    }

    // The disk rate (bytes/s) of the checkpoint files: a read is the measurement that counts; until one was made the
    // rate of the last file this process wrote stands in (same disk, page cache included, so a first estimate only)
    void observe_disk(double bytes, double seconds, bool is_read) {
        if (!std::isfinite(seconds) || seconds < kMinDiskSampleS || bytes <= 0 || (has_disk_read_ && !is_read)) return;
        const double rate = bytes / seconds;
        disk_bytes_s_ = has_disk_read_ && is_read ? (1.0 - kEmaAlpha) * disk_bytes_s_ + kEmaAlpha * rate : rate;
        has_disk_ = true, has_disk_read_ = has_disk_read_ || is_read;
    }
    // Reading a file of `bytes` takes less time than computing `tokens` again. Both rates must be measured, else the
    // answer is yes (the first read is the measurement).
    bool load_pays(double bytes, size_t tokens) const {
        if (!has_disk_ || !has_prefill_) return true;
        return bytes / disk_bytes_s_ < static_cast<double>(tokens) / prefill_tok_s_;
    }

    // Writing a file of `bytes` takes less time than computing `tokens` again. The rate is the writer's
    // (`write_bytes_s`), else the disk rate above; with neither the answer is yes, as in load_pays (the first file is
    // the measurement). The prefill rate falls back to the prior of the thresholds.
    bool write_pays(double bytes, size_t tokens, double write_bytes_s) const {
        const double rate = write_bytes_s > 0 ? write_bytes_s : (has_disk_ ? disk_bytes_s_ : 0.0);
        return rate <= 0 || bytes / rate < static_cast<double>(tokens) / prefill_tok_s();
    }

    CheckpointThresholds thresholds(bool deterministic = false) const {
        if (deterministic || (!has_prefill_ && !has_stash_)) return {};
        const double r_pf = has_prefill_ ? prefill_tok_s_ : kPriorPrefillTokS;
        const double t_st = has_stash_ ? stash_s_ : kPriorStashS;
        const double raw = kTailBreakEven * r_pf * t_st;
        const double bounded =
            std::clamp(raw, static_cast<double>(kMinTailTokens), static_cast<double>(kMaxTailTokens));
        const size_t tail = static_cast<size_t>(std::llround(bounded / static_cast<double>(kGranule))) * kGranule;
        return {tail, 2 * tail, 4 * tail, 8 * tail, std::min(kDefaultStashMin, tail)};
    }

    bool has_prefill() const { return has_prefill_; }
    bool has_stash() const { return has_stash_; }
    double prefill_tok_s() const { return has_prefill_ ? prefill_tok_s_ : kPriorPrefillTokS; }
    double stash_s() const { return has_stash_ ? stash_s_ : kPriorStashS; }

private:
    double prefill_tok_s_ = kPriorPrefillTokS;
    double stash_s_ = kPriorStashS;
    std::array<double, kStashWindow> recent_stash_{};
    size_t stash_seen_ = 0;
    bool has_prefill_ = false;
    bool has_stash_ = false;
    double disk_bytes_s_ = 0;
    bool has_disk_ = false, has_disk_read_ = false;
};

}  // namespace tona::server
