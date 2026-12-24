// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Adaptive prefill attention slice sizer for Metal (#179): sizes each attention command-buffer slice from measured
// GPU command-buffer duration (MTLCommandBuffer.GPUEndTime - GPUStartTime) so shallow contexts avoid redundant
// command-buffer splits while deep contexts stay below the 0.5 s macOS throttling threshold (metal/AGENTS.md).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace tona::metal {

class AttnSliceSizer {
public:
    static constexpr double kTargetSec = 0.25;  // half of the 0.5 s command-buffer ceiling (metal/AGENTS.md)
    static constexpr double kSafetySec = 0.40;  // immediate shrink threshold
    static constexpr uint32_t kMinSlice = 64;   // multiple of 16 (covers bq=8 and bq=16 prefill tiles)
    static constexpr uint32_t kMaxSlice = 2048;
    static constexpr uint32_t kAlign = 16;

    // Aligns non-zero fixed overrides to kAlign (covers bq=8 and bq=16 tiled prefill kernels) within [kAlign,
    // kMaxSlice]; 0 keeps adaptive sizing enabled.
    static uint32_t align_fixed(uint32_t v) {
        if (v == 0) return 0;
        const uint32_t clamped = std::clamp(v, kAlign, kMaxSlice);
        return std::max(kAlign, (clamped / kAlign) * kAlign);
    }

    explicit AttnSliceSizer(uint32_t fixed_override = 0) : fixed_(align_fixed(fixed_override)) {}

    // Next slice token count for prefill starting at position `pos` with `rem` tokens left in the chunk.
    uint32_t next(uint64_t pos, uint32_t rem) const {
        if (rem == 0) return 0;
        if (fixed_ > 0) return std::min(rem, fixed_);
        if (!has_sample_) return std::min(rem, initial_slice(pos, rem));
        const double ctx = std::max<double>((double)pos + 256.0, 512.0);
        const double desired = kTargetSec / (sec_per_tok_ctx_ * ctx);
        return std::min(rem, clamp_align(desired));
    }

    // Record the measured GPU time (seconds) of an attention command buffer covering `tokens` starting at `pos`.
    void observe(uint64_t pos, uint32_t tokens, double gpu_sec) {
        if (fixed_ > 0 || tokens == 0 || !std::isfinite(gpu_sec) || gpu_sec <= 0.0) return;
        const double ctx = std::max<double>((double)pos + 0.5 * (double)tokens, 256.0);
        const double rate = gpu_sec / ((double)tokens * ctx);
        if (!has_sample_) {
            sec_per_tok_ctx_ = rate;
            has_sample_ = true;
            return;
        }
        if (gpu_sec > kSafetySec)
            sec_per_tok_ctx_ = std::max(sec_per_tok_ctx_, rate);
        else
            sec_per_tok_ctx_ = 0.7 * sec_per_tok_ctx_ + 0.3 * rate;
    }

    // A command buffer of `tokens` at `pos` that macOS cancelled after `gpu_sec`: counted as at least twice the safety
    // time, so the next slice there is at most about a third of this one (0.25 s target over 0.8 s)
    void failed(uint64_t pos, uint32_t tokens, double gpu_sec) {
        observe(pos, tokens, std::isfinite(gpu_sec) ? std::max(gpu_sec, 2.0 * kSafetySec) : 2.0 * kSafetySec);
    }

    bool has_sample() const { return has_sample_; }
    double rate() const { return sec_per_tok_ctx_; }

private:
    static uint32_t initial_slice(uint64_t pos, uint32_t rem) {
        const uint64_t end = pos + rem;
        if (end <= 4096) return kMaxSlice;
        if (end <= 16384) return 512;
        return 256;
    }

    static uint32_t clamp_align(double desired) {
        const double clamped = std::clamp(desired, (double)kMinSlice, (double)kMaxSlice);
        const uint32_t aligned = ((uint32_t)clamped / kAlign) * kAlign;
        return std::max(kMinSlice, aligned);
    }

    uint32_t fixed_ = 0;
    bool has_sample_ = false;
    double sec_per_tok_ctx_ = 0.0;
};

// The runners feed the sizer the GPU time of the command buffers opened as "attend". After the last slice the next
// buffer opens as kAfterAttend, so the projection and FFN after the attention are not counted as attention time.
// Counted, they made the sizer keep slices 32 times too small on Ministral 3 at 24K and prefill 0 to 47K 7.5% slower
// (research/measurements/2026-12-24-mac-ministral-prefill-depth.md). Every model runs its slices through
// for_each_attn_slice, so none can leave that buffer open.
inline constexpr const char* kAttend = "attend";
inline constexpr const char* kAfterAttend = "after_attend";

// open(name, pos, tokens) opens a command buffer part; run(t, tokens) encodes the slice at offset t of the chunk.
template <class Open, class Run>
void for_each_attn_slice(const AttnSliceSizer& sizer, uint64_t pos0, uint32_t nb, Open&& open, Run&& run) {
    for (uint32_t t = 0; t < nb;) {
        const uint32_t sl = sizer.next(pos0 + t, nb - t);
        open(kAttend, pos0 + t, sl);
        run(t, sl);
        t += sl;
    }
    open(kAfterAttend, pos0 + nb, 0u);
}

inline bool is_after_attend(const char* name) { return std::strcmp(name, kAfterAttend) == 0; }

}  // namespace tona::metal
