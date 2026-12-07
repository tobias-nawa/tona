// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Whether a decode cycle drafts at all. A cycle with a block drafter costs the drafter (injection, block, scorer) plus
// a verify pass of the width; a cycle without drafts costs one plain pass. Where the acceptance is low the speculative
// cycle is the slower one (Bolt on the RTX 3090 Ti, code at 2K: 2.3 tokens per cycle of 25 ms against 11.1 ms per
// plain token), and the best width of the calibrated chooser cannot help once the drafter has run. The gate measures
// both rates in the real cycles (tokens per ms, exponential moving averages of tokens and of time) and takes the
// better one; the other one is probed now and then, because its rate goes stale while it is not used. The choice only
// moves the schedule: the verify pass decides every token, so the output does not change (utility-gated speculation
// for MoE: Cascade, arXiv 2506.20675).
#pragma once

namespace tona::spec {

class CycleGate {
public:
    // true: draft in this cycle. spec_probe_every / plain_probe_every: cycles between the probes of the unused mode
    bool use_spec() {
        cycles_++;
        if (spec_n_ < kWarm) return mode_ = true;
        if (plain_n_ < kPlainWarm) return mode_ = false;
        // Hysteresis: leave speculation below the plain rate, come back above it by the margin
        const double s = rate(spec_tok_, spec_ms_), p = rate(plain_tok_, plain_ms_);
        const bool spec_better = prefer_spec_ ? s >= kLeave * p : s >= kEnter * p;
        prefer_spec_ = spec_better;
        if (burst_ > 0) return --burst_, mode_ = !spec_better;
        if (cycles_ - last_switch_probe_ >= (spec_better ? kPlainProbeEvery : kSpecProbeEvery)) {
            last_switch_probe_ = cycles_;
            burst_ = spec_better ? 0 : kSpecBurst - 1;  // a plain probe is one cycle, a speculative probe a burst
            return mode_ = !spec_better;
        }
        return mode_ = spec_better;
    }

    // tokens committed by the cycle and its wall time, of the mode use_spec() returned
    void observe(int tokens, double ms) {
        if (ms <= 0) return;
        if (mode_)
            add(spec_tok_, spec_ms_, spec_n_, tokens, ms);
        else
            add(plain_tok_, plain_ms_, plain_n_, tokens, ms);
    }

    double spec_rate() const { return rate(spec_tok_, spec_ms_); }
    double plain_rate() const { return rate(plain_tok_, plain_ms_); }

private:
    static constexpr int kWarm = 6, kPlainWarm = 3, kPlainProbeEvery = 48, kSpecProbeEvery = 16, kSpecBurst = 4;
    static constexpr double kLeave = 0.98, kEnter = 1.05, kAlpha = 0.1;

    static double rate(double tok, double ms) { return ms > 0 ? tok / ms : 0.0; }
    static void add(double& tok, double& ms, int& n, int t, double m) {
        // the first observations average, then the moving average takes over
        const double a = n < 8 ? 1.0 / (n + 1) : kAlpha;
        tok = n == 0 ? t : tok + a * (t - tok);
        ms = n == 0 ? m : ms + a * (m - ms);
        n++;
    }

    double spec_tok_ = 0, spec_ms_ = 0, plain_tok_ = 0, plain_ms_ = 0;
    int spec_n_ = 0, plain_n_ = 0, burst_ = 0;
    bool prefer_spec_ = true;
    long cycles_ = 0, last_switch_probe_ = 0;
    bool mode_ = true;
};

}  // namespace tona::spec
