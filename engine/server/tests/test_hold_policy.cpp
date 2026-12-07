// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The hold rule (server/hold_policy.h) and background hold controller (server/hold_controller.h)
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

#include "core/backend.h"
#include "server/hold_controller.h"
#include "server/hold_policy.h"
#include "testing/test_support.h"

using namespace tona::server;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) std::printf("failed: %s\n", what), fails++;
}

bool approx_eq(double a, double b) { return std::fabs(a - b) < 1e-9; }

// Minimal Backend stub that only observes clock_hold(on/off) transitions
class HoldStubBackend final : public tona::backend::Backend {
public:
    void clock_hold(bool on) override {
        if (on)
            on_count++;
        else
            off_count++;
        active = on;
    }
    std::atomic<int> on_count{0}, off_count{0};
    std::atomic<bool> active{false};

    tona::backend::Info info() const override { return {}; }
    const tona::backend::Stats& stats() const override { return st_; }
    const float* forward(const int32_t*, int) override { return nullptr; }
    const float* forward_multi(const int*, const int*, int, const int32_t*) override { return nullptr; }
    void commit(int) override {}
    void prefill(const int32_t*, int, std::vector<float>*) override {}
    int prefill_chunk() const override { return 0; }
    void reset() override {}
    void recover() override {}
    int64_t pos() const override { return 0; }
    int64_t max_ctx() const override { return 16; }
    const std::vector<int32_t>& tokens() const override { return toks_; }
    void save_state() override {}
    void load_state() override {}
    bool has_state() const override { return false; }
    const std::vector<int32_t>& snap_tokens() const override { return toks_; }
    const std::vector<int32_t>& snap_tokens_of(int) const override { return toks_; }
    void stash(tona::backend::HostSnap&) const override {}
    size_t stash_bytes() const override { return 0; }
    void unstash(const tona::backend::HostSnap&) override {}
    bool snap_fits(const tona::backend::HostSnap&) const override { return false; }
    size_t state_bytes() const override { return 0; }
    size_t dring_bytes() const override { return 0; }
    size_t kv_row_bytes() const override { return 0; }
    int seqs() const override { return 1; }
    int slot() const override { return 0; }
    void use_slot(int) override {}
    void draft(int, const float*, int) override {}
    const float* draft_logits() const override { return nullptr; }
    const float* draft_gate() const override { return nullptr; }
    bool has_mtp() const override { return false; }
    tona::backend::MtpPick mtp_fill(int32_t) override { return {}; }
    tona::backend::MtpPick mtp_step(int32_t) override { return {}; }
    void mtp_step_multi(const int*, const int32_t*, int, tona::backend::MtpPick*) override {}
    void mtp_keep_logits(bool) override {}
    const float* mtp_logits() const override { return nullptr; }
    size_t mtp_rows() const override { return 0; }
    int32_t mtp_token(size_t) const override { return -1; }

private:
    tona::backend::Stats st_;
    std::vector<int32_t> toks_;
};

// Too few pauses or a rate of zero: no hold
void test_no_basis() {
    check(approx_eq(hold_seconds({5, 6, 7}, 20), 0), "three pauses");
    check(approx_eq(hold_seconds({5, 6, 7, 8}, 0), 0), "rate zero");
}

// Pauses alike: all covered (cost = mean pause / 1 = 7 s <= 20), with the margin
void test_alike() {
    const std::vector<double> g = {5, 6, 7, 8, 9, 6, 7, 8};
    check(approx_eq(hold_seconds(g, 20, 1.0), 9), "alike, no margin");
    check(approx_eq(hold_seconds(g, 20, 1.1), 9 * 1.1), "alike, margin");
}

// One long absence among short pauses: covering it costs (7 x 6 + 600) / 8 = 80 s per save, over the rate of 20, so the
// hold stops at the usual pause; at the rate of 200 it is covered
void test_absence() {
    const std::vector<double> lunch = {6, 6, 6, 6, 6, 6, 6, 600};
    check(approx_eq(hold_seconds(lunch, 20, 1.0), 6), "absence not covered");
    check(approx_eq(hold_seconds(lunch, 200, 1.0), 600), "absence covered at a high rate");
    check(approx_eq(hold_seconds({60, 60, 60, 60}, 20, 1.0), 0), "every pause over the rate");
}

// The window keeps the newest kWindow pauses
void test_window() {
    PauseWindow w;
    for (int i = 0; i < 40; i++) w.add(i);
    check(w.gaps().size() == kWindow, "window size");
    check(approx_eq(w.gaps().front(), 8) && approx_eq(w.gaps().back(), 39), "window content");
}

void wait_until_true(const std::atomic<bool>& flag, int max_ms = 2000) {
    for (int i = 0; i < max_ms && !flag.load(); i += 5) std::this_thread::sleep_for(std::chrono::milliseconds(5));
}

void test_hold_controller() {
    HoldStubBackend be;
    tona::test::unset_env("TONA_CLOCK_HOLD");
    check(HoldController::from_env(be) == nullptr, "from_env off");
    tona::test::set_env("TONA_CLOCK_HOLD", "1");
    tona::test::set_env("TONA_CLOCK_HOLD_S_PER_SAVE", "20");
    auto hc = HoldController::from_env(be);
    tona::test::unset_env("TONA_CLOCK_HOLD");
    tona::test::unset_env("TONA_CLOCK_HOLD_S_PER_SAVE");
    check(hc != nullptr, "from_env on");
    if (!hc) return;

    // Warm arrival does not add a pause; four short pauses build the window without starting a hold yet
    hc->idle();
    hc->arrival(true);
    for (int i = 0; i < 4; i++) {
        hc->idle();
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        hc->arrival(false);
    }
    check(be.on_count.load() == 0, "no hold before 4 pauses");

    // Fifth idle triggers a real hold; live totals() reports active held_s; arrival cancels it and counts covered
    hc->idle();
    wait_until_true(be.active);
    check(be.on_count.load() >= 1 && be.active.load(), "hold activated");
    const auto live = hc->totals();
    check(live.holds >= 1 && live.last_hold_s > 0.0 && live.held_s >= 0.0, "live totals");
    hc->arrival(false);
    check(!be.active.load() && be.off_count.load() == be.on_count.load(), "arrival stops hold");
    check(hc->totals().covered >= 1, "arrival counted as covered");

    // Let a short hold expire on its own (wait_until timeout path)
    const int before = be.on_count.load();
    hc->idle();
    for (int i = 0; i < 400 && be.on_count.load() == before; i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    for (int i = 0; i < 400 && be.active.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    check(!be.active.load() && be.off_count.load() == be.on_count.load(), "hold expired cleanly");
    hc.reset();
}

}  // namespace

int main() {
    test_no_basis();
    test_alike();
    test_absence();
    test_window();
    test_hold_controller();
    return fails ? 1 : 0;
}
