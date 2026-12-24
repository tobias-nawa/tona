// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/cuda/pin/host_exps_tier.h"

#include <chrono>
#include <cstdio>
#include <utility>

#include "base/env.h"
#include "core/memory/budget.h"
#include "core/memory/give_back_order.h"

namespace tona::cuda {

namespace {

double clock_now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

constexpr double kTickEveryS = 0.25;  // as the idle tick of the VRAM side and the HIP tier

}  // namespace

double HostExpsTier::now() const { return src_.now_s ? src_.now_s() : clock_now_s(); }

// What a user with a RAM limit wants to see: how much of the experts is pinned in RAM at the start
void HostExpsTier::log_pinned(const std::vector<backend::PinPiece>& pieces, const std::vector<bool>& held) {
    if (pieces.empty()) return;
    int64_t all = 0, pinned = 0;
    for (size_t i = 0; i < pieces.size(); ++i) {
        all += pieces[i].bytes;
        if (i < held.size() && held[i]) pinned += pieces[i].bytes;
    }
    const double cap = backend::ram_limit_gb();
    std::fprintf(stderr, "cuda host tier: pinned %.1f of %.1f GB of the experts in RAM%s", pinned / 1e9, all / 1e9,
                 cap > 0 ? "" : "\n");
    if (cap > 0) std::fprintf(stderr, " (RAM limit %.1f GB)\n", cap);
}

void HostExpsTier::start(std::vector<backend::PinPiece> pieces, std::vector<bool> held, bool have_profile, Hooks hooks,
                         int64_t free_after_start) {
    on_ = false;
    log_pinned(pieces, held);
    if (env::integer("TONA_RAM_GOVERNOR", 1) == 0 || env::flag("TONA_DETERMINISTIC") || pieces.empty()) return;
    const int64_t reserve =
        backend::pin_governor_reserve(free_after_start, backend::priority(), backend::total_ram_bytes() / 1e9);
    hooks_ = std::move(hooks);
    pieces_ = backend::PinPieces(std::move(pieces), std::move(held), reserve, have_profile);
    t0_ = now();
    on_ = true;
}

void HostExpsTier::tick(bool idle, bool copies_idle) {
    if (!on_ || !copies_idle) return;
    const double now = this->now();
    if (last_s_ >= 0 && now - last_s_ < kTickEveryS) return;
    last_s_ = now;
    backend::RamSample s;
    s.now_s = now - t0_;
    s.free = src_.free_ram ? src_.free_ram() : static_cast<int64_t>(backend::free_ram_bytes());
    s.pass_running = !idle;  // in an answer a release is bounded to a step; idle it takes what is missing at once
    const backend::PinPieces::Step step = pieces_.step(s);
    if (!step.give.empty()) {
        const double t = this->now();
        int64_t freed = 0;
        for (uint32_t l : step.give) {
            hooks_.release(l);
            pieces_.gave(l);
            freed += pieces_.bytes(l);
        }
        gave_bytes_ += freed;
        std::fprintf(stderr,
                     "cuda: RAM is short (%.1f GB free): gave %.1f GB of pinned experts back (%zu layers), the tier "
                     "holds %.1f of %.1f GB, cudaFreeHost took %.0f ms\n",
                     s.free / 1e9, freed / 1e9, step.give.size(), pieces_.held_bytes() / 1e9,
                     pieces_.total_bytes() / 1e9, (this->now() - t) * 1e3);
    } else if (step.take >= 0 && idle) {
        const auto l = static_cast<uint32_t>(step.take);
        const double t = this->now();
        if (hooks_.reload(l)) {
            pieces_.took(l);
            gave_bytes_ -= pieces_.bytes(l);
            std::fprintf(stderr,
                         "cuda: RAM is free again (%.1f GB): pinned a layer of experts again in %.0f ms, the tier "
                         "holds %.1f of %.1f GB\n",
                         s.free / 1e9, (this->now() - t) * 1e3, pieces_.held_bytes() / 1e9,
                         pieces_.total_bytes() / 1e9);
        }
    }
}

}  // namespace tona::cuda
