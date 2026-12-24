// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Giving pinned expert layers back to the system under RAM pressure and taking them again when it is gone.
#include "backends/hip/runtime/pin/mega_pin_tier.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <utility>

#include "backends/hip/platform/gtt.h"
#include "backends/hip/runtime/alloc_trace.h"
#include "backends/hip/runtime/mega.h"
#include "base/env.h"
#include "core/memory/budget.h"
#include "core/memory/give_back_order.h"

namespace tona::gpu {

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr double kTickEveryS = 0.25;  // as the idle tick of the VRAM side

}  // namespace

void PinTier::start(const Mega& m) {
    on_ = false;
    released_.clear();
    if (env::integer("TONA_RAM_GOVERNOR", 1) == 0 || env::flag("TONA_DETERMINISTIC") || m.pin_.empty()) return;
    budget_ = static_cast<int64_t>(m.pin_bytes_);
    if (budget_ <= 0) return;
    reserve_ = backend::pin_governor_reserve(static_cast<int64_t>(backend::free_ram_bytes()), backend::priority(),
                                             backend::total_ram_bytes() / 1e9);
    gov_ = backend::RamGovernor(backend::RamGovernorConfig::from_reserve(reserve_));
    t0_ = now_s();
    on_ = true;
}

// hipHostFree of a layer waits for the device if work is queued; here the stream is idle (the caller checked). Its
// time is not measured yet: every give-back logs it (first number to read in the P11 run of the common test).
// The score of a layer is the use count of the experts it holds: the layers with the lowest score go first, so the
// experts that the routers pick most stay. Without a profile the layers go from the last one.
int64_t PinTier::give_back(Mega& m, int64_t bytes) {
    std::vector<int64_t> score(m.h_.n_layer, 0);
    if (!m.profile_.empty())
        for (uint32_t l = 0; l < m.h_.n_layer; l++)
            for (int e : m.pin_[l].chosen) score[l] += m.profile_[m.experts_.offset(l) + e];
    const std::vector<uint32_t> order = backend::give_back_order(score, !m.profile_.empty());
    int64_t freed = 0;
    free_s_ = 0;
    for (uint32_t l : order) {
        if (freed >= bytes) break;
        PinLayer& P = m.pin_[l];
        if (!P.raw || P.registered) continue;       // userptr memory is only touched at load time
        std::fill(P.idx.begin(), P.idx.end(), -1);  // before the memory goes: no task may name a place of it
        P.host = nullptr;
        const double t0 = now_s();
        (void)trace::host_free(P.raw);
        free_s_ += now_s() - t0;
        std::erase(m.pin_allocs_, P.raw);
        const int64_t layer_bytes =
            static_cast<int64_t>(P.chosen.size()) * static_cast<int64_t>(m.cache_[l].slot_bytes);
        P.raw = nullptr;
        m.pin_bytes_ -= static_cast<size_t>(layer_bytes);
        freed += layer_bytes;
        released_.push_back(l);
        m.stats_.ram_released_layers++;
    }
    m.stats_.ram_released_bytes += freed;
    return freed;
}

// The last layer given back (the most used of them) comes first
bool PinTier::take_back(Mega& m) {
    if (released_.empty()) return false;
    const uint32_t l = released_.back();
    PinLayer& P = m.pin_[l];
    const int64_t bytes = static_cast<int64_t>(P.chosen.size() + 1) * static_cast<int64_t>(m.cache_[l].slot_bytes);
    const int64_t gtt = gtt_room();
    if (gtt != INT64_MAX && gtt < bytes + static_cast<int64_t>(m.deferred_pin_bytes())) return false;
    set_pin_gtt_left(bytes);  // the layer goes into GTT memory or stays given back
    m.pin_layer(l, P.chosen);
    released_.pop_back();
    m.stats_.ram_regrown_layers++;
    return true;
}

void PinTier::tick(Mega& m) {
    const bool idle = !std::exchange(in_pass_, false);
    if (!on_) return;
    // A pass, a prefill loan or an uncommitted pass in flight: not now; hipStreamQuery does not block
    if (!m.pf_loans_.empty() || m.awaiting_commit_ || hipStreamQuery(nullptr) != hipSuccess) return;
    const double now = now_s();
    if (last_s_ >= 0 && now - last_s_ < kTickEveryS) return;
    last_s_ = now;
    backend::RamSample s;
    s.now_s = now - t0_;
    s.free = static_cast<int64_t>(backend::free_ram_bytes());
    s.pass_running = false;  // the caller ticks between passes
    s.held = static_cast<int64_t>(m.pin_bytes_);
    s.budget = budget_;
    const int64_t delta = gov_.step(s);
    if (delta < 0) {
        m.prefetch_drain();  // no read of a pinned expert may be in flight
        const int64_t freed = give_back(m, -delta);
        if (freed > 0)
            std::fprintf(stderr,
                         "gpu::Mega: RAM is short (%.1f GB free): gave %.1f GB of pinned experts back, %zu layers "
                         "are read from the file now (tier %.1f of %.1f GB), hipHostFree took %.0f ms\n",
                         s.free / 1e9, freed / 1e9, released_.size(), m.pin_bytes_ / 1e9, budget_ / 1e9, free_s_ * 1e3);
    } else if (delta > 0 && idle && take_back(m)) {
        std::fprintf(stderr,
                     "gpu::Mega: RAM is free again (%.1f GB): pinned a layer of experts, %zu left to take back\n",
                     s.free / 1e9, released_.size());
    }
}

}  // namespace tona::gpu
