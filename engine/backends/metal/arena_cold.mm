// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The arena's cold path: the cache of recently read experts, the lookahead and the reads at a layer's stop
#include <dispatch/dispatch.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>

#include "backends/metal/arena.h"
#include "backends/metal/arena_plan.h"
#include "base/env.h"

namespace tona::metal {

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

void Arena::stage_cold_miss(uint32_t l, int e, bool keep, uint64_t& staging, std::vector<StagedExpert>& staged,
                            Jobs& jobs) {
    if (lru_cache_.lookup(l, e) >= 0) {
        point(l, e, lru_cache_.touch(l, e, tick_), nullptr);
        return;
    }
    int evicted = -1;
    uint64_t at = 0;
    const int slot = keep ? lru_cache_.stage_slot(l, tick_, &evicted, &at) : -1;
    if (evicted >= 0) clear_tab(l, evicted);
    if (slot < 0) at = arena_alloc_staging(staging, staging_, staging_bytes_, span_[l]);
    staged.push_back({l, e, slot, at});
    queue_reads(l, e, at, jobs);
}

void Arena::commit_staged(const std::vector<StagedExpert>& staged, uint64_t tick) {
    lru_cache_.commit(staged, tick);
    for (const StagedExpert& s : staged) point(s.layer, s.expert, s.at, nullptr);
}

void Arena::finish_ahead() {
    if (!ahead_group_) return;
    dispatch_group_wait((dispatch_group_t)ahead_group_, DISPATCH_TIME_FOREVER);
    ahead_group_ = nil;
    if (ahead_failed_.exchange(0)) {
        lru_cache_.rollback(ahead_staged_);
        ahead_staged_.clear();
        throw std::runtime_error("Metal arena: an expert read failed");
    }
    commit_staged(ahead_staged_, ahead_tick_);
    ahead_staged_.clear();
}

void Arena::prefetch(uint32_t l, const int32_t* ids, int n) {
    finish_ahead();
    tick_++, ticked_ = true;
    ahead_.clear();
    ahead_staged_.clear();
    ahead_set_.assign(experts_, 0);
    ahead_layer_ = l;
    ahead_tick_ = tick_;
    uint64_t predicted = 0;
    for (int i = 0; i < n; i++) {
        const int e = ids[i];
        if (e < 0 || (uint32_t)e >= experts_ || ahead_set_[e] || slot_[(size_t)l * experts_ + e] >= 0) continue;
        ahead_set_[e] = 1;
        predicted++;
        if (lru_cache_.lookup(l, e) >= 0) {
            (void)lru_cache_.touch(l, e, tick_);
            continue;
        }
        int evicted = -1;
        uint64_t at = 0;
        const int slot = lru_cache_.stage_slot(l, tick_, &evicted, &at);
        if (slot < 0) continue;  // no free slot: the stop reads it if it is routed
        if (evicted >= 0) clear_tab(l, evicted);
        ahead_staged_.push_back({l, e, slot, at});
        queue_reads(l, e, at, ahead_);
    }
    if (predicted > 0) {
        std::lock_guard<std::mutex> lock(state_mu_);
        stats_.predicted += predicted;
    }
    if (ahead_.empty()) return;
    dispatch_group_t g = dispatch_group_create();
    ahead_group_ = g;
    dispatch_group_async(g, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
      try {
          read_pieces(ahead_);
      } catch (...) {
          ahead_failed_.store(1);
      }
    });
}

void Arena::read_cold(uint32_t l, const int32_t* ids, int n, bool keep) {
    const double t0 = now_s();
    finish_ahead();
    wake(l, ids, n);  // before the GPU reads them: a volatile block's read is undefined
    Jobs jobs;
    std::vector<StagedExpert> staged;
    std::vector<uint8_t> seen(experts_, 0);
    uint64_t staging = staging_, bytes = 0;
    if (!ticked_) tick_++;
    ticked_ = false;
    const bool predicted = ahead_layer_ == l;
    ahead_layer_ = UINT32_MAX;
    uint64_t routed = 0, useful = 0;
    try {
        for (int i = 0; i < n; i++) {
            const int e = ids[i];
            if (e < 0 || (uint32_t)e >= experts_) continue;
            if (!use_.empty()) use_[(size_t)l * experts_ + e]++;
            if (seen[e] || slot_[(size_t)l * experts_ + e] >= 0) continue;
            seen[e] = 1;
            if (predicted) routed++, useful += ahead_set_[e];
            stage_cold_miss(l, e, keep, staging, staged, jobs);
        }
        for (const auto& [p, dst] : jobs) bytes += p->bytes;
        trace(l, ids, n, seen);
        if (!jobs.empty()) read_pieces(jobs);
    } catch (...) {
        lru_cache_.rollback(staged);
        throw;
    }
    commit_staged(staged, tick_);
    if (routed == 0 && jobs.empty()) return;
    std::lock_guard<std::mutex> lock(state_mu_);
    stats_.routed += routed, stats_.useful += useful;
    if (jobs.empty()) return;
    stats_.layers++, stats_.experts += jobs.size() / 3, stats_.bytes += bytes, stats_.seconds += now_s() - t0;
}

void Arena::abort_pass() noexcept {
    if (tab_) arena_zero_table((uint64_t*)tab_.contents, layers_, experts_);
}

void Arena::restore_entry(uint32_t l, uint32_t e) noexcept {
    const size_t idx = (size_t)l * experts_ + e;
    const int64_t s = slot_[idx];
    if (s >= 0 && block((uint64_t)s).buf) {
        const bool ok = !purge_ || (pin_of_[idx] >= 0 && pin_ok_[(size_t)pin_of_[idx]]);
        if (ok) {
            point(l, (int)e, (uint64_t)s, nullptr);
            return;
        }
    }
    const int16_t c = lru_cache_.lookup(l, (int)e);
    if (c >= 0) {
        const uint64_t at = lru_cache_.coff[(size_t)l * lru_ + (size_t)c];
        if (block(at).buf) {
            point(l, (int)e, at, nullptr);
            return;
        }
    }
    clear_tab(l, (int)e);
}

void Arena::restore_after_abort() noexcept {
    if (ahead_group_) {
        dispatch_group_wait((dispatch_group_t)ahead_group_, DISPATCH_TIME_FOREVER);
        ahead_group_ = nil;
    }
    const bool failed = ahead_failed_.exchange(0) != 0;
    if (!ahead_staged_.empty()) {
        if (failed) {
            lru_cache_.rollback(ahead_staged_);
        } else {
            lru_cache_.commit(ahead_staged_, ahead_tick_);
        }
        ahead_staged_.clear();
    }
    ahead_layer_ = UINT32_MAX;
    ticked_ = false;
    if (!tab_) return;
    std::lock_guard<std::mutex> lock(state_mu_);
    for (uint32_t l = 0; l < layers_; l++)
        for (uint32_t e = 0; e < experts_; e++) restore_entry(l, e);
    std::atomic_thread_fence(std::memory_order_release);
}

// TONA_METAL_ARENA_TRACE=file: per stop the layer, the distinct routed experts and which of them were cold, for
// offline cache simulations
void Arena::trace(uint32_t l, const int32_t* ids, int n, const std::vector<uint8_t>& cold) const {
    static std::FILE* f = [] {
        const char* p = env::text("TONA_METAL_ARENA_TRACE");
        return p ? std::fopen(p, "w") : nullptr;
    }();
    if (!f) return;
    std::vector<uint8_t> routed(experts_, 0);
    std::fprintf(f, "%u", l);
    for (int i = 0; i < n; i++)
        if (ids[i] >= 0 && (uint32_t)ids[i] < experts_ && !routed[ids[i]])
            routed[ids[i]] = 1, std::fprintf(f, " %d%s", ids[i], cold[ids[i]] ? "c" : "");
    std::fputc('\n', f);
}

}  // namespace tona::metal
