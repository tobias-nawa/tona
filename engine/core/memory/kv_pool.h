// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unified dynamic KV memory pool accounting and pressure policy (Stage 3, #32):
// Tracks active VRAM VMM chunks, stepped GTT pinned KV bytes, reserved VRAM headroom, active/cold/parked slots, and
// elastic expert generations under one priority-aware state machine. Pure host header: unit-tested without a GPU.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "core/memory/priority.h"

namespace tona::backend {

inline constexpr int kKvPoolMaxSlots = 4;

// Live telemetry snapshot exported through Backend::kv_pool_stats() and /status JSON.
struct KvPoolStats {
    size_t vram_kv_bytes = 0;                 // physically committed VRAM KV + indexer pool bytes across active slots
    size_t gtt_kv_bytes = 0;                  // allocated stepped GTT pinned host KV bytes across active slots
    size_t vram_reserved_bytes = 0;           // total VMM VA reserved (0 physical VRAM until committed)
    size_t headroom_bytes = 0;                // desktop/system VRAM reserve target (effective adaptive reserve)
    size_t vram_reserve_floor_bytes = 0;      // configured minimum VRAM reserve (priority or TONA_VRAM_RESERVE_MB)
    size_t vram_observed_other_bytes = 0;     // observed VRAM held by desktop and other processes
    size_t vram_effective_reserve_bytes = 0;  // live adaptive VRAM reserve target (matches headroom_bytes)
    bool vram_reserve_adaptive = false;       // true when adaptive reserve tracking is active
    int slots_total = 0;
    int slots_active = 0;
    int slots_cold = 0;
    int slots_parked = 0;
    int elastic_live = 0;
    int elastic_total = 0;
    Priority priority = Priority::Balanced;

    double vram_kv_mb() const { return static_cast<double>(vram_kv_bytes) / 1e6; }
    double gtt_kv_mb() const { return static_cast<double>(gtt_kv_bytes) / 1e6; }
};

enum class PoolPressure { Calm, Tight, Short };

struct PoolAction {
    PoolPressure pressure = PoolPressure::Calm;
    int elastic_delta = 0;        // < 0 shrink elastic generations, > 0 grow, 0 hold
    bool shrink_idle_kv = false;  // release idle active KV slots before shrinking more expert slots
    bool request_park = false;    // Work priority under Short VRAM pressure: park lowest-priority stream
};

class KvPool {
public:
    void init(int n_seqs, Priority prio = Priority::Balanced, int64_t reserve_mb = -1) {
        std::lock_guard<std::mutex> lock(mu_);
        n_seqs_ = std::clamp(n_seqs, 1, kKvPoolMaxSlots);
        prio_ = prio;
        policy_ = priority_policy(prio);
        const int64_t mb = reserve_mb >= 0 ? reserve_mb : effective_vram_reserve_mb(prio);
        floor_bytes_ = static_cast<size_t>(std::max<int64_t>(0, mb)) << 20;
        headroom_bytes_ = floor_bytes_;
        observed_other_bytes_ = 0;
        reserve_adaptive_ = false;
        active_.fill(false);
        vram_slot_.fill(0);
        gtt_slot_.fill(0);
        active_[0] = true;
        vram_reserved_ = 0;
        elastic_live_ = 0;
        elastic_total_ = 0;
    }

    void set_slot_state(int slot, bool active, size_t vram_bytes, size_t gtt_bytes) {
        std::lock_guard<std::mutex> lock(mu_);
        // The array bound check lets GCC 14 prove the index in range (-Warray-bounds after inlining in tests).
        if (slot < 0 || slot >= n_seqs_ || static_cast<size_t>(slot) >= active_.size()) return;
        active_[static_cast<size_t>(slot)] = active;
        vram_slot_[static_cast<size_t>(slot)] = active ? vram_bytes : 0;
        gtt_slot_[static_cast<size_t>(slot)] = active ? gtt_bytes : 0;
    }

    void set_vram_reserved(size_t bytes) {
        std::lock_guard<std::mutex> lock(mu_);
        vram_reserved_ = bytes;
    }

    void set_elastic(int live, int total) {
        std::lock_guard<std::mutex> lock(mu_);
        elastic_live_ = std::max(0, live);
        elastic_total_ = std::max(elastic_live_, total);
    }

    // Update live VRAM headroom from AdaptiveVramReserve. Never lowers headroom below the configured floor.
    void set_vram_reserve_bytes(size_t effective_bytes, size_t floor_bytes = 0, size_t observed_other_bytes = 0,
                                bool adaptive = false) {
        std::lock_guard<std::mutex> lock(mu_);
        if (floor_bytes > 0) floor_bytes_ = floor_bytes;
        headroom_bytes_ = std::max(floor_bytes_, effective_bytes);
        observed_other_bytes_ = observed_other_bytes;
        reserve_adaptive_ = adaptive;
    }

    Priority priority() const {
        std::lock_guard<std::mutex> lock(mu_);
        return prio_;
    }
    PriorityPolicy policy() const {
        std::lock_guard<std::mutex> lock(mu_);
        return policy_;
    }
    size_t headroom_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return headroom_bytes_;
    }
    size_t effective_reserve_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return headroom_bytes_;
    }
    size_t floor_reserve_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return floor_bytes_;
    }
    size_t observed_other_vram_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return observed_other_bytes_;
    }

    size_t vram_kv_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return vram_kv_bytes_locked();
    }

    size_t gtt_kv_bytes() const {
        std::lock_guard<std::mutex> lock(mu_);
        return gtt_kv_bytes_locked();
    }

    int slots_active() const {
        std::lock_guard<std::mutex> lock(mu_);
        return slots_active_locked();
    }

    int slots_cold() const {
        std::lock_guard<std::mutex> lock(mu_);
        return std::max(0, n_seqs_ - slots_active_locked());
    }

    KvPoolStats snapshot(int slots_parked = 0) const {
        std::lock_guard<std::mutex> lock(mu_);
        KvPoolStats st;
        st.vram_kv_bytes = vram_kv_bytes_locked();
        st.gtt_kv_bytes = gtt_kv_bytes_locked();
        st.vram_reserved_bytes = vram_reserved_;
        st.headroom_bytes = headroom_bytes_;
        st.vram_reserve_floor_bytes = floor_bytes_;
        st.vram_observed_other_bytes = observed_other_bytes_;
        st.vram_effective_reserve_bytes = headroom_bytes_;
        st.vram_reserve_adaptive = reserve_adaptive_;
        st.slots_total = n_seqs_;
        st.slots_active = slots_active_locked();
        st.slots_cold = std::max(0, n_seqs_ - st.slots_active);
        st.slots_parked = std::max(0, slots_parked);
        st.elastic_live = elastic_live_;
        st.elastic_total = elastic_total_;
        st.priority = prio_;
        return st;
    }

    // Classify current free VRAM against the priority headroom target (research/44-memory-priority.md).
    PoolPressure classify_vram(int64_t free_vram_bytes) const {
        std::lock_guard<std::mutex> lock(mu_);
        return classify_vram_locked(free_vram_bytes);
    }

    // Unified pressure decision combining VRAM governor delta, idle KV slots, and priority mode.
    PoolAction evaluate(int64_t free_vram_bytes, int gov_delta, int idle_active_slots) const {
        std::lock_guard<std::mutex> lock(mu_);
        PoolAction act;
        act.pressure = classify_vram_locked(free_vram_bytes);
        act.elastic_delta = gov_delta;
        if (act.pressure != PoolPressure::Calm && act.elastic_delta > 0) act.elastic_delta = 0;
        if (act.pressure != PoolPressure::Calm && idle_active_slots > 0) act.shrink_idle_kv = true;
        if (act.pressure == PoolPressure::Short && policy_.park_on_vram_pressure) act.request_park = true;
        return act;
    }

    // Bytes that must be reclaimed from the elastic pool before committing kv_delta_bytes of VRAM KV so free VRAM
    // stays at or above headroom_bytes_.
    size_t vram_needed_for_growth(size_t kv_delta_bytes, int64_t free_vram_bytes) const {
        std::lock_guard<std::mutex> lock(mu_);
        const int64_t after = free_vram_bytes - static_cast<int64_t>(kv_delta_bytes);
        const auto head = static_cast<int64_t>(headroom_bytes_);
        return after < head ? static_cast<size_t>(head - after) : 0;
    }

private:
    size_t vram_kv_bytes_locked() const {
        size_t sum = 0;
        for (int s = 0; s < n_seqs_; s++)
            if (active_[static_cast<size_t>(s)]) sum += vram_slot_[static_cast<size_t>(s)];
        return sum;
    }

    size_t gtt_kv_bytes_locked() const {
        size_t sum = 0;
        for (int s = 0; s < n_seqs_; s++)
            if (active_[static_cast<size_t>(s)]) sum += gtt_slot_[static_cast<size_t>(s)];
        return sum;
    }

    int slots_active_locked() const {
        int n = 0;
        for (int s = 0; s < n_seqs_; s++)
            if (active_[static_cast<size_t>(s)]) n++;
        return n;
    }

    PoolPressure classify_vram_locked(int64_t free_vram_bytes) const {
        const auto head = static_cast<int64_t>(headroom_bytes_);
        if (head <= 0) return PoolPressure::Calm;
        if (free_vram_bytes < head / 2) return PoolPressure::Short;
        if (free_vram_bytes < head) return PoolPressure::Tight;
        return PoolPressure::Calm;
    }

    mutable std::mutex mu_;
    int n_seqs_ = 1;
    Priority prio_ = Priority::Balanced;
    PriorityPolicy policy_;
    size_t floor_bytes_ = 1024ull << 20;
    size_t headroom_bytes_ = 1024ull << 20;
    size_t observed_other_bytes_ = 0;
    bool reserve_adaptive_ = false;
    size_t vram_reserved_ = 0;
    int elastic_live_ = 0;
    int elastic_total_ = 0;
    std::array<bool, kKvPoolMaxSlots> active_{};
    std::array<size_t, kKvPoolMaxSlots> vram_slot_{};
    std::array<size_t, kKvPoolMaxSlots> gtt_slot_{};
};

}  // namespace tona::backend
