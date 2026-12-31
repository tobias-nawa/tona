// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// TONA_PRIORITY: the user's answer to "who goes first when memory is short" (work, balanced, tona; alias speed),
// written by the installer and by `tona config set priority`. Read by the Metal backend's reserve and by the
// HIP backend's unified KvPool, VRAM reserve, elastic governor, and preemption quantum.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>

#include "base/env.h"
#include "core/memory/budget.h"

namespace tona::backend {

enum class Priority { Work, Balanced, Tona };

// Unknown or unset counts as balanced, the default of the installer, so a typo never takes memory from the user
inline Priority priority_of(std::string_view v) {
    if (v == "work") return Priority::Work;
    if (v == "tona" || v == "speed" || v == "server") return Priority::Tona;
    return Priority::Balanced;
}

inline Priority priority() {
    const char* v = env::text("TONA_PRIORITY");
    return v ? priority_of(v) : Priority::Balanced;
}

inline const char* priority_name(Priority p) {
    switch (p) {
        case Priority::Work:
            return "work";
        case Priority::Tona:
            return "tona";
        case Priority::Balanced:
            break;
    }
    return "balanced";
}

// Balanced preserves the RX 9060 XT profile defaults bit for bit (1024 MiB VRAM reserve, 8 GB RAM stash reserve, 5 s
// preemption quantum, 30 s elastic grow calm wait; research/44-memory-priority.md).
struct PriorityPolicy {
    Priority mode = Priority::Balanced;
    const char* name = "balanced";
    int64_t vram_reserve_mb = 1024;
    double ram_reserve_gb = 8.0;
    int64_t preempt_quantum_ms = 5000;
    double elastic_grow_calm_s = 30.0;
    bool park_on_vram_pressure = false;
};

inline PriorityPolicy priority_policy(Priority p) {
    switch (p) {
        case Priority::Work:
            return {Priority::Work, "work", 2048, 10.0, 2000, 60.0, true};
        case Priority::Tona:
            return {Priority::Tona, "tona", 768, 6.0, 10000, 15.0, false};
        case Priority::Balanced:
            break;
    }
    return {Priority::Balanced, "balanced", 1024, 8.0, 5000, 30.0, false};
}

// Explicit TONA_VRAM_RESERVE_MB always overrides the priority default; balanced preserves the 1024 MiB reference
// default.
inline int64_t effective_vram_reserve_mb(Priority p) {
    return std::max<int64_t>(0, env::integer("TONA_VRAM_RESERVE_MB", priority_policy(p).vram_reserve_mb));
}

// The same reserve in bytes: what the KV split (gpu/mega_alloc.cpp plan_kv_split) and the slot planner keep free
inline int64_t vram_reserve_bytes(Priority p) { return effective_vram_reserve_mb(p) << 20; }

// Explicit TONA_PREEMPT_QUANTUM_MS always overrides the priority default; balanced preserves the 5000 ms default.
inline int64_t effective_preempt_quantum_ms(Priority p) {
    return env::integer("TONA_PREEMPT_QUANTUM_MS", priority_policy(p).preempt_quantum_ms);
}

// The reserve's 1.5 GB of TIERED_CACHE_MIN_GB, which on the Mac is room for what passes wire: "tona" (server first)
// gives it to the experts in a start without TONA_RAM_GB, 19.6 against 16.7 tok/s decode on the Coder IQ1_M, paid
// with 28 to 525 MB of other programs' memory compressed per minute of requests
// (research/measurements/2026-11-17-mac-iq1m-reserve.md). With TONA_RAM_GB (the installer's start) it stays: there the
// reserve would fall to 1.5 GB and the Mac swapped (research/measurements/2026-11-25-mac-priority-check.md), and the
// installer's tona split already raises the limit. Work and balanced keep it: no unmeasured value in between.
inline double pass_room_gb(Priority p) { return p == Priority::Tona && ram_limit_gb() < 0 ? 0.0 : TIERED_CACHE_MIN_GB; }

// RAM that must stay free after a stash is copied (host MemAvailable and the cgroup headroom alike). Measured, not
// derived: with 5.0 GB left after the copy the engine thread hung for 48 min in hipMemcpy of the stash (--ctx 540672,
// 2 sequence slots, MemoryMax 54G: memory.current 52.9 of 58 GB, anon 9.5 + shmem 43.2, MemAvailable 5 GB, 0.5 GB
// free, no kernel message; research/measurements/2026-10-31-long-context-topk.md). The cause is not established;
// 8 GB is twice the 4 GB first guess, which the hang case (5.0 GB left) would still have passed.
// The reserve is the priority policy's ram_reserve_gb (work 10, balanced 8, tona 6 GB): one source of truth.
// Proportional RAM reserve: caps the fixed policy reserve (work 10, balanced 8, tona 6 GB) at 20 % of total RAM
// (minimum 2 GB floor) so 16-32 GB machines scale smoothly instead of losing stashing to a 64 GB desktop reserve; on
// machines with >= 50 GB RAM (e.g. 60.5 GiB reference desktop), 0.20 * total >= 10, so all three policies stay exact.
inline double effective_ram_reserve_gb(Priority p, double total_ram_gb) {
    const double policy_gb = priority_policy(p).ram_reserve_gb;
    if (total_ram_gb <= 0.0) return policy_gb;
    return std::min(policy_gb, std::max(2.0, 0.20 * total_ram_gb));
}

// TONA_TEST_STASH_RESERVE_GB lowers the reserve to reproduce the stash-copy hang; not for production
inline double test_stash_reserve_gb() { return env_gb("TONA_TEST_STASH_RESERVE_GB"); }

// `test_gb`: the value of test_stash_reserve_gb(), for a caller that reads the environment once and asks many times
inline double stash_reserve_gb_for(Priority p, double total_ram_gb, double test_gb) {
    return test_gb >= 0 ? test_gb : effective_ram_reserve_gb(p, total_ram_gb);
}

inline double stash_reserve_gb_for(Priority p, double total_ram_gb) {
    return stash_reserve_gb_for(p, total_ram_gb, test_stash_reserve_gb());
}

inline double stash_reserve_gb_for(Priority p) { return stash_reserve_gb_for(p, total_ram_bytes() / 1e9); }

inline double stash_reserve_gb() {
    static const double v = stash_reserve_gb_for(priority());
    return v;
}

// Does a stash of `bytes` fit? Only if it fits the budget alone (`cap_gb`, TONA_PROMPT_RAM_GB or derived) and the free
// RAM leaves reserve_gb after the copy, counting `evictable` bytes of older stashes that would be dropped first. Pinned
// memory (shmem in the cgroup) is never free: free_ram_bytes counts it as used. Without the check the copy was made
// first and trimmed afterwards: a 1M conversation (16.8 GB) on top of 45 GB of pinned memory was OOM-killed although
// TONA_PROMPT_RAM_GB=0.
inline bool stash_fits(double bytes, double cap_gb, double free_bytes, double evictable, double reserve_gb) {
    return bytes <= cap_gb * 1e9 && bytes + reserve_gb * 1e9 <= free_bytes + evictable;
}

// Free RAM that must remain after the copy of a snapshot that lives only for one write to the SSD (seconds, never in
// stash_). The lasting stash keeps stash_reserve_gb() because it stays in RAM next to the experts and the page cache;
// the transient copy only has to leave the system its working room while the copy exists: 3% of the total RAM, at
// least 1 GB (room for the write's own file cache; 0.96 GB on 32 GB rounds up to 1). On unified memory the copy can
// still push out model pages (32 GB Mac, Ornith: a 0.4 GB copy took about 2 GB of resident model pages away).
// Work keeps the full reserve: the user's own programs come first there. Never above the lasting reserve, and the test
// override of that reserve applies to both.
// 1 GB and 3% are a safety value, not a derived one: the OS marks (about 0.2 GB on a 64 GB PC) are only a lower bound,
// and nothing the OS reports gives the rate at which other programs take memory while the copy exists. A formula would
// have to guess that rate, so the floor stays a safety value.
inline double transient_floor_gb_for(Priority p, double total_ram_gb) {
    const double reserve = stash_reserve_gb_for(p, total_ram_gb);
    if (p == Priority::Work || total_ram_gb <= 0.0) return reserve;
    return std::min(reserve, std::max(1.0, 0.03 * total_ram_gb));
}

inline double transient_floor_gb() { return transient_floor_gb_for(priority(), total_ram_bytes() / 1e9); }

// Does a snapshot of `bytes` that is written to the SSD and freed right after fit? It asks for the peak of the copy
// and the floor above, not for budget or evictable entries: it never enters the stash and never pushes one out.
inline bool transient_fits(double bytes, double free_bytes, double floor_gb) {
    return bytes + floor_gb * 1e9 <= free_bytes;
}

inline bool transient_fits(double bytes, double free_bytes) {
    return transient_fits(bytes, free_bytes, transient_floor_gb());
}

inline bool stash_fits(double bytes, double cap_gb, double free_bytes, double evictable) {
    return stash_fits(bytes, cap_gb, free_bytes, evictable, stash_reserve_gb());
}

}  // namespace tona::backend
