// TONA_PRIORITY: the user's answer to "who goes first when memory is short" (work, balanced, tona; alias speed),
// written by the installer and by `tona config set priority`. Read by the Metal backend's reserve and by the
// reference backend's unified KvPool, VRAM reserve, elastic governor, and preemption quantum.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>

#include "backend/budget.h"
#include "backend/env.h"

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

// Balanced preserves reference platform defaults bit for bit (1024 MiB VRAM reserve, 8 GB RAM stash reserve, 5 s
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

}  // namespace tona::backend
