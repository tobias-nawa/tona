// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/context_plan.h"

#include <algorithm>
#include <cstdlib>
#include <format>

#include "core/memory/kv_rows.h"
#include "core/module.h"
#include "core/setup/kv_plan.h"

namespace tona::install {

const std::vector<int>& context_steps() {
    static const std::vector<int> steps(kContextSteps.begin(), kContextSteps.end());
    return steps;
}

double kv_budget_bytes(const ContextBudget& b, int ctx) {
    if (b.agents <= 0 || ctx <= 0 || b.kv_bytes_per_pos <= 0) return 0;
    const double in_vram = static_cast<double>(std::min(ctx, std::max(0, b.hot_cells)));
    if (!b.dynamic_kv || b.agents == 1) return (static_cast<double>(ctx) * b.agents - in_vram) * b.kv_bytes_per_pos;
    const int init_step = std::min(ctx, kDynamicKvInit);
    return (static_cast<double>(ctx) - in_vram + static_cast<double>(b.agents - 1) * init_step) * b.kv_bytes_per_pos;
}

int plan_context(const ContextBudget& b) {
    const double room_bytes = std::max(0.0, b.ram_gb - b.pin_gb) * 1e9;
    // The budget grows with the context, so the largest context in grains of kContextGrain that fits is a bisection;
    // the top of the offered steps caps it (the maximum of every model offered)
    const int top = context_steps().back() / kContextGrain;
    int lo = 0, hi = top;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (kv_budget_bytes(b, mid * kContextGrain) <= room_bytes)
            lo = mid;
        else
            hi = mid - 1;
    }
    return std::max(kContextFloor, lo * kContextGrain);
}

std::string context_text(int ctx) { return std::format("{}K", ctx / 1024); }

int parse_context(const std::string& text) {
    char* end = nullptr;
    const long k = std::strtol(text.c_str(), &end, 10);
    if (end == text.c_str() || k <= 0 || (*end != 'K' && *end != 'k') || end[1] != '\0') return 0;
    return static_cast<int>(k * 1024);
}

Limits limits_of(const Module& m, const Settings& s) {
    Limits l = m.limits_for(s.model);
    if (m.name() == "cpu" || s.drafter.empty() || s.drafter == "none") return l;  // only a drafter changes the count
    const kvrows::Backend b = m.name() == "cuda"    ? kvrows::Backend::Cuda
                              : m.name() == "metal" ? kvrows::Backend::Metal
                                                    : kvrows::Backend::Hip;
    l.max_agents = std::min(l.max_agents, kvrows::engine_slots(s.model, b, true));
    return l;
}

void apply_limits(const Module* m, Settings& s) {
    if (!m) return;
    const Limits l = limits_of(*m, s);
    s.seqs = std::clamp(s.seqs, 1, l.max_agents);
    if (!l.auto_context) s.ctx_auto = false;
    if (l.contexts.empty() || (s.ctx_auto && l.auto_context)) return;
    if (std::find(l.contexts.begin(), l.contexts.end(), s.ctx) != l.contexts.end()) return;
    int pick = *std::min_element(l.contexts.begin(), l.contexts.end());
    for (int c : l.contexts)
        if (c <= s.ctx && c > pick) pick = c;
    s.ctx = pick;
}

void resolve_context(const Module* m, Settings& s) {
    apply_limits(m, s);
    if (m && s.ctx_auto) s.ctx = m->auto_context(s);
    if (m) s.ram_gb = m->written_ram_gb(s);
}

}  // namespace tona::install
