// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/kv_plan.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "core/context_plan.h"
#include "core/memory/kv_rows.h"
#include "core/model_memory.h"

namespace tona::install {

namespace {

constexpr double GB = 1e9;
// Smallest context the plan names when the card holds less than the floor; below it nothing starts (check() says so)
constexpr int kContextGrain = 1024;
constexpr int kContextBottom = 4096;

kvrows::Backend backend_of(const std::string& name) {
    return name == "cuda" ? kvrows::Backend::Cuda : name == "metal" ? kvrows::Backend::Metal : kvrows::Backend::Hip;
}

const kvrows::BackendRow& row_of(const std::string& backend, const std::string& model) {
    return kvrows::row_for(kvrows::model_of(model), backend_of(backend));
}

// Graphics memory the cache of all agents may take: the card less the dense weights, the extra conversations' state
// and the minimum of expert slots, and at most the model's share of the memory
double vram_allowance_gb(const kvrows::BackendRow& r, const Settings& s, int agents) {
    const ModelMemoryProfile& mem = model_memory_of(s);
    const double base = mem.vram_base_gb + std::max(0, agents - 1) * mem.vram_seq_gb;
    const double start_room = s.vram_gb - base - mem.min_slots * mem.vram_slot_gb;
    double policy = s.vram_gb - base;
    if (r.vram_share > 0) policy = r.vram_share * (s.vram_gb - (r.share_after_base ? mem.vram_base_gb : 0.0));
    return std::max(0.0, std::min(start_room, policy));
}

bool in_vram(const kvrows::BackendRow& r) { return r.placement == kvrows::Placement::Vram; }

// Longest context per agent in tokens that the card holds for this many agents
double vram_ctx_max(const std::string& backend, const Settings& s, int agents) {
    const kvrows::BackendRow& r = row_of(backend, s.model);
    const double pos = kv_bytes_per_pos(backend, s.model, s.drafter) * std::max(1, agents);
    return vram_allowance_gb(r, s, agents) * GB / pos;
}

}  // namespace

double kv_bytes_per_pos(const std::string& backend, const std::string& model, const std::string& drafter) {
    const kvrows::BackendRow& r = row_of(backend, model);
    return static_cast<double>(r.pos_bytes + (drafter == "none" || drafter.empty() ? 0 : r.drafter_bytes));
}

int kv_max_agents(const std::string& backend, const std::string& model) {
    return std::clamp(row_of(backend, model).max_agents, 1, kMaxAgents);
}

int plan_kv_context(const std::string& backend, const Settings& s) {
    if (s.model.empty()) return context_steps().back();  // no language model: no cache to size
    const kvrows::BackendRow& r = row_of(backend, s.model);
    const int agents = std::clamp(s.seqs, 1, kv_max_agents(backend, s.model));
    if (!in_vram(r))
        return plan_context(
            {s.ram_gb, model_memory_of(s).pin_all_gb(), kv_bytes_per_pos(backend, s.model, s.drafter), agents});
    const double fit = vram_ctx_max(backend, s, agents);
    const std::vector<int>& steps = context_steps();
    for (auto it = steps.rbegin(); it != steps.rend(); ++it)
        if (fit >= *it) return *it;
    if (fit >= kContextFloor) return kContextFloor;
    return std::max(kContextBottom, static_cast<int>(fit / kContextGrain) * kContextGrain);
}

int fit_agents(const std::string& backend, const Settings& s, int wanted) {
    const int cap = std::clamp(wanted, 1, kv_max_agents(backend, s.model));
    if (!in_vram(row_of(backend, s.model))) return cap;
    int n = cap;
    while (n > 1 && vram_ctx_max(backend, s, n) < kContextFloor) n--;
    return n;
}

std::vector<Note> kv_context_notes(const std::string& backend, const Settings& s) {
    std::vector<Note> n;
    if (s.model.empty() || !in_vram(row_of(backend, s.model))) return n;
    const double fit = vram_ctx_max(backend, s, std::max(1, s.seqs));
    if (fit < kContextFloor)
        n.push_back(
            {false,
             std::format("the card holds a context of about {}K for {} {}; the engine lowers a larger one to that",
                         static_cast<int>(fit / 1024), s.seqs, s.seqs == 1 ? "agent" : "agents")});
    return n;
}

}  // namespace tona::install
