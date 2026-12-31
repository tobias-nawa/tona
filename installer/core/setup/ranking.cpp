// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The ranking of models for a task on one machine: which models fit, and in which order they are offered. The context a
// model keeps on the card is planned once per candidate (Ranked), not in the comparator.
#include <algorithm>
#include <cmath>

#include "core/catalog.h"
#include "core/context_plan.h"
#include "core/flow.h"
#include "core/module.h"
#include "core/setup/kv_plan.h"
#include "core/setup/recommend.h"
#include "core/space.h"

namespace tona::install {

int64_t kv_start_context(const std::string& backend, const Settings& s) {
    if (s.model.empty()) return 0;
    if (backend == "metal") return kv_unified_context(s, metal_resident_gb(s.model));
    return kv_expected_ctx(backend, s);
}

namespace {

int strong_count(const offer::ModelCard& c) {
    int n = 0;
    for (const offer::LanguageVerdict& v : c.languages)
        if (v.level == offer::Level::Strong) ++n;
    return n;
}

bool is_primary_offer_for(const std::string& task, const std::string& hw_class, const std::string& model_id) {
    const offer::Offer* o = hw_class.empty() ? nullptr : offer::offer_for(task, hw_class);
    return o && o->recommended == model_id;
}

double decode_rate_of(const offer::ModelCard& c) {
    const offer::Rate* r = c.rate_at(16384);
    return (r && r->decode_tps) ? *r->decode_tps : 0.0;
}

}  // namespace

namespace {

// The context per agent the engine gives on this machine: the discrete card's planner on a PC, the unified planner on
// a Mac; a PC without a card is not limited by it
int card_context(const std::string& model, const HwBudget& b) {
    if (!b.has_gpu) return kContextFloor;
    if (b.one_memory)
        return kv_unified_context(model, default_drafter(model), b.vram_gb, b.ram_gb, metal_resident_gb(model));
    return kv_card_context(model, default_drafter(model), b.vram_gb, b.ram_gb, b.backend);
}

}  // namespace

namespace {

// The fit of a model whose card context is already known
list::Fit fit_with_context(const offer::ModelCard& card, const HwBudget& budget, int context) {
    // the size the download, the plan and the pages use: the model with its drafter
    const uint64_t bytes = model_bytes(card.id);
    const list::Fit fit = fit_of_size(bytes > 0 ? static_cast<double>(bytes) / 1e9 : card.size_gb(), budget);
    return fit != list::Fit::TooLarge && context < kContextUseful ? list::Fit::TooLarge : fit;
}

}  // namespace

list::Fit model_fit(const offer::ModelCard& card, const HwBudget& budget) {
    return fit_with_context(card, budget, card_context(card.id, budget));
}

int compare_task_quality(const std::string& task, const offer::ModelCard& a, const offer::ModelCard& b) {
    if (task == "coding") {
        const int sa = strong_count(a), sb = strong_count(b);
        return sa != sb ? (sa > sb ? -1 : 1) : 0;
    }
    if (task == "knowledge") {
        const bool la = has_spoken_strength(a), lb = has_spoken_strength(b);
        if (la != lb) return la ? -1 : 1;
        const double ka = measured_knowledge_pct(a), kb = measured_knowledge_pct(b);
        if (std::abs(ka - kb) > 1e-6) return ka > kb ? -1 : 1;
    }
    return 0;
}

namespace {

// A model with what the ranking needs of it, each computed once: the card context is a plan of the engine's memory
// rules, too costly to repeat in a comparator
struct Ranked {
    const offer::ModelCard* card = nullptr;
    int context = 0;
    list::Fit fit = list::Fit::TooLarge;
};

Ranked rank_of(const offer::ModelCard& c, const HwBudget& budget) {
    const int context = card_context(c.id, budget);
    return {&c, context, fit_with_context(c, budget, context)};
}

bool ranked_better(const std::string& task, const std::string& hw_class, const Ranked& a, const Ranked& b) {
    // a coding agent needs kContextFloor: a model that keeps less (still fine for chat and documents) comes behind
    const bool ca = a.context >= kContextFloor, cb = b.context >= kContextFloor;
    if (task == "coding" && ca != cb) return ca;
    if (const int q = compare_task_quality(task, *a.card, *b.card); q != 0) return q < 0;
    const bool pa = is_primary_offer_for(task, hw_class, a.card->id),
               pb = is_primary_offer_for(task, hw_class, b.card->id);
    if (pa != pb) return pa;
    const int fa = static_cast<int>(a.fit), fb = static_cast<int>(b.fit);
    if (fa != fb) return fa < fb;
    const double ra = decode_rate_of(*a.card), rb = decode_rate_of(*b.card);
    return std::abs(ra - rb) > 1e-6 ? ra > rb : a.card->size_bytes < b.card->size_bytes;
}

}  // namespace

bool better_for_task(const std::string& task, const std::string& hw_class, const HwBudget& budget,
                     const offer::ModelCard& a, const offer::ModelCard& b) {
    return ranked_better(task, hw_class, rank_of(a, budget), rank_of(b, budget));
}

std::vector<std::string> fitting_models(const std::string& task, const HwBudget& budget) {
    const offer::Task* t = offer::find_task(task);
    if (!t || !t->available || !budget.has_gpu) return {};
    const std::string hw_class = match_budget_class(budget).cls;
    std::vector<Ranked> fit;
    for (const offer::ModelCard& c : offer::model_cards()) {
        if (!c.listed || !contains(c.tasks, task)) continue;
        if (const Ranked r = rank_of(c, budget); r.fit != list::Fit::TooLarge) fit.push_back(r);
    }
    std::stable_sort(fit.begin(), fit.end(),
                     [&](const Ranked& a, const Ranked& b) { return ranked_better(task, hw_class, a, b); });
    std::vector<std::string> out;
    out.reserve(fit.size());
    for (const Ranked& r : fit) out.push_back(r.card->id);
    return out;
}

}  // namespace tona::install
