// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unified Step 2 "More models" ranking using the same statistical top-band and continuous desktop
// contention formula as `recommend_for_setup`.
#include <algorithm>
#include <cmath>
#include <functional>

#include "core/setup/recommend.h"
#include "core/setup/score.h"

namespace tona::install {

namespace {

using setup_detail::BandAnchor;
using setup_detail::card_decode_tps;
using setup_detail::coding_score;
using setup_detail::compare_band_score;
using setup_detail::compute_band_anchor;
using setup_detail::effective_pct;
using setup_detail::knowledge_score;
using setup_detail::quality_tier;
using setup_detail::ReqScore;

using ScoreFn = std::function<ReqScore(const offer::ModelCard&, const std::string&)>;

ReqScore aggregate_domain_score(const offer::ModelCard& card, const std::vector<std::string>& reqs,
                                const ScoreFn& scorer) {
    if (reqs.empty()) return scorer(card, "");
    if (reqs.size() == 1) return scorer(card, reqs.front());
    ReqScore out = scorer(card, reqs.front());
    int strong_n = 0, weak_n = 0, measured_n = 0, pct_n = 0;
    double pct_sum = 0.0;
    for (const std::string& r : reqs) {
        const ReqScore s = scorer(card, r);
        if (s.is_strong) ++strong_n;
        if (s.is_weak) ++weak_n;
        if (s.measured) ++measured_n;
        if (const double ep = effective_pct(s); ep >= 0.0) pct_sum += ep, ++pct_n;
    }
    out.is_strong = strong_n > 0;
    out.has_weak = weak_n > 0;
    out.is_weak = weak_n > 0 && strong_n == 0;
    out.measured = measured_n > 0;
    out.pct = pct_n > 0 ? pct_sum / static_cast<double>(pct_n) : -1.0;
    out.passed = -1;
    out.total = 0;
    return out;
}

bool domain_score_better(const ReqScore& a, const ReqScore& b) {
    const int ta = quality_tier(a), tb = quality_tier(b);
    if (ta != tb) return ta > tb;
    const double pa = effective_pct(a), pb = effective_pct(b);
    if (std::abs(pa - pb) > 1e-6) return pa > pb;
    return a.fallback_pct > b.fallback_pct;
}

struct MoreEntry {
    const offer::ModelCard* card = nullptr;
    bool fits = false;
    bool matches_task = false;
    ReqScore score;
};

MoreEntry eval_more_entry(const offer::ModelCard& card, const Selection& sel, const HwBudget& budget) {
    MoreEntry e;
    e.card = &card;
    e.fits = model_fit(card, budget) != list::Fit::TooLarge;
    e.score.contention = model_contention(card, budget);
    e.score.decode_tps = card_decode_tps(card);
    e.score.size_bytes = card.size_bytes;
    if (!e.fits) return e;

    const bool want_coding = contains(sel.tasks, "coding");
    const bool want_know = contains(sel.tasks, "knowledge") || (sel.tasks.empty() && !sel.knowledge_languages.empty());
    if (want_coding && contains(card.tasks, "coding")) {
        e.matches_task = true;
        e.score = aggregate_domain_score(card, sel.languages, [&](const offer::ModelCard& c, const std::string& id) {
            return coding_score(c, id, budget);
        });
    }
    if (want_know && contains(card.tasks, "knowledge")) {
        const ReqScore ks = aggregate_domain_score(
            card, sel.knowledge_languages,
            [&](const offer::ModelCard& c, const std::string& id) { return knowledge_score(c, id, budget); });
        if (!e.matches_task || domain_score_better(ks, e.score)) e.score = ks;
        e.matches_task = true;
    }
    if (contains(sel.tasks, "transcription") && contains(card.tasks, "transcription")) e.matches_task = true;
    return e;
}

bool compare_non_matching(const MoreEntry& a, const MoreEntry& b) {
    if (std::abs(a.score.contention - b.score.contention) > 1e-6) return a.score.contention < b.score.contention;
    if (std::abs(a.score.decode_tps - b.score.decode_tps) > 1e-6) return a.score.decode_tps > b.score.decode_tps;
    return a.card->size_bytes < b.card->size_bytes;
}

}  // namespace

std::vector<const offer::ModelCard*> rank_more_models(const Selection& sel, const HwBudget& budget,
                                                      const std::vector<std::string>& excluded_ids,
                                                      const std::vector<offer::ModelCard>& cards) {
    std::vector<MoreEntry> entries;
    std::vector<ReqScore> matching_scores;
    for (const offer::ModelCard& c : cards) {
        if (!c.listed || contains(excluded_ids, c.id)) continue;
        MoreEntry e = eval_more_entry(c, sel, budget);
        if (e.fits && e.matches_task) matching_scores.push_back(e.score);
        entries.push_back(e);
    }
    const BandAnchor anchor = compute_band_anchor(matching_scores);
    std::stable_sort(entries.begin(), entries.end(), [&](const MoreEntry& a, const MoreEntry& b) {
        if (a.fits != b.fits) return a.fits;
        if (!a.fits) return a.card->size_bytes < b.card->size_bytes;
        if (a.matches_task != b.matches_task) return a.matches_task;
        if (!a.matches_task) return compare_non_matching(a, b);
        return compare_band_score(a.score, b.score, anchor);
    });
    std::vector<const offer::ModelCard*> out;
    out.reserve(entries.size());
    for (const MoreEntry& e : entries) out.push_back(e.card);
    return out;
}

std::vector<const offer::ModelCard*> rank_more_models(const Selection& sel, const HwBudget& budget,
                                                      const std::vector<std::string>& excluded_ids) {
    return rank_more_models(sel, budget, excluded_ids, offer::model_cards());
}

}  // namespace tona::install
