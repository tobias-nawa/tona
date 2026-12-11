// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/recommend.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>
#include <functional>
#include <string_view>

#include "core/setup/score.h"

namespace tona::install {

namespace {

using setup_detail::BandAnchor;
using setup_detail::coding_score;
using setup_detail::compare_band_score;
using setup_detail::compute_band_anchor;
using setup_detail::effective_pct;
using setup_detail::kContentionTieEps;
using setup_detail::knowledge_score;
using setup_detail::kStatTiePct;
using setup_detail::ReqScore;
using setup_detail::upper_ascii;

constexpr double kTieMarginPct = 5.0;  // <= 5 pp margin: one model covers both languages without extra download
// Cohere Transcribe 2.0 (2.69 GB peak RSS) defaults on 24+ GB machines; 22.0 GB applies firmware/kernel RAM slack
// (physical 24 GB PCs typically report ~23.0-23.6 GiB, matching the ~10% slack in flow.cpp).
constexpr double kCohereMinRamGb = 22.0;

bool is_cohere_language(std::string_view lang) {
    const size_t cut = lang.find_first_of("_-@.");
    std::string code(lang.substr(0, cut));
    for (char& c : code) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    static constexpr std::string_view kSupported[] = {
        "de", "en", "fr", "es", "it", "pt", "nl", "pl", "ja", "ko", "zh", "ar", "vi", "el",
    };
    return std::any_of(std::begin(kSupported), std::end(kSupported), [&](std::string_view s) { return s == code; });
}

struct ReqItem {
    std::string id;
    std::string label;
};

bool covers_cleanly(const ReqScore& cand, const ReqScore& win) {
    if (cand.is_weak && !win.is_weak) return false;
    if (win.is_strong && !cand.is_strong) return false;
    if (win.measured && !cand.measured) return false;
    if (win.overall_strong > 0 && cand.overall_strong == 0) return false;
    if (win.pct >= 0.0 && cand.pct >= 0.0) {
        const bool within_pct = (win.pct - cand.pct) <= kTieMarginPct + 1e-6;
        const bool within_one_task = win.total > 0 && cand.total == win.total && (win.passed - cand.passed) <= 1;
        return within_pct || within_one_task;
    }
    return true;
}

bool meaningful_specialist_edge(const ReqScore& win_s, const ReqScore& own_s) {
    if (!win_s.is_weak && own_s.is_weak) return true;
    if (win_s.is_strong && !own_s.is_strong) return true;
    if (win_s.measured && !own_s.measured) return true;
    if (win_s.pct >= 0.0 && own_s.pct >= 0.0) return (win_s.pct - own_s.pct) > kStatTiePct + 1e-6;
    return false;
}

std::string join_labels(const std::vector<std::string>& labels) {
    std::string out;
    for (const std::string& l : labels) out += (out.empty() ? "" : ", ") + l;
    return out;
}

std::string format_specialist_note(const std::vector<std::string>& labels, const ReqScore& sc) {
    std::string head = join_labels(labels);
    if (sc.total > 0 && sc.passed >= 0) return std::format("{} {}/{}", head, sc.passed, sc.total);
    if (sc.pct >= 0.0) return std::format("{} {:.1f}%", head, sc.pct);
    return head;
}

std::string join_compact(const std::vector<std::string>& labels) {
    if (labels.empty()) return "";
    if (labels.size() <= 3) return join_labels(labels);
    return std::format("{}, {} +{}", labels[0], labels[1], labels.size() - 2);
}

std::string format_primary_reason(const std::string& domain, const std::vector<std::string>& labels,
                                  const offer::ModelCard& card, const std::vector<ReqScore>& scores) {
    std::string note = join_compact(labels);
    if (note.empty() && !card.strengths.empty())
        note = card.strengths.front().brief.empty() ? card.strengths.front().text : card.strengths.front().brief;
    if (domain == "Coding" && labels.size() == 1 && !scores.empty() && scores.front().total > 0)
        return std::format("{} ({} {}/{})", domain, note, scores.front().passed, scores.front().total);
    return note.empty() ? domain : std::format("{} ({})", domain, note);
}

using ScoreFn = std::function<ReqScore(const offer::ModelCard&, const std::string&)>;

struct CoverPick {
    size_t cand_idx = 0;
    std::vector<size_t> req_indices;
};

struct CoverCandidate {
    size_t cand_idx = 0;
    std::vector<size_t> cov;
    int wins = -1;
    double avg_pct = -1.0;
    double contention = 0.0;
    double decode_tps = 0.0;
    double fallback_pct = -1.0;
    uint64_t size_bytes = 0;
};

struct CoverAnchor {
    size_t best_cov = 0;
    int best_wins = -1;
    double best_avg_pct = -1.0;
    double min_contention = 1e9;
};

CoverCandidate eval_cover_candidate(size_t ci, const std::vector<bool>& done,
                                    const std::vector<std::vector<ReqScore>>& table,
                                    const std::vector<size_t>& winners) {
    CoverCandidate out{ci, {}, 0, -1.0, 0.0, 0.0, -1.0, 0};
    double sum = 0.0;
    int pct_n = 0;
    for (size_t ri = 0; ri < done.size(); ++ri) {
        if (done[ri] || !covers_cleanly(table[ci][ri], table[winners[ri]][ri])) continue;
        out.cov.push_back(ri);
        if (winners[ri] == ci) ++out.wins;
        if (const double ep = effective_pct(table[ci][ri]); ep >= 0.0) sum += ep, ++pct_n;
    }
    if (!out.cov.empty()) {
        const ReqScore& rep = table[ci][out.cov.front()];
        out.contention = rep.contention;
        out.decode_tps = rep.decode_tps;
        out.fallback_pct = rep.fallback_pct;
        out.size_bytes = rep.size_bytes;
    }
    if (pct_n > 0) out.avg_pct = sum / static_cast<double>(pct_n);
    return out;
}

CoverAnchor compute_cover_anchor(const std::vector<CoverCandidate>& cands) {
    CoverAnchor a;
    for (const CoverCandidate& c : cands) {
        if (c.cov.size() > a.best_cov || (c.cov.size() == a.best_cov && c.wins > a.best_wins))
            a.best_cov = c.cov.size(), a.best_wins = c.wins;
    }
    for (const CoverCandidate& c : cands)
        if (c.cov.size() == a.best_cov && c.wins == a.best_wins) a.best_avg_pct = std::max(a.best_avg_pct, c.avg_pct);
    for (const CoverCandidate& c : cands) {
        if (c.cov.size() != a.best_cov || c.wins != a.best_wins) continue;
        if (a.best_avg_pct < 0.0 || c.avg_pct >= a.best_avg_pct - kStatTiePct - 1e-6)
            a.min_contention = std::min(a.min_contention, c.contention);
    }
    return a;
}

bool cover_better_in_band(const CoverCandidate& a, const CoverCandidate& b, const CoverAnchor& anchor) {
    const bool la = a.contention <= anchor.min_contention + kContentionTieEps + 1e-9;
    const bool lb = b.contention <= anchor.min_contention + kContentionTieEps + 1e-9;
    if (la != lb) return la;
    if (!la && std::abs(a.contention - b.contention) > 1e-6) return a.contention < b.contention;
    if (std::abs(a.decode_tps - b.decode_tps) > 1e-6) return a.decode_tps > b.decode_tps;
    if (std::abs(a.avg_pct - b.avg_pct) > 1e-6) return a.avg_pct > b.avg_pct;
    if (std::abs(a.fallback_pct - b.fallback_pct) > 1e-6) return a.fallback_pct > b.fallback_pct;
    return a.size_bytes < b.size_bytes;
}

bool cover_better(const CoverCandidate& a, const CoverCandidate& b, const CoverAnchor& anchor) {
    if (a.cov.size() != b.cov.size()) return a.cov.size() > b.cov.size();
    if (a.wins != b.wins) return a.wins > b.wins;
    const bool ba = anchor.best_avg_pct < 0.0 || a.avg_pct >= anchor.best_avg_pct - kStatTiePct - 1e-6;
    const bool bb = anchor.best_avg_pct < 0.0 || b.avg_pct >= anchor.best_avg_pct - kStatTiePct - 1e-6;
    if (ba != bb) return ba;
    if (ba) return cover_better_in_band(a, b, anchor);
    if (std::abs(a.avg_pct - b.avg_pct) > 1e-6) return a.avg_pct > b.avg_pct;
    if (std::abs(a.contention - b.contention) > 1e-6) return a.contention < b.contention;
    if (std::abs(a.decode_tps - b.decode_tps) > 1e-6) return a.decode_tps > b.decode_tps;
    return a.size_bytes < b.size_bytes;
}

// Greedy minimal set cover over `reqs` using `covers_cleanly` against each requirement's winner.
std::vector<CoverPick> cover_requirements(size_t cand_count, size_t req_count,
                                          const std::vector<std::vector<ReqScore>>& table,
                                          const std::vector<size_t>& winners) {
    std::vector<bool> done(req_count, false);
    std::vector<CoverPick> picks;
    while (std::any_of(done.begin(), done.end(), [](bool d) { return !d; })) {
        std::vector<CoverCandidate> pool;
        for (size_t ci = 0; ci < cand_count; ++ci) {
            CoverCandidate cur = eval_cover_candidate(ci, done, table, winners);
            if (!cur.cov.empty()) pool.push_back(std::move(cur));
        }
        if (pool.empty()) break;
        const CoverAnchor anchor = compute_cover_anchor(pool);
        size_t best = 0;
        for (size_t i = 1; i < pool.size(); ++i)
            if (cover_better(pool[i], pool[best], anchor)) best = i;
        for (const size_t ri : pool[best].cov) done[ri] = true;
        picks.push_back({pool[best].cand_idx, std::move(pool[best].cov)});
    }
    return picks;
}

size_t pick_req_winner(const std::vector<ReqScore>& col) {
    const BandAnchor anchor = compute_band_anchor(col);
    size_t best = 0;
    for (size_t ci = 1; ci < col.size(); ++ci)
        if (compare_band_score(col[ci], col[best], anchor)) best = ci;
    return best;
}

void append_optional_specialist(std::vector<SetupRec>& out, const std::vector<const offer::ModelCard*>& cands,
                                const std::vector<ReqItem>& reqs, const std::vector<std::vector<ReqScore>>& table,
                                const std::vector<size_t>& winners, const std::vector<size_t>& owner) {
    std::vector<bool> picked(cands.size(), false);
    for (const size_t ci : owner)
        if (ci < picked.size()) picked[ci] = true;
    for (size_t ri = 0; ri < reqs.size(); ++ri) {
        const size_t w = winners[ri];
        if (picked[w] || owner[ri] >= cands.size()) continue;
        if (!meaningful_specialist_edge(table[w][ri], table[owner[ri]][ri])) continue;
        std::vector<std::string> spec_labels;
        for (size_t rj = ri; rj < reqs.size(); ++rj)
            if (winners[rj] == w && owner[rj] < cands.size() &&
                meaningful_specialist_edge(table[w][rj], table[owner[rj]][rj]))
                spec_labels.push_back(reqs[rj].label);
        out.push_back({cands[w]->id, format_specialist_note(spec_labels, table[w][ri]), false});
        break;
    }
}

std::vector<SetupRec> select_domain_recs(const std::string& domain, const std::vector<const offer::ModelCard*>& cands,
                                         const std::vector<ReqItem>& reqs, const ScoreFn& scorer) {
    if (cands.empty()) return {};
    if (reqs.empty()) {
        std::vector<ReqScore> col;
        col.reserve(cands.size());
        for (const offer::ModelCard* c : cands) col.push_back(scorer(*c, ""));
        const size_t best = pick_req_winner(col);
        return {{cands[best]->id, format_primary_reason(domain, {}, *cands[best], {col[best]}), true}};
    }
    std::vector<std::vector<ReqScore>> table(cands.size(), std::vector<ReqScore>(reqs.size()));
    std::vector<size_t> winners(reqs.size(), 0);
    for (size_t ri = 0; ri < reqs.size(); ++ri) {
        std::vector<ReqScore> col(cands.size());
        for (size_t ci = 0; ci < cands.size(); ++ci) table[ci][ri] = col[ci] = scorer(*cands[ci], reqs[ri].id);
        winners[ri] = pick_req_winner(col);
    }
    const std::vector<CoverPick> picks = cover_requirements(cands.size(), reqs.size(), table, winners);
    std::vector<SetupRec> out;
    std::vector<size_t> owner(reqs.size(), cands.size());
    for (const CoverPick& p : picks) {
        std::vector<std::string> labels;
        std::vector<ReqScore> scs;
        for (const size_t ri : p.req_indices) {
            owner[ri] = p.cand_idx;
            labels.push_back(reqs[ri].label);
            scs.push_back(table[p.cand_idx][ri]);
        }
        out.push_back({cands[p.cand_idx]->id, format_primary_reason(domain, labels, *cands[p.cand_idx], scs), true});
    }
    append_optional_specialist(out, cands, reqs, table, winners, owner);
    return out;
}

std::vector<const offer::ModelCard*> task_candidates(const std::string& task, const HwBudget& budget,
                                                     const std::vector<offer::ModelCard>& cards) {
    std::vector<const offer::ModelCard*> out;
    for (const offer::ModelCard& c : cards)
        if (c.listed && contains(c.tasks, task) && model_fit(c, budget) != list::Fit::TooLarge) out.push_back(&c);
    return out;
}

std::string coding_label(const std::string& id) {
    for (const offer::Language& l : offer::languages())
        if (l.id == id) return l.label;
    return id;
}

void merge_rec(std::vector<SetupRec>& dst, const SetupRec& rec) {
    for (SetupRec& existing : dst) {
        if (existing.model_id != rec.model_id) continue;
        if (rec.preselected && !existing.preselected) existing.preselected = true;
        if (!existing.reason.contains(rec.reason)) existing.reason += " · " + rec.reason;
        return;
    }
    dst.push_back(rec);
}

}  // namespace

std::vector<SetupRec> recommend_for_setup(const Selection& sel, const HwBudget& budget,
                                          const std::vector<offer::ModelCard>& cards) {
    std::vector<SetupRec> out;
    if (contains(sel.tasks, "coding")) {
        std::vector<ReqItem> reqs;
        reqs.reserve(sel.languages.size());
        for (const std::string& l : sel.languages) reqs.push_back({l, coding_label(l)});
        const auto cands = task_candidates("coding", budget, cards);
        const auto recs = select_domain_recs(
            "Coding", cands, reqs,
            [&](const offer::ModelCard& c, const std::string& id) { return coding_score(c, id, budget); });
        for (const SetupRec& r : recs) merge_rec(out, r);
    }
    if (contains(sel.tasks, "knowledge") || (sel.tasks.empty() && !sel.knowledge_languages.empty())) {
        std::vector<ReqItem> reqs;
        reqs.reserve(sel.knowledge_languages.size());
        for (const std::string& l : sel.knowledge_languages) reqs.push_back({l, upper_ascii(l)});
        const auto cands = task_candidates("knowledge", budget, cards);
        const auto recs = select_domain_recs(
            "Knowledge", cands, reqs,
            [&](const offer::ModelCard& c, const std::string& id) { return knowledge_score(c, id, budget); });
        for (const SetupRec& r : recs) merge_rec(out, r);
    }
    if (contains(sel.tasks, "transcription")) {
        const auto cands = task_candidates("transcription", budget, cards);
        if (!cands.empty()) {
            const std::string preferred = recommend_audio_model(sel.knowledge_languages, budget);
            const offer::ModelCard* chosen = cands.front();
            for (const offer::ModelCard* c : cands) {
                if (c->id == preferred) {
                    chosen = c;
                    break;
                }
            }
            merge_rec(out, {chosen->id, format_primary_reason("Transcription", {}, *chosen, {}), true});
        }
    }
    return out;
}

std::string recommend_audio_model(const std::vector<std::string>& spoken_languages, const HwBudget& budget) {
    if (budget.ram_gb < kCohereMinRamGb) return "parakeet-ultra";
    const bool all_supported = std::all_of(spoken_languages.begin(), spoken_languages.end(),
                                           [](const std::string& l) { return is_cohere_language(l); });
    return all_supported ? "cohere-transcribe-2.0" : "parakeet-ultra";
}

std::vector<SetupRec> recommend_for_setup(const Selection& sel, const HwBudget& budget) {
    return recommend_for_setup(sel, budget, offer::model_cards());
}

std::vector<std::string> recommended_model_ids(const Selection& sel, const HwBudget& budget) {
    std::vector<std::string> out;
    for (const SetupRec& r : recommend_for_setup(sel, budget))
        if (r.preselected) out.push_back(r.model_id);
    return out;
}

}  // namespace tona::install
