// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/recommend.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <format>
#include <functional>
#include <string_view>

namespace tona::install {

namespace {

constexpr double kTieMarginPct = 5.0;  // <= 5 pp margin: one model covers both languages without extra download

struct ReqItem {
    std::string id;
    std::string label;
};

struct ReqScore {
    bool is_strong = false;
    bool is_weak = false;
    bool measured = false;
    double pct = -1.0;  // 0..100 when parsed, -1 when unmeasured
    int passed = -1;
    int total = 0;
    double fallback_pct = -1.0;
    int overall_strong = 0;
    int fit_rank = 3;  // 0=Vram, 1=Ram, 2=Tight, 3=TooLarge
    double decode_tps = 0.0;
    uint64_t size_bytes = 0;
};

std::string lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string upper_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return out;
}

bool is_word_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0; }

bool has_whole_word(std::string_view text, std::string_view word) {
    if (word.empty()) return false;
    size_t pos = 0;
    while ((pos = text.find(word, pos)) != std::string_view::npos) {
        const bool left_ok = pos == 0 || !is_word_char(text[pos - 1]);
        const size_t end = pos + word.size();
        const bool right_ok = end == text.size() || !is_word_char(text[end]);
        if (left_ok && right_ok) return true;
        pos += 1;
    }
    return false;
}

const char* spoken_english_name(std::string_view id) {
    static constexpr std::pair<std::string_view, const char*> kNames[] = {
        {"en", "English"},    {"de", "German"},  {"fr", "French"}, {"es", "Spanish"}, {"it", "Italian"},
        {"pt", "Portuguese"}, {"nl", "Dutch"},   {"pl", "Polish"}, {"tr", "Turkish"}, {"uk", "Ukrainian"},
        {"ja", "Japanese"},   {"zh", "Chinese"}, {"ko", "Korean"}, {"ar", "Arabic"},
    };
    for (const auto& [k, v] : kNames)
        if (k == id) return v;
    return "";
}

bool remark_mentions_spoken(std::string_view text, std::string_view lang_id) {
    const std::string code = upper_ascii(lang_id);
    if (has_whole_word(text, code)) return true;
    const std::string name = spoken_english_name(lang_id);
    return !name.empty() && has_whole_word(lower_ascii(text), lower_ascii(name));
}

// Parse "N of M" from an offer language verdict detail; returns false if absent.
bool parse_ratio(const std::string& detail, int& passed, int& total, double& pct) {
    char* end = nullptr;
    const long p = std::strtol(detail.c_str(), &end, 10);
    if (end == detail.c_str() || !std::string_view(end).starts_with(" of ")) return false;
    char* end2 = nullptr;
    const long t = std::strtol(end + 4, &end2, 10);
    if (end2 == end + 4 || t <= 0) return false;
    passed = static_cast<int>(p);
    total = static_cast<int>(t);
    pct = 100.0 * static_cast<double>(passed) / static_cast<double>(total);
    return true;
}

double first_percent(std::string_view clause) {
    const size_t pct_pos = clause.find('%');
    if (pct_pos == std::string_view::npos || pct_pos == 0) return -1.0;
    size_t start = pct_pos;
    while (start > 0 && (std::isdigit(static_cast<unsigned char>(clause[start - 1])) || clause[start - 1] == '.'))
        --start;
    if (start == pct_pos) return -1.0;
    return std::strtod(std::string(clause.substr(start, pct_pos - start)).c_str(), nullptr);
}

// Parse "FR/ES (89.1/90.0%)" style paired percentages.
double slash_pair_percent(std::string_view text, std::string_view lang_id) {
    const std::string code = upper_ascii(lang_id);
    for (size_t slash = text.find('/'); slash != std::string_view::npos; slash = text.find('/', slash + 1)) {
        if (slash < 2 || slash + 3 > text.size()) continue;
        const std::string_view left = text.substr(slash - 2, 2);
        const std::string_view right = text.substr(slash + 1, 2);
        if (left != code && right != code) continue;
        const size_t open = text.find('(', slash + 3);
        const size_t close = open == std::string_view::npos ? std::string_view::npos : text.find(')', open);
        if (open == std::string_view::npos || close == std::string_view::npos || open - (slash + 3) > 2) continue;
        const std::string_view nums = text.substr(open + 1, close - open - 1);
        const size_t num_slash = nums.find('/');
        if (num_slash == std::string_view::npos || !nums.contains('%')) continue;
        const std::string_view part = (left == code) ? nums.substr(0, num_slash) : nums.substr(num_slash + 1);
        return std::strtod(std::string(part).c_str(), nullptr);
    }
    return -1.0;
}

std::vector<std::string_view> split_clauses(std::string_view text) {
    std::vector<std::string_view> out;
    size_t start = 0;
    for (size_t i = 0; i <= text.size(); ++i) {
        if (i == text.size() || text[i] == ',' || text[i] == ';' || text[i] == '(' || text[i] == ')') {
            if (i > start) out.push_back(text.substr(start, i - start));
            start = i + 1;
        }
    }
    return out;
}

double spoken_score_pct(std::string_view text, std::string_view lang_id) {
    if (const double paired = slash_pair_percent(text, lang_id); paired >= 0.0) return paired;
    const std::vector<std::string_view> clauses = split_clauses(text);
    double general = -1.0;
    for (const std::string_view clause : clauses) {
        if (!remark_mentions_spoken(clause, lang_id)) continue;
        const double pct = first_percent(clause);
        if (pct < 0.0) continue;
        const std::string low = lower_ascii(clause);
        if (!low.contains("across") && !low.contains("overall")) return pct;
        if (general < 0.0) general = pct;
    }
    return general;
}

double card_decode_tps(const offer::ModelCard& c) {
    const offer::Rate* r = c.rate_at(16384);
    return (r && r->decode_tps) ? *r->decode_tps : 0.0;
}

int card_strong_count(const offer::ModelCard& c) {
    int n = 0;
    for (const offer::LanguageVerdict& v : c.languages)
        if (v.level == offer::Level::Strong) ++n;
    return n;
}

double card_overall_coding_pct(const offer::ModelCard& c) {
    double sum = 0.0;
    int count = 0;
    for (const offer::LanguageVerdict& v : c.languages) {
        if (v.basis != offer::Basis::Measured) continue;
        int p = 0, t = 0;
        double pct = 0.0;
        if (parse_ratio(v.detail, p, t, pct)) sum += pct, ++count;
    }
    return count > 0 ? sum / static_cast<double>(count) : -1.0;
}

ReqScore coding_score(const offer::ModelCard& c, const std::string& lang_id, const HwBudget& budget) {
    ReqScore s;
    s.overall_strong = card_strong_count(c);
    s.fallback_pct = card_overall_coding_pct(c);
    s.fit_rank = static_cast<int>(model_fit(c, budget));
    s.decode_tps = card_decode_tps(c);
    s.size_bytes = c.size_bytes;
    if (const offer::LanguageVerdict* v = c.verdict(lang_id)) {
        s.is_strong = v->level == offer::Level::Strong;
        s.is_weak = v->level == offer::Level::Weak;
        s.measured = v->basis == offer::Basis::Measured;
        if (s.measured) parse_ratio(v->detail, s.passed, s.total, s.pct);
    }
    return s;
}

// Breadth of multilingual support derived neutrally from offer.json strengths/weaknesses:
// broad multilingual models outrank narrow regional (e.g. 2-language) models on unbenchmarked world languages.
int card_spoken_breadth(const offer::ModelCard& c) {
    int count = 0;
    for (const KnowledgeLanguage& kl : knowledge_languages()) {
        const bool strong = std::any_of(c.strengths.begin(), c.strengths.end(), [&](const offer::Remark& r) {
            return remark_mentions_spoken(r.brief, kl.id) || remark_mentions_spoken(r.text, kl.id);
        });
        const bool weak = std::any_of(c.weaknesses.begin(), c.weaknesses.end(), [&](const offer::Remark& w) {
            return remark_mentions_spoken(w.brief, kl.id) || remark_mentions_spoken(w.text, kl.id);
        });
        if (strong && !weak) ++count;
    }
    for (const offer::Remark& r : c.strengths) {
        const std::string low = lower_ascii(r.text);
        if (low.contains("multilingual") || low.contains("more languages")) ++count;
    }
    return count;
}

ReqScore knowledge_score(const offer::ModelCard& c, const std::string& lang_id, const HwBudget& budget) {
    ReqScore s;
    s.overall_strong = card_spoken_breadth(c);
    s.fallback_pct = measured_knowledge_pct(c);
    s.fit_rank = static_cast<int>(model_fit(c, budget));
    s.decode_tps = card_decode_tps(c);
    s.size_bytes = c.size_bytes;
    for (const offer::Remark& w : c.weaknesses)
        if (remark_mentions_spoken(w.brief, lang_id) || remark_mentions_spoken(w.text, lang_id)) s.is_weak = true;
    for (const offer::Remark& r : c.strengths) {
        if (!remark_mentions_spoken(r.brief, lang_id) && !remark_mentions_spoken(r.text, lang_id)) continue;
        s.is_strong = true;
        if (r.basis == offer::Basis::Measured) s.measured = true;
        const double pct = spoken_score_pct(r.text, lang_id);
        if (pct > s.pct) s.pct = pct;
    }
    return s;
}

bool score_better(const ReqScore& a, const ReqScore& b) {
    if (a.is_weak != b.is_weak) return !a.is_weak;
    if (a.is_strong != b.is_strong) return a.is_strong;
    if (a.measured != b.measured) return a.measured;
    if (std::abs(a.pct - b.pct) > 1e-6) return a.pct > b.pct;
    if (a.overall_strong != b.overall_strong) return a.overall_strong > b.overall_strong;
    if (std::abs(a.fallback_pct - b.fallback_pct) > 1e-6) return a.fallback_pct > b.fallback_pct;
    if (a.fit_rank != b.fit_rank) return a.fit_rank < b.fit_rank;
    if (std::abs(a.decode_tps - b.decode_tps) > 1e-6) return a.decode_tps > b.decode_tps;
    return a.size_bytes < b.size_bytes;
}

bool covers_cleanly(const ReqScore& cand, const ReqScore& win) {
    if (cand.is_weak && !win.is_weak) return false;
    if (win.is_strong && !cand.is_strong) return false;
    if (win.measured && !cand.measured) return false;
    if (win.pct >= 0.0 && cand.pct >= 0.0) {
        const bool within_pct = (win.pct - cand.pct) <= kTieMarginPct + 1e-6;
        const bool within_one_task = win.total > 0 && cand.total == win.total && (win.passed - cand.passed) <= 1;
        return within_pct || within_one_task;
    }
    return true;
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
    double avg_pct = -2.0;
};

CoverCandidate eval_cover_candidate(size_t ci, const std::vector<bool>& done,
                                    const std::vector<std::vector<ReqScore>>& table,
                                    const std::vector<size_t>& winners) {
    CoverCandidate out{ci, {}, 0, -1.0};
    double sum = 0.0;
    int pct_n = 0;
    for (size_t ri = 0; ri < done.size(); ++ri) {
        if (done[ri] || !covers_cleanly(table[ci][ri], table[winners[ri]][ri])) continue;
        out.cov.push_back(ri);
        if (winners[ri] == ci) ++out.wins;
        if (table[ci][ri].pct >= 0.0) sum += table[ci][ri].pct, ++pct_n;
    }
    if (pct_n > 0) out.avg_pct = sum / static_cast<double>(pct_n);
    return out;
}

bool cover_better(const CoverCandidate& a, const CoverCandidate& b, const std::vector<std::vector<ReqScore>>& table) {
    if (a.cov.size() != b.cov.size()) return a.cov.size() > b.cov.size();
    if (a.wins != b.wins) return a.wins > b.wins;
    if (std::abs(a.avg_pct - b.avg_pct) > 1e-6) return a.avg_pct > b.avg_pct;
    return score_better(table[a.cand_idx][a.cov.front()], table[b.cand_idx][b.cov.front()]);
}

// Greedy minimal set cover over `reqs` using `covers_cleanly` against each requirement's winner.
std::vector<CoverPick> cover_requirements(size_t cand_count, size_t req_count,
                                          const std::vector<std::vector<ReqScore>>& table,
                                          const std::vector<size_t>& winners) {
    std::vector<bool> done(req_count, false);
    std::vector<CoverPick> picks;
    while (std::any_of(done.begin(), done.end(), [](bool d) { return !d; })) {
        CoverCandidate best;
        for (size_t ci = 0; ci < cand_count; ++ci) {
            CoverCandidate cur = eval_cover_candidate(ci, done, table, winners);
            if (!cur.cov.empty() && (best.cov.empty() || cover_better(cur, best, table))) best = std::move(cur);
        }
        if (best.cov.empty()) break;
        for (const size_t ri : best.cov) done[ri] = true;
        picks.push_back({best.cand_idx, std::move(best.cov)});
    }
    return picks;
}

std::vector<SetupRec> select_domain_recs(const std::string& domain, const std::vector<const offer::ModelCard*>& cands,
                                         const std::vector<ReqItem>& reqs, const ScoreFn& scorer) {
    if (cands.empty()) return {};
    if (reqs.empty()) {
        size_t best = 0;
        ReqScore best_s = scorer(*cands[0], "");
        for (size_t i = 1; i < cands.size(); ++i) {
            const ReqScore s = scorer(*cands[i], "");
            if (score_better(s, best_s)) best = i, best_s = s;
        }
        return {{cands[best]->id, format_primary_reason(domain, {}, *cands[best], {best_s}), true}};
    }
    std::vector<std::vector<ReqScore>> table(cands.size(), std::vector<ReqScore>(reqs.size()));
    std::vector<size_t> winners(reqs.size(), 0);
    for (size_t ri = 0; ri < reqs.size(); ++ri) {
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            table[ci][ri] = scorer(*cands[ci], reqs[ri].id);
            if (ci == 0 || score_better(table[ci][ri], table[winners[ri]][ri])) winners[ri] = ci;
        }
    }
    const std::vector<CoverPick> picks = cover_requirements(cands.size(), reqs.size(), table, winners);
    std::vector<SetupRec> out;
    std::vector<bool> picked(cands.size(), false);
    for (const CoverPick& p : picks) {
        picked[p.cand_idx] = true;
        std::vector<std::string> labels;
        std::vector<ReqScore> scs;
        for (const size_t ri : p.req_indices) labels.push_back(reqs[ri].label), scs.push_back(table[p.cand_idx][ri]);
        out.push_back({cands[p.cand_idx]->id, format_primary_reason(domain, labels, *cands[p.cand_idx], scs), true});
    }
    // Optional unchecked narrow-margin specialist (at most 1 per domain): beat a pre-selected model on >=1 requirement.
    for (size_t ri = 0; ri < reqs.size(); ++ri) {
        const size_t w = winners[ri];
        if (picked[w]) continue;
        std::vector<std::string> spec_labels;
        for (size_t rj = ri; rj < reqs.size(); ++rj)
            if (winners[rj] == w) spec_labels.push_back(reqs[rj].label);
        out.push_back({cands[w]->id, format_specialist_note(spec_labels, table[w][ri]), false});
        break;
    }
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

bool has_spoken_strength(const offer::ModelCard& c) { return card_spoken_breadth(c) > 0; }

bool remark_mentions_any_spoken(const offer::Remark& r) {
    for (const KnowledgeLanguage& kl : knowledge_languages())
        if (remark_mentions_spoken(r.brief, kl.id) || remark_mentions_spoken(r.text, kl.id)) return true;
    return false;
}

double measured_knowledge_pct(const offer::ModelCard& c) {
    double best = -1.0;
    for (const offer::Remark& r : c.strengths) {
        if (r.basis != offer::Basis::Measured || !remark_mentions_any_spoken(r)) continue;
        const double pct = first_percent(r.text);
        if (pct > best) best = pct;
    }
    return best;
}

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
    if (contains(sel.tasks, "knowledge") || !sel.knowledge_languages.empty()) {
        std::vector<ReqItem> reqs;
        reqs.reserve(sel.knowledge_languages.size());
        for (const std::string& l : sel.knowledge_languages) reqs.push_back({l, upper_ascii(l)});
        const auto cands = task_candidates("knowledge", budget, cards);
        const auto recs = select_domain_recs(
            "Knowledge", cands, reqs,
            [&](const offer::ModelCard& c, const std::string& id) { return knowledge_score(c, id, budget); });
        for (const SetupRec& r : recs) merge_rec(out, r);
    }
    return out;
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
