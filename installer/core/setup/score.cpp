// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/score.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <utility>

namespace tona::install {

namespace {

std::string lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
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
    const std::string code = setup_detail::upper_ascii(lang_id);
    if (has_whole_word(text, code)) return true;
    const std::string name = spoken_english_name(lang_id);
    return !name.empty() && has_whole_word(lower_ascii(text), lower_ascii(name));
}

bool remark_weak_for_spoken(const offer::Remark& w, std::string_view lang_id) {
    // Prefer `brief` when present: prose `text` may name strong languages after "than" ("weaker in FR/ES than DE/EN").
    if (!w.brief.empty()) return remark_mentions_spoken(w.brief, lang_id);
    const std::string low = lower_ascii(w.text);
    const size_t than_pos = low.find(" than ");
    const std::string_view scope =
        than_pos == std::string::npos ? std::string_view(w.text) : std::string_view(w.text).substr(0, than_pos);
    return remark_mentions_spoken(scope, lang_id);
}

bool remark_mentions_any_spoken(const offer::Remark& r) {
    for (const KnowledgeLanguage& kl : knowledge_languages())
        if (remark_mentions_spoken(r.brief, kl.id) || remark_mentions_spoken(r.text, kl.id)) return true;
    return false;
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
    const std::string code = setup_detail::upper_ascii(lang_id);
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
    double general = -1.0;
    for (const std::string_view clause : split_clauses(text)) {
        if (!remark_mentions_spoken(clause, lang_id)) continue;
        const double pct = first_percent(clause);
        if (pct < 0.0) continue;
        const std::string low = lower_ascii(clause);
        if (!low.contains("across") && !low.contains("overall")) return pct;
        if (general < 0.0) general = pct;
    }
    return general;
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

// Breadth of multilingual support derived neutrally from offer.json strengths/weaknesses:
// broad multilingual models outrank narrow regional (e.g. 2-language) models on unbenchmarked world languages.
int card_spoken_breadth(const offer::ModelCard& c) {
    int count = 0;
    for (const KnowledgeLanguage& kl : knowledge_languages()) {
        const bool strong = std::any_of(c.strengths.begin(), c.strengths.end(), [&](const offer::Remark& r) {
            return remark_mentions_spoken(r.brief, kl.id) || remark_mentions_spoken(r.text, kl.id);
        });
        const bool weak = std::any_of(c.weaknesses.begin(), c.weaknesses.end(),
                                      [&](const offer::Remark& w) { return remark_weak_for_spoken(w, kl.id); });
        if (strong && !weak) ++count;
    }
    for (const offer::Remark& r : c.strengths) {
        const std::string low = lower_ascii(r.text);
        if (low.contains("multilingual") || low.contains("more languages")) ++count;
    }
    return count;
}

bool compare_in_top_band(const setup_detail::ReqScore& a, const setup_detail::ReqScore& b,
                         const setup_detail::BandAnchor& anchor) {
    using namespace setup_detail;
    const bool la = a.contention <= anchor.min_contention + kContentionTieEps + 1e-9;
    const bool lb = b.contention <= anchor.min_contention + kContentionTieEps + 1e-9;
    if (la != lb) return la;
    if (!la && std::abs(a.contention - b.contention) > 1e-6) return a.contention < b.contention;
    if (std::abs(a.decode_tps - b.decode_tps) > 1e-6) return a.decode_tps > b.decode_tps;
    if (std::abs(a.fallback_pct - b.fallback_pct) > 1e-6) return a.fallback_pct > b.fallback_pct;
    const double pa = effective_pct(a), pb = effective_pct(b);
    if (std::abs(pa - pb) > 1e-6) return pa > pb;
    if (std::abs(a.contention - b.contention) > 1e-6) return a.contention < b.contention;
    return a.size_bytes < b.size_bytes;
}

}  // namespace

bool has_spoken_strength(const offer::ModelCard& c) { return card_spoken_breadth(c) > 0; }

double measured_knowledge_pct(const offer::ModelCard& c) {
    double best = -1.0;
    for (const offer::Remark& r : c.strengths) {
        if (r.basis != offer::Basis::Measured || !remark_mentions_any_spoken(r)) continue;
        const double pct = first_percent(r.text);
        if (pct > best) best = pct;
    }
    return best;
}

double model_contention(const offer::ModelCard& card, const HwBudget& budget) {
    using namespace setup_detail;
    const double size_gb = card.size_gb();
    double ram_share = 0.0;
    double spill_share = 0.0;
    if (!budget.one_memory) {
        const double usable_vram = std::max(0.0, budget.vram_gb - kDesktopVramReserveGb);
        const double ram_used = std::max(0.0, size_gb - usable_vram);
        ram_share = budget.ram_gb > 0.0 ? ram_used / budget.ram_gb : 0.0;
        spill_share = size_gb > 0.0 ? ram_used / size_gb : 0.0;
    } else {
        const double ram_used = size_gb + kUnifiedKvOverheadGb;
        ram_share = budget.ram_gb > 0.0 ? ram_used / budget.ram_gb : 0.0;
        const double gpu_cap = kUnifiedGpuFraction * budget.ram_gb;
        spill_share = size_gb > 0.0 ? std::max(0.0, ram_used - gpu_cap) / size_gb : 0.0;
    }
    const double raw = ram_share + 0.5 * spill_share;
    if (spill_share <= 1e-6 && raw <= kComfortContentionMax) return 0.0;
    return raw;
}

namespace setup_detail {

std::string upper_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return out;
}

double card_decode_tps(const offer::ModelCard& c) {
    const offer::Rate* r = c.rate_at(16384);
    return (r && r->decode_tps) ? *r->decode_tps : 0.0;
}

ReqScore coding_score(const offer::ModelCard& c, const std::string& lang_id, const HwBudget& budget) {
    ReqScore s;
    s.overall_strong = card_strong_count(c);
    s.fallback_pct = card_overall_coding_pct(c);
    s.fit_rank = static_cast<int>(model_fit(c, budget));
    s.contention = model_contention(c, budget);
    s.decode_tps = card_decode_tps(c);
    s.size_bytes = c.size_bytes;
    if (const offer::LanguageVerdict* v = c.verdict(lang_id)) {
        s.is_strong = v->level == offer::Level::Strong;
        s.is_weak = v->level == offer::Level::Weak;
        s.has_weak = s.is_weak;
        s.measured = v->basis == offer::Basis::Measured;
        if (s.measured) parse_ratio(v->detail, s.passed, s.total, s.pct);
    }
    return s;
}

ReqScore knowledge_score(const offer::ModelCard& c, const std::string& lang_id, const HwBudget& budget) {
    ReqScore s;
    s.overall_strong = card_spoken_breadth(c);
    s.fallback_pct = measured_knowledge_pct(c);
    s.fit_rank = static_cast<int>(model_fit(c, budget));
    s.contention = model_contention(c, budget);
    s.decode_tps = card_decode_tps(c);
    s.size_bytes = c.size_bytes;
    for (const offer::Remark& w : c.weaknesses)
        if (remark_weak_for_spoken(w, lang_id)) s.is_weak = true, s.has_weak = true;
    for (const offer::Remark& r : c.strengths) {
        if (!remark_mentions_spoken(r.brief, lang_id) && !remark_mentions_spoken(r.text, lang_id)) continue;
        s.is_strong = true;
        if (r.basis == offer::Basis::Measured) s.measured = true;
        const double pct = spoken_score_pct(r.text, lang_id);
        if (pct > s.pct) s.pct = pct;
    }
    return s;
}

// Primary quality tier: direct verdict (!is_weak, is_strong, measured, !has_weak);
// unmeasured Open rows fall back to overall domain evidence so measured multilingual models beat unmeasured ones.
int quality_tier(const ReqScore& s) {
    const int direct = (s.is_weak ? 0 : 8) + (s.is_strong ? 4 : 0) + (s.measured ? 2 : 0) + (s.has_weak ? 0 : 1);
    if (s.is_strong || s.measured || s.is_weak) return direct * 4 + 3;
    return direct * 4 + (s.fallback_pct >= 0.0 ? 2 : 0) + (s.overall_strong > 0 ? 1 : 0);
}

double effective_pct(const ReqScore& s) {
    if (s.pct >= 0.0) return s.pct;
    return (s.is_strong || s.measured || s.is_weak) ? -1.0 : s.fallback_pct;
}

bool in_top_band(const ReqScore& s, const BandAnchor& anchor) {
    if (quality_tier(s) != anchor.best_tier) return false;
    return anchor.best_pct < 0.0 || effective_pct(s) >= anchor.best_pct - kStatTiePct - 1e-6;
}

BandAnchor compute_band_anchor(const std::vector<ReqScore>& scores) {
    BandAnchor a;
    for (const ReqScore& s : scores) a.best_tier = std::max(a.best_tier, quality_tier(s));
    for (const ReqScore& s : scores)
        if (quality_tier(s) == a.best_tier) a.best_pct = std::max(a.best_pct, effective_pct(s));
    for (const ReqScore& s : scores)
        if (in_top_band(s, a)) a.min_contention = std::min(a.min_contention, s.contention);
    return a;
}

bool compare_band_score(const ReqScore& a, const ReqScore& b, const BandAnchor& anchor) {
    const int ta = quality_tier(a), tb = quality_tier(b);
    if (ta != tb) return ta > tb;
    const bool ba = in_top_band(a, anchor), bb = in_top_band(b, anchor);
    if (ba != bb) return ba;
    if (ba) return compare_in_top_band(a, b, anchor);
    const double pa = effective_pct(a), pb = effective_pct(b);
    if (std::abs(pa - pb) > 1e-6) return pa > pb;
    if (std::abs(a.contention - b.contention) > 1e-6) return a.contention < b.contention;
    if (std::abs(a.decode_tps - b.decode_tps) > 1e-6) return a.decode_tps > b.decode_tps;
    if (std::abs(a.fallback_pct - b.fallback_pct) > 1e-6) return a.fallback_pct > b.fallback_pct;
    return a.size_bytes < b.size_bytes;
}

}  // namespace setup_detail

}  // namespace tona::install
