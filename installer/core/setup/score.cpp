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

double task_speed(const offer::ModelCard& c, const std::string& task) {
    if (task == "documents")
        return c.page_rate ? c.page_rate->pages_per_minute : 0.0;  // pages per minute, unset until measured
    if (task != "transcription") return card_decode_tps(c);
    // Speech models store the real-time factor as their prefill rate (audio seconds per second)
    const offer::Rate* r = c.rate_at(0);
    return (r && r->prefill_tps) ? *r->prefill_tps : 0.0;
}

double speed_weight(const std::string& task) {
    if (task == "coding") return kCodingSpeedWeight;
    if (task == "knowledge") return kKnowledgeSpeedWeight;
    return kTranscriptionSpeedWeight;
}

std::string english_label(const std::string& id) {
    const std::string name = spoken_english_name(id);
    return name.empty() ? upper_ascii(id) : name;
}

namespace {

double smoothed_error(int fails, int n) { return (static_cast<double>(fails) + 1.0) / (static_cast<double>(n) + 2.0); }

std::vector<LangResult> coding_results(const offer::ModelCard& c) {
    std::vector<LangResult> out;
    for (const offer::Language& l : offer::languages()) {
        const offer::LanguageVerdict* v = c.verdict(l.id);
        int passed = 0, total = 0;
        double pct = 0.0;
        if (!v || v->basis != offer::Basis::Measured || !parse_ratio(v->detail, passed, total, pct)) continue;
        out.push_back({l.id, l.label, static_cast<int>(std::lround(pct)), smoothed_error(total - passed, total)});
    }
    return out;
}

std::vector<LangResult> knowledge_results(const offer::ModelCard& c) {
    std::vector<LangResult> out;
    for (const KnowledgeLanguage& kl : knowledge_languages()) {
        double best = -1.0;
        for (const offer::Remark& r : c.strengths)
            if (r.basis == offer::Basis::Measured && remark_mentions_spoken(r.text, kl.id))
                best = std::max(best, spoken_score_pct(r.text, kl.id));
        if (best < 0.0) continue;
        const int fails = static_cast<int>(std::lround((100.0 - best) / 100.0 * kKnowledgeItemsPerLanguage));
        out.push_back({kl.id, english_label(kl.id), static_cast<int>(std::lround(best)),
                       smoothed_error(fails, kKnowledgeItemsPerLanguage)});
    }
    return out;
}

// "2.56% DE / 3.54% EN FLEURS WER": the word error rate of a language is the percent right before its code
double wer_of(std::string_view text, const std::string& code) {
    const std::string tag = "% " + code;
    for (size_t at = text.find(tag); at != std::string_view::npos; at = text.find(tag, at + 1)) {
        const size_t end = at + tag.size();
        if (end < text.size() && std::isalnum(static_cast<unsigned char>(text[end]))) continue;
        size_t start = at;
        while (start > 0 && (std::isdigit(static_cast<unsigned char>(text[start - 1])) || text[start - 1] == '.'))
            --start;
        if (start < at) return std::strtod(std::string(text.substr(start, at - start)).c_str(), nullptr);
    }
    return -1.0;
}

std::vector<LangResult> transcription_results(const offer::ModelCard& c) {
    std::vector<LangResult> out;
    for (const offer::Remark& r : c.strengths) {
        if (r.basis != offer::Basis::Measured || !r.text.contains("WER")) continue;
        for (const KnowledgeLanguage& kl : knowledge_languages()) {
            const double wer = wer_of(r.text, upper_ascii(kl.id));
            if (wer < 0.0) continue;
            out.push_back({kl.id, english_label(kl.id), static_cast<int>(std::lround(100.0 - wer)), wer / 100.0});
        }
    }
    return out;
}

}  // namespace

std::vector<LangResult> language_results(const offer::ModelCard& c, const std::string& task) {
    if (task == "coding") return coding_results(c);
    if (task == "knowledge") return knowledge_results(c);
    if (task == "documents") return {};  // one reader, no per-language test
    return transcription_results(c);
}

bool weak_in_language(const offer::ModelCard& c, const std::string& id) {
    return std::any_of(c.weaknesses.begin(), c.weaknesses.end(),
                       [&](const offer::Remark& w) { return remark_weak_for_spoken(w, id); });
}

bool is_speaker_label_model(const offer::ModelCard& c) {
    return contains(c.tasks, "transcription") && transcription_results(c).empty();
}

}  // namespace setup_detail

}  // namespace tona::install
