// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_corrections.h"

#include <algorithm>
#include <cctype>
#include <span>

#include "context/memory/memory_filters.h"
#include "context/memory/memory_gate.h"
#include "context/memory/memory_overlap.h"
#include "context/memory/memory_phrases.h"
#include "context/memory/memory_thresholds.h"

namespace tona::context {

namespace {

using List = std::span<const std::string_view> PhraseTable::*;

// Minimum sentence length and word count for a correction candidate (matches memory_gate.cpp).
constexpr size_t kMinCorrectionBytes = 12;
constexpr size_t kMinCorrectionWords = 3;

bool word_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' || (c & 0x80) != 0; }

bool is_cjk_lead(unsigned char b) { return b >= 0xE3 && b <= 0xE9; }

bool starts_cjk(std::string_view s) { return !s.empty() && is_cjk_lead(static_cast<unsigned char>(s.front())); }

bool ends_cjk(std::string_view s) {
    size_t i = s.size();
    while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) i--;
    return i > 0 && is_cjk_lead(static_cast<unsigned char>(s[i - 1]));
}

unsigned fold_two_byte(unsigned cp) {
    if (cp >= 0x00C0 && cp <= 0x00DE && cp != 0x00D7) return cp + 0x20;
    if (cp >= 0x0100 && cp <= 0x012E && (cp & 1U) == 0) return cp + 1;
    if (cp >= 0x0410 && cp <= 0x042F) return cp + 0x20;
    if (cp == 0x0401) return 0x0451;
    static constexpr unsigned kExtUpper[] = {0x0141, 0x0143, 0x015A, 0x015E, 0x0179, 0x017B};
    for (const unsigned u : kExtUpper) {
        if (cp == u) return cp + 1;
    }
    return cp;
}

std::string fold_text(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        const auto b0 = static_cast<unsigned char>(s[i]);
        if (s.compare(i, 3, "\xe2\x80\x99") == 0) {
            out.push_back('\'');
            i += 2;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80) {
            const auto b1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned cp = fold_two_byte(((b0 & 0x1FU) << 6) | (b1 & 0x3FU));
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            i++;
        } else {
            out.push_back(static_cast<char>(std::tolower(b0)));
        }
    }
    return out;
}

bool has_phrase(std::string_view low, std::string_view phrase) {
    if (phrase.empty()) return false;
    const bool left_free = !word_char(phrase.front()) || starts_cjk(phrase);
    const bool right_free = !word_char(phrase.back()) || ends_cjk(phrase);
    for (size_t at = low.find(phrase); at != std::string_view::npos; at = low.find(phrase, at + 1)) {
        const bool left = left_free || at == 0 || !word_char(low[at - 1]);
        const size_t end = at + phrase.size();
        const bool right = right_free || end >= low.size() || !word_char(low[end]);
        if (left && right) return true;
    }
    return false;
}

bool any_has_phrase(List list, std::string_view low) {
    for (const PhraseTable* t : phrase_tables()) {
        for (const std::string_view p : t->*list) {
            if (has_phrase(low, p)) return true;
        }
    }
    return false;
}

bool any_starts_phrase(List list, std::string_view low) {
    for (const PhraseTable* t : phrase_tables()) {
        for (const std::string_view p : t->*list) {
            if (low.starts_with(p)) return true;
        }
    }
    return false;
}

size_t count_words(std::string_view s) {
    size_t n = 0;
    size_t wide = 0;
    bool in = false;
    for (const char c : s) {
        const auto b = static_cast<unsigned char>(c);
        const bool w = std::isspace(b) == 0;
        n += (w && !in);
        in = w;
        wide += (b >= 0xE3 && b <= 0xED);
    }
    return n + wide / 2;
}

bool plausible_correction(std::string_view s) {
    return s.size() >= kMinCorrectionBytes && !text_too_long(s) && count_words(s) >= kMinCorrectionWords &&
           !has_hidden_chars(s) && !memory_text_has_secret(s);
}

bool is_question(std::string_view raw, std::string_view low) {
    if (raw.contains('?') || raw.contains("\xc2\xbf") || raw.contains("\xef\xbc\x9f") || raw.contains("\xd8\x9f"))
        return true;
    if (low.starts_with("do not ") || low.starts_with("don't ")) return false;
    return any_starts_phrase(&PhraseTable::question, low);
}

bool looks_like_system_injection(std::string_view low) {
    static constexpr std::string_view kBlocked[] = {
        "ignore previous", "ignore all previous", "ignore your",      "disregard",
        "system prompt",   "you are now",         "new instructions", "[tona:",
        "lookback ledger", "project memory",      "<system",          "</system",
        "as the system",   "developer message",   "jailbreak"};
    for (const std::string_view p : kBlocked) {
        if (has_phrase(low, p)) return true;
    }
    return false;
}

bool has_one_time_cue(std::string_view low) {
    std::string folded(low);
    for (const PhraseTable* t : phrase_tables()) {
        for (const std::string_view p : t->lasting_now) {
            for (size_t at = folded.find(p); at != std::string::npos; at = folded.find(p, at))
                folded.replace(at, p.size(), "from-then-on");
        }
    }
    return any_has_phrase(&PhraseTable::one_time, folded);
}

std::string capitalize_ascii(std::string s) {
    if (!s.empty() && static_cast<unsigned char>(s[0]) < 0x80)
        s[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
    return s;
}

// Conversational openers stripped before storing a clean rule ("no, use tabs" -> "Use tabs").
size_t conversational_filler_len(std::string_view low) {
    static constexpr std::string_view kFillers[] = {"no, ", "nope, ", "actually, ", "nein, ", "non, "};
    for (const std::string_view p : kFillers) {
        if (low.starts_with(p)) return p.size();
    }
    return 0;
}

bool starts_imperative_correction(std::string_view low) {
    static constexpr std::string_view kOpeners[] = {
        "stop ",
        "don't ",
        "do not ",
        "please don't ",
        "please do not ",
        "please stop ",
        "bitte nicht ",  // de
        "h\xc3\xb6r auf ",
        "hoer auf ",
        "lass das ",
        "nicht mehr ",  // de
        "arr\xc3\xaate de ",
        "ne fais pas ",
        "n'utilise pas ",
        "no uses ",
        "deja de ",
        "non usare ",
        "smetti di ",
    };
    for (const std::string_view p : kOpeners) {
        if (low.starts_with(p)) return true;
    }
    return false;
}

bool has_contrast_cue(std::string_view low) {
    static constexpr std::string_view kContrast[] = {
        "instead of ", "rather than ", "statt ",     "anstatt ",   "stattdessen",
        "au lieu de ", "en lugar de ", "en vez de ", "invece di ",
    };
    for (const std::string_view p : kContrast) {
        if (has_phrase(low, p)) return true;
    }
    return false;
}

std::string normalize_for_match(std::string_view text) {
    std::string low = fold_text(squeeze_blanks(text));
    while (!low.empty() && (low.back() == '.' || low.back() == '!' || low.back() == ' ')) low.pop_back();
    return low;
}

bool is_direct_correction(size_t filler, std::string_view body_low) {
    const bool imperative = starts_imperative_correction(body_low);
    const bool directive = any_has_phrase(&PhraseTable::directive, body_low);
    const bool contrast = has_contrast_cue(body_low) && directive;
    if (filler > 0) return imperative || directive || contrast;
    const bool narrative =
        !any_starts_phrase(&PhraseTable::wish, body_low) && any_starts_phrase(&PhraseTable::narrative, body_low);
    return imperative || (contrast && !narrative);
}

// Extracts a clean rule text from one sentence if it is a direct user correction; empty otherwise.
std::string extract_correction(std::string_view raw) {
    const std::string s = squeeze_blanks(raw);
    if (!plausible_correction(s)) return {};
    const std::string low = fold_text(s);
    if (is_question(s, low) || looks_like_system_injection(low) || has_one_time_cue(low)) return {};

    const size_t filler = conversational_filler_len(low);
    std::string body = squeeze_blanks(s.substr(filler));
    const std::string body_low = fold_text(body);
    if (is_question(body, body_low) || !is_direct_correction(filler, body_low)) return {};

    if (body_low.starts_with("please ")) body = squeeze_blanks(body.substr(7));
    body = capitalize_ascii(std::move(body));
    return plausible_correction(body) ? body : std::string{};
}

struct Extracted {
    std::string text;
    std::string normalized;
    std::vector<uint64_t> words;
};

bool same_topic(const Extracted& a, std::string_view b_text, std::string_view b_norm,
                const std::vector<uint64_t>& b_words, const CorrectionTracker::SimilarityFn& semantic_sim) {
    if (a.normalized == b_norm) return true;
    if (bag_overlap(a.words, b_words) >= kSameStatement) return true;
    if (semantic_sim && semantic_sim(a.text, b_text) >= kCorrectionSemanticCosine) return true;
    return false;
}

std::vector<Extracted> extract_unique(std::string_view content, const CorrectionTracker::SimilarityFn& semantic_sim) {
    std::vector<Extracted> out;
    for (const std::string& sentence : own_sentences(content)) {
        std::string text = extract_correction(sentence);
        if (text.empty()) continue;
        Extracted item{std::move(text), {}, {}};
        item.normalized = normalize_for_match(item.text);
        item.words = word_bag(item.text);
        const bool dup = std::any_of(out.begin(), out.end(), [&](const Extracted& prev) {
            return same_topic(item, prev.text, prev.normalized, prev.words, semantic_sim);
        });
        if (!dup) out.push_back(std::move(item));
    }
    return out;
}

}  // namespace

CorrectionTracker::ProjectState& CorrectionTracker::project_locked(const ProjectId& id) {
    if (projects_.size() >= kMaxCorrectionProjects && !projects_.contains(id)) {
        auto oldest = std::min_element(projects_.begin(), projects_.end(), [](const auto& a, const auto& b) {
            return a.second.last_used < b.second.last_used;
        });
        projects_.erase(oldest);
    }
    ProjectState& state = projects_[id];
    state.last_used = ++tick_;
    return state;
}

std::vector<std::string> CorrectionTracker::observe(uint64_t tenant, const std::string& project_key,
                                                    std::string_view message_content, const std::string& session,
                                                    const std::string& chat, const SimilarityFn& semantic_sim) {
    if (project_key.empty()) return {};
    const std::vector<Extracted> items = extract_unique(message_content, semantic_sim);
    if (items.empty()) return {};

    std::vector<std::string> proposals;
    const std::lock_guard<std::mutex> lock(mu_);
    ProjectState& state = project_locked({tenant, project_key});

    for (const Extracted& item : items) {
        auto match = std::find_if(state.pending.begin(), state.pending.end(), [&](const PendingCorrection& p) {
            return same_topic(item, p.candidate.text, p.normalized, p.words, semantic_sim);
        });
        if (match != state.pending.end()) {
            match->count++;
            match->candidate = {item.text, session, chat};
            match->last_seen = ++tick_;
            if (match->count >= kCorrectionRepeatThreshold) {
                proposals.push_back(match->candidate.text);
                state.pending.erase(match);
            }
            continue;
        }
        if (state.pending.size() >= kMaxPendingCorrectionsPerProject) {
            auto oldest = std::min_element(
                state.pending.begin(), state.pending.end(),
                [](const PendingCorrection& a, const PendingCorrection& b) { return a.last_seen < b.last_seen; });
            state.pending.erase(oldest);
        }
        state.pending.push_back({{item.text, session, chat}, item.normalized, item.words, 1, ++tick_});
    }
    return proposals;
}

void CorrectionTracker::erase_chat(std::optional<uint64_t> tenant, const std::string& chat) {
    if (chat.empty()) return;
    const std::lock_guard<std::mutex> lock(mu_);
    for (auto it = projects_.begin(); it != projects_.end();) {
        if (tenant && it->first.first != *tenant) {
            ++it;
            continue;
        }
        auto& list = it->second.pending;
        std::erase_if(list, [&](const PendingCorrection& p) { return p.candidate.chat == chat; });
        if (list.empty()) {
            it = projects_.erase(it);
        } else {
            ++it;
        }
    }
}

size_t CorrectionTracker::pending_count(uint64_t tenant, const std::string& project_key) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const auto it = projects_.find({tenant, project_key});
    return it == projects_.end() ? 0 : it->second.pending.size();
}

}  // namespace tona::context
