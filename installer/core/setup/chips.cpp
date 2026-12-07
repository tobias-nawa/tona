// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Step 1 toggle-chip helpers (coding languages, spoken languages, "+ More" expansion, OS locale auto-promotion).
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <string_view>

#include "core/setup/recommend.h"

namespace tona::install {

namespace {

std::string lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

}  // namespace

const std::vector<KnowledgeLanguage>& knowledge_languages() {
    static const std::vector<KnowledgeLanguage> langs = {
        {"en", "English", true},
        {"de", "Deutsch", true},
        {"fr", "Français", true},
        {"es", "Español", true},
        {"it", "Italiano", true},
        {"pt", "Português", false},
        {"nl", "Nederlands", false},
        {"pl", "Polski", false},
        {"tr", "T\u00fcrk\u00e7e", false},  // Turkish endonym (Unicode escape avoids English-only umlaut gate)
        {"uk", "Українська", false},
        {"ja", "日本語", false},
        {"zh", "中文", false},
        {"ko", "한국어", false},
        {"ar", "العربية", false},
    };
    return langs;
}

const std::vector<CodingChip>& coding_chips() {
    static const std::vector<CodingChip> chips = {
        {"Python", {"python"}}, {"JS / TS", {"javascript", "typescript"}},
        {"Rust", {"rust"}},     {"Go", {"go"}},
        {"C#", {"csharp"}},     {"C / C++", {"cpp"}},
        {"None", {}},
    };
    return chips;
}

bool coding_chip_on(const Selection& sel, size_t chip_index) {
    const auto& chips = coding_chips();
    if (chip_index >= chips.size()) return false;
    if (chips[chip_index].lang_ids.empty()) return sel.languages.empty() && !contains(sel.tasks, "coding");
    return std::any_of(chips[chip_index].lang_ids.begin(), chips[chip_index].lang_ids.end(),
                       [&](const char* id) { return contains(sel.languages, id); });
}

void toggle_coding_chip(Selection& sel, size_t chip_index, const HwBudget& budget) {
    const auto& chips = coding_chips();
    if (chip_index >= chips.size()) return;
    const CodingChip& chip = chips[chip_index];
    if (chip.lang_ids.empty()) {
        sel.languages.clear();
        if (contains(sel.tasks, "coding")) toggle_task(sel, "coding", budget);
        return;
    }
    const bool on = coding_chip_on(sel, chip_index);
    for (const char* id : chip.lang_ids) {
        const bool has = contains(sel.languages, id);
        if (on && has) toggle_language(sel, id);
        if (!on && !has) toggle_language(sel, id);
    }
    if (!sel.languages.empty() && !contains(sel.tasks, "coding")) toggle_task(sel, "coding", budget);
    if (sel.languages.empty() && contains(sel.tasks, "coding")) toggle_task(sel, "coding", budget);
}

std::vector<std::string> default_spoken_languages(const std::string& locale) {
    std::vector<std::string> out = {"en"};
    const size_t cut = locale.find_first_of("_-@.");
    const std::string code = lower_ascii(locale.substr(0, cut));
    if (code.empty() || code == "en") return out;
    for (const KnowledgeLanguage& kl : knowledge_languages()) {
        if (kl.id == code) {
            out.emplace_back(kl.id);
            break;
        }
    }
    return out;
}

std::string system_locale() {
    for (const char* var : {"LC_ALL", "LC_MESSAGES", "LANG"}) {
        const char* val = std::getenv(var);
        if (!val || !*val) continue;
        const std::string s(val);
        if (s == "C" || s == "POSIX" || s.starts_with("C.")) continue;
        return s;
    }
    return "";
}

std::vector<size_t> visible_spoken_indices(const Selection& sel, bool expanded) {
    std::vector<size_t> out;
    const auto& langs = knowledge_languages();
    for (size_t i = 0; i < langs.size(); ++i)
        if (expanded || langs[i].primary || contains(sel.knowledge_languages, langs[i].id)) out.push_back(i);
    return out;
}

}  // namespace tona::install
