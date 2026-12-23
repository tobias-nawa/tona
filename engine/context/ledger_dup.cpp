// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/ledger_dup.h"

#include <algorithm>
#include <cctype>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace tona::context {

namespace {

// UTF-8 sequences of terminal punctuation (ideographic, fullwidth and Devanagari full stops, question and exclamation
// marks) and of the blocks of other punctuation that separate words (CJK symbols, general punctuation, fullwidth forms)
bool starts_with(std::string_view s, size_t at, std::string_view seq) { return s.substr(at, seq.size()) == seq; }

size_t terminator_len(std::string_view s, size_t at) {
    for (const std::string_view t : {"\xE3\x80\x82", "\xEF\xBC\x81", "\xEF\xBC\x9F", "\xEF\xBC\x8E", "\xEF\xBC\x9B",
                                     "\xE0\xA5\xA4", "\xE2\x80\xA6"}) {
        if (starts_with(s, at, t)) return t.size();
    }
    const char c = s[at];
    const bool spaced = at + 1 >= s.size() || std::isspace(static_cast<unsigned char>(s[at + 1])) != 0;
    if ((c == '!' || c == '?' || c == ';' || c == '\n') || (c == '.' && spaced)) return 1;
    return 0;
}

size_t separator_len(std::string_view s, size_t at) {
    const auto c = static_cast<unsigned char>(s[at]);
    if (c < 0x80) return std::isalnum(c) != 0 ? 0 : 1;
    if (at + 2 < s.size() + 0 && ((c == 0xE3 && static_cast<unsigned char>(s[at + 1]) == 0x80) ||
                                  (c == 0xEF && static_cast<unsigned char>(s[at + 1]) == 0xBC) ||
                                  (c == 0xE2 && static_cast<unsigned char>(s[at + 1]) == 0x80)))
        return 3;
    return 0;
}

void lower_append(std::string& out, std::string_view s, size_t& at) {
    const auto c = static_cast<unsigned char>(s[at]);
    if (c < 0x80) {
        out += static_cast<char>(std::tolower(c));
    } else if (c == 0xD0 && at + 1 < s.size() && static_cast<unsigned char>(s[at + 1]) >= 0x90 &&
               static_cast<unsigned char>(s[at + 1]) <= 0x9F) {  // Cyrillic А-П
        out += static_cast<char>(c), out += static_cast<char>(static_cast<unsigned char>(s[++at]) + 0x20);
    } else if (c == 0xD0 && at + 1 < s.size() && static_cast<unsigned char>(s[at + 1]) >= 0xA0 &&
               static_cast<unsigned char>(s[at + 1]) <= 0xAF) {  // Cyrillic Р-Я
        out += static_cast<char>(0xD1), out += static_cast<char>(static_cast<unsigned char>(s[++at]) - 0x20);
    } else if (c == 0xC3 && at + 1 < s.size() && static_cast<unsigned char>(s[at + 1]) >= 0x80 &&
               static_cast<unsigned char>(s[at + 1]) <= 0x9E && static_cast<unsigned char>(s[at + 1]) != 0x97) {
        out += static_cast<char>(c), out += static_cast<char>(static_cast<unsigned char>(s[++at]) + 0x20);  // Latin-1
    } else {
        out += static_cast<char>(c);
    }
}

// One sentence as its words in sorted order (word order does not matter), words joined by one space
std::string sentence_key(std::vector<std::string>& words) {
    std::sort(words.begin(), words.end());
    std::string out;
    for (const auto& w : words) out += (out.empty() ? "" : " ") + w;
    return out;
}

// The words of the whole text, sorted: texts that differ only in punctuation or order have the same ones, wherever the
// sentences end
std::string flat_key(std::string_view text) {
    std::vector<std::string> words;
    std::string word;
    for (size_t i = 0; i < text.size(); i++) {
        if (const size_t n = std::max(terminator_len(text, i), separator_len(text, i))) {
            if (!word.empty()) words.push_back(std::move(word));
            word.clear();
            i += n - 1;
        } else {
            lower_append(word, text, i);
        }
    }
    if (!word.empty()) words.push_back(std::move(word));
    return sentence_key(words);
}

std::set<std::string> sentence_keys(std::string_view text) {
    std::set<std::string> keys;
    std::vector<std::string> words;
    std::string word;
    const auto end_word = [&] {
        if (!word.empty()) words.push_back(std::move(word));
        word.clear();
    };
    const auto end_sentence = [&] {
        end_word();
        if (!words.empty()) keys.insert(sentence_key(words));
        words.clear();
    };
    for (size_t i = 0; i < text.size(); i++) {
        if (const size_t t = terminator_len(text, i)) {
            end_sentence();
            i += t - 1;
        } else if (const size_t s = separator_len(text, i)) {
            end_word();
            i += s - 1;
        } else {
            lower_append(word, text, i);
        }
    }
    end_sentence();
    return keys;
}

// The extractor writes the section tag in front of a sentence it took from the user's words ("[S17] Decision: ..."):
// the tag is not part of what was said, so the same sentence with and without it is one
std::string_view without_section_tag(std::string_view text) {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) text.remove_prefix(1);
    if (text.empty() || text.front() != '[') return text;
    const size_t close = text.find(']');
    if (close == std::string_view::npos || text.substr(0, close).find_first_of(" \n") != std::string_view::npos)
        return text;
    return text.substr(close + 1);
}

// The distinct words of a whole text, hashed (FNV-1a), sorted
std::vector<uint64_t> word_hashes(std::string_view text) {
    std::vector<uint64_t> out;
    std::string word;
    const auto flush = [&] {
        if (!word.empty()) {
            uint64_t x = 1469598103934665603ULL;
            for (const char c : word) x = (x ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
            out.push_back(x);
            word.clear();
        }
    };
    for (size_t i = 0; i < text.size(); i++) {
        if (const size_t n = std::max(terminator_len(text, i), separator_len(text, i))) {
            flush();
            i += n - 1;
        } else {
            lower_append(word, text, i);
        }
    }
    flush();
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

}  // namespace

const std::vector<uint64_t>& words_of(std::string_view text, WordSet& cache) {
    const size_t h = std::hash<std::string_view>{}(text);
    if (cache.text_hash != h || cache.words.empty())
        cache.words = word_hashes(without_section_tag(text)), cache.text_hash = h;
    return cache.words;
}

bool words_nested(const std::vector<uint64_t>& first, const std::vector<uint64_t>& second) {
    return std::includes(second.begin(), second.end(), first.begin(), first.end()) ||
           std::includes(first.begin(), first.end(), second.begin(), second.end());
}

TextOverlap text_overlap(std::string_view first, std::string_view second) {
    first = without_section_tag(first);
    second = without_section_tag(second);
    if (const std::string flat = flat_key(first); !flat.empty() && flat == flat_key(second)) return TextOverlap::Same;
    const std::set<std::string> a = sentence_keys(first);
    const std::set<std::string> b = sentence_keys(second);
    if (a.empty() || b.empty()) return TextOverlap::None;
    const bool a_in_b = std::includes(b.begin(), b.end(), a.begin(), a.end());
    const bool b_in_a = std::includes(a.begin(), a.end(), b.begin(), b.end());
    if (a_in_b && b_in_a) return TextOverlap::Same;
    if (b_in_a) return TextOverlap::FirstCoversSecond;
    return a_in_b ? TextOverlap::SecondCoversFirst : TextOverlap::None;
}

}  // namespace tona::context
