// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_overlap.h"

#include <algorithm>
#include <functional>

#include "context/text.h"

namespace tona::context {

namespace {

constexpr size_t kMinWordsToCompare = 3;
// Words of any script, no identifier parts: two statements that share most of them say the same
constexpr TermOptions kOverlapTerms{false, false, true};

}  // namespace

// FNV-1a over each word
std::vector<uint64_t> word_bag(const std::string& text) {
    std::vector<uint64_t> out;
    for (const auto& w : terms(text, kOverlapTerms)) {
        uint64_t h = 1469598103934665603ULL;
        for (const char c : w) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ULL;
        out.push_back(h);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

double bag_overlap(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    if (a.empty() || b.empty() || (a.size() < kMinWordsToCompare && b.size() < kMinWordsToCompare)) return 0.0;
    size_t common = 0;
    for (size_t i = 0, j = 0; i < a.size() && j < b.size();) {
        if (a[i] == b[j]) {
            common++, i++, j++;
        } else if (a[i] < b[j]) {
            i++;
        } else {
            j++;
        }
    }
    return static_cast<double>(common) / static_cast<double>(a.size() + b.size() - common);
}

double word_overlap(const std::string& a, const std::string& b) { return bag_overlap(word_bag(a), word_bag(b)); }

const std::vector<uint64_t>& words_of(const MemoryEntry& e) {
    const size_t h = std::hash<std::string>{}(e.text);
    if (e.words_of_text != h || e.words.empty()) e.words = word_bag(e.text), e.words_of_text = h;
    return e.words;
}

}  // namespace tona::context
