// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What of the active ledger fits a budget: the rendering for the prompt, the eviction order, the byte cap of a token
// budget.
#include <algorithm>
#include <array>
#include <string>
#include <unordered_map>
#include <vector>

#include "context/ledger/ledger.h"

namespace tona::context {

namespace {

int verbatim_eviction_rank(LedgerKind kind) {
    switch (kind) {
        case LedgerKind::OpenTask:
        case LedgerKind::Fact:
        case LedgerKind::FileState:
            return 12;
        case LedgerKind::Decision:
            return 13;
        case LedgerKind::Rule:
            return 14;
        case LedgerKind::Goal:
            return 15;
    }
    return 12;
}

int model_eviction_rank(LedgerKind kind) {
    switch (kind) {
        case LedgerKind::OpenTask:
            return 0;
        case LedgerKind::Fact:
            return 1;
        case LedgerKind::FileState:
            return 2;
        case LedgerKind::Decision:
            return 3;
        case LedgerKind::Rule:
            return 4;
        case LedgerKind::Goal:
            return 5;
    }
    return 0;
}

int eviction_rank(const LedgerItem& item) {
    if (item.pinned) return 100;
    return item.model_added ? model_eviction_rank(item.kind) : verbatim_eviction_rank(item.kind);
}

}  // namespace

namespace {

constexpr std::array<std::pair<LedgerKind, const char*>, 6> kRenderGroups = {{
    {LedgerKind::Goal, "Goal"},
    {LedgerKind::Rule, "Rules"},
    {LedgerKind::OpenTask, "Open tasks"},
    {LedgerKind::Fact, "Key facts"},
    {LedgerKind::FileState, "File state"},
    {LedgerKind::Decision, "Decisions"},
}};

std::string render_title(const char* title) { return "### " + std::string(title) + "\n"; }

std::string render_item(const LedgerItem& item) {
    std::string line = "- [" + item.id + "]";
    if (!item.scope.empty()) line += " (" + item.scope + ")";
    return line + " " + item.text + "\n";
}

}  // namespace

namespace {

// Length of the decimal digit at `at` (ASCII, Arabic-Indic U+0660 to U+0669, fullwidth U+FF10 to U+FF19), 0 if none
size_t digit_len(const std::string& s, size_t at) {
    const auto c = static_cast<unsigned char>(s[at]);
    if (c >= '0' && c <= '9') return 1;
    if (at + 1 < s.size() && c == 0xD9 && static_cast<unsigned char>(s[at + 1]) >= 0xA0 &&
        static_cast<unsigned char>(s[at + 1]) <= 0xA9)
        return 2;
    if (at + 2 < s.size() && c == 0xEF && static_cast<unsigned char>(s[at + 1]) == 0xBC &&
        static_cast<unsigned char>(s[at + 2]) >= 0x90 && static_cast<unsigned char>(s[at + 2]) <= 0x99)
        return 3;
    return 0;
}

// The text with every run of digits replaced by one '#': "tests 41 of 90" and "tests 42 of 90" are one family
std::string family_of(const LedgerItem& item) {
    std::string key(1, static_cast<char>('0' + static_cast<int>(item.kind)));
    for (size_t i = 0; i < item.text.size();) {
        if (const size_t n = digit_len(item.text, i)) {
            if (key.back() != '#') key += '#';
            i += n;
        } else {
            key += item.text[i++];
        }
    }
    return key;
}

}  // namespace

// What fits `max_chars`: pinned items first, then the families in the order of the groups and of their first item, one
// item of each per round, the newest of a family first, until a round adds nothing. A family that repeats (a counter)
// so cannot push out a single decision; what is left out stays in the ledger.
std::vector<bool> Ledger::fitting(size_t max_chars) const {
    std::vector<bool> chosen(items_.size(), false);
    std::array<bool, kRenderGroups.size()> titled{};
    size_t used = 0;
    const auto group_of = [](LedgerKind k) {
        return static_cast<size_t>(
            std::find_if(kRenderGroups.begin(), kRenderGroups.end(), [k](const auto& g) { return g.first == k; }) -
            kRenderGroups.begin());
    };
    const auto take = [&](size_t i, bool force) {
        const size_t g = group_of(items_[i].kind);
        const size_t cost =
            render_item(items_[i]).size() + (titled[g] ? 0 : render_title(kRenderGroups[g].second).size());
        if (!force && used + cost > max_chars) return false;
        used += cost, titled[g] = true, chosen[i] = true;
        return true;
    };
    std::vector<std::vector<size_t>> families;  // each newest first
    std::unordered_map<std::string, size_t> index;
    std::vector<size_t> order;  // the first item of each family in group order
    for (size_t g = 0; g < kRenderGroups.size(); g++) {
        for (size_t i = 0; i < items_.size(); i++) {
            const LedgerItem& it = items_[i];
            if (it.status != LedgerStatus::Active || it.kind != kRenderGroups[g].first) continue;
            if (it.pinned) {
                take(i, true);
                continue;
            }
            const auto [pos, fresh] = index.try_emplace(family_of(it), families.size());
            if (fresh) families.emplace_back();
            families[pos->second].insert(families[pos->second].begin(), i);
        }
    }
    for (size_t round = 0, added = 1; added > 0; round++) {
        added = 0;
        for (const auto& fam : families) {
            if (round < fam.size() && take(fam[round], false)) added++;
        }
    }
    return chosen;
}

std::string Ledger::render(size_t max_chars) const {
    const std::vector<bool> chosen = max_chars > 0 ? fitting(max_chars) : std::vector<bool>();
    std::string out;
    for (const auto& [kind, title] : kRenderGroups) {
        std::string block;
        for (size_t i = 0; i < items_.size(); i++) {
            const LedgerItem& item = items_[i];
            if (item.status != LedgerStatus::Active || item.kind != kind) continue;
            if (max_chars > 0 && !chosen[i]) continue;
            block += render_item(item);
        }
        if (!block.empty()) out += render_title(title) + block;
    }
    return out;
}

// One pass: the size of the whole rendering is counted once, then the cheapest items go (in eviction order, the
// earlier item first on a tie) while their lines and, with the last of a group, its title are taken off the size.
void Ledger::enforce_budget(size_t max_chars) {
    if (max_chars == 0) return;
    size_t total = render().size();
    if (total <= max_chars) return;
    std::array<size_t, kRenderGroups.size()> left{};
    const auto group_of = [](LedgerKind k) {
        return static_cast<size_t>(
            std::find_if(kRenderGroups.begin(), kRenderGroups.end(), [k](const auto& g) { return g.first == k; }) -
            kRenderGroups.begin());
    };
    std::vector<size_t> victims;
    for (size_t i = 0; i < items_.size(); i++) {
        if (items_[i].status != LedgerStatus::Active) continue;
        left[group_of(items_[i].kind)]++;
        if (!items_[i].pinned) victims.push_back(i);
    }
    std::stable_sort(victims.begin(), victims.end(),
                     [&](size_t a, size_t b) { return eviction_rank(items_[a]) < eviction_rank(items_[b]); });
    for (const size_t v : victims) {
        if (total <= max_chars) break;
        const size_t g = group_of(items_[v].kind);
        total -= render_item(items_[v]).size();
        if (--left[g] == 0) total -= render_title(kRenderGroups[g].second).size();
        items_[v].status = LedgerStatus::Resolved;
        items_[v].reason = "evicted for ledger budget";
        ++mutations_;
    }
}

size_t Ledger::byte_cap_for(size_t max_tokens, const TokenCounter& count) const {
    const std::string whole = render();
    size_t tokens = count(whole);
    if (tokens <= max_tokens || whole.empty()) return 0;
    size_t cap = std::max<size_t>(whole.size() * max_tokens / tokens, 1);
    while (cap > 1) {
        tokens = count(render(cap));
        if (tokens <= max_tokens) break;
        const size_t next = cap * max_tokens / tokens;  // below cap, as tokens > max_tokens
        cap = next > 1 ? next - 1 : 1;
    }
    return cap;
}

}  // namespace tona::context
