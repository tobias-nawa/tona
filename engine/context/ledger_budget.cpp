// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What of the active ledger fits a budget: the rendering for the prompt, the eviction order, the byte cap of a token
// budget.
#include <algorithm>
#include <array>

#include "context/ledger.h"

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

std::string Ledger::render(size_t max_chars) const {
    std::string out;
    for (const auto& [kind, title] : kRenderGroups) {
        std::string block;
        for (const auto& item : items_) {
            if (item.status != LedgerStatus::Active || item.kind != kind) continue;
            std::string line = render_item(item);
            if (max_chars > 0 && !item.pinned && out.size() + block.size() + line.size() + 24 > max_chars) continue;
            block += line;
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
