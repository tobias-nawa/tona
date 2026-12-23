// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/ledger.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <set>

namespace tona::context {

namespace {

constexpr size_t kMaxItemText = 280;

std::string normalize_key(std::string_view s) {
    std::string out;
    bool prev_sep = true;
    for (const unsigned char c : s) {
        if (std::isalnum(c) != 0) {
            out.push_back(static_cast<char>(std::tolower(c)));
            prev_sep = false;
        } else if (!prev_sep) {
            out.push_back('_');
            prev_sep = true;
        }
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out;
}

double trigram_sim(std::string_view a, std::string_view b) {
    const auto grams = [](std::string_view t) {
        std::set<std::string> g;
        std::string low;
        for (const unsigned char c : t) low += std::isalnum(c) != 0 ? static_cast<char>(std::tolower(c)) : ' ';
        for (size_t i = 0; i + 3 <= low.size(); i++) g.insert(low.substr(i, 3));
        return g;
    };
    const auto x = grams(a);
    const auto y = grams(b);
    if (x.empty() || y.empty()) return 0.0;
    size_t common = 0;
    for (const auto& t : x) common += y.count(t);
    return static_cast<double>(common) / static_cast<double>(x.size() + y.size() - common);
}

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

bool item_has_anchor(const LedgerItem& item, std::string_view needle) {
    if (needle.empty()) return false;
    if (item.text.contains(needle)) return true;
    for (const auto& a : item.anchors) {
        if (a == needle || a.contains(needle)) return true;
    }
    return false;
}

std::vector<std::string> merge_anchors(std::vector<std::string> explicit_anchors, std::string_view text) {
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    const auto push = [&](std::string a) {
        a = trim(a);
        if (!a.empty() && out.size() < 12 && seen.insert(a).second) out.push_back(std::move(a));
    };
    for (auto& a : explicit_anchors) push(std::move(a));
    for (auto& a : anchors(text, 12)) push(std::move(a));
    return out;
}

bool same_scope(const std::string& a, const std::string& b) {
    return a.empty() || b.empty() || to_lower(a) == to_lower(b);
}

bool subjects_conflict(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty()) return false;
    const std::string na = normalize_key(a);
    const std::string nb = normalize_key(b);
    if (na.empty() || nb.empty()) return false;
    return na == nb;
}

bool is_work_log_noise(LedgerKind kind, std::string_view text) {
    if (kind != LedgerKind::Decision) return false;
    const std::string low = to_lower(text);
    for (const char* prefix : {"ran pytest", "ran tests", "tests failed", "tests passed", "read file", "reading ",
                               "checked ", "searching for", "looking for"}) {
        if (low.starts_with(prefix)) return true;
    }
    return false;
}

}  // namespace

const char* ledger_kind_name(LedgerKind k) {
    switch (k) {
        case LedgerKind::Goal:
            return "goal";
        case LedgerKind::Rule:
            return "rule";
        case LedgerKind::Decision:
            return "decision";
        case LedgerKind::Fact:
            return "fact";
        case LedgerKind::OpenTask:
            return "open_task";
        case LedgerKind::FileState:
            return "file_state";
    }
    return "fact";
}

const char* ledger_kind_prefix(LedgerKind k) {
    switch (k) {
        case LedgerKind::Goal:
            return "G";
        case LedgerKind::Rule:
            return "R";
        case LedgerKind::Decision:
            return "D";
        case LedgerKind::Fact:
            return "F";
        case LedgerKind::OpenTask:
            return "T";
        case LedgerKind::FileState:
            return "S";
    }
    return "F";
}

bool parse_ledger_kind(std::string_view name, LedgerKind& out) {
    const std::string k = to_lower(trim(name));
    if (k == "goal") return out = LedgerKind::Goal, true;
    if (k == "rule") return out = LedgerKind::Rule, true;
    if (k == "decision") return out = LedgerKind::Decision, true;
    if (k == "fact") return out = LedgerKind::Fact, true;
    if (k == "open_task" || k == "open" || k == "task") return out = LedgerKind::OpenTask, true;
    if (k == "file_state" || k == "file") return out = LedgerKind::FileState, true;
    return false;
}

const char* ledger_status_name(LedgerStatus s) {
    switch (s) {
        case LedgerStatus::Active:
            return "active";
        case LedgerStatus::Superseded:
            return "superseded";
        case LedgerStatus::Resolved:
            return "resolved";
    }
    return "active";
}

std::string Ledger::next_id(LedgerKind k) {
    int& n = counters_[static_cast<int>(k)];
    return std::string(ledger_kind_prefix(k)) + std::to_string(++n);
}

const LedgerItem* Ledger::find(const std::string& id) const {
    const auto it = std::find_if(items_.begin(), items_.end(), [&](const LedgerItem& e) { return e.id == id; });
    return it == items_.end() ? nullptr : &*it;
}

LedgerItem* Ledger::find_mut(const std::string& id) {
    const auto it = std::find_if(items_.begin(), items_.end(), [&](const LedgerItem& e) { return e.id == id; });
    return it == items_.end() ? nullptr : &*it;
}

void append_unique_anchors(std::vector<std::string>& dst, const std::vector<std::string>& src) {
    for (const auto& a : src) {
        if (std::find(dst.begin(), dst.end(), a) == dst.end()) dst.push_back(a);
    }
}

LedgerItem* find_duplicate_item(std::vector<LedgerItem>& items, LedgerKind kind, const std::string& scope,
                                const std::string& text) {
    for (auto& existing : items) {
        if (existing.status != LedgerStatus::Active || existing.kind != kind) continue;
        if (!same_scope(existing.scope, scope)) continue;
        if (trigram_sim(existing.text, text) >= 0.85) return &existing;
    }
    return nullptr;
}

bool has_any_anchor(const std::string& text, const std::vector<std::string>& item_anchors, const std::string& needle) {
    return text.contains(needle) || std::find(item_anchors.begin(), item_anchors.end(), needle) != item_anchors.end();
}

// Rejects late-arriving adds from an earlier section_id whose distinctive anchor was already superseded at
// t_invalid >= section_id (or unconditionally at t_invalid == 0), preventing out-of-order idle summaries from
// resurrecting invalidated values.
bool is_stale_resurrection(const std::vector<LedgerItem>& items, const std::string& text,
                           const std::vector<std::string>& item_anchors, int section_id) {
    if (section_id <= 0) return false;
    std::unordered_set<std::string> active_anchors;
    for (const auto& e : items) {
        if (e.status == LedgerStatus::Active) active_anchors.insert(e.anchors.begin(), e.anchors.end());
    }
    for (const auto& old : items) {
        if (old.status != LedgerStatus::Superseded) continue;
        if (old.t_invalid > 0 && old.t_invalid < section_id) continue;
        for (const auto& a : old.anchors) {
            if (a.size() >= 4 && !active_anchors.contains(a) && has_any_anchor(text, item_anchors, a)) return true;
        }
    }
    return false;
}

std::string Ledger::add_or_update(const AddSpec& spec) {
    const std::string text = clip(trim(spec.text), kMaxItemText);
    if (text.empty() || is_work_log_noise(spec.kind, text) || refuses(text)) return "";
    const std::string norm_subj = normalize_key(spec.subject);
    const std::string scope = trim(spec.scope);
    std::vector<std::string> item_anchors = merge_anchors(spec.anchors, text);

    if (is_stale_resurrection(items_, text, item_anchors, spec.section_id)) return "";

    if (LedgerItem* dup = find_duplicate_item(items_, spec.kind, scope, text)) {
        if (spec.pinned) dup->pinned = true;
        if (!spec.model_added) dup->model_added = false;
        append_unique_anchors(dup->anchors, item_anchors);
        return dup->id;
    }

    const std::string id = next_id(spec.kind);
    if (!norm_subj.empty()) {
        supersede_by_subject(spec.kind, scope, norm_subj, id, "updated subject " + norm_subj, spec.section_id);
    }

    LedgerItem item;
    item.id = id;
    item.kind = spec.kind;
    item.subject = norm_subj;
    item.text = text;
    item.anchors = std::move(item_anchors);
    item.scope = scope;
    item.status = LedgerStatus::Active;
    item.section_id = spec.section_id;
    item.pinned = spec.pinned;
    item.model_added = spec.model_added;
    items_.push_back(std::move(item));
    return id;
}

bool Ledger::supersede_by_id(const std::string& old_id, const std::string& by_id, const std::string& reason,
                             int section_id) {
    LedgerItem* old = find_mut(old_id);
    if (!old || old->status != LedgerStatus::Active || old_id == by_id) return false;
    old->status = LedgerStatus::Superseded;
    old->t_invalid = section_id;
    old->superseded_by = by_id;
    old->reason = clip(trim(reason), 120);
    return true;
}

std::string Ledger::supersede_with_new(const std::string& old_id, const AddSpec& replacement,
                                       const std::string& reason) {
    const LedgerItem* old = find(old_id);
    if (!old || old->status != LedgerStatus::Active) return "";
    AddSpec spec = replacement;
    if (spec.subject.empty()) spec.subject = old->subject;
    if (spec.scope.empty()) spec.scope = old->scope;
    std::string new_id = add_or_update(spec);
    if (new_id.empty()) return "";
    supersede_by_id(old_id, new_id, reason, spec.section_id);
    return new_id;
}

int Ledger::supersede_by_anchor(const std::string& old_anchor, const std::string& by_id, const std::string& reason,
                                int section_id) {
    int count = 0;
    for (auto& item : items_) {
        if (item.status != LedgerStatus::Active || item.id == by_id) continue;
        if (!item_has_anchor(item, old_anchor)) continue;
        item.status = LedgerStatus::Superseded;
        item.t_invalid = section_id;
        item.superseded_by = by_id;
        item.reason = clip(trim(reason), 120);
        count++;
    }
    return count;
}

int Ledger::supersede_by_subject(LedgerKind kind, const std::string& scope, const std::string& subject,
                                 const std::string& by_id, const std::string& reason, int section_id) {
    const std::string norm = normalize_key(subject);
    if (norm.empty()) return 0;
    int count = 0;
    for (auto& item : items_) {
        if (item.status != LedgerStatus::Active || item.id == by_id || item.kind != kind) continue;
        if (!same_scope(item.scope, scope)) continue;
        if (!subjects_conflict(item.subject, norm)) continue;
        item.status = LedgerStatus::Superseded;
        item.t_invalid = section_id;
        item.superseded_by = by_id;
        item.reason = clip(trim(reason), 120);
        count++;
    }
    return count;
}

bool Ledger::resolve_by_id(const std::string& id, const std::string& note, int section_id) {
    LedgerItem* item = find_mut(id);
    if (!item || item->status != LedgerStatus::Active) return false;
    item->status = LedgerStatus::Resolved;
    item->t_invalid = section_id;
    item->reason = clip(trim(note), 120);
    return true;
}

int Ledger::resolve_by_anchor(const std::string& anchor, const std::string& note, int section_id) {
    int count = 0;
    for (auto& item : items_) {
        if (item.status != LedgerStatus::Active || !item_has_anchor(item, anchor)) continue;
        item.status = LedgerStatus::Resolved;
        item.t_invalid = section_id;
        item.reason = clip(trim(note), 120);
        count++;
    }
    return count;
}

bool Ledger::reparent_by_anchor(const std::string& anchor, const std::string& new_scope,
                                const std::string& extra_anchor, int section_id) {
    bool moved = false;
    for (auto& item : items_) {
        if (item.status != LedgerStatus::Active || !item_has_anchor(item, anchor)) continue;
        item.scope = trim(new_scope);
        item.section_id = section_id;
        if (!extra_anchor.empty() && !item.text.contains(extra_anchor)) {
            item.text = clip(item.text + " [" + extra_anchor + "]", kMaxItemText);
            if (std::find(item.anchors.begin(), item.anchors.end(), extra_anchor) == item.anchors.end())
                item.anchors.push_back(extra_anchor);
        }
        moved = true;
    }
    return moved;
}

std::string Ledger::listing() const {
    std::string out;
    for (const auto& item : items_) {
        if (item.status != LedgerStatus::Active) continue;
        out += item.id + " [" + ledger_kind_name(item.kind) + "]";
        if (!item.scope.empty()) out += " (" + item.scope + ")";
        if (!item.subject.empty()) out += " <" + item.subject + ">";
        out += " " + item.text + "\n";
    }
    return out;
}

std::string Ledger::render(size_t max_chars) const {
    static constexpr std::array<std::pair<LedgerKind, const char*>, 6> kGroups = {{
        {LedgerKind::Goal, "Goal"},
        {LedgerKind::Rule, "Rules"},
        {LedgerKind::OpenTask, "Open tasks"},
        {LedgerKind::Fact, "Key facts"},
        {LedgerKind::FileState, "File state"},
        {LedgerKind::Decision, "Decisions"},
    }};
    std::string out;
    for (const auto& [kind, title] : kGroups) {
        std::string block;
        for (const auto& item : items_) {
            if (item.status != LedgerStatus::Active || item.kind != kind) continue;
            std::string line = "- [" + item.id + "]";
            if (!item.scope.empty()) line += " (" + item.scope + ")";
            line += " " + item.text + "\n";
            if (max_chars > 0 && !item.pinned && out.size() + block.size() + line.size() + 24 > max_chars) continue;
            block += line;
        }
        if (!block.empty()) out += "### " + std::string(title) + "\n" + block;
    }
    return out;
}

void Ledger::enforce_budget(size_t max_chars) {
    if (max_chars == 0) return;
    while (render().size() > max_chars) {
        size_t victim = items_.size();
        for (size_t i = 0; i < items_.size(); i++) {
            if (items_[i].status != LedgerStatus::Active || items_[i].pinned) continue;
            if (victim == items_.size() || eviction_rank(items_[i]) < eviction_rank(items_[victim])) victim = i;
        }
        if (victim == items_.size()) break;
        items_[victim].status = LedgerStatus::Resolved;
        items_[victim].reason = "evicted for ledger budget";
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

bool Ledger::set_pinned(const std::string& id, bool pinned) {
    LedgerItem* item = find_mut(id);
    if (!item) return false;
    if (pinned && item->status != LedgerStatus::Active) return false;
    item->pinned = pinned;
    return true;
}

std::unordered_map<std::string, std::string> Ledger::superseded_anchors() const {
    std::unordered_set<std::string> active_anchors;
    for (const auto& item : items_) {
        if (item.status != LedgerStatus::Active) continue;
        for (const auto& a : item.anchors) active_anchors.insert(a);
    }
    std::unordered_map<std::string, std::string> out;
    for (const auto& item : items_) {
        if (item.status != LedgerStatus::Superseded) continue;
        const std::string tag = item.superseded_by.empty() ? item.id : item.superseded_by;
        for (const auto& a : item.anchors) {
            // Only flag anchors that are NOT still used by an active item (e.g. a shared file path stays active,
            // while an old value/file like rates_old.csv or sky_old or LIMIT_x=100 is strictly superseded).
            if (a.size() >= 4 && !active_anchors.contains(a)) out[a] = tag;
        }
    }
    return out;
}

std::unordered_set<int> Ledger::superseded_sections() const {
    std::unordered_set<int> out;
    for (const auto& item : items_) {
        if (item.status == LedgerStatus::Superseded && item.section_id > 0) out.insert(item.section_id);
    }
    return out;
}

size_t Ledger::active_count() const {
    return static_cast<size_t>(std::count_if(items_.begin(), items_.end(),
                                             [](const LedgerItem& e) { return e.status == LedgerStatus::Active; }));
}

}  // namespace tona::context
