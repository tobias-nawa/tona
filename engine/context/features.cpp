// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/features.h"

#include <algorithm>
#include <deque>
#include <initializer_list>

namespace tona::context {

namespace {

bool contains_any(std::string_view low, std::initializer_list<const char*> keys) {
    return std::any_of(keys.begin(), keys.end(), [&](const char* k) { return low.contains(k); });
}

bool edit_tool(std::string_view name) {
    const std::string t = to_lower(name);
    return contains_any(t, {"edit", "write", "patch", "replace", "create", "apply"});
}

bool refetchable_call(const ToolCall& c) {
    const std::string t = to_lower(c.name);
    if (contains_any(t, {"read", "grep", "glob", "search", "list", "find"})) return true;
    if (!c.args.is_object() || !c.args.contains("command") || !c.args["command"].is_string()) return false;
    const std::string cmd = to_lower(c.args["command"].get<std::string>());
    for (const char* k : {"ls", "cat ", "grep", "find ", "head", "tail", "git status", "git diff", "git log", "du "}) {
        if (cmd.starts_with(k)) return true;
    }
    return false;
}

void scan_message(const Message& m, std::deque<const ToolCall*>& pending, double& refetchable, double& total,
                  bool& error, bool& passes) {
    total += static_cast<double>(m.content.size());
    if (m.role == "tool") {
        const ToolCall* call = pending.empty() ? nullptr : pending.front();
        if (!pending.empty()) pending.pop_front();
        if (call && refetchable_call(*call)) refetchable += static_cast<double>(m.content.size());
        const std::string t = to_lower(m.content);
        error = error || contains_any(t, {"error:", "failed", "traceback", "panic"});
        passes = passes || (t.contains("passed") && !t.contains("failed"));
    }
    for (const auto& c : m.calls) pending.push_back(&c);
}

void scan_text(const Message& m, bool& instruction, bool& decision, bool& done_seen) {
    const std::string t = to_lower(m.content);
    if (m.role == "user") {
        instruction =
            instruction || contains_any(t, {"never ", "always ", "must ", "do not", "don't", "make sure", "remember"});
    }
    if (m.role == "assistant") {
        decision = decision || contains_any(t, {"decision", "decided", "instead of", "chose", "will use", "reversal"});
        done_seen = done_seen || contains_any(t, {"done", "fixed", "resolved", "closed"});
    }
}

void collect_reversal_anchors(const Message& m, std::unordered_set<std::string>& out) {
    const std::string low = to_lower(m.content);
    if (!contains_any(low, {"reversal", "instead of", "not from", "no longer", "replaced", "change of plan"})) return;
    for (auto& a : anchors(m.content, 24)) out.insert(std::move(a));
}

}  // namespace

void HistoryIndex::scan_section(const std::vector<Message>& msgs, const Section& sec, SectionScan& p) {
    std::deque<const ToolCall*> pending;
    std::string combined;
    bool done_seen = false;
    for (size_t i = sec.first; i < sec.last && i < msgs.size(); i++) {
        const Message& m = msgs[i];
        scan_message(m, pending, p.refetchable, p.total, p.error, p.passes);
        scan_text(m, p.instruction, p.decision, done_seen);
        collect_reversal_anchors(m, p.reversal_anchors);
        if (done_seen) {
            for (auto& a : anchors(m.content, 20)) p.done_anchors.insert(std::move(a));
        }
        for (const auto& c : m.calls) {
            const bool ed = edit_tool(c.name);
            p.edit = p.edit || ed;
            for (auto& path : call_paths(c)) (ed ? p.edited_paths : p.read_paths).push_back(std::move(path));
        }
        combined += m.content + "\n";
    }
    p.fixed = p.error && p.passes;
    p.all_anchors = anchors(combined, 200);
}

std::shared_ptr<const SectionScan> ScanCache::get(uint64_t key) const {
    const std::lock_guard lk(mu_);
    const auto it = map_.find(key);
    return it == map_.end() ? nullptr : it->second;
}

void ScanCache::put(uint64_t key, std::shared_ptr<const SectionScan> scan) {
    const std::lock_guard lk(mu_);
    map_[key] = std::move(scan);
}

void ScanCache::keep_only(const std::unordered_set<uint64_t>& keys) {
    const std::lock_guard lk(mu_);
    std::erase_if(map_, [&](const auto& kv) { return !keys.contains(kv.first); });
}

HistoryIndex::HistoryIndex(const std::vector<Message>& msgs, const std::vector<Section>& sections,
                           const std::unordered_set<int>& superseded_sections, ScanCache* cache)
    : per_(sections.size()), superseded_sections_(superseded_sections) {
    std::unordered_set<uint64_t> keys;
    for (size_t s = 0; s < sections.size(); s++) {
        keys.insert(sections[s].key);
        per_[s] = cache ? cache->get(sections[s].key) : nullptr;
        if (!per_[s]) {
            auto scan = std::make_shared<SectionScan>();
            scan_section(msgs, sections[s], *scan);
            per_[s] = scan;
            if (cache) cache->put(sections[s].key, std::move(scan));
        }
        for (const auto& path : per_[s]->edited_paths) last_edit_[path] = s;
        for (const auto& a : per_[s]->reversal_anchors) last_reversal_[a] = s;
        if (per_[s]->passes) last_pass_ = s, any_pass_ = true;
    }
    if (cache) cache->keep_only(keys);
}

double HistoryIndex::stale_of(size_t s) const {
    if (superseded_sections_.contains(static_cast<int>(s) + 1)) return 1.0;
    const SectionScan& p = *per_[s];
    for (const auto& a : p.all_anchors) {
        const auto it = last_reversal_.find(a);
        if (it != last_reversal_.end() && it->second > s) return 1.0;
    }
    double num = 0.0;
    double den = 0.0;
    for (const auto& path : p.read_paths) {
        den += 1.0;
        const auto it = last_edit_.find(path);
        if (it != last_edit_.end() && it->second > s) num += 1.0;
    }
    for (const auto& path : p.edited_paths) {
        den += 1.0;
        const auto it = last_edit_.find(path);
        if (it != last_edit_.end() && it->second > s) num += 0.5;
    }
    return den > 0.0 ? std::min(1.0, num / den) : 0.0;
}

bool HistoryIndex::open_of(size_t s) const {
    const SectionScan& p = *per_[s];
    if (!p.error || p.passes) return false;
    return !(any_pass_ && last_pass_ > s);
}

SectionFeatures HistoryIndex::features(size_t s) const {
    const SectionScan& p = *per_[s];
    SectionFeatures f;
    double kind_score = 0.2;
    if (p.instruction)
        kind_score = 1.0;
    else if (p.decision)
        kind_score = 0.85;
    else if (p.edit)
        kind_score = 0.7;
    else if (p.fixed)
        kind_score = 0.6;
    const double source_score = p.instruction ? 1.0 : (p.decision ? 0.7 : 0.5);
    f.importance = 0.7 * kind_score + 0.3 * source_score;
    f.stale = stale_of(s);
    f.refetch = p.total > 0.0 ? std::min(1.0, p.refetchable / p.total) : 0.0;
    f.open = open_of(s) ? 1.0 : 0.0;
    return f;
}

}  // namespace tona::context
