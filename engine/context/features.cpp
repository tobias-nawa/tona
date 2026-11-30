#include "context/features.h"

#include <algorithm>
#include <cctype>
#include <deque>

namespace tona::context {

namespace {

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}

bool contains_any(const std::string& text, std::initializer_list<const char*> keys) {
    return std::any_of(keys.begin(), keys.end(), [&](const char* k) { return text.contains(k); });
}

bool edit_tool(const std::string& name) {
    const std::string t = lower(name);
    return contains_any(t, {"edit", "write", "patch", "replace", "create", "apply"});
}

// Calls whose result the agent can get again: reading, searching and listing
bool refetchable_call(const ToolCall& c) {
    const std::string t = lower(c.name);
    if (contains_any(t, {"read", "grep", "glob", "search", "list", "find"})) return true;
    if (!c.args.is_object() || !c.args.contains("command") || !c.args["command"].is_string()) return false;
    const std::string cmd = lower(c.args["command"].get<std::string>());
    for (const char* k : {"ls", "cat ", "grep", "find ", "head", "tail", "git status", "git diff", "git log", "du "})
        if (cmd.starts_with(k)) return true;
    return false;
}

void scan_message(const Message& m, std::deque<const ToolCall*>& pending, double& refetchable, double& total,
                  bool& error, bool& passes) {
    total += (double)m.content.size();
    if (m.role == "tool") {
        const ToolCall* call = pending.empty() ? nullptr : pending.front();
        if (!pending.empty()) pending.pop_front();
        if (call && refetchable_call(*call)) refetchable += (double)m.content.size();
        const std::string t = lower(m.content);
        error = error || contains_any(t, {"error:", "failed", "traceback", "panic"});
        passes = passes || (contains_any(t, {"passed"}) && !t.contains("failed"));
    }
    for (const auto& c : m.calls) pending.push_back(&c);
}

void scan_text(const Message& m, bool& instruction, bool& decision, bool& done_seen) {
    const std::string t = lower(m.content);
    if (m.role == "user")
        instruction = instruction || contains_any(t, {"never ", "always ", "must ", "do not", "don't", "make sure",
                                                      "remember", "keep every"});
    if (m.role == "assistant") {
        decision = decision || contains_any(t, {"decision", "decided", "instead of", "chose", "will use", "reversal"});
        done_seen = done_seen || contains_any(t, {"done", "fixed", "resolved", "completed"});
    }
}

// A statement that replaces an earlier value: only the anchors it names count (the rest of its section is not stale)
bool reversal_statement(const Message& m) {
    return m.role == "assistant" &&
           contains_any(lower(m.content), {"reversal", "not from", "any more", "instead of", "corrected"});
}

}  // namespace

void HistoryIndex::scan_section(const std::vector<Message>& msgs, const Section& sec, PerSection& p) {
    std::deque<const ToolCall*> pending;
    bool done = false, open_phrase = false;
    std::string text;
    for (size_t i = sec.first; i < sec.last && i < msgs.size(); i++) {
        const Message& m = msgs[i];
        scan_message(m, pending, p.refetchable, p.total, p.error, p.passes);
        scan_text(m, p.instruction, p.decision, done);
        if (reversal_statement(m))
            for (auto& a : anchors(m.content, 40)) p.reversal_anchors.insert(std::move(a));
        open_phrase = open_phrase || (m.role == "assistant" &&
                                      contains_any(lower(m.content), {"open item", "todo", "come back", "still need"}));
        text += m.content + "\n";
        for (const auto& c : m.calls) {
            text += c.args.dump() + "\n";
            for (auto& path : call_paths(c)) (edit_tool(c.name) ? p.edited_paths : p.read_paths).push_back(path);
            p.edit = p.edit || edit_tool(c.name);
        }
    }
    p.anchors = anchors(clip_middle(text, 30000, 10000), 40);
    p.all_anchors = anchors(clip_middle(text, 60000, 20000), 400);
    if (done) p.done_anchors.insert(p.anchors.begin(), p.anchors.end());
    if (open_phrase) p.open_anchors = p.anchors;
    p.fixed = p.error && p.passes;
}

HistoryIndex::HistoryIndex(const std::vector<Message>& msgs, const std::vector<Section>& sections)
    : per_(sections.size()) {
    for (size_t s = 0; s < sections.size(); s++) {
        scan_section(msgs, sections[s], per_[s]);
        for (const auto& path : per_[s].edited_paths) last_edit_[path] = s;
    }
}

// A file this section read or edited is edited again later, or a later section reverses something it names
double HistoryIndex::stale_of(size_t s) const {
    const PerSection& p = per_[s];
    // A later statement that names an anchor of this section replaces what it says: the precise signal first
    for (size_t t = s + 1; t < per_.size(); t++)
        for (const auto& a : p.all_anchors)
            if (per_[t].reversal_anchors.contains(a)) return 1;
    // Files this section read or edited that a later section edits again: a read is out of date then, an edit counts
    // half (the later edit often builds on it and is itself the current truth)
    const size_t files = p.read_paths.size() + p.edited_paths.size();
    double overwritten = 0;
    for (const auto* v : {&p.read_paths, &p.edited_paths})
        for (const auto& path : *v) {
            const auto it = last_edit_.find(path);
            if (it != last_edit_.end() && it->second > s) overwritten += v == &p.read_paths ? 1.0 : 0.5;
        }
    return files ? overwritten / (double)files : 0;
}

// An error no later section clears with a pass, or an open item that no later section reports done
bool HistoryIndex::open_of(size_t s) const {
    const PerSection& p = per_[s];
    bool open = p.error && !p.passes;
    for (size_t t = s + 1; t < per_.size() && open; t++) open = !per_[t].passes;
    if (p.open_anchors.empty()) return open;
    bool closed = false;
    for (size_t t = s + 1; t < per_.size() && !closed; t++)
        for (const auto& a : p.open_anchors) closed = closed || (per_[t].done_anchors.contains(a) && !a.contains(' '));
    return open || !closed;
}

SectionFeatures HistoryIndex::features(size_t s) const {
    const PerSection& p = per_[s];
    SectionFeatures f;
    const double type = p.instruction ? 1.0 : p.decision ? 0.8 : p.edit ? 0.7 : p.fixed ? 0.6 : p.total > 0 ? 0.2 : 0.1;
    const double source = p.instruction ? 1.0 : p.decision ? 0.6 : 0.5;
    f.importance = 0.7 * type + 0.3 * source;
    f.refetch = p.total > 0 ? p.refetchable / p.total : 0;
    f.stale = stale_of(s);
    f.open = open_of(s) ? 1 : 0;
    return f;
}

}  // namespace tona::context
