// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/summary.h"

#include <algorithm>
#include <unordered_set>

namespace tona::context {

namespace {

constexpr const char* kSystem =
    "You maintain a structured memory ledger for a coding-agent session. Return ONLY one JSON object with keys "
    "\"add\", \"supersede\", \"resolve\", and \"section_summary\".\n"
    "Rules:\n"
    "1. \"add\": array of {\"kind\": \"goal|rule|decision|fact|open_task|file_state\", \"subject\": \"short_key\", "
    "\"text\": \"concise verbatim statement\", \"anchors\": [\"exact_paths_symbols_values\"], \"scope\": \"\"}. "
    "Record ONLY in-force goals, user rules, active decisions, key values, open tasks, and key file entry points. "
    "NEVER log routine steps (reading files, running tests, dead ends) as decisions.\n"
    "2. \"supersede\": whenever this section changes a value, reverses a choice, or overrides an earlier rule in the "
    "active ledger, emit {\"id\": \"D1\", \"new_text\": \"new current value only\", \"subject\": \"same_key\", "
    "\"anchors\": [\"new_tokens\"], \"reason\": \"why\"}. Never leave the old value active.\n"
    "3. \"resolve\": when an open task or error is completed/fixed, emit {\"id\": \"T1\", \"note\": \"done\"}.\n"
    "4. \"section_summary\": concise (<=180 words) summary preserving exact file paths, symbols, commands, and errors. "
    "No markdown fences, no commentary outside the JSON object.";

bool edits_file(std::string_view tool) {
    const std::string t = to_lower(tool);
    for (const char* k : {"edit", "write", "patch", "replace", "create", "apply"}) {
        if (t.contains(k)) return true;
    }
    return false;
}

void add_distinct(std::vector<std::string>& v, std::string s, size_t max_n) {
    if (v.size() < max_n && !s.empty() && std::find(v.begin(), v.end(), s) == v.end()) v.push_back(std::move(s));
}

std::string join_vec(const std::vector<std::string>& v, const char* sep) {
    std::string out;
    for (const auto& x : v) out += (out.empty() ? "" : sep) + x;
    return out;
}

struct Trail {
    std::vector<std::string> edited;
    std::vector<std::string> read;
    std::vector<std::string> commands;
    std::vector<std::string> errors;
};

Trail collect_trail(const std::vector<Message>& section) {
    Trail t;
    for (const auto& m : section) {
        for (const auto& c : m.calls) {
            for (auto& p : call_paths(c)) add_distinct(edits_file(c.name) ? t.edited : t.read, std::move(p), 12);
            if (c.args.is_object() && c.args.contains("command") && c.args["command"].is_string()) {
                add_distinct(t.commands, clip(c.args["command"].get<std::string>(), 140), 6);
            }
        }
        if (m.role == "tool") {
            for (auto& a : anchors(m.content, 40)) {
                if (a.contains(' ')) add_distinct(t.errors, std::move(a), 3);
            }
        }
    }
    return t;
}

}  // namespace

std::vector<Message> summary_request(const std::vector<Message>& section, const std::string& ledger_listing,
                                     size_t transcript_chars, const std::string& previous) {
    std::string body;
    for (const auto& m : section) body += transcript(m, 1500);
    body = clip_middle(body, transcript_chars * 2 / 3, transcript_chars / 3);
    std::string user = "Active ledger:\n" + (ledger_listing.empty() ? "(empty)\n" : ledger_listing);
    if (!previous.empty()) user += "\nPrevious section: " + clip(previous, 220) + "\n";
    user += "\nSection transcript:\n" + body;
    return {{"system", kSystem, "", {}}, {"user", user, "", {}}};
}

std::string artifact_trail(const std::vector<Message>& section) {
    const Trail t = collect_trail(section);
    std::string out;
    if (!t.edited.empty()) out += "Edited: " + join_vec(t.edited, ", ") + "\n";
    if (!t.read.empty()) out += "Read: " + join_vec(t.read, ", ") + "\n";
    if (!t.commands.empty()) out += "Commands: " + join_vec(t.commands, "; ") + "\n";
    if (!t.errors.empty()) out += "Errors: " + join_vec(t.errors, "; ") + "\n";
    return out;
}

std::string digest(const std::vector<Message>& section) {
    std::string out;
    std::string last_assistant;
    for (const auto& m : section) {
        if (m.role == "user" && !m.content.empty()) {
            out += "User: " + clip(trim(m.content), 260) + "\n";
        } else if (m.role == "assistant" && !m.content.empty()) {
            const std::string low = to_lower(m.content);
            if (low.contains("decision:") || low.contains("reversal:") || low.contains("open item:") ||
                low.contains("change of plan:") || low.contains("salt_")) {
                out += "Note: " + clip(trim(m.content), 260) + "\n";
            }
            last_assistant = trim(m.content);
        }
    }
    if (!last_assistant.empty() && !out.contains(clip(last_assistant, 100))) {
        out += "Result: " + clip(last_assistant, 220) + "\n";
    }
    out += artifact_trail(section);
    return trim(out);
}

std::string scope_of(const std::string& summary, const std::vector<Message>& section) {
    if (const size_t p = summary.find("Scope:"); p != std::string::npos && p < 48) {
        const size_t e = summary.find('\n', p);
        return clip(trim(summary.substr(p + 6, e == std::string::npos ? std::string::npos : e - p - 6)), 80);
    }
    const Trail t = collect_trail(section);
    const std::string file = !t.edited.empty() ? t.edited.front() : (t.read.empty() ? "" : t.read.front());
    const size_t slash = file.rfind('/');
    if (slash == std::string::npos || slash == 0) return "";
    const std::string dir = file.substr(0, slash);
    const size_t second = dir.rfind('/');
    return second == std::string::npos ? dir : dir.substr(second + 1);
}

std::string scrub_superseded(const std::string& text,
                             const std::unordered_map<std::string, std::string>& superseded_anchors) {
    if (superseded_anchors.empty() || text.empty()) return text;
    std::string out;
    std::unordered_set<std::string> emitted_tombstones;
    for (const auto& line : split_lines(text)) {
        std::string replaced_by;
        for (const auto& [old_anchor, by_id] : superseded_anchors) {
            if (line.contains(old_anchor)) {
                replaced_by = by_id;
                break;
            }
        }
        if (!replaced_by.empty()) {
            const std::string marker = "[superseded by " + replaced_by + "]";
            if (emitted_tombstones.insert(marker).second) out += "- " + marker + "\n";
        } else {
            out += line + "\n";
        }
    }
    return trim(out);
}

}  // namespace tona::context
