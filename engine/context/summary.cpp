// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/summary.h"

#include <algorithm>
#include <cctype>
#include <unordered_set>

#include "context/agent_text.h"
#include "context/ledger/ledger_guard.h"

namespace tona::context {

namespace {

constexpr const char* kSystem =
    "You maintain a structured memory ledger for a coding-agent session. Return ONLY one compact JSON object with keys "
    "\"add\", \"supersede\", \"resolve\", and \"section_summary\".\n"
    "Strict formatting rules:\n"
    "- NEVER include reasoning, inner monologue, or first-person self-talk (\"I will...\", \"Let us check...\", "
    "\"Note: ...\"). Output terse factual statements only.\n"
    "- The Active ledger is ALREADY saved. NEVER copy, repeat, or restate existing Active ledger items in add or "
    "section_summary. For routine implementation/test turns with no new durable rule/decision/ticket, return "
    "\"add\": [].\n"
    "- \"add\": at most 3 genuinely NEW durable items NOT already in Active ledger (kind: "
    "goal|rule|decision|fact|open_task|file_state). Skip routine file reads, renames, and test runs. Keep each "
    "\"text\" to 1 concise sentence (<=140 chars) with verbatim anchors.\n"
    "- \"supersede\": when this section changes a value, reverses a choice, or overrides a rule in Active ledger, "
    "emit {\"id\":\"D1\",\"new_text\":\"new current value only\",\"subject\":\"same_key\",\"anchors\":[\"new_tok\"],"
    "\"reason\":\"why\"}.\n"
    "- \"resolve\": ONLY resolve an open task (T#) when THIS section explicitly states that specific ticket ID or "
    "subject was fixed or completed. NEVER resolve an unrelated open task just because another task ended with "
    "\"Done.\" or passing tests.\n"
    "- \"section_summary\": 1-2 factual sentences (<=60 words) preserving exact paths, symbols, commands, and errors.\n"
    "Decision example: {\"add\":[{\"kind\":\"decision\",\"subject\":\"rates\",\"text\":\"Exchange rates use "
    "rates_new.json.\",\"anchors\":[\"rates_new.json\"],\"scope\":\"\"}],\"supersede\":[{\"id\":\"D1\",\"new_text\":"
    "\"Exchange rates use rates_new.json.\",\"subject\":\"rates\",\"anchors\":[\"rates_new.json\"],\"reason\":"
    "\"switched format\"}],\"resolve\":[],\"section_summary\":\"Switched FX rates in ledger/rules.py to "
    "rates_new.json; pytest passed.\"}\n"
    "Routine example: {\"add\":[],\"resolve\":[],\"section_summary\":\"Renamed load_rule in ledger/rules.py and "
    "passed pytest -q (15 passed).\",\"supersede\":[]}";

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

std::vector<Message> summary_only_request(const std::vector<Message>& summary_request) {
    std::vector<Message> out = summary_request;
    if (!out.empty()) {
        out.back().content +=
            "\n\nAnswer with one JSON object that has only the key \"section_summary\": 1-2 factual sentences (<=" +
            std::to_string(kSummaryWords) + " words). No other key.";
    }
    return out;
}

std::string user_language_sample(const std::vector<Message>& msgs) {
    std::vector<std::string> users;
    for (const auto& m : msgs) {
        if (m.role != "user") continue;
        std::string text;
        bool gap = false;
        for (const char c : without_enclosing_quotes(without_agent_reminders(m.content))) {
            if (std::isspace(static_cast<unsigned char>(c)) != 0) {
                gap = !text.empty();
            } else {
                if (gap) text += ' ';
                gap = false;
                text += c;
            }
        }
        if (!text.empty()) users.push_back(clip(text, kSampleChars));
    }
    std::string out;
    const size_t n = std::min(kSampleMessages, users.size());
    for (size_t i = 0; i < n; i++) out += "- " + users[n == 1 ? 0 : i * (users.size() - 1) / (n - 1)] + "\n";
    return out;
}

std::vector<Message> words_request(const std::vector<Message>& summary_request, const std::string& answer,
                                   const std::string& user_sample) {
    std::vector<Message> out = summary_request;
    out.push_back({"assistant", answer, "", {}});
    std::string ask =
        "Now write the words a person would type to find this section again. \"" + std::string(kWordsUser) +
        "\" holds the key terms of the section (a thing, a setting, a place, a rule; not names, numbers or code, those "
        "are found as they are) in the language of the user's messages (below): each term as the usual compound word, "
        "then its separate parts, then one or two usual variants. \"" +
        std::string(kWordsEn) +
        "\" holds other English names and the general term for the same things. Never repeat a word of the section. Up "
        "to " +
        std::to_string(kMaxDiffWordsPerList) +
        " lower-case words or short phrases per list. Answer with one JSON object with the keys \"" + kWordsEn +
        "\" and \"" + kWordsUser + "\".";
    if (!user_sample.empty()) ask += "\n\nHow the user writes in this session:\n" + user_sample;
    out.push_back({"user", ask, "", {}});
    return out;
}

std::string ledger_listing_for(const Ledger& ledger, std::string_view section_text, size_t room_tokens,
                               const TokenCounter& count) {
    std::vector<const LedgerItem*> active;
    for (const auto& it : ledger.items()) {
        if (it.status == LedgerStatus::Active) active.push_back(&it);
    }
    std::string out;
    size_t used = 0;
    for (const LedgerItem* it : order_by_fit(std::move(active), section_text, true)) {
        std::string line = Ledger::listing_line(*it);
        const size_t cost = count(line);
        if (used + cost > room_tokens) continue;
        used += cost;
        out += line;
    }
    return out;
}

std::vector<Message> summary_request_in(const std::vector<Message>& section, const Ledger& ledger,
                                        size_t transcript_chars, const std::string& previous, size_t n_ctx,
                                        const TokenCounter& count) {
    std::vector<Message> bare = summary_request(section, "", transcript_chars, previous);
    size_t fixed = kSummaryAnswerTokens;
    for (const auto& m : bare) fixed += message_tokens(m, count);
    const size_t room = n_ctx > fixed ? n_ctx - fixed : 0;
    std::string section_text;
    for (const auto& m : section) section_text += transcript(m, 1500);
    return summary_request(section, ledger_listing_for(ledger, section_text, room, count), transcript_chars, previous);
}

std::vector<std::pair<size_t, size_t>> section_chunks(const std::vector<Message>& section, size_t chunk_tokens,
                                                      const TokenCounter& count) {
    std::vector<std::pair<size_t, size_t>> out;
    size_t first = 0;
    size_t used = 0;
    for (size_t i = 0; i < section.size(); i++) {
        const size_t t = message_tokens(section[i], count);
        if (chunk_tokens > 0 && i > first && used + t > chunk_tokens) {
            out.emplace_back(first, i);
            first = i;
            used = 0;
        }
        used += t;
    }
    if (first < section.size()) out.emplace_back(first, section.size());
    return out;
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
