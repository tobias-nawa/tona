#include "context/summary.h"

#include <algorithm>
#include <cctype>

namespace tona::context {

namespace {

constexpr const char* kSystem =
    "You compress one section of a coding-agent session for later reference. A section is a user request and the "
    "agent steps that followed. Another model will read your summary instead of the section, so it must stay "
    "useful on its own.\n"
    "Write the summary in at most 250 words: what was asked, what was done, what was found, what is left. Keep "
    "file paths, symbols, commands, error messages, numbers and decisions verbatim. No preamble, no advice.\n"
    "Then edit the standing list of the session. goal: what the user wants to reach overall (at most two). rule: an "
    "instruction of the user about how to work (never..., always..., use...). decision: a choice taken, with its "
    "reason. open: unfinished work; remove it when done. Edit lines: \"+ kind: text\" adds, \"~ E3: text\" "
    "changes, \"- E3\" removes. Write NONE if nothing changes.\n"
    "Answer in exactly this form:\nSUMMARY\n<text>\nEVERGREEN\n<edit lines or NONE>";

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}

bool edits_file(const std::string& tool) {
    const std::string t = lower(tool);
    for (const char* k : {"edit", "write", "patch", "replace", "create", "apply"})
        if (t.find(k) != std::string::npos) return true;
    return false;
}

void add_distinct(std::vector<std::string>& v, std::string s, size_t max) {
    if (v.size() < max && !s.empty() && std::find(v.begin(), v.end(), s) == v.end()) v.push_back(std::move(s));
}

std::string join(const std::vector<std::string>& v, const char* sep) {
    std::string s;
    for (const auto& x : v) s += (s.empty() ? "" : sep) + x;
    return s;
}

struct Trail {
    std::vector<std::string> edited, read, commands, errors;
};

Trail collect_trail(const std::vector<Message>& section) {
    Trail t;
    for (const auto& m : section) {
        for (const auto& c : m.calls) {
            for (auto& p : call_paths(c)) add_distinct(edits_file(c.name) ? t.edited : t.read, std::move(p), 12);
            if (c.args.is_object() && c.args.contains("command") && c.args["command"].is_string())
                add_distinct(t.commands, clip(c.args["command"].get<std::string>(), 140), 6);
        }
        if (m.role == "tool")
            for (auto& a : anchors(m.content, 40))
                if (a.find(' ') != std::string::npos) add_distinct(t.errors, std::move(a), 3);
    }
    return t;
}

}  // namespace

std::vector<Message> summary_request(const std::vector<Message>& section, const std::string& evergreen_listing,
                                     size_t transcript_chars) {
    std::string body;
    for (const auto& m : section) body += transcript(m, 1500);
    body = clip_middle(body, transcript_chars * 2 / 3, transcript_chars / 3);
    std::string user =
        "Standing list of the session now:\n" + (evergreen_listing.empty() ? "(empty)\n" : evergreen_listing);
    user += "\nSection:\n" + body;
    return {{"system", kSystem, "", {}}, {"user", user, "", {}}};
}

ParsedSummary parse_summary(const std::string& output) {
    ParsedSummary r;
    const size_t s = output.find("SUMMARY");
    if (s == std::string::npos) return r;
    const size_t e = output.find("\nEVERGREEN", s);
    const size_t text_begin = s + 7;
    r.text = output.substr(text_begin, (e == std::string::npos ? output.size() : e) - text_begin);
    if (e != std::string::npos) {
        r.edits = output.substr(e + 10);
        if (r.edits.find("NONE") != std::string::npos && r.edits.find('+') == std::string::npos) r.edits.clear();
    }
    while (!r.text.empty() && std::isspace((unsigned char)r.text.front())) r.text.erase(0, 1);
    while (!r.text.empty() && std::isspace((unsigned char)r.text.back())) r.text.pop_back();
    r.ok = r.text.size() >= 20;
    return r;
}

SummaryResult finish_summary(const std::string& output, const std::vector<Message>& section) {
    const ParsedSummary ps = parse_summary(output);
    SummaryResult r;
    r.model = ps.ok;
    r.text = ps.ok ? ps.text + "\n" + artifact_trail(section) : digest(section);
    if (ps.ok) r.edits = ps.edits;
    return r;
}

std::string artifact_trail(const std::vector<Message>& section) {
    const Trail t = collect_trail(section);
    std::string s;
    if (!t.edited.empty()) s += "Files edited: " + join(t.edited, ", ") + "\n";
    if (!t.read.empty()) s += "Files read: " + join(t.read, ", ") + "\n";
    if (!t.commands.empty()) s += "Commands: " + join(t.commands, " | ") + "\n";
    if (!t.errors.empty()) s += "Errors: " + join(t.errors, " | ") + "\n";
    return s;
}

std::string digest(const std::vector<Message>& section) {
    std::string s;
    for (const auto& m : section)
        if (m.role == "user" && !m.content.empty()) {
            s += "Request: " + clip(m.content, 300) + "\n";
            break;
        }
    for (size_t i = section.size(); i-- > 0;)
        if (section[i].role == "assistant" && !section[i].content.empty()) {
            s += "Last answer: " + clip(section[i].content, 300) + "\n";
            break;
        }
    return s + artifact_trail(section);
}

}  // namespace tona::context
