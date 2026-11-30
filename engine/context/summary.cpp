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
    "Begin the summary with the line \"Scope: <product or module or files> > <topic>\", and, when it continues earlier "
    "work, the line \"Continues: <the earlier topic>\". Name the subject of every statement; a reader sees this "
    "summary without the others.\n"
    "Then edit the standing list of the session. goal: what the user wants to reach overall (at most two). rule: an "
    "instruction of the user about how to work (never..., always..., use...). decision: a choice or value that stays "
    "in force (a design choice, a value, a rule id), with its reason; "
    "never what you did in this section, that belongs in the summary. open: unfinished work; remove it when done. Edit "
    "lines: \"+ kind: text\" adds, \"~ E3: text\" "
    "changes, \"- E3\" removes. Write NONE if nothing changes.\n"
    "Rate how much a later step may need this section, from 1 (nothing) to 5 (essential), on the IMPORTANCE line.\n"
    "Answer in exactly this form:\nSUMMARY\n<text>\nIMPORTANCE\n<1-5>\nEVERGREEN\n<edit lines or NONE>";

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}

bool edits_file(const std::string& tool) {
    const std::string t = lower(tool);
    for (const char* k : {"edit", "write", "patch", "replace", "create", "apply"})
        if (t.contains(k)) return true;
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
                if (a.contains(' ')) add_distinct(t.errors, std::move(a), 3);
    }
    return t;
}

}  // namespace

std::vector<Message> summary_request(const std::vector<Message>& section, const std::string& evergreen_listing,
                                     size_t transcript_chars, const std::string& previous) {
    std::string body;
    for (const auto& m : section) body += transcript(m, 1500);
    body = clip_middle(body, transcript_chars * 2 / 3, transcript_chars / 3);
    std::string user =
        "Standing list of the session now:\n" + (evergreen_listing.empty() ? "(empty)\n" : evergreen_listing);
    user += "\nThe section before this one began: " + (previous.empty() ? std::string("(none)") : previous) + "\n";
    user += "\nSection:\n" + body;
    return {{"system", kSystem, "", {}}, {"user", user, "", {}}};
}

std::vector<Message> digest_request(const std::string& overview, const std::string& section_summary, size_t max_words) {
    const std::string system =
        "You keep one structured overview of a long coding-agent session, in four parts: Intent (the current goal in "
        "at most 40 "
        "words, not a list of every request), Files (paths touched and what changed), Decisions (choices, rules and "
        "values in force, with their ids and numbers: this part gets the most room), Next (open work). You "
        "get the overview so far and the summary of the next part; merge only what the new part adds or changes into "
        "the matching part and leave the rest as it is. Keep file paths, symbols, commands, identifiers and numbers "
        "verbatim; when the new part changes a value or reverses a decision, write the new one and drop the old. At "
        "most " +
        std::to_string(max_words) + " words in all. No preamble.";
    return {{"system", system, "", {}},
            {"user",
             "Overview so far:\n" + (overview.empty() ? "(empty)" : overview) + "\n\nNew part:\n" + section_summary,
             "",
             {}}};
}

namespace {

int rating_after(const std::string& output, size_t imp) {
    for (size_t i = imp + 11; i < output.size() && i < imp + 20; i++)
        if (output[i] >= '1' && output[i] <= '5') return output[i] - '0';
    return 0;
}

std::string strip(std::string s) {
    while (!s.empty() && std::isspace((unsigned char)s.front())) s.erase(0, 1);
    while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();
    return s;
}

}  // namespace

ParsedSummary parse_summary(const std::string& output) {
    ParsedSummary r;
    const size_t s = output.find("SUMMARY");
    if (s == std::string::npos) return r;
    const size_t e = output.find("\nEVERGREEN", s), imp = output.find("\nIMPORTANCE", s);
    const size_t text_end = imp != std::string::npos && (e == std::string::npos || imp < e) ? imp : e;
    r.text = strip(output.substr(s + 7, (text_end == std::string::npos ? output.size() : text_end) - s - 7));
    if (imp != std::string::npos) r.rating = rating_after(output, imp);
    if (e != std::string::npos) {
        r.edits = output.substr(e + 10);
        if (r.edits.contains("NONE") && !r.edits.contains('+')) r.edits.clear();
    }
    r.ok = r.text.size() >= 20;
    return r;
}

std::vector<Message> review_request(const std::string& history, const std::string& draft, size_t max_words) {
    const std::string system =
        "You check the engine's record of a long coding-agent session before the old history is replaced by it. You "
        "get the old history and the draft: the notes the engine keeps instead of it. The draft was written without "
        "seeing the whole session, so do not trust it: ask what is MISSING from it (rules, values, ids, decisions, "
        "files that the next step needs) and what is OUTDATED or wrong in it (values replaced later, decisions "
        "reversed, work notes that are not decisions). Answer in exactly this form:\nOVERVIEW\nAt most " +
        std::to_string(max_words) +
        " words: the task, the state, the next step, open problems.\nEDITS\nCorrections to the draft's standing "
        "list, one per line: \"+ kind: text\" adds a goal, rule, decision or open item that is missing, \"~ E3: "
        "text\" replaces an entry with the right value, \"- E5: reason\" removes an outdated entry. Write NONE if "
        "the list is right. Do not rewrite the draft.";
    return {{"system", system, "", {}},
            {"user", "Draft of the compacted context:\n" + draft + "\n\nOld history:\n" + history, "", {}}};
}

ParsedReview parse_review(const std::string& output) {
    ParsedReview r;
    const size_t o = output.find("OVERVIEW"), e = output.find("\nEDITS", o == std::string::npos ? 0 : o);
    if (o == std::string::npos) return r;
    r.overview = strip(output.substr(o + 8, e == std::string::npos ? std::string::npos : e - o - 8));
    if (e != std::string::npos) r.edits = output.substr(e + 6);
    if (r.edits.contains("NONE") && !r.edits.contains('+') && !r.edits.contains('~')) r.edits.clear();
    r.ok = r.overview.size() >= 20;
    return r;
}

std::string scope_of(const std::string& summary, const std::vector<Message>& section) {
    if (const size_t p = summary.find("Scope:"); p != std::string::npos && p < 40) {
        const size_t e = summary.find('\n', p);
        return clip(strip(summary.substr(p + 6, e == std::string::npos ? std::string::npos : e - p - 6)), 80);
    }
    const Trail t = collect_trail(section);
    const std::string file = !t.edited.empty() ? t.edited.front() : t.read.empty() ? std::string() : t.read.front();
    const size_t slash = file.rfind('/');
    if (slash == std::string::npos || slash == 0) return "";
    const std::string dir = file.substr(0, slash);
    const size_t second = dir.rfind('/');
    return second == std::string::npos || second == 0 ? dir : dir.substr(second + 1);
}

SummaryResult finish_summary(const std::string& output, const std::vector<Message>& section) {
    const ParsedSummary ps = parse_summary(output);
    SummaryResult r;
    r.model = ps.ok;
    r.rating = ps.rating;
    r.text = ps.ok ? ps.text + "\n" + artifact_trail(section) : digest(section);
    r.scope = scope_of(ps.ok ? ps.text : "", section);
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
