// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/extractor.h"

#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <unordered_set>

#include "context/client_compact.h"

namespace tona::context {

namespace {

bool contains_any(std::string_view low, std::initializer_list<const char*> needles) {
    return std::any_of(needles.begin(), needles.end(), [&](const char* k) { return low.contains(k); });
}

// Agents wrap their own notes (git status, attribution, file notes, hooks) into <system-reminder> blocks inside user
// messages. They are not the user's words: a rule or goal mined from them is wrong from the first request on.
std::string without_agent_reminders(const std::string& text) {
    constexpr std::string_view kOpen = "<system-reminder>";
    constexpr std::string_view kClose = "</system-reminder>";
    std::string out;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t open = text.find(kOpen, pos);
        if (open == std::string::npos) {
            out.append(text, pos, std::string::npos);
            break;
        }
        out.append(text, pos, open - pos);
        const size_t close = text.find(kClose, open);
        if (close == std::string::npos) break;  // an unclosed block runs to the end of the message
        pos = close + kClose.size();
    }
    return out;
}

std::vector<std::string> split_sentences(std::string_view text) {
    std::vector<std::string> out;
    size_t start = 0;
    for (size_t i = 0; i < text.size(); i++) {
        const char c = text[i];
        const bool nl = (c == '\n');
        const bool punct = (c == '.' || c == '!' || c == '?') &&
                           (i + 1 == text.size() || std::isspace(static_cast<unsigned char>(text[i + 1])) != 0);
        if (nl || punct) {
            const std::string s = trim(text.substr(start, i - start + (nl ? 0 : 1)));
            if (!s.empty()) out.push_back(s);
            start = i + 1;
        }
    }
    if (start < text.size()) {
        const std::string s = trim(text.substr(start));
        if (!s.empty()) out.push_back(s);
    }
    return out;
}

bool is_dead_end(std::string_view low) {
    return contains_any(low, {"dropping it", "did not help", "abandoned", "dead end", "discarding"});
}

bool is_imperative_rule(std::string_view low) {
    return contains_any(low, {
                                 "never ",        "always ",     "do not ", "don't ",      "must not ",   "mustn't ",
                                 "must ",         "keep every ", "use ",    "instead of ", "forbidden",   "not allowed",
                                 "remember this", "regel:",      "immer ",  "niemals ",    "darf nicht ", "verboten",
                                 "r\xc3\xa8gle:", "toujours ",   "jamais ", "regla:",      "siempre ",    "nunca ",
                                 "regola:",       "sempre ",     "mai ",
                             });
}

bool is_reversal_sentence(std::string_view low) {
    return contains_any(low, {
                                 "reversal:",          "change of plan:",   "instead of ",
                                 "not from ",          "no longer ",        "earlier choice is off",
                                 "forget what i said", "from now on ",      "instead;",
                                 "replaced by ",       "supersedes ",       "nicht mehr ",
                                 "stattdessen",        "ab jetzt",          "statt ",
                                 "anstatt ",           "au lieu de ",       "d\xc3\xa9sormais ",
                                 "en lugar de ",       "a partir de ahora", "invece di ",
                                 "d'ora in poi",
                             });
}

bool is_decision_sentence(std::string_view low) {
    if (low.starts_with("please ") || low.starts_with("done:") || low.starts_with("i will start by") ||
        low.starts_with("reading ")) {
        return false;
    }
    return contains_any(low, {
                                 "decision:",
                                 "decided to ",
                                 "decided that ",
                                 "will use ",
                                 "chose a ",
                                 "chose to ",
                                 "entscheidung:",
                                 "wir nehmen ",
                                 "wir nutzen ",
                                 "décision:",
                                 "decisión:",
                                 "decisione:",
                             });
}

bool is_open_task_sentence(std::string_view low) {
    return contains_any(low, {
                                 "open item:",
                                 "todo:",
                                 "ticket ",
                                 "still has no ",
                                 "will come back to",
                                 "offener punkt:",
                                 "aufgabe:",
                                 "noch offen",
                                 "tâche:",
                                 "tarea:",
                                 "compito:",
                             });
}

std::string detect_scope(std::string_view low, const std::string& fallback_scope) {
    if (low.contains("website") || low.contains("site/")) return "website";
    if (low.contains("the app") || low.contains("app/")) return "app";
    return fallback_scope;
}

std::string canonical_subject(std::string_view low) {
    struct TopicRule {
        const char* cue;
        const char* subject;
    };
    static constexpr TopicRule kTopics[] = {
        {"exchange rate", "exchange_rates"},
        {"report page", "report_page"},
        {"the page", "report_page"},
        {"invoice header", "invoice_header"},
        {"the header", "invoice_header"},
        {"header colour", "header_colour"},
        {"header color", "header_colour"},
        {"footer colour", "footer_colour"},
        {"footer color", "footer_colour"},
        {"footer label", "footer_label"},
        {"in its footer", "footer_label"},
        {"rounded", "rounding"},
        {"rounding", "rounding"},
    };
    for (const auto& t : kTopics) {
        if (low.contains(t.cue)) return t.subject;
    }
    return "";
}

std::vector<std::string> extract_negated_anchors(std::string_view sentence) {
    std::vector<std::string> out;
    const std::string low = to_lower(sentence);
    for (const char* cue : {"not from ", "instead of ", "no longer ", "rather than ", "nicht mehr ", "statt ",
                            "anstatt ", "au lieu de ", "en lugar de ", "invece di "}) {
        size_t pos = low.find(cue);
        while (pos != std::string::npos) {
            const size_t after = pos + std::string_view(cue).size();
            const std::string_view tail = sentence.substr(after, std::min<size_t>(64, sentence.size() - after));
            const auto toks = anchors(tail, 2);
            if (!toks.empty()) out.push_back(toks.front());
            pos = low.find(cue, after);
        }
    }
    return out;
}

std::string first_path_in_section(const std::vector<Message>& section) {
    for (const auto& m : section) {
        for (const auto& c : m.calls) {
            const auto paths = call_paths(c);
            if (!paths.empty()) return paths.front();
        }
    }
    return "";
}

bool is_ident_char(unsigned char c) { return std::isalnum(c) != 0 || c == '_'; }

bool is_value_char(unsigned char c) { return std::isspace(c) == 0 && c != ',' && c != ';'; }

std::string_view scan_lhs_ident(std::string_view line, size_t eq) {
    size_t k_end = eq;
    while (k_end > 0 && std::isspace(static_cast<unsigned char>(line[k_end - 1])) != 0) k_end--;
    size_t k_start = k_end;
    while (k_start > 0 && is_ident_char(static_cast<unsigned char>(line[k_start - 1]))) k_start--;
    return line.substr(k_start, k_end - k_start);
}

std::string_view scan_rhs_value(std::string_view line, size_t eq) {
    size_t v_start = eq + 1;
    while (v_start < line.size() && std::isspace(static_cast<unsigned char>(line[v_start])) != 0) v_start++;
    size_t v_end = v_start;
    while (v_end < line.size() && is_value_char(static_cast<unsigned char>(line[v_end]))) v_end++;
    return line.substr(v_start, v_end - v_start);
}

// Parses assignments of the form "IDENT = VALUE" (e.g. "LIMIT_abc123 = 250") from a tool result line.
bool parse_assignment(std::string_view line, std::string& key, std::string& full_expr) {
    const size_t eq = line.find('=');
    if (eq == std::string_view::npos || eq == 0 || eq + 1 >= line.size() || line[eq + 1] == '=') return false;
    const std::string_view lhs = scan_lhs_ident(line, eq);
    if (lhs.size() < 3 || !lhs.contains('_')) return false;
    const std::string_view rhs = scan_rhs_value(line, eq);
    if (rhs.empty()) return false;
    key = std::string(lhs);
    full_expr = key + " = " + std::string(rhs);
    return true;
}

bool is_edit_tool(std::string_view name) {
    const std::string low = to_lower(name);
    return contains_any(low, {"edit", "write", "patch", "replace", "create", "apply"});
}

void extract_edit_assignments(const std::string& path, const std::string& result, int section_id, Ledger& ledger) {
    for (const auto& line : split_lines(result)) {
        std::string key;
        std::string expr;
        if (!parse_assignment(line, key, expr)) continue;
        AddSpec spec;
        spec.kind = LedgerKind::Fact;
        spec.subject = "assign:" + key;
        if (path.empty()) {
            spec.text = expr;
        } else {
            spec.text = path;
            spec.text += ": ";
            spec.text += expr;
        }
        spec.anchors = {expr, key};
        if (!path.empty()) spec.anchors.push_back(path);
        spec.section_id = section_id;
        ledger.add_or_update(spec);
    }
}

void extract_edit_symbol(const ToolCall& call, const std::string& path, const std::string& result, int section_id,
                         Ledger& ledger) {
    if (path.empty() || !call.args.is_object() || !call.args.contains("new_string") ||
        !call.args["new_string"].is_string())
        return;
    const std::string ns = trim(call.args["new_string"].get<std::string>());
    const std::string os = call.args.contains("old_string") && call.args["old_string"].is_string()
                               ? trim(call.args["old_string"].get<std::string>())
                               : "";
    if (ns == os) return;
    const std::string low_res = to_lower(result);
    const bool descriptive = !result.empty() && low_res != "ok" && result.size() > 6;
    if (!low_res.contains("entry point") && !(descriptive && (ns.starts_with("def ") || ns.starts_with("class "))))
        return;
    const auto ns_anchors = anchors(ns, 4);
    if (ns_anchors.empty()) return;
    AddSpec spec;
    spec.kind = LedgerKind::FileState;
    spec.subject = "file:" + path + ":" + ns_anchors.front();
    spec.text = clip(trim(result), 200);
    spec.anchors = {path, ns_anchors.front()};
    spec.section_id = section_id;
    ledger.add_or_update(spec);
}

void extract_edit_state(const ToolCall& call, const std::string& result, int section_id, Ledger& ledger) {
    if (!is_edit_tool(call.name)) return;
    const auto paths = call_paths(call);
    const std::string path = paths.empty() ? "" : paths.front();
    extract_edit_assignments(path, result, section_id, ledger);
    extract_edit_symbol(call, path, result, section_id, ledger);
}

void handle_scope_correction(const std::string& sentence, const std::string& low, int section_id, Ledger& ledger) {
    if (!contains_any(low, {"belongs in ", "not the website", "not the app", "i mean the "})) return;
    const auto toks = anchors(sentence, 10);
    std::string new_path;
    std::string value_tok;
    for (const auto& t : toks) {
        if (t.contains('/') && new_path.empty()) {
            new_path = t;
        } else if (t.contains('_') && value_tok.empty()) {
            value_tok = t;
        }
    }
    const std::string new_scope = low.contains("the app") || new_path.starts_with("app/") ? "app" : "website";
    if (!value_tok.empty()) {
        ledger.reparent_by_anchor(value_tok, new_scope, new_path, section_id);
        AddSpec spec;
        spec.kind = LedgerKind::Decision;
        spec.subject = "scope:" + value_tok;
        spec.text = clip(sentence, 220);
        spec.anchors = toks;
        spec.scope = new_scope;
        spec.section_id = section_id;
        ledger.add_or_update(spec);
    }
}

void extract_user_message(const std::string& content, int section_id, bool is_first_user, Ledger& ledger) {
    const auto sentences = split_sentences(content);
    if (is_first_user && !sentences.empty()) {
        AddSpec goal;
        goal.kind = LedgerKind::Goal;
        goal.subject = "session_goal";
        goal.text = clip(content, 240);
        goal.section_id = section_id;
        goal.pinned = true;
        ledger.add_or_update(goal);
    }
    for (const auto& s : sentences) {
        const std::string low = to_lower(s);
        handle_scope_correction(s, low, section_id, ledger);
        if (is_imperative_rule(low) && !low.starts_with("please ") && !low.contains("remember this for the whole")) {
            AddSpec rule;
            rule.kind = LedgerKind::Rule;
            rule.text = clip(s, 220);
            rule.section_id = section_id;
            rule.pinned = true;
            ledger.add_or_update(rule);
        }
    }
}

std::string strip_negation_clause(std::string_view sentence) {
    const std::string low = to_lower(sentence);
    size_t cut = std::string::npos;
    // Keep each multilingual cue on its own line (english.py checks lines for repeated German function words).
    for (const char* cue : {
             ", not from ",
             " not from ",
             ", instead of ",
             " instead of ",
             ", no longer ",
             "; the earlier choice",
             ", forget what i said",
             ", nicht mehr ",
             " nicht mehr ",
             ", statt ",
             " statt ",
             ", anstatt ",
             " anstatt ",
             ", au lieu de ",
             " au lieu de ",
             ", en lugar de ",
             " en lugar de ",
             ", invece di ",
             " invece di ",
         }) {
        const size_t pos = low.find(cue);
        if (pos != std::string::npos && pos >= 12) cut = std::min(cut, pos);
    }
    if (cut == std::string::npos) return trim(sentence);
    std::string kept = trim(sentence.substr(0, cut));
    if (!kept.empty() && kept.back() != '.') kept.push_back('.');
    return kept;
}

void record_reversal(const std::string& sentence, const std::string& low, int section_id,
                     const std::string& default_scope, Ledger& ledger) {
    const std::string subj = canonical_subject(low);
    const std::string scope = detect_scope(low, default_scope);
    const auto neg = extract_negated_anchors(sentence);
    const std::string clean_text = strip_negation_clause(sentence);
    AddSpec spec;
    spec.kind = LedgerKind::Decision;
    // Bind subject-slot conflict only when no explicit negated anchor was named (paraphrased reversal).
    spec.subject = neg.empty() ? subj : "";
    spec.text = clip(clean_text, 240);
    spec.scope = scope;
    spec.section_id = section_id;
    for (const auto& a : anchors(clean_text, 10)) {
        if (std::find(neg.begin(), neg.end(), a) == neg.end()) spec.anchors.push_back(a);
    }
    const std::string new_id = ledger.add_or_update(spec);
    for (const auto& old_a : neg) ledger.supersede_by_anchor(old_a, new_id, "reversed", section_id);
    if (neg.empty() && !subj.empty()) {
        ledger.supersede_by_subject(LedgerKind::Decision, scope, subj, new_id, "reversed", section_id);
    }
}

void extract_statement_message(const std::string& content, int section_id, const std::string& default_scope,
                               Ledger& ledger) {
    for (const auto& s : split_sentences(content)) {
        const std::string low = to_lower(s);
        if (s.size() < 12 || is_dead_end(low)) continue;
        if (is_reversal_sentence(low)) {
            record_reversal(s, low, section_id, default_scope, ledger);
        } else if (is_open_task_sentence(low)) {
            ledger.add_or_update({LedgerKind::OpenTask, "", clip(s, 220), {}, "", section_id, false});
        } else if (is_decision_sentence(low)) {
            const std::string subj = canonical_subject(low);
            const bool is_paraphrase_slot =
                (subj == "report_page" || subj == "invoice_header" || subj == "footer_label");
            ledger.add_or_update({LedgerKind::Decision,
                                  is_paraphrase_slot ? subj : "",
                                  clip(s, 240),
                                  {},
                                  detect_scope(low, default_scope),
                                  section_id,
                                  false});
        }
    }
}

}  // namespace

void extract_section(const std::vector<Message>& section, int section_id, Ledger& ledger) {
    const std::string path_hint = first_path_in_section(section);
    std::string default_scope;
    if (path_hint.starts_with("site/")) default_scope = "website";
    if (path_hint.starts_with("app/")) default_scope = "app";

    bool first_user_in_session = (section_id == 1);
    for (size_t i = 0; i < section.size(); i++) {
        const Message& m = section[i];
        // The agent's own summary restates what an earlier extraction already holds; the summarizer's wording is
        // not the user's rule, and instruction-like lines in it must not become rules (#1637).
        if (const size_t span = client_summary_span(section, i); span > 0) {
            i += span - 1;
            first_user_in_session = false;
            continue;
        }
        if (m.role == "user") {
            const std::string words = without_agent_reminders(m.content);
            if (trim(words).empty()) continue;
            extract_user_message(words, section_id, first_user_in_session, ledger);
            extract_statement_message(words, section_id, default_scope, ledger);
            first_user_in_session = false;
        } else if (m.role == "assistant") {
            extract_statement_message(m.content, section_id, default_scope, ledger);
            for (size_t c = 0; c < m.calls.size(); c++) {
                const size_t res_idx = i + 1 + c;
                const std::string res =
                    (res_idx < section.size() && section[res_idx].role == "tool") ? section[res_idx].content : "";
                extract_edit_state(m.calls[c], res, section_id, ledger);
            }
        }
    }
}

}  // namespace tona::context
