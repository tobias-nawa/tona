// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Structured JSON diff schema and parser for Lookback v2 Ledger (#74, #278).
#include <algorithm>
#include <cctype>
#include <charconv>
#include <unordered_set>

#include "base/json_safe.h"
#include "context/json_get.h"
#include "context/ledger/ledger.h"
#include "context/ledger/secrets.h"

namespace tona::context {

namespace {

constexpr int kMaxModelAdds = 6;
constexpr size_t kMaxModelTextChars = 240;

std::string extract_json_object(std::string_view raw) {
    const size_t first = raw.find('{');
    const size_t last = raw.rfind('}');
    if (first == std::string_view::npos || last == std::string_view::npos || last <= first) return "";
    return std::string(raw.substr(first, last - first + 1));
}

std::vector<std::string> read_string_array(const json& obj, const char* key) {
    std::vector<std::string> out;
    if (!obj.contains(key) || !obj[key].is_array()) return out;
    for (const auto& el : obj[key]) {
        if (el.is_string()) out.push_back(el.get<std::string>());
    }
    return out;
}

bool is_generic_resolve_word(std::string_view w) {
    static const std::unordered_set<std::string_view> kGeneric = {
        "still", "export", "issue",  "tests", "check",  "value", "change", "module", "error",  "fixed",
        "files", "tasks",  "ticket", "items", "about",  "after", "before", "other",  "their",  "which",
        "where", "there",  "could",  "would", "should", "using", "added",  "build",  "report", "ledger",
    };
    return kGeneric.contains(w);
}

bool looks_like_monologue(std::string_view text) {
    const std::string low = to_lower(trim(text));
    for (const char* prefix : {"i will ", "let us ", "let's ", "note: ", "i should ", "i need to "}) {
        if (low.starts_with(prefix)) return true;
    }
    return false;
}

bool is_routine_model_worklog(std::string_view text) {
    const std::string low = to_lower(trim(text));
    for (const char* keep_cue : {"decision:", "entry point", "rule", "ticket", "="}) {
        if (low.contains(keep_cue)) return false;
    }
    for (const char* noise : {"tests passed", "ran pytest", "no-op edit", "renamed '", "renamed "}) {
        if (low.contains(noise)) return true;
    }
    return false;
}

std::string clip_word_boundary(std::string_view raw, size_t max_chars) {
    std::string t = trim(raw);
    if (t.size() <= max_chars) return t;
    std::string cut = clip(t, max_chars);
    if (cut.ends_with("...")) cut.resize(cut.size() - 3);
    const size_t sp = cut.rfind(' ');
    if (sp != std::string::npos && sp > max_chars / 2) cut.resize(sp);
    return trim(cut) + "...";
}

bool has_resolve_evidence(const LedgerItem& item, std::string_view section_low) {
    if (section_low.empty()) return true;
    if (!item.anchors.empty()) {
        for (const auto& a : item.anchors) {
            if (a.size() >= 3 && section_low.contains(to_lower(a))) return true;
        }
        return false;
    }
    for (const auto& w : terms(item.subject + " " + item.text)) {
        if (w.size() >= 5 && !is_generic_resolve_word(w) && section_low.contains(w)) return true;
    }
    return false;
}

}  // namespace

// The keys are declared in alphabetical order on purpose: the answer is written in the declared order, and the
// summaries of Lookback were measured with this order.
json ledger_diff_json_schema() {
    const json strings = {{"type", "array"}, {"items", {{"type", "string"}}}};
    const json item_schema = {
        {"type", "object"},
        {"properties",
         {{"anchors", strings},
          {"kind", {{"type", "string"}, {"enum", {"goal", "rule", "decision", "fact", "open_task", "file_state"}}}},
          {"scope", {{"type", "string"}}},
          {"subject", {{"type", "string"}}},
          {"text", {{"type", "string"}}}}},
        {"required", {"kind", "text"}},
        {"additionalProperties", false}};
    const json supersede_schema = {{"type", "object"},
                                   {"properties",
                                    {{"anchors", strings},
                                     {"by", {{"type", "string"}}},
                                     {"id", {{"type", "string"}}},
                                     {"new_text", {{"type", "string"}}},
                                     {"reason", {{"type", "string"}}},
                                     {"subject", {{"type", "string"}}}}},
                                   {"required", {"id"}},
                                   {"additionalProperties", false}};
    const json resolve_schema = {{"type", "object"},
                                 {"properties", {{"id", {{"type", "string"}}}, {"note", {{"type", "string"}}}}},
                                 {"required", {"id"}},
                                 {"additionalProperties", false}};
    return {{"type", "object"},
            {"properties",
             {{"add", {{"type", "array"}, {"items", item_schema}}},
              {"resolve", {{"type", "array"}, {"items", resolve_schema}}},
              {"search_words", strings},
              {"section_summary", {{"type", "string"}}},
              {"supersede", {{"type", "array"}, {"items", supersede_schema}}}}},
            {"required", {"add", "supersede", "resolve", "section_summary"}},
            {"additionalProperties", false}};
}

// The answer of the words call; the grammar needs both lists, so that the model writes them
json words_json_schema() {
    const json list = {{"type", "array"}, {"items", {{"type", "string"}}}};
    return {{"type", "object"},
            {"properties", {{kWordsEn, list}, {kWordsUser, list}}},
            {"required", {kWordsEn, kWordsUser}},
            {"additionalProperties", false}};
}

json summary_only_json_schema() {
    return {{"type", "object"},
            {"properties", {{"section_summary", {{"type", "string"}}}}},
            {"required", {"section_summary"}},
            {"additionalProperties", false}};
}

std::string with_words(const std::string& summary_answer, const std::string& words_answer) {
    json doc = json::parse(summary_answer, nullptr, false);
    const json words = json::parse(words_answer, nullptr, false);
    if (!doc.is_object() || !words.is_object()) return summary_answer;
    for (const char* key : {kWordsUser, kWordsEn}) {
        if (words.contains(key) && words[key].is_array()) doc[key] = words[key];
    }
    return doc.dump();
}

// The word lists of an answer (the summary answer has none; the words call of the hook adds them): at most
// kMaxDiffWordsPerList short words in each of "words_user" and "words_en", and the old optional "search_words", none
// that looks like a secret, the user's list first, no word twice
std::vector<std::string> parse_search_words(const json& doc) {
    std::vector<std::string> out;
    for (const char* key : {kWordsUser, kWordsEn, "search_words"}) {
        if (!doc.contains(key) || !doc[key].is_array()) continue;
        std::vector<std::string> list;
        for (const auto& w : doc[key]) {
            if (!w.is_string() || list.size() >= kMaxDiffWordsPerList) continue;
            const std::string word = trim(w.get<std::string>());
            if (word.empty() || word.size() > kMaxSearchWordBytes || word.contains('\n') || contains_secret(word))
                continue;
            list.push_back(word);
        }
        merge_search_words(out, list);
    }
    return out;
}

void merge_search_words(std::vector<std::string>& into, const std::vector<std::string>& more) {
    const auto lower = [](std::string w) {
        std::transform(w.begin(), w.end(), w.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return w;
    };
    for (const auto& w : more) {
        if (into.size() >= kMaxSummarySearchWords) break;
        const std::string lw = lower(w);
        const bool seen = std::any_of(into.begin(), into.end(), [&](const std::string& o) { return lower(o) == lw; });
        if (!seen) into.push_back(w);
    }
    std::string joined;
    for (const auto& w : into) joined += (joined.empty() ? "" : " ") + w;
    if (contains_secret(joined)) into.clear();
}

void Ledger::apply_json_adds(const json& doc, int section_id, const std::string& scope, DiffResult& out) {
    if (!doc.contains("add") || !doc["add"].is_array()) return;
    int taken = 0;
    for (const auto& entry : doc["add"]) {
        if (taken >= kMaxModelAdds) break;
        if (!entry.is_object()) continue;
        LedgerKind kind = LedgerKind::Fact;
        if (!parse_ledger_kind(json_str(entry, "kind"), kind)) continue;
        const std::string raw_text = json_str(entry, "text");
        if (looks_like_monologue(raw_text) || is_routine_model_worklog(raw_text)) continue;
        AddSpec spec;
        spec.kind = kind;
        spec.subject = json_str(entry, "subject");
        spec.text = clip_word_boundary(raw_text, kMaxModelTextChars);
        spec.anchors = read_string_array(entry, "anchors");
        spec.scope = json_str(entry, "scope");
        if (spec.scope.empty()) spec.scope = scope;
        spec.section_id = section_id;
        spec.model_added = true;
        if (!add_or_update(spec).empty()) {
            out.added++;
            taken++;
        }
    }
}

void Ledger::apply_json_supersedes(const json& doc, int section_id, const std::string& scope, DiffResult& out) {
    if (!doc.contains("supersede") || !doc["supersede"].is_array()) return;
    for (const auto& entry : doc["supersede"]) {
        if (!entry.is_object()) continue;
        const std::string old_id = trim(json_str(entry, "id"));
        if (old_id.empty()) continue;
        const std::string reason = json_str(entry, "reason");
        const std::string new_text = trim(json_str(entry, "new_text"));
        if (!new_text.empty()) {
            const LedgerItem* old = find(old_id);
            AddSpec spec;
            spec.kind = old ? old->kind : LedgerKind::Decision;
            spec.subject = json_str(entry, "subject");
            spec.text = new_text;
            spec.anchors = read_string_array(entry, "anchors");
            spec.scope = scope;
            spec.section_id = section_id;
            if (!supersede_with_new(old_id, spec, reason).empty()) out.superseded++;
        } else {
            const std::string by_id = trim(json_str(entry, "by"));
            if (supersede_by_id(old_id, by_id, reason, section_id)) out.superseded++;
        }
    }
}

void Ledger::apply_json_resolves(const json& doc, int section_id, std::string_view section_text, DiffResult& out) {
    if (!doc.contains("resolve") || !doc["resolve"].is_array()) return;
    const std::string section_low = to_lower(section_text);
    for (const auto& entry : doc["resolve"]) {
        if (!entry.is_object()) continue;
        const std::string id = trim(json_str(entry, "id"));
        if (id.empty()) continue;
        const LedgerItem* target = find(id);
        if (!target || target->status != LedgerStatus::Active || target->pinned) continue;
        if (!has_resolve_evidence(*target, section_low)) continue;
        if (resolve_by_id(id, json_str(entry, "note"), section_id)) out.resolved++;
    }
}

void Ledger::apply_fallback_line(const std::string& line, int section_id, const std::string& scope, DiffResult& out) {
    if (line.size() < 4) return;
    if (line[0] == '-') {
        const std::string rest = trim(line.substr(1));
        const std::string id = rest.substr(0, rest.find_first_of(": \t"));
        if (resolve_by_id(id, "resolved", section_id)) out.resolved++;
        return;
    }
    const size_t colon = line.find(':');
    if (colon == std::string::npos) return;
    if (line[0] == '~') {
        const std::string old_id = trim(line.substr(1, colon - 1));
        const LedgerItem* old = find(old_id);
        AddSpec spec{
            old ? old->kind : LedgerKind::Decision, "", trim(line.substr(colon + 1)), {}, scope, section_id, false};
        if (!supersede_with_new(old_id, spec, "updated").empty()) out.superseded++;
    } else if (line[0] == '+') {
        LedgerKind kind = LedgerKind::Fact;
        if (!parse_ledger_kind(line.substr(1, colon - 1), kind)) return;
        AddSpec spec{kind, "", trim(line.substr(colon + 1)), {}, scope, section_id, false};
        if (!add_or_update(spec).empty()) out.added++;
    }
}

void Ledger::apply_fallback_lines(const std::string& raw, int section_id, const std::string& scope, DiffResult& out) {
    for (const auto& raw_line : split_lines(raw)) apply_fallback_line(trim(raw_line), section_id, scope, out);
}

DiffResult Ledger::apply_json_diff(const std::string& raw, int section_id, const std::string& default_scope,
                                   std::string_view section_text) {
    DiffResult out;
    const std::string candidate = extract_json_object(raw);
    if (!candidate.empty()) {
        const json doc = tona::safe_json_parse<json>(candidate);
        if (!doc.is_discarded() && doc.is_object()) {
            out.parsed_json = true;
            if (doc.contains("section_summary") && doc["section_summary"].is_string()) {
                out.section_summary = trim(doc["section_summary"].get<std::string>());
            }
            out.search_words = parse_search_words(doc);
            apply_json_adds(doc, section_id, default_scope, out);
            apply_json_supersedes(doc, section_id, default_scope, out);
            apply_json_resolves(doc, section_id, section_text, out);
            return out;
        }
    }
    apply_fallback_lines(raw, section_id, default_scope, out);
    return out;
}

json Ledger::to_json() const {
    json items_arr = json::array();
    for (const auto& it : items_) {
        items_arr.push_back({{"id", it.id},
                             {"kind", ledger_kind_name(it.kind)},
                             {"subject", it.subject},
                             {"text", it.text},
                             {"anchors", it.anchors},
                             {"scope", it.scope},
                             {"status", ledger_status_name(it.status)},
                             {"section_id", it.section_id},
                             {"t_invalid", it.t_invalid},
                             {"superseded_by", it.superseded_by},
                             {"reason", it.reason},
                             {"pinned", it.pinned},
                             {"model_added", it.model_added}});
    }
    json cnt = json::object();
    for (const auto& [k, v] : counters_) cnt[std::to_string(k)] = v;
    json out = {{"items", std::move(items_arr)}, {"counters", std::move(cnt)}};
    if (salt_ != 0) {
        out["salt"] = std::to_string(salt_);
        out["forgotten"] = json(std::vector<std::string>(forgotten_.begin(), forgotten_.end()));
    }
    return out;
}

namespace {

bool parse_ledger_item(const json& e, LedgerItem& item) {
    if (!e.is_object()) return false;
    LedgerKind kind = LedgerKind::Fact;
    if (!parse_ledger_kind(json_str(e, "kind"), kind)) return false;
    item.id = json_str(e, "id");
    if (item.id.empty()) return false;
    item.kind = kind;
    item.subject = json_str(e, "subject");
    item.text = json_str(e, "text");
    item.anchors = read_string_array(e, "anchors");
    item.scope = json_str(e, "scope");
    const std::string st = json_str(e, "status", "active");
    item.status = st == "superseded" ? LedgerStatus::Superseded
                  : st == "resolved" ? LedgerStatus::Resolved
                                     : LedgerStatus::Active;
    item.section_id = json_int<int>(e, "section_id", 0);
    item.t_invalid = json_int<int>(e, "t_invalid", 0);
    item.superseded_by = json_str(e, "superseded_by");
    item.reason = json_str(e, "reason");
    item.pinned = json_bool(e, "pinned", false);
    item.model_added = json_bool(e, "model_added", false);
    return true;
}

}  // namespace

Ledger Ledger::from_json(const json& doc) {
    Ledger out;
    if (!doc.is_object()) return out;
    if (doc.contains("counters") && doc["counters"].is_object()) {
        for (const auto& [k, v] : doc["counters"].items()) {
            int key = 0;
            const auto res = std::from_chars(k.data(), k.data() + k.size(), key);
            if (res.ec == std::errc{} && res.ptr == k.data() + k.size() && v.is_number_integer()) {
                out.counters_[key] = v.get<int>();
            }
        }
    }
    if (doc.contains("salt") && doc["salt"].is_string()) {
        const std::string s = doc["salt"].get<std::string>();
        std::from_chars(s.data(), s.data() + s.size(), out.salt_);
        for (const auto& h : read_string_array(doc, "forgotten")) out.forgotten_.insert(h);
    }
    if (!doc.contains("items") || !doc["items"].is_array()) return out;
    for (const auto& e : doc["items"]) {
        LedgerItem item;
        if (parse_ledger_item(e, item)) out.items_.push_back(std::move(item));
    }
    return out;
}

}  // namespace tona::context
