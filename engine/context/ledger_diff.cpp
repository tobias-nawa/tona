// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Structured JSON diff schema and parser for Lookback v2 Ledger (#74, #278).
#include "context/ledger.h"

namespace tona::context {

namespace {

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

}  // namespace

json ledger_diff_json_schema() {
    const json item_schema = {
        {"type", "object"},
        {"properties",
         {{"kind", {{"type", "string"}, {"enum", {"goal", "rule", "decision", "fact", "open_task", "file_state"}}}},
          {"subject", {{"type", "string"}}},
          {"text", {{"type", "string"}}},
          {"anchors", {{"type", "array"}, {"items", {{"type", "string"}}}}},
          {"scope", {{"type", "string"}}}}},
        {"required", {"kind", "text"}},
        {"additionalProperties", false}};
    const json supersede_schema = {{"type", "object"},
                                   {"properties",
                                    {{"id", {{"type", "string"}}},
                                     {"by", {{"type", "string"}}},
                                     {"new_text", {{"type", "string"}}},
                                     {"subject", {{"type", "string"}}},
                                     {"anchors", {{"type", "array"}, {"items", {{"type", "string"}}}}},
                                     {"reason", {{"type", "string"}}}}},
                                   {"required", {"id"}},
                                   {"additionalProperties", false}};
    const json resolve_schema = {{"type", "object"},
                                 {"properties", {{"id", {{"type", "string"}}}, {"note", {{"type", "string"}}}}},
                                 {"required", {"id"}},
                                 {"additionalProperties", false}};
    return {{"type", "object"},
            {"properties",
             {{"add", {{"type", "array"}, {"items", item_schema}}},
              {"supersede", {{"type", "array"}, {"items", supersede_schema}}},
              {"resolve", {{"type", "array"}, {"items", resolve_schema}}},
              {"section_summary", {{"type", "string"}}}}},
            {"required", {"add", "supersede", "resolve", "section_summary"}},
            {"additionalProperties", false}};
}

void Ledger::apply_json_adds(const json& doc, int section_id, const std::string& scope, DiffResult& out) {
    if (!doc.contains("add") || !doc["add"].is_array()) return;
    for (const auto& entry : doc["add"]) {
        if (!entry.is_object()) continue;
        LedgerKind kind = LedgerKind::Fact;
        if (!parse_ledger_kind(entry.value("kind", ""), kind)) continue;
        AddSpec spec;
        spec.kind = kind;
        spec.subject = entry.value("subject", "");
        spec.text = entry.value("text", "");
        spec.anchors = read_string_array(entry, "anchors");
        spec.scope = entry.value("scope", "");
        if (spec.scope.empty()) spec.scope = scope;
        spec.section_id = section_id;
        if (!add_or_update(spec).empty()) out.added++;
    }
}

void Ledger::apply_json_supersedes(const json& doc, int section_id, const std::string& scope, DiffResult& out) {
    if (!doc.contains("supersede") || !doc["supersede"].is_array()) return;
    for (const auto& entry : doc["supersede"]) {
        if (!entry.is_object()) continue;
        const std::string old_id = trim(entry.value("id", ""));
        if (old_id.empty()) continue;
        const std::string reason = entry.value("reason", "");
        const std::string new_text = trim(entry.value("new_text", ""));
        if (!new_text.empty()) {
            const LedgerItem* old = find(old_id);
            AddSpec spec;
            spec.kind = old ? old->kind : LedgerKind::Decision;
            spec.subject = entry.value("subject", "");
            spec.text = new_text;
            spec.anchors = read_string_array(entry, "anchors");
            spec.scope = scope;
            spec.section_id = section_id;
            if (!supersede_with_new(old_id, spec, reason).empty()) out.superseded++;
        } else {
            const std::string by_id = trim(entry.value("by", ""));
            if (supersede_by_id(old_id, by_id, reason, section_id)) out.superseded++;
        }
    }
}

void Ledger::apply_json_resolves(const json& doc, int section_id, DiffResult& out) {
    if (!doc.contains("resolve") || !doc["resolve"].is_array()) return;
    for (const auto& entry : doc["resolve"]) {
        if (!entry.is_object()) continue;
        const std::string id = trim(entry.value("id", ""));
        if (!id.empty() && resolve_by_id(id, entry.value("note", ""), section_id)) out.resolved++;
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

DiffResult Ledger::apply_json_diff(const std::string& raw, int section_id, const std::string& default_scope) {
    DiffResult out;
    const std::string candidate = extract_json_object(raw);
    if (!candidate.empty()) {
        const json doc = json::parse(candidate, nullptr, false);
        if (!doc.is_discarded() && doc.is_object()) {
            out.parsed_json = true;
            if (doc.contains("section_summary") && doc["section_summary"].is_string()) {
                out.section_summary = trim(doc["section_summary"].get<std::string>());
            }
            apply_json_adds(doc, section_id, default_scope, out);
            apply_json_supersedes(doc, section_id, default_scope, out);
            apply_json_resolves(doc, section_id, out);
            return out;
        }
    }
    apply_fallback_lines(raw, section_id, default_scope, out);
    return out;
}

}  // namespace tona::context
