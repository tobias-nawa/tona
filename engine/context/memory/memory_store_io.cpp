// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_store_io.h"

#include <algorithm>
#include <iomanip>
#include <sstream>

#include "third_party/nlohmann/json.hpp"

namespace tona::context {

using nlohmann::json;

namespace {

json entry_json(const MemoryEntry& e) {
    return {{"id", e.id},
            {"kind", memory_kind_name(e.kind)},
            {"text", e.text},
            {"date", e.date},
            {"session", e.session},
            {"strength", memory_strength_name(e.strength)},
            {"status", memory_status_name(e.status)},
            {"replaced", e.replaced},
            {"superseded_by", e.superseded_by},
            {"chat", e.chat},
            {"also", e.also},
            {"kept", e.kept}};
}

bool entry_from_json(const json& j, MemoryEntry& e) {
    if (!j.is_object()) return false;
    e.id = j.value("id", "");
    e.text = j.value("text", "");
    e.date = j.value("date", "");
    e.session = j.value("session", "");
    e.replaced = j.value("replaced", "");
    e.superseded_by = j.value("superseded_by", "");
    e.chat = j.value("chat", "");
    if (j.contains("also") && j["also"].is_array())
        for (const auto& c : j["also"])
            if (c.is_string() && !c.get<std::string>().empty()) e.also.push_back(c.get<std::string>());
    e.kept = j.value("kept", false);
    return !e.id.empty() && parse_memory_kind(j.value("kind", ""), e.kind) &&
           parse_memory_strength(j.value("strength", "sure"), e.strength) &&
           parse_memory_status(j.value("status", ""), e.status);
}

}  // namespace

std::string project_to_json(uint64_t tenant, const MemoryProject& p) {
    json entries = json::array();
    for (const auto& e : p.entries) entries.push_back(entry_json(e));
    const json doc = {{"version", kSchemaVersion},
                      {"tenant_hash", hex16(tenant)},
                      {"key", p.key},
                      {"name", p.name},
                      {"path", p.path},
                      {"enabled", p.enabled},
                      {"next_id", p.next_id},
                      {"salt", p.salt},
                      {"erased", p.erased},
                      {"entries", std::move(entries)}};
    return doc.dump(-1, ' ', false, json::error_handler_t::replace);
}

bool project_from_json(const std::string& raw, uint64_t tenant, const std::string& key, MemoryProject& out) {
    const json doc = json::parse(raw, nullptr, false);
    if (doc.is_discarded() || !doc.is_object() || doc.value("version", 0) != kSchemaVersion) return false;
    if (doc.value("tenant_hash", "") != hex16(tenant) || doc.value("key", "") != key) return false;
    out = MemoryProject{};
    out.key = key;
    out.name = doc.value("name", "");
    out.path = doc.value("path", "");
    out.enabled = doc.value("enabled", false);
    out.next_id = std::max(1, doc.value("next_id", 1));
    out.salt = doc.value("salt", "");
    if (doc.contains("erased") && doc["erased"].is_array()) {
        for (const auto& h : doc["erased"])
            if (h.is_string()) out.erased.push_back(h.get<std::string>());
    }
    if (doc.contains("entries") && doc["entries"].is_array()) {
        for (const auto& j : doc["entries"]) {
            MemoryEntry e;
            if (entry_from_json(j, e)) out.entries.push_back(std::move(e));
        }
    }
    return true;
}

std::string hex16(uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << v;
    return oss.str();
}

}  // namespace tona::context
