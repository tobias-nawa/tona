// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/tona_v1/ledger_export.h"

#include <algorithm>
#include <array>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "context/session/persist.h"

namespace tona::server {

namespace {

std::string format_session_id(uint64_t id, uint64_t fingerprint) {
    if (fingerprint == 0) return "session-" + std::to_string(id);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << fingerprint;
    return oss.str();
}

bool has_file_extension(std::string_view token) {
    static constexpr std::array<std::string_view, 22> kExts = {
        ".h",  ".hpp", ".c",  ".cc", ".cpp", ".cu",   ".hip", ".go",   ".js",  ".ts",   ".tsx",
        ".py", ".md",  ".sh", ".rs", ".sql", ".json", ".yml", ".yaml", ".css", ".html", ".toml"};
    for (const std::string_view ext : kExts) {
        if (token.size() > ext.size() && token.ends_with(ext)) return true;
    }
    return token.size() > 6 && token.ends_with(".cmake");
}

#if __cplusplus >= 202302L
bool has_ch(std::string_view s, char c) { return s.contains(c); }
#else
bool has_ch(std::string_view s, char c) { return s.find(c) != std::string_view::npos; }
#endif

bool looks_like_file_path(std::string_view token) {
    if (token.empty() || has_ch(token, ' ')) return false;
    if (token.starts_with("http://") || token.starts_with("https://")) return false;
    return has_ch(token, '/') || has_file_extension(token);
}

json extract_files(const context::LedgerItem& item) {
    json files = json::array();
    std::unordered_set<std::string> seen;
    const auto consider = [&](const std::string& tok) {
        if (looks_like_file_path(tok) && seen.insert(tok).second) files.push_back(tok);
    };
    for (const auto& anchor : item.anchors) consider(anchor);
    if (!item.scope.empty()) consider(item.scope);
    return files;
}

std::string primary_anchor(const context::LedgerItem& item) {
    if (!item.anchors.empty()) return item.anchors.front();
    if (!item.subject.empty()) return item.subject;
    return item.scope;
}

json ledger_entry_json(const context::LedgerItem& item) {
    json obj = {{"id", item.id},
                {"kind", context::ledger_kind_name(item.kind)},
                {"anchor", primary_anchor(item)},
                {"anchors", item.anchors},
                {"text", item.text},
                {"status", context::ledger_status_name(item.status)},
                {"valid_from", item.section_id},
                {"valid_until", item.t_invalid > 0 ? json(item.t_invalid) : json(nullptr)},
                {"superseded_by", item.superseded_by.empty() ? json(nullptr) : json(item.superseded_by)},
                {"files", extract_files(item)},
                {"section", item.section_id},
                {"pinned", item.pinned}};
    if (!item.scope.empty()) obj["scope"] = item.scope;
    if (!item.reason.empty()) obj["reason"] = item.reason;
    return obj;
}

struct ExportSession {
    std::string session_id;
    int64_t updated_at = 0;
    bool persisted = false;
    json entries = json::array();
};

json build_entries(const context::Ledger& ledger, std::string_view status_filter) {
    json entries = json::array();
    for (const auto& item : ledger.items()) {
        if (!status_filter.empty() && status_filter != context::ledger_status_name(item.status)) continue;
        entries.push_back(ledger_entry_json(item));
    }
    return entries;
}

}  // namespace

json export_ledger_json(const ContextHook* hook, bool include_persisted, std::string_view status_filter,
                        std::optional<uint64_t> tenant_filter) {
    if (!hook || !hook->enabled()) {
        return {{"api_version", "1"}, {"lookback_enabled", false}, {"sessions", json::array()}};
    }

    std::vector<ExportSession> collected;
    std::unordered_set<uint64_t> seen_fp;
    for (const auto& s : hook->store().ledger_sessions(tenant_filter)) {
        if (s.fingerprint != 0) seen_fp.insert(s.fingerprint);
        collected.push_back(
            {format_session_id(s.id, s.fingerprint), s.updated_epoch_s, false, build_entries(s.ledger, status_filter)});
    }
    if (include_persisted) {
        if (const auto persist = hook->store().persist_store(); persist && persist->active()) {
            for (const auto& p : persist->load_all_ledgers(tenant_filter)) {
                if (p.fingerprint != 0 && seen_fp.contains(p.fingerprint)) continue;
                collected.push_back({format_session_id(0, p.fingerprint), p.updated_epoch_s, true,
                                     build_entries(p.ledger, status_filter)});
            }
        }
    }
    std::sort(collected.begin(), collected.end(),
              [](const ExportSession& a, const ExportSession& b) { return a.updated_at > b.updated_at; });

    json sessions = json::array();
    for (auto& s : collected) {
        sessions.push_back({{"session_id", std::move(s.session_id)},
                            {"updated_at", s.updated_at},
                            {"persisted", s.persisted},
                            {"entries", std::move(s.entries)}});
    }
    return {{"api_version", "1"}, {"lookback_enabled", true}, {"sessions", std::move(sessions)}};
}

}  // namespace tona::server
