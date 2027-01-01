// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/session/persist.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>

#include "base/lookback_paths.h"
#include "context/json_get.h"
#include "context/session/private_file.h"

namespace tona::context {

namespace fs = std::filesystem;

namespace {

constexpr int kSchemaVersion = 1;

int64_t unix_now_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string hex64(uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << v;
    return oss.str();
}

bool parse_hex64(std::string_view s, uint64_t& out) {
    if (s.empty() || s.size() > 16) return false;
    uint64_t v = 0;
    for (const char ch : s) {
        uint64_t digit = 0;
        if (ch >= '0' && ch <= '9') {
            digit = static_cast<uint64_t>(ch - '0');
        } else if (ch >= 'a' && ch <= 'f') {
            digit = static_cast<uint64_t>(ch - 'a') + 10ULL;
        } else if (ch >= 'A' && ch <= 'F') {
            digit = static_cast<uint64_t>(ch - 'A') + 10ULL;
        } else {
            return false;
        }
        v = (v << 4) | digit;
    }
    out = v;
    return true;
}

struct CacheFile {
    fs::path path;
    int64_t updated_s = 0;
    size_t bytes = 0;
};

int64_t read_updated_epoch(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return 0;
    std::string buf(256, '\0');
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    buf.resize(static_cast<size_t>(in.gcount()));
    size_t k = buf.find("\"updated_epoch_s\"");
    if (k == std::string::npos) {
        // The keys are sorted, so the stamp sits near the end behind the summaries and the ledger
        in.clear();
        in.seekg(0, std::ios::end);
        const std::streamoff size = in.tellg();
        in.seekg(std::max<std::streamoff>(0, size - 160));
        buf.assign(160, '\0');
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        buf.resize(static_cast<size_t>(in.gcount()));
        k = buf.find("\"updated_epoch_s\"");
        if (k == std::string::npos) return 0;
    }
    const size_t colon = buf.find(':', k);
    if (colon == std::string::npos) return 0;
    size_t i = colon + 1;
    while (i < buf.size() && (buf[i] == ' ' || buf[i] == '\t')) i++;
    int64_t val = 0;
    bool any = false;
    while (i < buf.size() && buf[i] >= '0' && buf[i] <= '9') {
        val = val * 10 + (buf[i] - '0');
        any = true;
        i++;
    }
    return any ? val : 0;
}

int64_t file_timestamp_s(const fs::path& p) {
    const int64_t recorded = read_updated_epoch(p);
    if (recorded > 0) return recorded;
    std::error_code ec;
    const auto ft = fs::last_write_time(p, ec);
    if (ec) return 0;
    const auto sctp = std::chrono::time_point_cast<std::chrono::seconds>(ft - fs::file_time_type::clock::now() +
                                                                         std::chrono::system_clock::now());
    return sctp.time_since_epoch().count();
}

std::unordered_map<uint64_t, SectionSummary> parse_persisted_summaries(const json& doc) {
    std::unordered_map<uint64_t, SectionSummary> out;
    if (!doc.contains("summaries") || !doc["summaries"].is_object()) return out;
    for (const auto& [hex_key, entry] : doc["summaries"].items()) {
        uint64_t key = 0;
        if (!parse_hex64(hex_key, key) || !entry.is_object()) continue;
        SectionSummary sm;
        sm.text = json_str(entry, "text");
        sm.tokens = json_int<size_t>(entry, "tokens", 0);
        sm.model = json_bool(entry, "model", false);
        sm.scope = json_str(entry, "scope");
        sm.model_id = json_str(entry, "model_id");
        if (entry.contains("search_words") && entry["search_words"].is_array()) {
            // A file that was edited or damaged cannot grow the index past what one section may hold
            for (const auto& w : entry["search_words"]) {
                if (!w.is_string() || sm.search_words.size() >= kMaxSummarySearchWords) continue;
                if (w.get<std::string>().size() <= kMaxSearchWordBytes) sm.search_words.push_back(w.get<std::string>());
            }
        }
        out[key] = std::move(sm);
    }
    return out;
}

}  // namespace

PersistStore::PersistStore(PersistConfig cfg) : cfg_(std::move(cfg)) {
    if (!cfg_.enabled) return;
    dir_ = cfg_.dir.empty() ? tona::base::lookback_cache_dir() : cfg_.dir;
}

fs::path PersistStore::file_for(uint64_t session_fp) const { return dir_ / (hex64(session_fp) + ".json"); }

bool PersistStore::ensure_dir() const { return active() && make_private_dir(dir_); }

namespace {

bool parse_tenant_hash(const json& doc, uint64_t& out) {
    out = 0;
    if (!doc.contains("tenant_hash")) return true;
    return doc["tenant_hash"].is_string() && parse_hex64(doc["tenant_hash"].get<std::string>(), out);
}

}  // namespace

bool PersistStore::load(uint64_t session_fp, std::unordered_map<uint64_t, SectionSummary>& summaries, Ledger& ledger,
                        std::optional<uint64_t> expected_tenant, uint64_t* out_tenant) const {
    if (!active()) return false;
    const fs::path path = file_for(session_fp);
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const json doc = json::parse(raw, nullptr, false);
    if (doc.is_discarded() || !doc.is_object() || json_int<int>(doc, "version", 0) != kSchemaVersion) return false;

    uint64_t stored_tenant = 0;
    if (!parse_tenant_hash(doc, stored_tenant)) return false;
    if (expected_tenant.has_value() && stored_tenant != *expected_tenant) return false;

    const int64_t updated = json_int<int64_t>(doc, "updated_epoch_s", 0);
    if (cfg_.max_age_s > 0 && updated > 0 && unix_now_s() - updated > cfg_.max_age_s) {
        std::error_code ec;
        fs::remove(path, ec);
        return false;
    }

    if (out_tenant) *out_tenant = stored_tenant;
    summaries = parse_persisted_summaries(doc);
    ledger = (doc.contains("ledger") && doc["ledger"].is_object()) ? Ledger::from_json(doc["ledger"]) : Ledger{};
    return true;
}

namespace {

bool read_persisted_ledger(const fs::path& path, int64_t now_s, int64_t max_age_s,
                           std::optional<uint64_t> expected_tenant, PersistedLedgerSession& out) {
    uint64_t fp = 0;
    if (!parse_hex64(path.stem().string(), fp)) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const json doc = json::parse(raw, nullptr, false);
    if (doc.is_discarded() || !doc.is_object() || json_int<int>(doc, "version", 0) != kSchemaVersion) return false;
    uint64_t stored_tenant = 0;
    if (!parse_tenant_hash(doc, stored_tenant)) return false;
    if (expected_tenant.has_value() && stored_tenant != *expected_tenant) return false;
    const int64_t updated = json_int<int64_t>(doc, "updated_epoch_s", 0);
    if (max_age_s > 0 && updated > 0 && now_s - updated > max_age_s) return false;
    out.fingerprint = fp;
    out.updated_epoch_s = updated > 0 ? updated : file_timestamp_s(path);
    out.ledger = (doc.contains("ledger") && doc["ledger"].is_object()) ? Ledger::from_json(doc["ledger"]) : Ledger{};
    return true;
}

}  // namespace

std::vector<PersistedLedgerSession> PersistStore::load_all_ledgers(std::optional<uint64_t> expected_tenant) const {
    std::vector<PersistedLedgerSession> out;
    if (!active()) return out;
    std::error_code ec;
    if (!fs::exists(dir_, ec)) return out;
    const int64_t now_s = unix_now_s();
    for (const auto& entry : fs::directory_iterator(dir_, ec)) {
        if (ec) break;
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry_ec || entry.path().extension() != ".json") continue;
        PersistedLedgerSession s;
        if (read_persisted_ledger(entry.path(), now_s, cfg_.max_age_s, expected_tenant, s)) out.push_back(std::move(s));
    }
    std::sort(out.begin(), out.end(), [](const PersistedLedgerSession& a, const PersistedLedgerSession& b) {
        return a.updated_epoch_s > b.updated_epoch_s;
    });
    return out;
}

bool PersistStore::save(uint64_t session_fp, const std::unordered_map<uint64_t, SectionSummary>& summaries,
                        const Ledger& ledger, int64_t now_epoch_s, uint64_t tenant_hash, uint64_t chat_tag) const {
    if (!ensure_dir()) return false;
    const int64_t ts = now_epoch_s > 0 ? now_epoch_s : unix_now_s();
    json sum_obj = json::object();
    for (const auto& [key, sm] : summaries) {
        json entry = {{"text", sm.text}, {"tokens", sm.tokens}, {"model", sm.model}, {"scope", sm.scope}};
        if (!sm.model_id.empty()) entry["model_id"] = sm.model_id;
        if (!sm.search_words.empty()) entry["search_words"] = sm.search_words;
        sum_obj[hex64(key)] = std::move(entry);
    }
    json doc = {{"version", kSchemaVersion},
                {"updated_epoch_s", ts},
                {"tenant_hash", hex64(tenant_hash)},
                {"summaries", std::move(sum_obj)},
                {"ledger", ledger.to_json()}};
    if (chat_tag != 0) doc["chat_tag"] = hex64(chat_tag);
    const std::string payload = doc.dump(-1, ' ', false, json::error_handler_t::replace);
    if (!write_private_atomic(file_for(session_fp), payload)) return false;
    (void)prune(ts);
    return true;
}

namespace {

bool remove_file(const fs::path& path) {
    std::error_code rm_ec;
    return fs::remove(path, rm_ec) && !rm_ec;
}

bool expired_file(int64_t max_age_s, int64_t now_s, int64_t updated_s) {
    return max_age_s > 0 && updated_s > 0 && now_s - updated_s > max_age_s;
}

size_t prune_lru(std::vector<CacheFile>& kept, size_t total_bytes, size_t max_bytes) {
    if (max_bytes == 0 || total_bytes <= max_bytes) return 0;
    std::sort(kept.begin(), kept.end(),
              [](const CacheFile& a, const CacheFile& b) { return a.updated_s < b.updated_s; });
    size_t removed = 0;
    for (const auto& f : kept) {
        if (total_bytes <= max_bytes) break;
        if (remove_file(f.path)) {
            total_bytes -= std::min(total_bytes, f.bytes);
            removed++;
        }
    }
    return removed;
}

}  // namespace

size_t PersistStore::prune(int64_t now_epoch_s) const {
    if (!active()) return 0;
    std::error_code ec;
    if (!fs::exists(dir_, ec)) return 0;
    const int64_t now_s = now_epoch_s > 0 ? now_epoch_s : unix_now_s();

    std::vector<CacheFile> kept;
    size_t total_bytes = 0;
    size_t removed = 0;
    for (const auto& entry : fs::directory_iterator(dir_, ec)) {
        if (ec) break;
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry_ec || entry.path().extension() != ".json") continue;
        const int64_t updated = file_timestamp_s(entry.path());
        const size_t bytes = static_cast<size_t>(entry.file_size(entry_ec));
        if (entry_ec) continue;
        if (expired_file(cfg_.max_age_s, now_s, updated)) {
            removed += remove_file(entry.path()) ? 1 : 0;
            continue;
        }
        kept.push_back({entry.path(), updated, bytes});
        total_bytes += bytes;
    }
    return removed + prune_lru(kept, total_bytes, cfg_.max_total_bytes);
}

namespace {

// True when the file at path is a Lookback file of this tenant (no tenant: any) that belongs to chat_tag (0 = any
// chat).
bool belongs_to_chat(const fs::path& path, std::optional<uint64_t> tenant_hash, uint64_t chat_tag) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const json doc = json::parse(raw, nullptr, false);
    if (doc.is_discarded() || !doc.is_object()) return false;
    uint64_t tenant = 0, tag = 0;
    if (!parse_tenant_hash(doc, tenant) || (tenant_hash && tenant != *tenant_hash)) return false;
    if (doc.contains("chat_tag") && doc["chat_tag"].is_string()) parse_hex64(doc["chat_tag"].get<std::string>(), tag);
    return chat_tag == 0 || tag == chat_tag;
}

}  // namespace

std::vector<uint64_t> PersistStore::erase_chat(std::optional<uint64_t> tenant_hash, uint64_t chat_tag) const {
    std::vector<uint64_t> gone;
    if (dir_.empty()) return gone;
    std::error_code ec;
    if (!fs::exists(dir_, ec)) return gone;
    for (const auto& entry : fs::directory_iterator(dir_, ec)) {
        if (ec) break;
        std::error_code entry_ec;
        uint64_t fp = 0;
        if (!entry.is_regular_file(entry_ec) || entry_ec || entry.path().extension() != ".json" ||
            !parse_hex64(entry.path().stem().string(), fp))
            continue;
        if (!belongs_to_chat(entry.path(), tenant_hash, chat_tag)) continue;
        if (fs::remove(entry.path(), entry_ec) && !entry_ec) gone.push_back(fp);
    }
    return gone;
}

size_t PersistStore::clear_all() const {
    if (dir_.empty()) return 0;
    std::error_code ec;
    if (!fs::exists(dir_, ec)) return 0;
    size_t removed = 0;
    for (const auto& entry : fs::directory_iterator(dir_, ec)) {
        if (ec) break;
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry_ec) continue;
        const auto ext = entry.path().extension();
        if (ext != ".json" && ext != ".tmp") continue;
        if (fs::remove(entry.path(), entry_ec) && !entry_ec) removed++;
    }
    return removed;
}

}  // namespace tona::context
