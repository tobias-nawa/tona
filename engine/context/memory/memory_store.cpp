// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_store.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <random>
#include <set>
#include <sstream>

#include "base/project_key.h"
#include "base/sha256.h"
#include "context/memory/memory_filters.h"
#include "context/private_file.h"
#include "context/text.h"

namespace tona::context {

namespace fs = std::filesystem;

namespace {

constexpr int kSchemaVersion = 1;
// How many hashes of erased texts a project keeps: one per deleted entry, the oldest go first.
constexpr size_t kMaxErased = 1000;
// Two entries of one kind with at least this share of their words in common are one statement said twice.
constexpr double kSameStatement = 0.6;
constexpr size_t kMinWordsToCompare = 3;
// A "forget that" names an entry when this share of the words is shared, and no other entry comes close.
constexpr double kForgetMatch = 0.3;
constexpr double kForgetMargin = 1.5;

std::string hex16(uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << v;
    return oss.str();
}

std::string lower_squeezed(const std::string& text) { return to_lower(squeeze_blanks(text)); }

std::string random_salt() {
    std::random_device rd;
    return hex16((static_cast<uint64_t>(rd()) << 32) ^ rd());
}

// Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm), so that no locale or gmtime is involved.
std::string iso_date(int64_t epoch_s) {
    int64_t z = epoch_s / 86400 + 719468;
    const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const int64_t doe = z - era * 146097;
    const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const int64_t mp = (5 * doy + 2) / 153;
    const int64_t d = doy - (153 * mp + 2) / 5 + 1;
    const int64_t m = mp < 10 ? mp + 3 : mp - 9;
    const int64_t y = yoe + era * 400 + (m <= 2 ? 1 : 0);
    char buf[16];
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02d", static_cast<int>(y), static_cast<int>(m), static_cast<int>(d));
    return buf;
}

double word_overlap(const std::string& a, const std::string& b) {
    const auto ta = terms(a);
    const auto tb = terms(b);
    const std::set<std::string> sa(ta.begin(), ta.end());
    const std::set<std::string> sb(tb.begin(), tb.end());
    if (sa.empty() || sb.empty() || (sa.size() < kMinWordsToCompare && sb.size() < kMinWordsToCompare)) return 0.0;
    size_t common = 0;
    for (const auto& w : sa) common += sb.contains(w);
    return static_cast<double>(common) / static_cast<double>(sa.size() + sb.size() - common);
}

json entry_json(const MemoryEntry& e) {
    return {{"id", e.id},
            {"kind", memory_kind_name(e.kind)},
            {"text", e.text},
            {"date", e.date},
            {"session", e.session},
            {"strength", memory_strength_name(e.strength)},
            {"status", memory_status_name(e.status)},
            {"replaced", e.replaced},
            {"superseded_by", e.superseded_by}};
}

bool entry_from_json(const json& j, MemoryEntry& e) {
    if (!j.is_object()) return false;
    e.id = j.value("id", "");
    e.text = j.value("text", "");
    e.date = j.value("date", "");
    e.session = j.value("session", "");
    e.replaced = j.value("replaced", "");
    e.superseded_by = j.value("superseded_by", "");
    return !e.id.empty() && parse_memory_kind(j.value("kind", ""), e.kind) &&
           parse_memory_strength(j.value("strength", "sure"), e.strength) &&
           parse_memory_status(j.value("status", ""), e.status);
}

std::string project_json(uint64_t tenant, const MemoryProject& p) {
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

bool parse_project(const std::string& raw, uint64_t tenant, const std::string& key, MemoryProject& out) {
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

StoreResult check_text(std::string& text) {
    text = squeeze_blanks(text);
    if (text.empty()) return StoreResult::Empty;
    if (has_hidden_chars(text)) return StoreResult::Hidden;
    if (text_too_long(text)) return StoreResult::TooLong;
    if (memory_text_has_secret(text)) return StoreResult::Secret;
    return StoreResult::Ok;
}

MemoryEntry* find_entry(MemoryProject& p, const std::string& id) {
    for (auto& e : p.entries)
        if (e.id == id) return &e;
    return nullptr;
}

void forget_text(MemoryProject& p, const std::string& text) {
    if (text.empty()) return;
    if (p.salt.empty()) p.salt = random_salt();
    p.erased.push_back(erased_hash(p.salt, text));
    if (p.erased.size() > kMaxErased) p.erased.erase(p.erased.begin(), p.erased.end() - kMaxErased);
}

bool erased_before(const MemoryProject& p, const std::string& text) {
    if (p.salt.empty() || p.erased.empty()) return false;
    const std::string h = erased_hash(p.salt, text);
    return std::find(p.erased.begin(), p.erased.end(), h) != p.erased.end();
}

void drop_hash(MemoryProject& p, const std::string& text) {
    if (p.salt.empty()) return;
    const std::string h = erased_hash(p.salt, text);
    p.erased.erase(std::remove(p.erased.begin(), p.erased.end(), h), p.erased.end());
}

// Room for one more entry: replaced ones go first, oldest first. Past the cap of noted entries the oldest noted goes.
bool make_room(MemoryProject& p, bool adding_noted) {
    if (adding_noted) {
        while (static_cast<size_t>(std::count_if(p.entries.begin(), p.entries.end(), [](const MemoryEntry& e) {
                   return e.strength == MemoryStrength::Noted && e.status == MemoryStatus::Active;
               })) >= kMemoryMaxNoted) {
            auto it = std::find_if(p.entries.begin(), p.entries.end(), [](const MemoryEntry& e) {
                return e.strength == MemoryStrength::Noted && e.status == MemoryStatus::Active;
            });
            forget_text(p, it->text);
            p.entries.erase(it);
        }
    }
    while (p.entries.size() >= kMemoryMaxEntries) {
        auto it = std::find_if(p.entries.begin(), p.entries.end(),
                               [](const MemoryEntry& e) { return e.status == MemoryStatus::Replaced; });
        if (it == p.entries.end()) return false;
        p.entries.erase(it);
    }
    return true;
}

}  // namespace

const char* store_result_reason(StoreResult r) {
    switch (r) {
        case StoreResult::Empty:
            return "empty";
        case StoreResult::TooLong:
            return "too_long";
        case StoreResult::Secret:
            return "secret";
        case StoreResult::Hidden:
            return "hidden_characters";
        case StoreResult::Erased:
            return "erased";
        case StoreResult::Full:
            return "full";
        case StoreResult::Disabled:
            return "disabled";
        case StoreResult::StillThere:
            return "folder_exists";
        case StoreResult::BadKey:
            return "bad_key";
        case StoreResult::NotFound:
            return "not_found";
        default:
            return "failed";
    }
}

std::string erased_hash(const std::string& salt, const std::string& text) {
    Sha256 sha;
    sha.update(salt);
    sha.update("\0", 1);
    sha.update(lower_squeezed(text));
    return sha256_hex(sha.finish()).substr(0, 16);
}

MemoryStore::MemoryStore(fs::path dir) : dir_(std::move(dir)) {}

std::string MemoryStore::today() const {
    if (today_) return today_();
    return iso_date(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
                        .count());
}

fs::path MemoryStore::file_for(uint64_t tenant, const std::string& key) const {
    return dir_ / (hex16(tenant) + "-" + key + ".json");
}

MemoryProject* MemoryStore::load_locked(uint64_t tenant, const std::string& key) const {
    if (!active() || !base::valid_project_key(key)) return nullptr;
    const Id id{tenant, key};
    if (auto it = cache_.find(id); it != cache_.end()) return it->second.loaded ? &it->second.project : nullptr;
    std::ifstream in(file_for(tenant, key), std::ios::binary);
    if (!in) return nullptr;
    const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    Slot slot;
    if (!parse_project(raw, tenant, key, slot.project)) return nullptr;
    slot.loaded = true;
    return &(cache_[id] = std::move(slot)).project;
}

StoreResult MemoryStore::save_locked(uint64_t tenant, MemoryProject& p) const {
    if (!make_private_dir(dir_)) return StoreResult::Failed;
    const std::string payload = project_json(tenant, p);
    if (payload.size() > kMemoryMaxFileBytes) return StoreResult::Full;
    if (!write_private_atomic(file_for(tenant, p.key), payload)) return StoreResult::Failed;
    Slot slot;
    slot.project = p;
    slot.loaded = true;
    cache_[{tenant, p.key}] = std::move(slot);
    return StoreResult::Ok;
}

std::optional<MemoryProject> MemoryStore::get(uint64_t tenant, const std::string& key) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const MemoryProject* p = load_locked(tenant, key);
    if (!p) return std::nullopt;
    return *p;
}

std::vector<MemoryProject> MemoryStore::list(uint64_t tenant) const {
    std::vector<MemoryProject> out;
    if (!active()) return out;
    const std::lock_guard<std::mutex> lock(mu_);
    std::error_code ec;
    const std::string prefix = hex16(tenant) + "-";
    for (const auto& de : fs::directory_iterator(dir_, ec)) {
        if (ec) break;
        const std::string name = de.path().filename().string();
        if (!name.starts_with(prefix) || de.path().extension() != ".json") continue;
        const std::string key = name.substr(prefix.size(), name.size() - prefix.size() - 5);
        if (const MemoryProject* p = load_locked(tenant, key)) out.push_back(*p);
    }
    std::sort(out.begin(), out.end(), [](const MemoryProject& a, const MemoryProject& b) { return a.key < b.key; });
    return out;
}

StoreResult MemoryStore::set_enabled(uint64_t tenant, const std::string& key, bool enabled, const ProjectLabel& label) {
    if (!base::valid_project_key(key)) return StoreResult::BadKey;
    if (!active()) return StoreResult::Failed;
    const bool follows_default = default_enabled(tenant);
    const std::lock_guard<std::mutex> lock(mu_);
    MemoryProject work;
    if (const MemoryProject* p = load_locked(tenant, key)) {
        work = *p;
    } else if (!enabled && !follows_default) {
        return StoreResult::Ok;  // off and never written: nothing to write (with the default on, "off" is a setting)
    }
    work.key = key;
    work.enabled = enabled;
    if (work.name.empty()) work.name = label.name;
    if (!label.path.empty()) work.path = label.path;
    if (work.salt.empty()) work.salt = random_salt();
    return save_locked(tenant, work);
}

StoreResult MemoryStore::add(uint64_t tenant, const std::string& key, const NewEntry& in, std::string* id) {
    const std::lock_guard<std::mutex> lock(mu_);
    const MemoryProject* cur = load_locked(tenant, key);
    if (!cur) return base::valid_project_key(key) ? StoreResult::NotFound : StoreResult::BadKey;
    if (!cur->enabled) return StoreResult::Disabled;
    NewEntry e = in;
    if (e.by_hand) e.strength = MemoryStrength::Sure;
    if (const StoreResult r = check_text(e.text); r != StoreResult::Ok) return r;
    MemoryProject work = *cur;
    if (erased_before(work, e.text)) {
        if (!e.by_hand) return StoreResult::Erased;
        drop_hash(work, e.text);
    }
    const std::string same = lower_squeezed(e.text);
    for (auto& old : work.entries) {
        if (old.status == MemoryStatus::Replaced || lower_squeezed(old.text) != same) continue;
        if (id) *id = old.id;
        // The same statement again, in another chat or by hand, makes a noted entry sure
        const bool again = old.strength == MemoryStrength::Noted &&
                           (e.strength == MemoryStrength::Sure || (!e.session.empty() && e.session != old.session));
        if (!again) return StoreResult::Ok;
        old.strength = MemoryStrength::Sure;
        return save_locked(tenant, work);
    }
    if (!make_room(work, e.strength == MemoryStrength::Noted)) return StoreResult::Full;
    MemoryEntry entry;
    entry.id = "M" + std::to_string(work.next_id++);
    entry.kind = e.kind;
    entry.text = e.text;
    entry.date = today();
    entry.session = e.session;
    entry.strength = e.strength;
    for (auto& old : work.entries) {
        if (old.status == MemoryStatus::Active && old.kind == entry.kind &&
            word_overlap(old.text, entry.text) >= kSameStatement) {
            old.status = MemoryStatus::Replaced;
            old.superseded_by = entry.id;
        }
    }
    work.entries.push_back(entry);
    if (const StoreResult r = save_locked(tenant, work); r != StoreResult::Ok) return r;
    if (id) *id = entry.id;
    return StoreResult::Ok;
}

StoreResult MemoryStore::edit(uint64_t tenant, const std::string& key, const std::string& id, const std::string& text) {
    const std::lock_guard<std::mutex> lock(mu_);
    const MemoryProject* cur = load_locked(tenant, key);
    if (!cur) return StoreResult::NotFound;
    std::string fresh = text;
    if (const StoreResult r = check_text(fresh); r != StoreResult::Ok) return r;
    MemoryProject work = *cur;
    MemoryEntry* e = find_entry(work, id);
    if (!e || e->status == MemoryStatus::Replaced) return StoreResult::NotFound;
    drop_hash(work, fresh);
    e->replaced = e->text;
    e->text = fresh;
    return save_locked(tenant, work);
}

StoreResult MemoryStore::make_sure(uint64_t tenant, const std::string& key, const std::string& id) {
    const std::lock_guard<std::mutex> lock(mu_);
    const MemoryProject* cur = load_locked(tenant, key);
    if (!cur) return StoreResult::NotFound;
    MemoryProject work = *cur;
    MemoryEntry* e = find_entry(work, id);
    if (!e || e->status == MemoryStatus::Replaced) return StoreResult::NotFound;
    e->strength = MemoryStrength::Sure;
    return save_locked(tenant, work);
}

std::string MemoryStore::forget_best(uint64_t tenant, const std::string& key, const std::string& words,
                                     const std::string& session) {
    std::string id;
    {
        const std::lock_guard<std::mutex> lock(mu_);
        const MemoryProject* cur = load_locked(tenant, key);
        if (!cur || !cur->enabled) return {};
        double best = 0.0, second = 0.0;
        const MemoryEntry* pick = nullptr;
        for (const auto& e : cur->entries) {
            if (e.status != MemoryStatus::Active) continue;
            // With no words the newest entry of this chat is meant (the entries are in the order they were made)
            const double score = words.empty() ? (!session.empty() && e.session == session ? 1.0 : 0.0)
                                               : word_overlap(e.text, words);
            if (score <= 0.0) continue;
            if (words.empty() || score > best) {
                second = words.empty() ? 0.0 : best;
                best = score;
                pick = &e;
            } else {
                second = std::max(second, score);
            }
        }
        // Unsure which one is meant (a weak match, or two that come close): change nothing
        if (!pick || (!words.empty() && (best < kForgetMatch || best < second * kForgetMargin))) return {};
        id = pick->id;
    }
    return erase(tenant, key, id) == StoreResult::Ok ? id : std::string{};
}

StoreResult MemoryStore::erase(uint64_t tenant, const std::string& key, const std::string& id) {
    const std::lock_guard<std::mutex> lock(mu_);
    const MemoryProject* cur = load_locked(tenant, key);
    if (!cur) return StoreResult::NotFound;
    MemoryProject work = *cur;
    if (!find_entry(work, id)) return StoreResult::NotFound;
    std::vector<MemoryEntry> kept;
    for (auto& e : work.entries) {
        if (e.id == id || e.superseded_by == id) {
            forget_text(work, e.text);
            forget_text(work, e.replaced);
        } else {
            kept.push_back(std::move(e));
        }
    }
    work.entries = std::move(kept);
    return save_locked(tenant, work);
}

StoreResult MemoryStore::erase_project(uint64_t tenant, const std::string& key) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (!base::valid_project_key(key)) return StoreResult::BadKey;
    if (!load_locked(tenant, key)) return StoreResult::NotFound;
    std::error_code ec;
    fs::remove(file_for(tenant, key), ec);
    fs::remove(file_for(tenant, key).string() + ".tmp", ec);
    cache_.erase({tenant, key});
    return StoreResult::Ok;
}

StoreResult MemoryStore::adopt(uint64_t tenant, const std::string& to, const std::string& from,
                               const std::function<bool(const std::string&)>& folder_exists) {
    const std::lock_guard<std::mutex> lock(mu_);
    const MemoryProject* dst = load_locked(tenant, to);
    const MemoryProject* src = load_locked(tenant, from);
    if (!dst || !src || to == from) return StoreResult::NotFound;
    if (!dst->enabled) return StoreResult::Disabled;
    if (src->path.empty() || folder_exists(src->path)) return StoreResult::StillThere;
    MemoryProject work = *dst;
    const MemoryProject old = *src;
    std::map<std::string, std::string> renamed;
    for (const auto& e : old.entries) {
        MemoryEntry n = e;
        n.id = "M" + std::to_string(work.next_id++);
        renamed[e.id] = n.id;
        work.entries.push_back(std::move(n));
    }
    for (auto& e : work.entries) {
        if (const auto it = renamed.find(e.superseded_by); it != renamed.end()) e.superseded_by = it->second;
    }
    if (work.entries.size() > kMemoryMaxEntries) return StoreResult::Full;
    if (const StoreResult r = save_locked(tenant, work); r != StoreResult::Ok) return r;
    std::error_code ec;
    fs::remove(file_for(tenant, from), ec);
    cache_.erase({tenant, from});
    return StoreResult::Ok;
}

bool MemoryStore::default_enabled(uint64_t tenant) const {
    const std::lock_guard<std::mutex> lock(mu_);
    if (!active()) return false;
    if (const auto it = defaults_.find(tenant); it != defaults_.end()) return it->second;
    std::ifstream in(dir_ / (hex16(tenant) + "-default.json"), std::ios::binary);
    bool on = false;
    if (in) {
        const std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const json doc = json::parse(raw, nullptr, false);
        on = doc.is_object() && doc.value("tenant_hash", "") == hex16(tenant) && doc.value("enabled", false);
    }
    return defaults_[tenant] = on;
}

StoreResult MemoryStore::set_default(uint64_t tenant, bool enabled) {
    if (!active()) return StoreResult::Failed;
    const std::lock_guard<std::mutex> lock(mu_);
    const json doc = {{"version", kSchemaVersion}, {"tenant_hash", hex16(tenant)}, {"enabled", enabled}};
    if (!make_private_dir(dir_) || !write_private_atomic(dir_ / (hex16(tenant) + "-default.json"), doc.dump()))
        return StoreResult::Failed;
    defaults_[tenant] = enabled;
    return StoreResult::Ok;
}

bool MemoryStore::effective_enabled(uint64_t tenant, const std::string& key) const {
    if (const auto p = get(tenant, key)) return p->enabled;
    return default_enabled(tenant);
}

StoreResult MemoryStore::note_done(uint64_t tenant, const std::string& key, const std::string& token) {
    const std::lock_guard<std::mutex> lock(mu_);
    const MemoryProject* cur = load_locked(tenant, key);
    if (!cur) return StoreResult::NotFound;
    MemoryProject work = *cur;
    forget_text(work, token);
    return save_locked(tenant, work);
}

bool MemoryStore::refuses(uint64_t tenant, const std::string& key, const std::string& text) const {
    const std::lock_guard<std::mutex> lock(mu_);
    const MemoryProject* p = load_locked(tenant, key);
    return p && erased_before(*p, text);
}

}  // namespace tona::context
