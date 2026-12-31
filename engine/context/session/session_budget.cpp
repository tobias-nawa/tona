// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cctype>
#include <charconv>

#include "base/host_mem.h"
#include "context/session/persist.h"
#include "context/session/session.h"

namespace tona::context {

namespace {

// SplitMix64 finalizer (Steele et al., OOPSLA 2014) for full 64-bit avalanche on session fingerprints.
uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

uint64_t hash_u64(uint64_t val, uint64_t seed) {
    return hash64(std::string_view(reinterpret_cast<const char*>(&val), sizeof(val)), seed);
}

}  // namespace

size_t archive_cap_for_ram(uint64_t host_ram_bytes) {
    constexpr size_t kMinCap = size_t{4} << 20;   // 4 MiB floor for small 8 GB laptops
    constexpr size_t kMaxCap = size_t{32} << 20;  // 32 MiB ceiling for 64 GB+ workstations
    if (host_ram_bytes == 0) return size_t{8} << 20;
    const uint64_t scaled = host_ram_bytes / 1024ULL;
    const size_t clamped = static_cast<size_t>(std::min<uint64_t>(scaled, kMaxCap));
    return std::clamp(clamped, kMinCap, kMaxCap);
}

size_t default_archive_cap() { return archive_cap_for_ram(tona::base::total_ram_bytes()); }

size_t total_archive_cap_for_ram(uint64_t host_ram_bytes) {
    // 4x per-session budget bounds aggregate archive RAM across all 16-32 live sessions (32 MiB on 8 GB, 128 MiB max).
    constexpr size_t kSessionsFactor = 4;
    return archive_cap_for_ram(host_ram_bytes) * kSessionsFactor;
}

size_t default_total_archive_cap() { return total_archive_cap_for_ram(tona::base::total_ram_bytes()); }

size_t max_sessions_for_ram(uint64_t host_ram_bytes) {
    constexpr size_t kMinSessions = 16;  // 16 live sessions on 8-32 GB machines
    constexpr size_t kMaxSessions = 32;  // 32 live sessions on 64+ GB workstations
    if (host_ram_bytes == 0) return kMinSessions;
    const uint64_t ram_gb = host_ram_bytes / (1ULL << 30);
    const size_t scaled = static_cast<size_t>(std::min<uint64_t>(ram_gb / 2ULL, kMaxSessions));
    return std::clamp(scaled, kMinSessions, kMaxSessions);
}

size_t default_max_sessions() { return max_sessions_for_ram(tona::base::total_ram_bytes()); }

uint64_t keyed_session_fingerprint(uint64_t tenant_hash, std::string_view session_key) {
    if (session_key.empty()) return 0;
    uint64_t h = hash64("tona-keyed-session-v1");
    h = hash_u64(tenant_hash, h);
    h = hash64("\x1f", h);
    h = hash64(session_key, h);
    const uint64_t fp = mix64(h);
    return fp != 0 ? fp : 1;
}

uint64_t unscoped_session_fingerprint(uint64_t tenant_hash, const std::vector<Message>& msgs,
                                      const std::vector<uint64_t>& hashes) {
    if (hashes.empty()) return 0;
    const size_t body = body_start(msgs);
    // Require >= 3 body messages (e.g., user1 + assistant1 + user2/tool1) before assigning a disk fingerprint so a
    // 1-message starter prompt ("Hi") never resurrects another session's persisted ledger (#767).
    if (hashes.size() < body + 3) return 0;

    uint64_t h = hash64("tona-unscoped-session-v1");
    h = hash_u64(tenant_hash, h);
    const uint64_t ph = prefix_hash(hashes, body + 3);
    h = hash_u64(ph, h);
    const uint64_t fp = mix64(h);
    return fp != 0 ? fp : 1;
}

namespace {

int64_t session_epoch_now_s() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

struct SessionKey {
    uint64_t id = 0;
    uint64_t fp = 0;
    bool has_fp = false;
    bool valid = false;
};

SessionKey parse_session_key(std::string_view raw) {
    SessionKey k;
    if (raw.starts_with("session-")) {
        const std::string_view num = raw.substr(8);
        if (num.empty()) return k;
        const auto res = std::from_chars(num.data(), num.data() + num.size(), k.id);
        k.valid = (res.ec == std::errc{} && res.ptr == num.data() + num.size() && k.id > 0);
        return k;
    }
    if (raw.empty() || raw.size() > 16) return k;
    uint64_t v = 0;
    for (const char ch : raw) {
        uint64_t digit = 0;
        if (ch >= '0' && ch <= '9') {
            digit = static_cast<uint64_t>(ch - '0');
        } else if (ch >= 'a' && ch <= 'f') {
            digit = static_cast<uint64_t>(ch - 'a') + 10ULL;
        } else if (ch >= 'A' && ch <= 'F') {
            digit = static_cast<uint64_t>(ch - 'A') + 10ULL;
        } else {
            return k;
        }
        v = (v << 4) | digit;
    }
    k.fp = v;
    k.has_fp = true;
    k.valid = true;
    return k;
}

// Removes the lines of a text that contain `needle`
bool scrub_lines(std::string& text, const std::string& needle) {
    if (needle.empty() || !text.contains(needle)) return false;
    std::string out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        const std::string_view line = std::string_view(text).substr(pos, nl - pos);
        if (!line.contains(needle)) {
            out.append(line);
            if (nl < text.size()) out.push_back('\n');
        }
        pos = nl + 1;
    }
    text = std::move(out);
    return true;
}

// A search word that sits inside the erased text goes too (they only serve the search, so dropping one is safe)
void scrub_search_words(std::vector<std::string>& words, const std::string& needle) {
    if (needle.empty()) return;
    std::string low = needle;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::erase_if(words, [&](const std::string& w) {
        std::string lw = w;
        std::transform(lw.begin(), lw.end(), lw.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return low.contains(lw);
    });
}

void scrub_summaries(std::unordered_map<uint64_t, SectionSummary>& summaries, const std::string& needle) {
    for (auto& [key, sm] : summaries) {
        scrub_lines(sm.text, needle);
        scrub_search_words(sm.search_words, needle);
    }
}

MutateResult apply_ledger_action(Ledger& ledger, const std::string& item_id, LedgerAction action) {
    MutateResult res;
    res.session_found = true;
    if (!ledger.find(item_id)) return res;
    res.item_found = true;
    if (action == LedgerAction::Pin) {
        res.ok = ledger.set_pinned(item_id, true);
    } else if (action == LedgerAction::Unpin) {
        res.ok = ledger.set_pinned(item_id, false);
    } else {
        if (const LedgerItem* it = ledger.find(item_id)) res.erased = it->text;
        res.ok = ledger.forget_by_id(item_id);
    }
    if (const LedgerItem* updated = ledger.find(item_id)) res.item = *updated;
    return res;
}

MutateResult mutate_persisted_ledger(const PersistStore& persist, uint64_t fp, const std::string& item_id,
                                     LedgerAction action, std::optional<uint64_t> expected_tenant) {
    std::unordered_map<uint64_t, SectionSummary> summaries;
    Ledger ledger;
    uint64_t stored_tenant = 0;
    if (!persist.load(fp, summaries, ledger, expected_tenant, &stored_tenant)) return {};
    const MutateResult res = apply_ledger_action(ledger, item_id, action);
    if (res.ok) scrub_summaries(summaries, res.erased);
    if (res.ok) (void)persist.save(fp, summaries, ledger, session_epoch_now_s(), stored_tenant);
    return res;
}

}  // namespace

std::vector<LedgerSessionSnapshot> SessionStore::ledger_sessions(std::optional<uint64_t> tenant_filter) const {
    std::lock_guard lk(mu_);
    std::vector<LedgerSessionSnapshot> out;
    out.reserve(sessions_.size());
    for (const auto& s : sessions_) {
        if (tenant_filter.has_value() && s.tenant_hash != *tenant_filter) continue;
        out.push_back({s.id, s.fingerprint, s.updated_epoch_s, s.ledger});
    }
    std::sort(out.begin(), out.end(), [](const LedgerSessionSnapshot& a, const LedgerSessionSnapshot& b) {
        return a.updated_epoch_s > b.updated_epoch_s;
    });
    return out;
}

// The first chunk of an unfinished summary that holds the sentence (as written, or escaped in the model's JSON) is
// dropped with every later one, which keeps the order; the idle job summarizes them again.
void SessionStore::scrub_partials(Session& s, const std::string& needle) {
    if (needle.empty()) return;
    std::string escaped = json(needle).dump();
    escaped = escaped.substr(1, escaped.size() - 2);
    for (auto& [key, part] : s.partial) {
        for (size_t i = 0; i < part.raws.size(); i++) {
            if (part.raws[i].contains(needle) || part.raws[i].contains(escaped)) {
                part.raws.resize(i);
                break;
            }
        }
    }
}

// The archived original chat keeps what the client sent; the forgotten sentence is replaced there too, so recall
// cannot bring it back. What the client keeps in its own history is outside Lookback.
void SessionStore::scrub_archive(Session& s, const std::string& needle) {
    if (needle.empty() || !s.archive) return;
    auto copy = std::make_shared<std::vector<ArchiveEntry>>(*s.archive);
    for (auto& e : *copy) {
        scrub_lines(e.summary, needle);
        for (auto& m : e.msgs) {
            for (size_t at = m.content.find(needle); at != std::string::npos; at = m.content.find(needle, at)) {
                m.content.replace(at, needle.size(), "[forgotten]");
            }
        }
    }
    s.archive = std::move(copy);
}

MutateResult SessionStore::mutate_ledger_item(std::string_view session_id, const std::string& item_id,
                                              LedgerAction action, std::optional<uint64_t> expected_tenant) {
    const SessionKey key = parse_session_key(session_id);
    if (!key.valid || item_id.empty()) return {};
    std::lock_guard lk(mu_);
    for (auto& s : sessions_) {
        const bool match = key.has_fp ? (s.fingerprint == key.fp) : (s.id == key.id);
        if (!match) continue;
        if (expected_tenant.has_value() && s.tenant_hash != *expected_tenant) return {};
        const MutateResult res = apply_ledger_action(s.ledger, item_id, action);
        if (res.ok) {
            scrub_summaries(s.summaries, res.erased);
            scrub_archive(s, res.erased);
            scrub_partials(s, res.erased);
            s.frozen = Frozen{};
            s.recalled = Recalled{};
            s.updated_epoch_s = session_epoch_now_s();
            if (persist_ && persist_->active() && s.fingerprint != 0) {
                (void)persist_->save(s.fingerprint, s.summaries, s.ledger, s.updated_epoch_s, s.tenant_hash);
            }
        }
        return res;
    }
    if (key.has_fp && persist_ && persist_->active()) {
        return mutate_persisted_ledger(*persist_, key.fp, item_id, action, expected_tenant);
    }
    return {};
}

}  // namespace tona::context
