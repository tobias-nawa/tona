// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Session store for Lookback v2 (#74, #767). Tracks message hashes, stable sections, the typed Evergreen Ledger,
// section summaries, frozen prefix-cache-stable head, recalled block, and dropped-section archive. Sessions are
// strictly isolated by tenant_hash and optional explicit session_key; optional 0600 disk persistence stores ONLY
// compact Hash(section) -> SectionSummary + Ledger state (never raw conversation text).
#pragma once

#include <chrono>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "context/ledger.h"
#include "context/section.h"
#include "context/shape.h"

namespace tona::context {

class PersistStore;

// Rule 9 continuous formulas: per-session archive budget (clamp(ram / 1024, 4 MiB, 32 MiB)), global archive cap
// across all live sessions (4x per-session budget), and default live session cap (clamp(ram_gb / 2, 16, 32)).
size_t archive_cap_for_ram(uint64_t host_ram_bytes);
size_t default_archive_cap();
size_t total_archive_cap_for_ram(uint64_t host_ram_bytes);
size_t default_total_archive_cap();
size_t max_sessions_for_ram(uint64_t host_ram_bytes);
size_t default_max_sessions();

// Isolation scope for one Lookback session (#767).
// tenant_hash partitions both in-memory matching and disk persistence strictly by authenticated tenant/user.
// session_key (when non-empty) selects O(1) exact matching by (tenant_hash, session_key) instead of prefix overlap.
struct SessionScope {
    uint64_t tenant_hash = 0;
    std::string session_key;
};

uint64_t keyed_session_fingerprint(uint64_t tenant_hash, std::string_view session_key);
uint64_t unscoped_session_fingerprint(uint64_t tenant_hash, const std::vector<Message>& msgs,
                                      const std::vector<uint64_t>& hashes);

struct SectionSummary {
    std::string text;
    size_t tokens = 0;
    bool model = false;
    std::string scope;
    std::string model_id;
};

struct Frozen {
    size_t cut = 0;
    uint64_t prefix = 0;
    std::vector<Message> head;
    std::vector<uint64_t> keys;
    size_t head_tokens = 0;
    size_t built_n_ctx = 0;
    bool valid() const { return cut > 0; }
};

struct Recalled {
    std::vector<uint64_t> keys;
    std::string text;
    size_t tokens = 0;
};

struct ArchiveEntry {
    uint64_t key = 0;
    std::vector<Message> msgs;
    std::string summary;
    double score = 0.0;
    size_t chars = 0;
};

using TermIndex = std::unordered_map<uint64_t, std::vector<std::string>>;

struct Snapshot {
    uint64_t id = 0;
    std::vector<uint64_t> hashes;
    std::vector<size_t> tokens;
    std::vector<Section> sections;
    std::unordered_map<uint64_t, SectionSummary> summaries;
    std::unordered_set<uint64_t> extracted;
    Ledger ledger;
    Frozen frozen;
    Recalled recalled;
    ShapeState shape;
    std::shared_ptr<const TermIndex> terms;
    std::shared_ptr<const std::vector<ArchiveEntry>> archive;
};

struct SummaryWork {
    uint64_t session = 0;
    uint64_t key = 0;
    int section_id = 0;
    std::vector<Message> msgs;
    std::string ledger_listing;
    std::string previous;
    size_t tokens = 0;
    bool is_upgrade = false;
};

struct LedgerSessionSnapshot {
    uint64_t id = 0;
    uint64_t fingerprint = 0;
    int64_t updated_epoch_s = 0;
    Ledger ledger;
};

enum class LedgerAction { Pin, Unpin, Forget };

struct MutateResult {
    bool ok = false;
    bool session_found = false;
    bool item_found = false;
    LedgerItem item;
};

class SessionStore {
public:
    SessionStore(size_t max_sessions, size_t step_cap, size_t archive_chars = default_archive_cap(),
                 std::shared_ptr<PersistStore> persist = nullptr, size_t total_archive_chars = 0);
    // Non-copyable: keyed_ and by_id_ store SessionList::iterator into sessions_.
    SessionStore(const SessionStore&) = delete;
    SessionStore& operator=(const SessionStore&) = delete;

    // Registers or continues a session within `scope` and runs deterministic extraction on newly closed sections.
    Snapshot observe(const std::vector<Message>& msgs, const TokenCounter& count, const SessionScope& scope = {});
    // Installs a compacted frozen head if its cut and prefix hash still match the live session.
    bool set_frozen(uint64_t id, Frozen f);
    // Installs recalled archive text if the expected snapshot length and prefix hash still match the live session.
    bool set_recalled(uint64_t id, Recalled r, size_t expected_len, uint64_t expected_prefix);

    // Stores the prompt shape state (masked tool outputs, growth estimate, recall anchor) of the session.
    bool set_shape(uint64_t id, ShapeState st);

    // Returns the oldest closed section without a model/extractive summary in the most recent session.
    std::optional<SummaryWork> next_work() const;

    // Stores a section summary and applies the model's structured JSON diff to the session ledger.
    bool store_summary(uint64_t id, uint64_t key, SectionSummary sm, const std::string& raw_diff,
                       size_t ledger_cap = 8000);

    // Read-only snapshot of active sessions' ledgers (ordered most recently updated first).
    // When `tenant_filter` is set, returns only sessions owned by that tenant_hash.
    std::vector<LedgerSessionSnapshot> ledger_sessions(std::optional<uint64_t> tenant_filter = std::nullopt) const;
    // User-driven ledger mutation ("pin", "unpin", "forget") across live sessions and 0600 persisted sessions (#74).
    // When `expected_tenant` is set, rejects cross-tenant sessions as not found (never leaking existence).
    MutateResult mutate_ledger_item(std::string_view session_id, const std::string& item_id, LedgerAction action,
                                    std::optional<uint64_t> expected_tenant = std::nullopt);
    std::shared_ptr<PersistStore> persist_store() const { return persist_; }

    void clear();
    size_t sessions() const;
    size_t pending_sections() const;
    size_t max_sessions() const { return max_sessions_; }
    size_t archive_cap() const { return archive_cap_; }
    size_t total_archive_cap() const { return total_archive_cap_; }
    size_t total_archive_chars() const;

private:
    struct ScopedKey {
        uint64_t tenant_hash = 0;
        std::string session_key;
        bool operator==(const ScopedKey&) const = default;
    };

    struct ScopedKeyHash {
        size_t operator()(const ScopedKey& k) const noexcept {
            const uint64_t h = hash64(k.session_key, k.tenant_hash ^ 0x9e3779b97f4a7c15ULL);
            return static_cast<size_t>(h);
        }
    };

    struct Session {
        uint64_t id = 0;
        uint64_t tenant_hash = 0;
        std::string session_key;
        uint64_t fingerprint = 0;
        std::vector<Message> msgs;
        std::vector<uint64_t> hashes;
        std::vector<size_t> tokens;
        std::vector<Section> sections;
        std::unordered_map<uint64_t, SectionSummary> summaries;
        std::unordered_set<uint64_t> extracted;
        std::unordered_set<uint64_t> upgrade_attempted;
        Ledger ledger;
        Frozen frozen;
        Recalled recalled;
        ShapeState shape;
        std::shared_ptr<TermIndex> terms = std::make_shared<TermIndex>();
        std::shared_ptr<std::vector<ArchiveEntry>> archive = std::make_shared<std::vector<ArchiveEntry>>();
        size_t archive_chars = 0;
        std::chrono::steady_clock::time_point seen = std::chrono::steady_clock::now();
        int64_t updated_epoch_s = 0;
    };

    using SessionList = std::list<Session>;

    SessionList::iterator locate(const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes,
                                 const SessionScope& scope);
    void evict_oldest();
    void hydrate_if_ready(Session& s, const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes);
    void extend(Session& s, const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes,
                const TokenCounter& count);
    void archive_dropped(Session& s, size_t keep);
    void enforce_total_archive_cap(uint64_t active_id);
    void index_terms(Session& s);
    void prune_stale_terms(Session& s);
    void extract_closed(Session& s);

    size_t max_sessions_ = 16;
    size_t step_cap_ = 6000;
    size_t archive_cap_ = size_t{8} << 20;
    size_t total_archive_cap_ = size_t{32} << 20;
    std::shared_ptr<PersistStore> persist_;
    uint64_t next_id_ = 1;
    mutable std::mutex mu_;
    SessionList sessions_;
    std::unordered_map<ScopedKey, SessionList::iterator, ScopedKeyHash> keyed_;
    std::unordered_map<uint64_t, SessionList::iterator> by_id_;
};

static_assert(!std::is_copy_constructible_v<SessionStore>);
static_assert(!std::is_copy_assignable_v<SessionStore>);

}  // namespace tona::context
