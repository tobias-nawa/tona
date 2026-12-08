// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Session store for Lookback v2 (#74). Tracks message hashes, stable sections, the typed Evergreen Ledger,
// section summaries, frozen prefix-cache-stable head, recalled block, and dropped-section archive. Optional 0600 disk
// persistence stores ONLY compact Hash(section) -> SectionSummary + Ledger state (never raw conversation text).
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "context/ledger.h"
#include "context/section.h"

namespace tona::context {

class PersistStore;

// Rule 9 continuous formula: per-session archive budget derived from host RAM (clamp(ram / 1024, 4 MiB, 32 MiB)).
size_t archive_cap_for_ram(uint64_t host_ram_bytes);
size_t default_archive_cap();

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
                 std::shared_ptr<PersistStore> persist = nullptr);

    // Registers or continues a session and runs deterministic extraction on any newly closed sections.
    Snapshot observe(const std::vector<Message>& msgs, const TokenCounter& count);
    void set_frozen(uint64_t id, Frozen f);
    void set_recalled(uint64_t id, Recalled r);

    // Returns the oldest closed section without a model/extractive summary in the most recent session.
    std::optional<SummaryWork> next_work() const;

    // Stores a section summary and applies the model's structured JSON diff to the session ledger.
    bool store_summary(uint64_t id, uint64_t key, SectionSummary sm, const std::string& raw_diff,
                       size_t ledger_cap = 8000);

    // Read-only snapshot of every active session's ledger (ordered most recently updated first).
    std::vector<LedgerSessionSnapshot> ledger_sessions() const;
    // User-driven ledger mutation ("pin", "unpin", "forget") across live sessions and 0600 persisted sessions (#74).
    MutateResult mutate_ledger_item(std::string_view session_id, const std::string& item_id, LedgerAction action);
    std::shared_ptr<PersistStore> persist_store() const { return persist_; }

    void clear();
    size_t sessions() const;
    size_t pending_sections() const;
    size_t archive_cap() const { return archive_cap_; }

private:
    struct Session {
        uint64_t id = 0;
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
        std::shared_ptr<TermIndex> terms = std::make_shared<TermIndex>();
        std::shared_ptr<std::vector<ArchiveEntry>> archive = std::make_shared<std::vector<ArchiveEntry>>();
        std::chrono::steady_clock::time_point seen = std::chrono::steady_clock::now();
        int64_t updated_epoch_s = 0;
    };

    Session& locate(const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes);
    void extend(Session& s, const std::vector<Message>& msgs, const std::vector<uint64_t>& hashes,
                const TokenCounter& count);
    void archive_dropped(Session& s, size_t keep) const;
    void index_terms(Session& s);
    void extract_closed(Session& s);

    size_t max_sessions_ = 8;
    size_t step_cap_ = 6000;
    size_t archive_cap_ = size_t{8} << 20;
    std::shared_ptr<PersistStore> persist_;
    uint64_t next_id_ = 1;
    mutable std::mutex mu_;
    std::vector<Session> sessions_;
};

}  // namespace tona::context
