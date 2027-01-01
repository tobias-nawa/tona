// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Lightweight 0600 disk cache for Lookback v2 (#74). Stores ONLY compact Hash(section) -> SectionSummary + Ledger
// state (~40-60 KB/session), NEVER raw conversation transcripts, with 0700 dir / 0600 file permissions, no
// age limit (a coding session resumed after months keeps its summaries) and a 20 MiB total LRU cap.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <unordered_map>

#include "context/ledger/ledger.h"
#include "context/session/session.h"

namespace tona::context {

struct PersistConfig {
    bool enabled = true;
    std::filesystem::path dir;                          // empty -> default tona::base::lookback_cache_dir()
    int64_t max_age_s = 0;                              // 0: no age limit, only the size cap evicts
    size_t max_total_bytes = size_t{20} * 1024 * 1024;  // 20 MiB total LRU cap
};

struct PersistedLedgerSession {
    uint64_t fingerprint = 0;
    int64_t updated_epoch_s = 0;
    Ledger ledger;
};

class PersistStore {
public:
    explicit PersistStore(PersistConfig cfg = {});

    bool active() const { return cfg_.enabled && !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }

    // Loads persisted summaries and ledger for `session_fp`. When `expected_tenant` is set, rejects files owned by a
    // different tenant_hash. Returns false on miss, disabled, tenant mismatch, or corrupt file.
    bool load(uint64_t session_fp, std::unordered_map<uint64_t, SectionSummary>& summaries, Ledger& ledger,
              std::optional<uint64_t> expected_tenant = std::nullopt, uint64_t* out_tenant = nullptr) const;

    // Loads non-expired persisted ledgers in dir_ (for read-only inspection via /tona/v1/context/ledger).
    // When `expected_tenant` is set, includes only files owned by that tenant_hash.
    std::vector<PersistedLedgerSession> load_all_ledgers(std::optional<uint64_t> expected_tenant = std::nullopt) const;

    // Atomically persists compact summaries and ledger for `session_fp` with 0600 permissions and enforces TTL/LRU.
    // `chat_tag` (chat_tag.h, 0: none) is written so that deleting the chat can find the file.
    bool save(uint64_t session_fp, const std::unordered_map<uint64_t, SectionSummary>& summaries, const Ledger& ledger,
              int64_t now_epoch_s = 0, uint64_t tenant_hash = 0, uint64_t chat_tag = 0) const;

    // Deleting a chat: removes the files of `tenant_hash` that carry `chat_tag` (0: every file of the tenant) and
    // returns the fingerprints of the sessions they held.
    std::vector<uint64_t> erase_chat(std::optional<uint64_t> tenant_hash, uint64_t chat_tag) const;

    // Removes entries older than max_age_s and oldest entries above max_total_bytes. Returns number of files removed.
    size_t prune(int64_t now_epoch_s = 0) const;

    // Removes all Lookback cache files in dir_. Returns number of files removed.
    size_t clear_all() const;

    std::filesystem::path file_for(uint64_t session_fp) const;

private:
    bool ensure_dir() const;

    PersistConfig cfg_;
    std::filesystem::path dir_;
};

}  // namespace tona::context
