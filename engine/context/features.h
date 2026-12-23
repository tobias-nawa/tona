// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-section ranking features computed from session messages and ledger invalidation state.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "context/section.h"

namespace tona::context {

struct SectionFeatures {
    double importance = 0.0;  // content type (user rule, decision, edit, error) + source weight
    double stale = 0.0;       // 1.0 when a ledger item from this section was superseded, or later edits/reversals
    double refetch = 0.0;     // share of bytes from cheap refetchable reads/listings
    double open = 0.0;        // unresolved error or open item
};

// What one section's messages say (paths, anchors, error and pass marks); a function of the messages alone
struct SectionScan {
    std::vector<std::string> read_paths;
    std::vector<std::string> edited_paths;
    std::unordered_set<std::string> reversal_anchors;
    std::unordered_set<std::string> done_anchors;
    bool error = false;
    bool passes = false;
    bool instruction = false;
    bool decision = false;
    bool edit = false;
    bool fixed = false;
    double refetchable = 0.0;
    double total = 0.0;
    std::vector<std::string> all_anchors;
};

// The scans of a session by section key (a hash of the section's messages, so a changed section has another key). A
// section is read once, not on every compaction; entries of sections that are gone are dropped after each use.
class ScanCache {
public:
    std::shared_ptr<const SectionScan> get(uint64_t key) const;
    void put(uint64_t key, std::shared_ptr<const SectionScan> scan);
    void keep_only(const std::unordered_set<uint64_t>& keys);

private:
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, std::shared_ptr<const SectionScan>> map_;
};

class HistoryIndex {
public:
    HistoryIndex(const std::vector<Message>& msgs, const std::vector<Section>& sections,
                 const std::unordered_set<int>& superseded_sections = {}, ScanCache* cache = nullptr);
    SectionFeatures features(size_t s) const;

private:
    double stale_of(size_t s) const;
    bool open_of(size_t s) const;

    static void scan_section(const std::vector<Message>& msgs, const Section& sec, SectionScan& p);
    std::vector<std::shared_ptr<const SectionScan>> per_;
    std::unordered_map<std::string, size_t> last_edit_;
    // The last section that holds each reversal anchor, and the last section whose checks pass: stale_of and open_of
    // ask "does a later section have it" and read these instead of walking every later section
    std::unordered_map<std::string, size_t> last_reversal_;
    size_t last_pass_ = 0;
    bool any_pass_ = false;
    std::unordered_set<int> superseded_sections_;
};

}  // namespace tona::context
