// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-section ranking features computed from session messages and ledger invalidation state.
#pragma once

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

class HistoryIndex {
public:
    HistoryIndex(const std::vector<Message>& msgs, const std::vector<Section>& sections,
                 const std::unordered_set<int>& superseded_sections = {});
    SectionFeatures features(size_t s) const;

private:
    double stale_of(size_t s) const;
    bool open_of(size_t s) const;

    struct PerSection {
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

    static void scan_section(const std::vector<Message>& msgs, const Section& sec, PerSection& p);
    std::vector<PerSection> per_;
    std::unordered_map<std::string, size_t> last_edit_;
    // The last section that holds each reversal anchor, and the last section whose checks pass: stale_of and open_of
    // ask "does a later section have it" and read these instead of walking every later section
    std::unordered_map<std::string, size_t> last_reversal_;
    size_t last_pass_ = 0;
    bool any_pass_ = false;
    std::unordered_set<int> superseded_sections_;
};

}  // namespace tona::context
