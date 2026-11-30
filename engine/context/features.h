// Per-section features of the ranking beyond relevance, age and trending. Each is computed from the messages alone,
// each is in [0,1], so the ablation can switch every one off by weight.
#pragma once

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "context/section.h"

namespace tona::context {

struct SectionFeatures {
    double importance = 0;  // content type (user instruction, decision, edit, fixed error > read, listing) and source
    double stale = 0;       // a later section overwrote what this one states (file edited later, value reversed)
    double refetch = 0;     // share of the section the agent can get again cheaply (file contents, listings)
    double open = 0;        // an error or an open item that no later section resolves
};

// What later sections do to earlier ones, built once per compaction over the whole history
class HistoryIndex {
public:
    HistoryIndex(const std::vector<Message>& msgs, const std::vector<Section>& sections);
    SectionFeatures features(size_t s) const;

private:
    double stale_of(size_t s) const;
    bool open_of(size_t s) const;
    struct PerSection {
        std::vector<std::string> read_paths, edited_paths, open_anchors;
        std::unordered_set<std::string> reversal_anchors;  // named by a reversal statement inside this section
        std::unordered_set<std::string> done_anchors;      // named next to "done", "fixed", "resolved"
        bool error = false, passes = false, instruction = false, decision = false, edit = false, fixed = false;
        double refetchable = 0, total = 0;
        std::vector<std::string> anchors;      // the first 40: what the ranking features look at
        std::vector<std::string> all_anchors;  // up to 400: what a later reversal statement is matched against
    };
    static void scan_section(const std::vector<Message>& msgs, const Section& sec, PerSection& p);
    std::vector<PerSection> per_;
    std::unordered_map<std::string, size_t> last_edit_;  // path -> newest section that edited it
};

}  // namespace tona::context
