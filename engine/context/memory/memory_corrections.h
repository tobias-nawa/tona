// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Repeated-correction rule proposals for project memory (#1640): tracks direct user corrections per project and
// proposes a noted rule once the user corrects the same habit across multiple turns.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "context/memory/memory_thresholds.h"

namespace tona::context {

// A single correction may be a one-off fix; two corrections on the same subject signal a recurring preference worth
// proposing as a noted rule.
inline constexpr size_t kCorrectionRepeatThreshold = 2;
// Bounded number of projects tracked in RAM, matching kMaxConversations and kMaxSeenProjects in project_memory.cpp.
inline constexpr size_t kMaxCorrectionProjects = 256;
// Bounded pending corrections per project; oldest entries are evicted first to keep memory usage bounded.
inline constexpr size_t kMaxPendingCorrectionsPerProject = 64;
// Cosine similarity floor for matching paraphrased corrections, shared with kSameStatementCosine.
inline constexpr double kCorrectionSemanticCosine = kSameStatementCosine;

struct CorrectionCandidate {
    std::string text;     // cleaned, capitalized rule text to propose as Noted
    std::string session;  // conversation/session hash
    std::string chat;     // chat tag (may be empty)
};

class CorrectionTracker {
public:
    using SimilarityFn = std::function<double(std::string_view, std::string_view)>;

    // Inspects one user message (own sentences only) for direct corrections. Returns proposed rule texts once a
    // correction topic reaches kCorrectionRepeatThreshold turns, clearing the matched pending record.
    std::vector<std::string> observe(uint64_t tenant, const std::string& project_key, std::string_view message_content,
                                     const std::string& session, const std::string& chat,
                                     const SimilarityFn& semantic_sim = {});

    void erase_chat(std::optional<uint64_t> tenant, const std::string& chat);
    size_t pending_count(uint64_t tenant, const std::string& project_key) const;

private:
    struct PendingCorrection {
        CorrectionCandidate candidate;
        std::string normalized;
        std::vector<uint64_t> words;
        size_t count = 1;
        uint64_t last_seen = 0;
    };

    struct ProjectState {
        std::vector<PendingCorrection> pending;
        uint64_t last_used = 0;
    };

    using ProjectId = std::pair<uint64_t, std::string>;

    ProjectState& project_locked(const ProjectId& id);

    mutable std::mutex mu_;
    std::map<ProjectId, ProjectState> projects_;
    uint64_t tick_ = 0;
};

}  // namespace tona::context
