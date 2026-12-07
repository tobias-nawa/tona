// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Baseline compaction variants (client-side harness rolling summary and observation masking) for A/B replay (#74).
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "context/tools/compact_replay/replay_io.h"

namespace tona::replay {

struct HarnessConfig {
    size_t n_ctx = 131072;
    size_t overhead = 15000;
    double trigger = 0.75;
    size_t keep_tail = 8000;
    int summary_tokens = 1800;
};

struct VariantEvent {
    std::vector<Message> msgs;
    size_t tokens = 0;
    double stall_s = 0.0;
};

class HarnessSim {
public:
    HarnessSim(HarnessConfig cfg, context::TokenCounter count, ModelClient* model)
        : cfg_(cfg), count_(std::move(count)), model_(model) {}

    bool step(const std::vector<Message>& hist);
    const VariantEvent& last() const { return ev_; }

private:
    size_t tokens_of(const std::vector<Message>& hist, size_t from, size_t to) const;
    std::vector<Message> current(const std::vector<Message>& hist) const;

    HarnessConfig cfg_;
    context::TokenCounter count_;
    ModelClient* model_ = nullptr;
    size_t cut_ = 0;
    std::string summary_;
    VariantEvent ev_;
};

std::vector<Message> mask_observations(const std::vector<Message>& hist, size_t keep_results, size_t budget_tokens,
                                       const context::TokenCounter& count);

}  // namespace tona::replay
