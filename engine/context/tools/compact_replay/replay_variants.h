// The comparison variants of the replay rig: a harness-style compaction (one summary of the old history, written by
// the model when the window is nearly full) and observation masking (old tool results replaced by a stub).
#pragma once

#include "context/tools/compact_replay/replay_io.h"

namespace tona::replay {

struct VariantEvent {
    std::vector<Message> msgs;
    double stall_s = 0;  // model time spent on this compaction
    size_t tokens = 0;   // estimated prompt tokens after it
};

struct VariantConfig {
    size_t n_ctx = 0, overhead = 0, keep_tail = 20000;  // keep_tail: tokens of recent history kept verbatim
    double trigger = 0.9;
    int summary_tokens = 3000;
};

// Rolling summary the way OpenCode and Claude Code do it: when the history crosses the trigger, the model writes a
// summary of the old part (the previous summary plus everything after it), the last keep_tail tokens stay raw.
class HarnessSim {
public:
    HarnessSim(VariantConfig cfg, const ModelClient* model, context::TokenCounter count)
        : cfg_(cfg), model_(model), count_(std::move(count)) {}
    // Called at a request boundary with the full original history; true if a compaction ran (see event)
    bool step(const std::vector<Message>& hist);
    const VariantEvent& event() const { return ev_; }
    // The history as the harness would send it now
    std::vector<Message> current(const std::vector<Message>& hist) const;

private:
    size_t tokens_of(const std::vector<Message>& hist, size_t from, size_t to) const;
    VariantConfig cfg_;
    const ModelClient* model_;
    context::TokenCounter count_;
    std::string summary_;
    size_t cut_ = 0;
    VariantEvent ev_;
};

// Observation masking: when the history crosses the trigger, tool results older than the newest `keep_results` are
// replaced by "[output omitted]" until it fits in target_frac of the window. No model, the prefix changes.
std::vector<Message> mask_observations(const std::vector<Message>& hist, size_t keep_results, size_t budget_tokens,
                                       const context::TokenCounter& count);

}  // namespace tona::replay
