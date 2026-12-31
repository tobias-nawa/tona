// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The setup asks the cache rule for the same card, model file and agents again and again while a screen redraws and
// while memory_for_gb searches; the rule walks the free memory exactly and takes up to a second, so each answer is
// computed once per process. The key is every input the answer depends on: the model, the head, the agents, the
// request and the card as the engine's start has it with the rates of its kernels.
#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <tuple>

#include "core/setup/engine_memory.h"
#include "core/setup/q4_rule.h"

namespace tona::install {

using RuleKey = std::tuple<std::string, const void*, int, int64_t, bool, bool, bool, int, size_t, size_t, size_t,
                           size_t, double, double, double, size_t, std::string>;

inline RuleKey rule_key(const std::string& model, const void* curve, bool head, const CardTerms& t) {
    return {model,
            curve,
            t.limits.seqs,
            t.limits.max_ctx,
            head,
            t.limits.enable_mtp,
            t.limits.has_watchdog,
            static_cast<int>(t.limits.priority),
            t.limits.free_vram,
            t.limits.reserve_vram,
            t.limits.free_ram_bytes,
            t.limits.total_ram_bytes,
            t.device_bytes_per_s,
            t.read_bytes_per_s,
            t.copy_bytes_per_s,
            t.whole_card,
            engine_env_values()};
}

// The answer for `key`, from `compute` the first time
template <class Compute>
int64_t remembered(const RuleKey& key, Compute compute) {
    static std::mutex mu;
    static std::map<RuleKey, int64_t> answers;
    {
        const std::lock_guard<std::mutex> lock(mu);
        const auto it = answers.find(key);
        if (it != answers.end()) return it->second;
    }
    const int64_t v = compute();
    const std::lock_guard<std::mutex> lock(mu);
    answers.emplace(key, v);
    return v;
}

}  // namespace tona::install
