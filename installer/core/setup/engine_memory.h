// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The engine's plan (kv_engine_ctx) is a pure function of the fields below and of the process environment (the reserve
// and the priority are read from it). A screen asks for the same card again and again: the context search probes about
// ten requests, and every redraw and every change of another setting repeats them, so each answer is computed once per
// process, as the cache rule's answers are (rule_memory.h).
#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>

#include "core/plan.h"

namespace tona::install {

using EngineKey =
    std::tuple<std::string, std::string, std::string, std::string, std::string, double, double, double, double, double,
               double, double, double, int, int, int64_t, int64_t, int, bool, bool, bool, bool>;

inline EngineKey engine_key(const std::string& backend, const Settings& s, int64_t wanted, int64_t row_bytes,
                            int cuda_pass) {
    return {backend,        s.model,         s.drafter,       s.priority,      s.use,          s.ram_gb,
            s.vram_gb,      s.vram_total_gb, s.gpu_gbs,       s.host_link_gbs, s.vram_used_gb, s.vram_reserved_gb,
            s.ram_total_gb, s.ctx,           s.seqs,          wanted,          row_bytes,      cuda_pass,
            s.ctx_auto,     s.gpu_fp8,       s.vram_headless, s.vram_limit};
}

// The answer for `key`, and the bytes the start lacks, from `compute` (the plan without memory: it fills the second
// value) the first time
template <class Compute>
int64_t remembered_engine_ctx(const EngineKey& key, int64_t* host_short, Compute compute) {
    static std::mutex mu;
    static std::map<EngineKey, std::pair<int64_t, int64_t>> answers;
    {
        const std::lock_guard<std::mutex> lock(mu);
        const auto it = answers.find(key);
        if (it != answers.end()) {
            if (host_short) *host_short = it->second.second;
            return it->second.first;
        }
    }
    int64_t lacking = 0;
    const int64_t ctx = compute(&lacking);
    if (host_short) *host_short = lacking;
    const std::lock_guard<std::mutex> lock(mu);
    answers.emplace(key, std::pair{ctx, lacking});
    return ctx;
}

}  // namespace tona::install
