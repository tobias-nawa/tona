// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Model-derived VRAM and RAM footprint profiles for the installer modules (hip_gfx1200, cuda_nvidia).
// Replaces per-module hardcoded Coder constants (VRAM_BASE_GB=6.3, PIN_ALL_GB=31.6) with a single table keyed by
// catalog model ID, falling back to the Coder profile when a model ID is unknown.
#pragma once

#include <algorithm>
#include <string>
#include <string_view>

#include "core/plan.h"

namespace tona::install {

struct ModelMemoryProfile {
    const char* id;
    double vram_base_gb;     // dense weights + scratch + prefill workspace + checkpoint
    double vram_slot_gb;     // one expert slot across all MoE layers
    double vram_seq_gb;      // extra VRAM per parallel conversation beyond the first
    int min_slots;           // minimum expert slots (active experts per token)
    double experts_gb;       // total routed expert bytes in RAM
    double ram_overhead_gb;  // non-expert RAM overhead (OS/page cache/buffers)

    constexpr double pin_all_gb() const { return experts_gb + ram_overhead_gb; }
    constexpr double vram_min_gb(int seqs) const {
        return vram_base_gb + min_slots * vram_slot_gb + std::max(0, seqs - 1) * vram_seq_gb;
    }
};

// Default profile (Coder IQ1_M, measured with TONA_VRAM_LOG=1 and 2026-10-27-ram-limit.md).
inline constexpr ModelMemoryProfile kDefaultModelMemory = {"coder-iq1_m", 6.3, 0.0982, 0.422, 10, 25.2, 6.4};

inline constexpr ModelMemoryProfile kModelMemoryTable[] = {
    kDefaultModelMemory,
    {"ornith-1.5-35b-a3b", 3.6, 0.068, 0.35, 8, 18.6, 6.4},
    {"qwen4-35b-a3b", 4.6, 0.068, 0.35, 8, 18.1, 14.0},
    {"nemotron-bolt-74b-a9b-24gb", 5.8, 0.075, 0.40, 6, 20.4, 6.4},
    {"inkling-2-mini-iq3_s", 3.4, 0.055, 0.30, 8, 12.2, 6.4},
    {"bienenelfe-1.1-iq2_xs", 3.6, 0.045, 0.35, 6, 19.8, 6.4},
    {"bienenelfe-1.1-q4_k_m", 4.5, 0.085, 0.38, 6, 36.0, 6.4},
    {"ministral-3-14b", 8.5, 0.0, 0.50, 0, 0.0, 2.0},
    // Native CPU audio models (measured peak RSS in research/measurements/2026-12-08-audio-phase2-wer-xrt.md; 0 VRAM).
    {"parakeet-ultra", 0.0, 0.0, 0.0, 0, 0.0, 1.5},
    {"cohere-transcribe-2.0", 0.0, 0.0, 0.0, 0, 0.0, 2.8},
    {"nemotron-3-diarization", 0.0, 0.0, 0.0, 0, 0.0, 0.3},
    // Document reader on the CPU: 1.9 GB of weights plus working memory; the engine peak is not measured yet (#1552).
    {"mineru-2.5-pro", 0.0, 0.0, 0.0, 0, 0.0, 3.0},
};

inline const ModelMemoryProfile& model_memory_of(std::string_view model_id) {
    for (const auto& p : kModelMemoryTable)
        if (model_id == p.id) return p;
    return kDefaultModelMemory;
}

inline const ModelMemoryProfile& model_memory_of(const Settings& s) {
    if (!s.model.empty()) return model_memory_of(s.model);
    for (const std::string& id : s.models) {
        for (const auto& p : kModelMemoryTable)
            if (id == p.id) return p;
    }
    return kDefaultModelMemory;
}

}  // namespace tona::install
