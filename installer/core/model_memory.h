// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Model-derived VRAM and RAM footprint profiles for the installer modules (hip_gfx1200, cuda_nvidia).
// Replaces per-module hardcoded Coder constants (VRAM_BASE_GB=6.3, PIN_ALL_GB=31.6) with a single table keyed by
// catalog model ID, falling back to the Coder profile when a model ID is unknown.
#pragma once

#include <algorithm>
#include <string>
#include <string_view>

#include "core/backend_types.h"
#include "core/memory/budget.h"
#include "core/plan.h"
#include "core/setup/ornith_geometry.h"
#include "models/qwen35moe/slot_state.h"

namespace tona::install {

// RAM the running server holds beside the pinned experts and the terms of budget.h: `held` of the engine's pin-budget
// line was 0.24 GB on the Coder and 0.12 GB on Bolt, and the anonymous memory after one answer 0.24 GB; the larger,
// rounded up (research/measurements/2026-12-24-ram-terms.md). The old 1.9 GB here was a remainder of the 31.6 GB at
// which the Coder first pinned fully in October, before the engine's terms were defined.
inline constexpr double kProcessRamGb = 0.3;

struct ModelMemoryProfile {
    const char* id;
    double vram_base_gb;  // dense weights + scratch + prefill workspace + checkpoint
    double vram_slot_gb;  // one expert slot across all MoE layers
    // Extra VRAM per parallel conversation beyond the first. 0 for a model with one slot on PC (Inkling, Ministral):
    // the other conversations wait parked in RAM, which the engine's stash term (prompt_reserve_gb) already holds
    double vram_seq_gb;
    int min_slots;            // minimum expert slots (active experts per token)
    double experts_gb;        // routed expert bytes of the file, the engine's all_expert_bytes (pinned together)
    double ram_extra_gb;      // RAM of the model beyond the engine's common terms (below), or all of it without experts
    double drafter_gb = 0.0;  // VRAM the start reserves for the --dflash drafter (Bolt: nh_draft_plan.h, tested)

    // What the engine keeps free beside pinned experts (core/memory/budget.h pin_budget_from_limit): headroom, the
    // minimum for stashed conversations and the page cache floor, taken from the engine's own definitions, plus the
    // process term measured at the start. A model without experts has only its own RAM.
    inline double ram_overhead_gb() const {
        if (experts_gb <= 0.0) return ram_extra_gb;
        return tona::backend::RAM_SLACK_GB + tona::backend::prompt_reserve_gb() + tona::backend::CACHE_MIN_GB +
               kProcessRamGb + ram_extra_gb;
    }
    inline double pin_all_gb() const { return experts_gb + ram_overhead_gb(); }
    constexpr double vram_min_gb(int seqs) const {
        return vram_base_gb + min_slots * vram_slot_gb + std::max(0, seqs - 1) * vram_seq_gb;
    }
};

// Default profile (Coder IQ1_M, measured with TONA_VRAM_LOG=1 and 2026-10-27-ram-limit.md). The experts are the bytes
// of the routed-expert tensors as the engine logs them ("all experts" in its pin-budget line): Coder 25.15, Bolt 17.05
// (equal to the sum over the file), Ornith 19.50 (0.5 GB below the file sum). Qwen4 (18.12) matches its log. Inkling
// and Bienenelfe are file sums, not yet read from an engine log.
inline constexpr ModelMemoryProfile kDefaultModelMemory = {"coder-iq1_m", 6.3, 0.0982, 0.422, 10, 25.15, 0.0};

inline constexpr ModelMemoryProfile kModelMemoryTable[] = {
    kDefaultModelMemory,
    {"ornith-1.5-35b-a3b", 3.6, 0.068, 0.35, 8, 19.50, 0.0},
    // Qwen4 pinned all 18.12 GB of experts at a limit of 23.0 GB in a real start: no extra beyond the common terms
    {"qwen4-35b-a3b", 4.6, 0.068, 0.35, 8, 18.12, 0.0},
    {"nemotron-bolt-74b-a9b-24gb", 5.8, 0.075, 0.0, 6, 17.05, 0.0, 0.99},  // one slot with its drafter (kv_rows.h)
    {"inkling-2-mini-iq3_s", 3.4, 0.055, 0.0, 8, 9.52, 0.0},
    {"bienenelfe-1.1-iq2_xs", 3.6, 0.045, 0.35, 6, 19.25, 0.0},
    {"bienenelfe-1.1-q4_k_m", 4.5, 0.085, 0.38, 6, 43.75, 0.0},
    {"ministral-3-14b", 8.5, 0.0, 0.0, 0, 0.0, 2.0},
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

// The profile of the settings' model; the drafter the engine reserves VRAM for counts into the base
inline ModelMemoryProfile model_memory_of(const Settings& s) {
    ModelMemoryProfile p = kDefaultModelMemory;
    if (!s.model.empty()) {
        p = model_memory_of(s.model);
    } else {
        for (const std::string& id : s.models) {
            const ModelMemoryProfile& m = model_memory_of(id);
            if (id == m.id) {
                p = m;
                break;
            }
        }
    }
    if (s.drafter == "dflash") p.vram_base_gb += p.drafter_gb;
    // HIP Mega commits only the state of a further conversation when it starts (lazy slots): the bytes of the buffers
    // the engine allocates for it, from the same list (models/qwen35moe/slot_state.h), not a measured figure
    if (s.backend == "hip" && s.model == "ornith-1.5-35b-a3b")
        p.vram_seq_gb = static_cast<double>(tona::qwen35moe::hip_slot_state_bytes(ornith_hparams(), tona::backend::BMAX,
                                                                                  s.drafter == "mtp")) /
                        1e9;
    return p;
}

}  // namespace tona::install
