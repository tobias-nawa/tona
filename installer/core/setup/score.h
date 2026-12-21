// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Internal scoring of a model for a task in one language, shared by `recommend.cpp`:
//   score = Q * S^w * R
// Q is the error share of the best model divided by the error share of this model in that language, S the speed on this
// PC divided by the fastest model, R room on the machine (1 / (1 + contention)). The score only orders; it is never
// shown.
#pragma once

#include <string>
#include <vector>

#include "core/setup/recommend.h"

namespace tona::install::setup_detail {

// Physical memory reserves for the desktop contention term.
inline constexpr double kDesktopVramReserveGb =
    1.5;                                             // GB reserved for desktop compositor and KV cache on discrete GPUs
inline constexpr double kUnifiedKvOverheadGb = 1.5;  // GB runtime and KV headroom on unified memory
inline constexpr double kUnifiedGpuFraction = 0.78;  // macOS wired GPU pool fraction, matching budget_for_class
inline constexpr double kComfortContentionMax = 0.40;  // interference-free floor when spill == 0 (<= 40% unified RAM)

// Exponent w of the speed factor: how much waiting matters for the task.
inline constexpr double kCodingSpeedWeight = 0.5;         // an agent waits on every turn of a long session
inline constexpr double kKnowledgeSpeedWeight = 0.25;     // one answer is read while it appears
inline constexpr double kTranscriptionSpeedWeight = 0.1;  // a recording runs once, in the background
// Items per language of the multilingual knowledge suite (440 items for DE/EN/FR/ES, 550 with IT): the n of the
// smoothed error share (fails + 1) / (n + 2).
inline constexpr int kKnowledgeItemsPerLanguage = 110;
inline constexpr double kRedErrorFactor = 4.0;  // a chosen language is red from 4x the errors of the best model

// One tested language of a model for a task (coding: unsolved exercises, knowledge: wrong answers, transcription: WER)
struct LangResult {
    std::string id;     // "python", "de"
    std::string label;  // "Python", "German"
    int pct = 0;        // shown in the detail line (share solved, answered or recognized)
    double err = 1.0;   // smoothed error share, the Q of the score
};

std::string upper_ascii(std::string_view s);
// "German" for "de"; the code in capitals for a language without an English name
std::string english_label(const std::string& id);
double card_decode_tps(const offer::ModelCard& c);
// What the speed factor compares: decode tok/s, for transcription the real-time factor, for documents pages per minute
double task_speed(const offer::ModelCard& c, const std::string& task);
double speed_weight(const std::string& task);
// Every language of `task` this model was measured in; empty for an untested model
std::vector<LangResult> language_results(const offer::ModelCard& c, const std::string& task);
// True when a weakness remark of the card names this spoken language (the maker says it is poor there)
bool weak_in_language(const offer::ModelCard& c, const std::string& id);
// A transcription card without a WER is the speaker-label model (no recognition, its own row on the page)
bool is_speaker_label_model(const offer::ModelCard& c);

}  // namespace tona::install::setup_detail
