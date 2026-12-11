// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Neutral, data-driven model recommendations and Step 1 toggle-chip helpers for the 2-step `tona setup` flow.
// Every recommendation is derived from measured per-language/per-task scores and hardware fit in offer.json
// with zero hardcoded model IDs.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "core/flow.h"
#include "offer/offer.h"

namespace tona::install {

// Step 1 coding language toggle chips ("Python", "JS / TS", ..., "None").
struct CodingChip {
    const char* label;
    std::vector<const char*> lang_ids;  // empty for the virtual "None" chip
};

const std::vector<CodingChip>& coding_chips();
bool coding_chip_on(const Selection& sel, size_t chip_index);
void toggle_coding_chip(Selection& sel, size_t chip_index, const HwBudget& budget);

// Default spoken languages from a locale string (e.g. "de_DE.UTF-8", "pl_PL.UTF-8"): always includes "en",
// plus any supported language in knowledge_languages() matching the locale prefix (auto-promoted into Step 1).
std::vector<std::string> default_spoken_languages(const std::string& locale);
std::string system_locale();

// Indices into knowledge_languages() visible in Step 1: the 5 primary languages plus any active auto-promoted
// language when `expanded` is false, or all supported languages when `expanded` is true.
std::vector<size_t> visible_spoken_indices(const Selection& sel, bool expanded);

// Neutral knowledge quality helpers shared with core/flow.cpp.
bool has_spoken_strength(const offer::ModelCard& c);
double measured_knowledge_pct(const offer::ModelCard& c);

// Continuous desktop interference ("contention") score for a model on a machine budget.
// Returns 0.0 when the model fits with comfortable desktop headroom; grows with RAM pressure and spill.
double model_contention(const offer::ModelCard& card, const HwBudget& budget);

// One recommended (or optional narrow-margin specialist) model for Step 2.
struct SetupRec {
    std::string model_id;
    std::string reason;       // concise 1-line reason derived from offer.json
    bool preselected = true;  // true: [x] minimal covering set; false: [ ] optional specialist
};

// Symmetric per-requirement winner selection for Coding + Knowledge against an explicit card list (testable
// with synthetic catalogs) or the compiled offer catalog.
std::vector<SetupRec> recommend_for_setup(const Selection& sel, const HwBudget& budget,
                                          const std::vector<offer::ModelCard>& cards);
std::vector<SetupRec> recommend_for_setup(const Selection& sel, const HwBudget& budget);

// Apply `recommend_for_setup` to `sel.models` (keeping only pre-selected recommendations).
std::vector<std::string> recommended_model_ids(const Selection& sel, const HwBudget& budget);

// Automatic default speech-to-text model for a hardware budget and chosen spoken languages:
// returns "cohere-transcribe-2.0" when system RAM >= 24 GB and every selected spoken language is among
// Cohere's 14 supported languages, otherwise "parakeet-ultra" (740 MB, 25 EU languages).
std::string recommend_audio_model(const std::vector<std::string>& spoken_languages, const HwBudget& budget);

// Rank listed models not in `excluded_ids` for Step 2's "More models" list using the same top-band and
// contention formula as `recommend_for_setup`. Fitting models always precede TooLarge models.
std::vector<const offer::ModelCard*> rank_more_models(const Selection& sel, const HwBudget& budget,
                                                      const std::vector<std::string>& excluded_ids,
                                                      const std::vector<offer::ModelCard>& cards);
std::vector<const offer::ModelCard*> rank_more_models(const Selection& sel, const HwBudget& budget,
                                                      const std::vector<std::string>& excluded_ids);

}  // namespace tona::install
