// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Data-driven model recommendations and Step 1 toggle-chip helpers for the 2-step `tona setup` flow.
// Every recommendation is derived from measured per-language/per-task results, speed and hardware fit in offer.json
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

// One recommended model for Step 2.
struct SetupRec {
    std::string model_id;
    std::string reason;       // concise 1-line reason: the task and the chosen languages it is the pick for
    bool preselected = true;  // always true: a recommendation is ticked
};

// One tested language of a model in the detail line of its row
struct LangTest {
    std::string label;     // "Python", "German"
    int pct = 0;           // share solved, answered or recognized
    bool chosen = false;   // one of the languages the user chose (green)
    bool distant = false;  // chosen and the model makes >= 4x the smoothed errors of the best model (red, marked)
};

// One row of a task table
struct RankedModel {
    const offer::ModelCard* card = nullptr;
    bool recommended = false;                  // ticked by default
    std::vector<std::string> recommended_for;  // labels of the chosen languages this model wins
    std::vector<LangTest> tests;               // every tested language, in the order of the test
    double speed = 0;                          // decode tok/s; for transcription the real-time factor
};

// The table of one task: the models that fit this machine, recommended ones first
struct TaskTable {
    std::string task;
    std::vector<RankedModel> rows;
    std::vector<std::string> untested;  // chosen languages no model of the table was tested in (labels)
};

// Ranks the fitting models of `task` per chosen language (ids of languages() for coding, of knowledge_languages()
// otherwise): score = Q * S^w * R, the best score in each language is recommended, several winners are all recommended
// and a model that wins several languages once. Nothing tested in any chosen language: the fastest model that fits
// the machine best wins. The speaker-label model is not part of any table.
TaskTable rank_task(const std::string& task, const std::vector<std::string>& languages, const HwBudget& budget,
                    const std::vector<offer::ModelCard>& cards);
// The tables of the chosen tasks (coding, knowledge) and of transcription (always, a recording needs a model)
std::vector<TaskTable> rank_tasks(const Selection& sel, const HwBudget& budget,
                                  const std::vector<offer::ModelCard>& cards);
std::vector<TaskTable> rank_tasks(const Selection& sel, const HwBudget& budget);

// The recommendation of every table of `sel.tasks`, once per model
std::vector<SetupRec> recommend_for_setup(const Selection& sel, const HwBudget& budget,
                                          const std::vector<offer::ModelCard>& cards);
std::vector<SetupRec> recommend_for_setup(const Selection& sel, const HwBudget& budget);

// Apply `recommend_for_setup` to `sel.models` (keeping only pre-selected recommendations).
std::vector<std::string> recommended_model_ids(const Selection& sel, const HwBudget& budget);

// True when `sel` has a model that turns a recording into text (not the speaker-label model)
bool audio_text_ticked(const Selection& sel);
// A recording needs a model for the text, and its speakers are named only with the speaker-label model: both are
// ticked when the model page is filled, also over the settings of an earlier setup that had neither. `recs` are the
// recommendations of the audio table.
void tick_audio_defaults(Selection& sel, const std::vector<SetupRec>& recs, const HwBudget& budget);
// An earlier setup that never offered the document reader chose nothing about it: its recommended model is ticked, as
// the audio model is ticked over settings that had none. Nothing changes when a reader is already ticked.
void tick_document_defaults(Selection& sel, const HwBudget& budget);
// The one rule for the document reader: ticked unless the user unticked it (`declined`, from the answer an earlier
// setup recorded or from the tick on page 2). Run after every change of the model list, in every path.
void settle_document_reader(Selection& sel, const HwBudget& budget, bool declined);
// The selection with the tasks that have a table on every page 2: audio to text and reading documents
Selection with_side_tasks(Selection sel);
// What the guided setup ticks on a first run before the user touches anything: coding with its recommended model, the
// spoken languages, and the audio defaults (knowledge stays off). The guided pages and `tona setup --yes` start from
// the same selection, so both install the same.
Selection guided_defaults(Selection sel, const HwBudget& budget);

// The model of the offer that adds speaker labels to a transcript; nullptr when the offer has none
const offer::ModelCard* speaker_label_model(const std::vector<offer::ModelCard>& cards);
const offer::ModelCard* speaker_label_model();

}  // namespace tona::install
