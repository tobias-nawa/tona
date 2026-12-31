// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The flow of the installer without a screen: which page follows which, what is pre-selected per task, language and
// hardware class, and what a choice means for the settings. The terminal pages (tui*.cpp) and the commands without a
// screen (cli.h) both call this, so a choice on a page and the same choice on the command line give the same plan.
#pragma once

#include <string>
#include <vector>

#include "core/hw.h"
#include "core/plan.h"
#include "core/ui/model_list.h"
#include "offer/offer.h"

namespace tona::install {

enum class Page { Machine, Tasks, Review };

struct KnowledgeLanguage {
    const char* id;
    const char* label;
    bool primary = true;  // shown in the default compact row; false sits under "+ More" unless auto-promoted
};
const std::vector<KnowledgeLanguage>& knowledge_languages();

// Continuous memory budget of a machine, used to compute per-model fit and task recommendations without fixed buckets.
struct HwBudget {
    double vram_gb = 0;        // largest discrete GPU VRAM (PC) or unified working set (Mac), in GiB
    double ram_gb = 0;         // total system RAM, in GiB
    bool one_memory = false;   // Apple Silicon unified memory
    bool has_gpu = false;      // false on a PC with no discrete GPU of known VRAM
    std::string backend = {};  // optional discrete backend ("hip", "cuda"); empty defaults to "hip"
};

HwBudget budget_of(const Hardware& h);
HwBudget budget_for_class(const std::string& cls);

struct HwMatch {
    std::string cls;      // id of a reference class of the offer data; empty if none matches
    bool exact = false;   // true only when the machine matches a measured/reference class
    bool no_gpu = false;  // a PC without a GPU of known memory size: no class, cls is empty
    HwBudget budget;      // continuous memory budget for model fit and recommendations
};

// Reference class match plus continuous memory budget. Never falls back to a larger class on undersized hardware.
// The class whose budget the machine reaches (match_hw_class from the budget alone)
HwMatch match_budget_class(const HwBudget& budget);
HwMatch match_hw_class(const Hardware& h);

// Honest continuous fit of a model on a hardware budget (never clamps TooLarge to Tight).
list::Fit model_fit(const offer::ModelCard& card, const HwBudget& budget);
// The same rule for a size in GB: the one place that decides whether a model fits a machine, used by the setup lists
// and by the control center, so a model marked as fitting in one fits in the other
list::Fit fit_of_size(double size_gb, const HwBudget& budget);
// Listed models that serve `task` and fit `budget` (never Fit::TooLarge), ranked best first.
std::vector<std::string> fitting_models(const std::string& task, const HwBudget& budget);
// One plain sentence when a machine with a known GPU or unified memory has no model that keeps a usable context
// (kContextUseful), with the memory that would do; empty when any model for coding or knowledge fits, and on a PC
// without a GPU of known memory size
std::string no_model_note(const HwBudget& budget);
// One plain sentence when only knowledge models fit (none for coding), with the memory that would do; empty otherwise
std::string no_coding_note(const HwBudget& budget);

// What the user chose. All ids are ids of the offer data; `models` is in the order of the offer (task order, the
// recommendation before the alternative), so the first one is the model the server starts with.
struct Selection {
    std::vector<std::string> tasks, languages, knowledge_languages, models;
};

bool contains(const std::vector<std::string>& v, const std::string& id);

// Coding and knowledge with their recommendations: what Enter on every page gives. The alternatives stay off.
Selection default_selection(const HwBudget& budget);
Selection default_selection(const std::string& cls);

// A task that is "coming" or unknown cannot be switched on (returns false). Switching a task on adds its
// recommendation, switching it off removes the models only that task offered.
bool toggle_task(Selection& sel, const std::string& task, const HwBudget& budget);
bool toggle_task(Selection& sel, const std::string& task, const std::string& cls);
void toggle_language(Selection& sel, const std::string& language);
void toggle_knowledge_language(Selection& sel, const std::string& language);
// Any listed catalog model can be switched on or off
bool toggle_model(Selection& sel, const std::string& model, const HwBudget& budget);
bool toggle_model(Selection& sel, const std::string& model, const std::string& cls);

struct TaskModels {
    const offer::Task* task = nullptr;
    const offer::Offer* offer = nullptr;  // optional reference-class offer metadata
    const offer::ModelCard* recommended = nullptr;
    const offer::ModelCard* alternative = nullptr;  // nullptr: none
};
// One entry per chosen task that has at least one fitting model on this budget
std::vector<TaskModels> task_models(const Selection& sel, const HwBudget& budget);
std::vector<TaskModels> task_models(const Selection& sel, const std::string& cls);

// Coding languages apply when coding is chosen
bool needs_languages(const Selection& sel);
Page next_page(Page from, const Selection& sel, bool show_machine = false);
Page prev_page(Page from, const Selection& sel, bool show_machine = false);
// The 2 setup pages in order (Machine is prepended only when a hardware warning exists)
std::vector<Page> page_order(const Selection& sel, bool show_machine = false);

// "2 / 3" for `page` in `order`; empty when the page is not in the order (a view of its own, such as the page for a
// machine without a supported card) or there is only one page, so no header says "3 / 2" or "1 / 1"
std::string page_counter(Page page, const std::vector<Page>& order);

// The model the server starts with: the first chosen one; empty if none is chosen
std::string primary_model(const Selection& sel);
// Default drafter of a model from the catalog (models.toml); hardware-aware overload disables DSpark on <=12 GB CUDA.
std::string default_drafter(const std::string& model);
std::string default_drafter(const std::string& model, const Settings& s);

// Per chosen language the model of the coding offer that is strongest for it
struct LanguageProposal {
    std::string language, model;
    offer::Level level = offer::Level::Open;
    offer::Basis basis = offer::Basis::None;
};
std::vector<LanguageProposal> language_proposals(const Selection& sel, const HwBudget& budget);
std::vector<LanguageProposal> language_proposals(const Selection& sel, const std::string& cls);

// The models the language page proposed, once each, in the order of the languages; the model page switches them on
std::vector<std::string> proposed_models(const Selection& sel, const HwBudget& budget);
std::vector<std::string> proposed_models(const Selection& sel, const std::string& cls);

// Models of the offer that are not chosen but strong in a chosen language where no chosen model is: the hint under
// the model list. Never switched on by itself, a model that large is the user's choice.
std::vector<std::string> models_to_consider(const Selection& sel, const HwBudget& budget);
std::vector<std::string> models_to_consider(const Selection& sel, const std::string& cls);

// The id of a model from what a user types: catalog id, card name ("coder"), or the start of an id; empty if unknown
std::string resolve_model(const std::string& name);

// Settings for a selection: model, models, drafter, languages
Settings apply_selection(Settings s, const Selection& sel);

// Comma separated ids; empty parts are dropped
std::vector<std::string> split_list(const std::string& csv);
std::string join_list(const std::vector<std::string>& v);

// A selection from names (command line)
struct NamedChoice {
    std::vector<std::string> tasks, languages, models;
};
struct FlowError {
    int code = 0;  // an ExitCode (exit_codes.h)
    std::string text;
};
// Nothing named: the default selection. Models named: they decide, and the tasks follow from them. Else the named
// tasks with their recommendations. False with `err` set if a name is unknown or a task is not available yet.
bool selection_from_names(const NamedChoice& in, const HwBudget& budget, Selection& out, FlowError& err);
bool selection_from_names(const NamedChoice& in, const std::string& cls, Selection& out, FlowError& err);

// The selection that belongs to settings (an existing configuration, or the defaults of a fresh machine): the models
// of the settings with the tasks that offer them. Falls back to the default selection if none of them is offered.
Selection selection_from_settings(const Settings& s, const HwBudget& budget);
Selection selection_from_settings(const Settings& s, const std::string& cls);

}  // namespace tona::install
