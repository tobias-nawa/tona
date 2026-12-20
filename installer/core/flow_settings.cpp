// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The selection of the pages from the settings of an earlier setup (tona.conf).
#include <algorithm>

#include "core/flow.h"
#include "core/plan.h"

namespace tona::install {

namespace {

// True when a chosen model is offered for coding only: dropping the coding table would drop it
bool coding_only_models(const Selection& sel, const HwBudget& budget) {
    const std::vector<std::string> coding = fitting_models("coding", budget);
    for (const std::string& m : sel.models) {
        if (!contains(coding, m)) continue;
        bool elsewhere = false;
        for (const offer::Task& t : offer::tasks())
            elsewhere |= t.id != "coding" && contains(fitting_models(t.id, budget), m);
        if (!elsewhere) return true;
    }
    return false;
}

// The coding languages some chosen model has a measured verdict for
std::vector<std::string> verdict_languages(const std::vector<std::string>& models) {
    std::vector<std::string> out;
    for (const offer::Language& l : offer::languages())
        for (const std::string& m : models)
            if (const offer::ModelCard* c = offer::model_card(m); c && !contains(out, l.id))
                if (const offer::LanguageVerdict* v = c->verdict(l.id); v && v->level != offer::Level::Open)
                    out.push_back(l.id);
    return out;
}

}  // namespace

Selection selection_from_settings(const Settings& s, const HwBudget& budget) {
    Selection sel;
    FlowError err;
    NamedChoice named{.tasks = {}, .languages = s.languages, .models = models_of(s)};
    if (selection_from_names(named, budget, sel, err) && !sel.models.empty()) {
        sel.knowledge_languages = s.knowledge_languages;
        // The models name every task that offers one of them, but page 1 asked for coding only with a coding language:
        // no language is the answer "None"
        // A file from before TONA_LANGS knows no language either: page 1 shows "None" and no Coding table, unless a
        // chosen model serves coding alone; then the languages it has a verdict for are ticked, so page 1 shows what
        // made the table
        if (s.languages.empty() && contains(sel.tasks, "coding")) {
            if (s.languages_known || !coding_only_models(sel, budget))
                sel.tasks.erase(std::find(sel.tasks.begin(), sel.tasks.end(), "coding"));
            else
                sel.languages = verdict_languages(sel.models);
        }
        if (sel.knowledge_languages.empty() && contains(sel.tasks, "knowledge")) sel.knowledge_languages = {"en"};
        return sel;
    }
    return default_selection(budget);
}
Selection selection_from_settings(const Settings& s, const std::string& cls) {
    return selection_from_settings(s, budget_for_class(cls));
}
}  // namespace tona::install
