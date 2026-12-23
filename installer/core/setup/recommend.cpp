// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/recommend.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "core/catalog.h"
#include "core/setup/score.h"

namespace tona::install {

namespace {

using setup_detail::LangResult;

// What the ranking knows about one model of the table
struct Cand {
    const offer::ModelCard* card = nullptr;
    std::vector<LangResult> results;
    double speed_factor = 1.0;  // S^w
    double room = 1.0;          // R
    double speed = 0;
};

const LangResult* result_in(const Cand& c, const std::string& id) {
    for (const LangResult& r : c.results)
        if (r.id == id) return &r;
    return nullptr;
}

std::string language_label(const std::string& task, const std::string& id) {
    if (task == "coding") {
        for (const offer::Language& l : offer::languages())
            if (l.id == id) return l.label;
        return id;
    }
    return setup_detail::english_label(id);
}

std::vector<Cand> candidates(const std::string& task, const HwBudget& budget,
                             const std::vector<offer::ModelCard>& cards) {
    std::vector<Cand> out;
    for (const offer::ModelCard& c : cards) {
        if (!c.listed || !contains(c.tasks, task) || model_fit(c, budget) == list::Fit::TooLarge) continue;
        if (task == "transcription" && setup_detail::is_speaker_label_model(c)) continue;
        Cand cand;
        cand.card = &c;
        cand.results = setup_detail::language_results(c, task);
        cand.speed = setup_detail::task_speed(c, task);
        cand.room = 1.0 / (1.0 + model_contention(c, budget));
        out.push_back(std::move(cand));
    }
    return out;
}

// S^w with S = speed / fastest; a model without a measured speed counts as the slowest one that has one
void apply_speed(std::vector<Cand>& cands, const std::string& task) {
    double fastest = 0.0, slowest = 1e300;
    for (const Cand& c : cands) {
        fastest = std::max(fastest, c.speed);
        if (c.speed > 0.0) slowest = std::min(slowest, c.speed);
    }
    for (Cand& c : cands) {
        const double s = fastest <= 0.0 ? 1.0 : (c.speed > 0.0 ? c.speed : slowest) / fastest;
        c.speed_factor = std::pow(s, setup_detail::speed_weight(task));
    }
}

double best_error(const std::vector<Cand>& cands, const std::string& lang) {
    double best = 2.0;
    for (const Cand& c : cands)
        if (const LangResult* r = result_in(c, lang)) best = std::min(best, r->err);
    return best;
}

// The score of a candidate in one language; 0 when it was not tested there (it cannot win)
double score_of(const Cand& c, const std::string& lang, double best_err) {
    if (lang.empty()) return c.speed_factor * c.room;
    const LangResult* r = result_in(c, lang);
    return r ? (best_err / r->err) * c.speed_factor * c.room : 0.0;
}

size_t winner_of(const std::vector<Cand>& cands, const std::string& lang) {
    const double best_err = lang.empty() ? 1.0 : best_error(cands, lang);
    size_t best = 0;
    double best_score = -1.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const double s = score_of(cands[i], lang, best_err);
        const bool tie = std::abs(s - best_score) < 1e-9;
        if (s > best_score + 1e-9 || (tie && cands[i].card->size_bytes < cands[best].card->size_bytes))
            best = i, best_score = s;
    }
    return best;
}

std::vector<LangTest> tests_of(const Cand& c, const std::vector<Cand>& cands, const std::vector<std::string>& langs) {
    std::vector<LangTest> out;
    for (const LangResult& r : c.results) {
        const bool chosen = contains(langs, r.id);
        const bool distant = chosen && r.err >= setup_detail::kRedErrorFactor * best_error(cands, r.id) - 1e-9;
        out.push_back({r.label, r.pct, chosen, distant});
    }
    return out;
}

double best_score_of(const Cand& c, const std::vector<Cand>& cands, const std::vector<std::string>& langs) {
    double best = 0.0;
    for (const std::string& l : langs) best = std::max(best, score_of(c, l, best_error(cands, l)));
    return best;
}

// A recorder keeps to the languages its maker lists: a chosen language outside the list never picks it. Without a
// recorded list nothing is excluded.
bool supports_all(const offer::ModelCard& c, const std::vector<std::string>& languages) {
    return c.spoken.empty() ||
           std::all_of(languages.begin(), languages.end(), [&](const std::string& l) { return contains(c.spoken, l); });
}

void keep_supporting(std::vector<Cand>& cands, const std::vector<std::string>& languages) {
    std::vector<Cand> kept;
    for (Cand& c : cands)
        if (supports_all(*c.card, languages)) kept.push_back(std::move(c));
    if (!kept.empty()) cands = std::move(kept);
}

// Chosen languages no model was tested in go to `untested`; for a spoken language the maker's own statement (a weakness
// remark naming it) is the only thing that can still rule a model out. Returns the languages with a test.
std::vector<std::string> split_tested(const std::string& task, const std::vector<std::string>& languages,
                                      std::vector<Cand>& cands, std::vector<std::string>& untested) {
    std::vector<std::string> tested;
    for (const std::string& l : languages) {
        if (std::any_of(cands.begin(), cands.end(), [&](const Cand& c) { return result_in(c, l); })) {
            tested.push_back(l);
            continue;
        }
        untested.push_back(language_label(task, l));
        if (task == "coding") continue;
        std::vector<Cand> kept;
        for (Cand& c : cands)
            if (!setup_detail::weak_in_language(*c.card, l)) kept.push_back(std::move(c));
        if (!kept.empty()) cands = std::move(kept);
    }
    return tested;
}

// The winner of every tested language; with no test at all the fastest model that fits the room best
struct Winners {
    std::vector<std::vector<std::string>> wins;  // labels of the languages a candidate wins
    std::vector<bool> picked;
    std::vector<size_t>
        first_win;  // index of the first language it wins: the winners follow the order of the languages
};

Winners pick_winners(const std::string& task, const std::vector<Cand>& cands, const std::vector<std::string>& tested) {
    Winners w{std::vector<std::vector<std::string>>(cands.size()), std::vector<bool>(cands.size(), false),
              std::vector<size_t>(cands.size(), tested.size())};
    if (tested.empty()) w.picked[winner_of(cands, "")] = true;
    for (size_t k = 0; k < tested.size(); ++k) {
        const size_t i = winner_of(cands, tested[k]);
        w.picked[i] = true;
        w.first_win[i] = std::min(w.first_win[i], k);
        w.wins[i].push_back(language_label(task, tested[k]));
    }
    return w;
}

// Coding without a language chosen is the class's one recommended model (the first of the offer for this machine), not
// a winner per tested language
void pick_class_model(const std::string& task, const HwBudget& budget, const std::vector<Cand>& cands, Winners& w) {
    const std::vector<std::string> fit = fitting_models(task, budget);
    if (fit.empty()) return;
    const auto it = std::ranges::find_if(cands, [&](const Cand& c) { return c.card->id == fit.front(); });
    if (it == cands.end()) return;
    std::ranges::fill(w.picked, false);
    for (auto& labels : w.wins) labels.clear();
    const size_t i = static_cast<size_t>(it - cands.begin());
    w.picked[i] = true, w.first_win[i] = 0;
}

}  // namespace

TaskTable rank_task(const std::string& task, const std::vector<std::string>& chosen, const HwBudget& budget,
                    const std::vector<offer::ModelCard>& cards) {
    TaskTable table;
    table.task = task;
    std::vector<Cand> cands = candidates(task, budget, cards);
    if (cands.empty()) return table;
    apply_speed(cands, task);
    // No language chosen (a command line without languages): every language of the test counts
    std::vector<std::string> languages = chosen;
    if (languages.empty())
        for (const Cand& c : cands)
            for (const LangResult& r : c.results)
                if (!contains(languages, r.id)) languages.push_back(r.id);
    if (task == "transcription") keep_supporting(cands, languages);
    const std::vector<std::string> tested = split_tested(task, languages, cands, table.untested);
    Winners w = pick_winners(task, cands, tested);
    if (chosen.empty() && task == "coding") pick_class_model(task, budget, cands, w);
    std::vector<size_t> order(cands.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::vector<double> rank_score(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) rank_score[i] = best_score_of(cands[i], cands, tested);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (w.picked[a] != w.picked[b]) return static_cast<bool>(w.picked[a]);
        if (w.picked[a] && w.first_win[a] != w.first_win[b]) return w.first_win[a] < w.first_win[b];
        return rank_score[a] > rank_score[b] + 1e-9;
    });
    for (const size_t i : order)
        table.rows.push_back(
            {cands[i].card, w.picked[i], std::move(w.wins[i]), tests_of(cands[i], cands, tested), cands[i].speed});
    return table;
}

std::vector<TaskTable> rank_tasks(const Selection& sel, const HwBudget& budget,
                                  const std::vector<offer::ModelCard>& cards) {
    std::vector<TaskTable> out;
    if (contains(sel.tasks, "coding")) out.push_back(rank_task("coding", sel.languages, budget, cards));
    if (contains(sel.tasks, "knowledge") || (sel.tasks.empty() && !sel.knowledge_languages.empty()))
        out.push_back(rank_task("knowledge", sel.knowledge_languages, budget, cards));
    out.push_back(rank_task("transcription", sel.knowledge_languages, budget, cards));
    out.push_back(rank_task("documents", {}, budget, cards));
    return out;
}

std::vector<TaskTable> rank_tasks(const Selection& sel, const HwBudget& budget) {
    return rank_tasks(sel, budget, offer::model_cards());
}

namespace {

std::string reason_of(const std::string& task, const std::vector<std::string>& labels) {
    std::string domain = task == "coding"      ? "Coding"
                         : task == "knowledge" ? "Knowledge"
                         : task == "documents" ? "Reading documents"
                                               : "Transcription";
    std::string note;
    for (const std::string& l : labels) note += (note.empty() ? "" : ", ") + l;
    return note.empty() ? domain : std::format("{} ({})", domain, note);
}

void merge_rec(std::vector<SetupRec>& dst, const SetupRec& rec) {
    for (SetupRec& existing : dst) {
        if (existing.model_id != rec.model_id) continue;
        if (!existing.reason.contains(rec.reason)) existing.reason += " · " + rec.reason;
        return;
    }
    dst.push_back(rec);
}

}  // namespace

std::vector<SetupRec> recommend_for_setup(const Selection& sel, const HwBudget& budget,
                                          const std::vector<offer::ModelCard>& cards) {
    std::vector<SetupRec> out;
    for (const TaskTable& t : rank_tasks(sel, budget, cards)) {
        if ((t.task == "transcription" || t.task == "documents") && !contains(sel.tasks, t.task)) continue;
        for (const RankedModel& m : t.rows)
            if (m.recommended) merge_rec(out, {m.card->id, reason_of(t.task, m.recommended_for), true});
    }
    return out;
}

std::vector<SetupRec> recommend_for_setup(const Selection& sel, const HwBudget& budget) {
    return recommend_for_setup(sel, budget, offer::model_cards());
}

bool audio_text_ticked(const Selection& sel) {
    const offer::ModelCard* speaker = speaker_label_model();
    return std::ranges::any_of(
        sel.models, [&](const std::string& id) { return is_audio_model(id) && !(speaker && id == speaker->id); });
}

void tick_audio_defaults(Selection& sel, const std::vector<SetupRec>& recs, const HwBudget& budget) {
    const offer::ModelCard* speaker = speaker_label_model();
    if (!audio_text_ticked(sel))
        for (const SetupRec& r : recs)
            if (is_audio_model(r.model_id) && toggle_model(sel, r.model_id, budget)) break;
    const bool room = speaker && model_fit(*speaker, budget) != list::Fit::TooLarge;
    if (room && !contains(sel.models, speaker->id) && audio_text_ticked(sel)) toggle_model(sel, speaker->id, budget);
}

void tick_document_defaults(Selection& sel, const HwBudget& budget) {
    if (std::ranges::any_of(sel.models, [](const std::string& id) { return is_document_model(id); })) return;
    const auto ranked = rank_task("documents", {}, budget, offer::model_cards());
    for (const RankedModel& m : ranked.rows)
        if (m.recommended && toggle_model(sel, m.card->id, budget)) return;
}

void settle_document_reader(Selection& sel, const HwBudget& budget, bool declined) {
    if (!declined) return tick_document_defaults(sel, budget);
    std::erase_if(sel.models, [](const std::string& id) { return is_document_model(id); });
}

Selection with_side_tasks(Selection sel) {
    // The audio table and the document reader are always there, each with one model ticked on every class it fits
    for (const char* task : {"transcription", "documents"})
        if (!contains(sel.tasks, task)) sel.tasks.emplace_back(task);
    return sel;
}

Selection guided_defaults(Selection sel, const HwBudget& budget) {
    if (sel.tasks.empty()) return sel;  // a platform whose model is not in the offer data keeps what its module says
    // A first run starts with coding (its recommended model), the audio defaults below and the document reader;
    // knowledge is the user's choice. The spoken languages stay ticked: the recording model is ranked by them.
    const std::vector<std::string> spoken = sel.knowledge_languages;
    if (contains(sel.tasks, "knowledge")) toggle_task(sel, "knowledge", budget);
    sel.knowledge_languages = spoken.empty() ? std::vector<std::string>{"en"} : spoken;
    // A recording needs a model whatever was chosen on page 1: the audio table is always there with one model ticked
    const std::vector<SetupRec> recs = recommend_for_setup(with_side_tasks(sel), budget);
    sel.models.clear();
    for (const SetupRec& r : recs)
        if (r.preselected) sel.models.push_back(r.model_id);
    if (sel.models.empty() && !recs.empty()) sel.models.push_back(recs.front().model_id);
    tick_audio_defaults(sel, recs, budget);
    return sel;
}

std::vector<std::string> recommended_model_ids(const Selection& sel, const HwBudget& budget) {
    std::vector<std::string> out;
    for (const SetupRec& r : recommend_for_setup(sel, budget))
        if (r.preselected) out.push_back(r.model_id);
    return out;
}

const offer::ModelCard* speaker_label_model(const std::vector<offer::ModelCard>& cards) {
    for (const offer::ModelCard& c : cards)
        if (c.listed && setup_detail::is_speaker_label_model(c)) return &c;
    return nullptr;
}

const offer::ModelCard* speaker_label_model() { return speaker_label_model(offer::model_cards()); }

}  // namespace tona::install
