// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/offer.h"

#include <algorithm>

#include "client/views/text.h"
#include "core/flow.h"
#include "core/hw.h"
#include "core/module.h"
#include "core/space.h"

namespace tona::client {

const ModelCard* Offer::find(const std::string& id) const {
    for (const ModelCard& c : cards)
        if (!c.id.empty() && c.id == id) return &c;
    return nullptr;
}

const ModelCard* Offer::find_by_name(const std::string& name) const {
    for (const ModelCard& c : cards)
        if (c.name == name || std::find(c.aliases.begin(), c.aliases.end(), name) != c.aliases.end()) return &c;
    return nullptr;
}

namespace {

constexpr uint32_t kSpeedContext = 16384;

std::string language_label(const std::string& id) {
    for (const offer::Language& l : offer::languages())
        if (l.id == id) return l.label;
    return id;
}

// The tasks a model serves (from its card, falling back to reference-class offers)
std::vector<std::string> tasks_of(const offer::ModelCard& m) {
    if (!m.tasks.empty()) return m.tasks;
    std::vector<std::string> out;
    for (const offer::Offer& o : offer::offers())
        if ((o.recommended == m.id || o.alternative == m.id) && std::find(out.begin(), out.end(), o.task) == out.end())
            out.push_back(o.task);
    return out;
}

// What the model downloads, its drafter included: the figure the setup list, the plan and the download use
// (install::model_bytes). A card without a catalog entry keeps the size of its pinned files.
double download_gb(const offer::ModelCard& m) {
    const uint64_t bytes = install::model_bytes(m.id);
    return bytes > 0 ? static_cast<double>(bytes) / 1e9 : m.size_gb();
}

ModelCard card_from(const offer::ModelCard& m) {
    ModelCard c;
    c.id = m.id, c.name = m.name, c.aliases = m.aliases, c.size_gb = download_gb(m), c.tasks = tasks_of(m);
    for (const offer::Offer& o : offer::offers()) {
        auto& list = o.recommended == m.id ? c.recommended_for : c.alternative_for;
        if ((o.recommended == m.id || o.alternative == m.id) &&
            std::find(list.begin(), list.end(), o.task) == list.end())
            list.push_back(o.task);
    }
    bool any_open = false;
    for (const offer::LanguageVerdict& v : m.languages) {
        if (v.level == offer::Level::Strong) c.strong.push_back(language_label(v.language));
        if (v.level == offer::Level::Weak) c.weak.push_back(language_label(v.language));
        if (v.level == offer::Level::Open) c.open.push_back(language_label(v.language)), any_open = true;
    }
    if (any_open) c.weak_note = tr("card_open");
    if (!m.rates.empty()) {
        // The same point as the installer's list (a coding agent works with about 16K in the window), so both
        // programs show one number per model, and the context is named next to it.
        const offer::Rate& r = *m.rate_at(kSpeedContext);
        c.decode_tok_s = r.decode_tps.value_or(0), c.speed_basis = r.basis, c.source = r.source;
        c.speed_context = r.context_tokens;
    }
    if (m.char_error_pct) c.char_error_pct = *m.char_error_pct;
    c.license = m.license.text, c.license_checked = m.license.verified;
    c.license_name = m.license.name, c.license_url = m.license.url, c.license_note = m.license.licence_note;
    c.policy_name = m.license.policy_name, c.policy_url = m.license.policy_url;
    c.policy_sha256 = m.license.policy_sha256, c.policy_read = m.license.policy_read;
    return c;
}

void update_card_ranks(ModelCard& c, const install::HwBudget& budget) {
    c.recommended_for.clear(), c.alternative_for.clear();
    for (const offer::Task& t : offer::active_tasks()) {
        const std::vector<std::string> fit = install::fitting_models(t.id, budget);
        if (!fit.empty() && fit.front() == c.id)
            c.recommended_for.push_back(t.id);
        else if (fit.size() > 1 && fit[1] == c.id)
            c.alternative_for.push_back(t.id);
    }
}

// Rank and estimate the offer for this machine's hardware without hiding larger models (rendered as TooLarge in UI)
void apply_hw_class(const install::Hardware& h, Offer& o) {
    const install::HwBudget budget = install::budget_of(h);
    const install::Module* module = install::find_module(h);
    const install::Settings settings = module ? module->recommend(h) : install::Settings{};
    o.fits_by_class = h.os == "macos";
    for (ModelCard& c : o.cards) {
        if (c.coming) continue;
        update_card_ranks(c, budget);
        const install::Estimate e = module ? module->estimate(h, settings, c.id) : install::Estimate{};
        if (e.decode.hi > 0) {
            c.decode_tok_s = e.decode.lo, c.decode_tok_s_hi = e.decode.hi;
            c.speed_context = e.context_tokens, c.speed_basis = Basis::Provisional;
        } else {
            c.decode_tok_s = 0, c.decode_tok_s_hi = 0, c.speed_basis = Basis::None;
        }
    }
}

}  // namespace

Offer build_offer(const install::Hardware* h) {
    Offer o;
    for (const offer::Task& t : offer::active_tasks()) {
        o.tasks.push_back({t.id, t.label, !t.available});
        if (t.available) continue;
        // A task without a model is announced, never hidden: one "coming" row with the note of the data
        ModelCard c;
        c.name = t.label, c.coming = true, c.note = t.coming_note, c.tasks = {t.id};
        o.cards.push_back(c);
    }
    for (const offer::ModelCard& m : offer::model_cards())
        if (m.listed) o.cards.push_back(card_from(m));
    if (h) apply_hw_class(*h, o);
    return o;
}

Offer build_offer() {
    // once per program: the hardware does not change while `tona` runs (the folder only sets where free space is read)
    static const install::Hardware h = install::detect(".");
    return build_offer(&h);
}

std::string model_label(const Offer& offer, const std::string& id) {
    const ModelCard* c = offer.find(id);
    return c && !c->name.empty() ? c->name + " (" + id + ")" : id;
}

bool card_strong_in(const ModelCard& c, const std::string& language) {
    return std::find(c.strong.begin(), c.strong.end(), language) != c.strong.end();
}

}  // namespace tona::client
