// The Models page as data: the cards of the offer as items of the shared list (core/model_list.h), with the words the
// page shows for them. The page itself is in view_models.cpp.
#include <algorithm>

#include "client/views/format.h"
#include "client/views/text.h"
#include "client/views/ui.h"

namespace tona::client {

namespace {

namespace li = install::list;

std::string join(const std::vector<std::string>& v) {
    std::string out;
    for (const std::string& s : v) out += (out.empty() ? "" : ", ") + s;
    return out;
}

// "40–76 tok/s" for an estimate, "96 tok/s" for a measurement, "≈96 tok/s" for another basis
std::string rate_text(const ModelCard& c) {
    if (c.decode_tok_s_hi > 0) return fdec(c.decode_tok_s, 0) + "–" + fdec(c.decode_tok_s_hi, 0) + " tok/s";
    if (c.decode_tok_s <= 0) return "";
    return std::string(c.speed_basis == Basis::Measured ? "" : "≈") + fdec(c.decode_tok_s, 0) + " tok/s";
}

std::string speed_sentence(const ModelCard& c) {
    if (c.decode_tok_s <= 0 && c.decode_tok_s_hi <= 0) return tr("card_speed_unknown");
    if (c.decode_tok_s_hi > 0)
        return fill(tr("card_speed_range"), fdec(c.decode_tok_s, 0) + "–" + fdec(c.decode_tok_s_hi, 0),
                    fctx(c.speed_context));
    const std::string unusual = c.speed_basis == Basis::Measured ? "" : ", " + basis_word(c.speed_basis);
    return fill(tr("card_speed_value"), fdec(c.decode_tok_s), fctx(c.speed_context)) + unusual;
}

std::string state_word(const ModelRow& r) {
    if (r.section == ModelRow::Section::Coming) return "";
    if (r.loaded) return "running";
    return r.section == ModelRow::Section::Installed ? "installed" : "download";
}

li::Item item_of(const UiState& s, const ModelRow& r, size_t index) {
    const ModelCard& c = *r.card;
    li::Item m;
    m.id = c.id.empty() ? "coming:" + c.name : c.id, m.name = c.name, m.purposes = c.tasks;
    m.recommended_for = c.recommended_for, m.alternative_for = c.alternative_for;
    m.status = c.coming ? li::Status::Coming : li::Status::Offered;
    m.size_gb = c.size_gb, m.speed = (c.decode_tok_s + c.decode_tok_s_hi) / (c.decode_tok_s_hi > 0 ? 2 : 1);
    m.speed_text = rate_text(c);
    m.fit = c.coming
                ? li::Fit::Vram
                : li::fit_for(c.size_gb, s.ram_total_gb, s.vram_total_gb, s.offer.fits_by_class, s.offer.fits_by_class);
    m.added = static_cast<int>(index), m.state = state_word(r);
    m.license = c.license.empty() ? "" : c.license + (c.license_checked ? "" : ", " + tr("card_license_unchecked"));
    if (c.coming) {
        m.why = c.note;
        return m;
    }
    m.why = c.strong.empty() ? "" : tr("card_good") + " " + join(c.strong);
    m.facts.push_back({tr("card_good"), c.strong.empty() ? tr("card_open") : join(c.strong), install::Role::Ok});
    m.facts.push_back({tr("card_weak"),
                       !c.weak.empty()       ? join(c.weak)
                       : c.weak_note.empty() ? tr("card_open")
                                             : c.weak_note,
                       install::Role::Tight});
    if (!c.open.empty()) m.facts.push_back({tr("card_open_langs"), join(c.open), install::Role::Dim});
    m.facts.push_back({tr("card_speed"), speed_sentence(c), install::Role::Plain});
    return m;
}

}  // namespace

li::ListInput model_list_input(const UiState& s, const std::vector<ModelRow>& rows) {
    li::ListInput in;
    in.boxes = false;
    for (size_t i = 0; i < s.offer.tasks.size(); i++) {
        const Task& t = s.offer.tasks[i];
        in.purposes.push_back({t.id, t.label, "", s.filter.task == 0 || s.filter.task == i + 1});
    }
    for (size_t i = 0; i < rows.size(); i++) in.items.push_back(item_of(s, rows[i], i));
    return in;
}

int models_list_width(const UiState& s) {
    return s.width >= kModelsPaneFrom ? std::clamp(s.width - 42, 80, 100) : s.width;
}

int models_list_rows(const UiState& s) {
    // the filter line, the head of the list, the action line, and at 80 columns the rule with three detail lines
    return std::max(3, s.height - 5 - 3 - (s.width >= kModelsPaneFrom ? 0 : 4));
}

std::vector<std::string> model_extra_lines(const ModelCard& c) {
    if (c.coming) return {};
    const std::string weak = !c.weak.empty() ? join(c.weak) : c.weak_note.empty() ? tr("card_open") : c.weak_note;
    const std::string license = c.license.empty() ? tr("card_open") : c.license;
    return {tr("card_weak") + " " + weak + " · " + speed_sentence(c),
            tr("card_license") + " " + license +
                (c.license_checked || c.license.empty() ? "" : ", " + tr("card_license_unchecked"))};
}

}  // namespace tona::client
