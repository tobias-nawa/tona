// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Models page as data: the cards of the offer as items of the shared list (core/model_list.h), with the words the
// page shows for them. The page itself is in view_models.cpp.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>

#include "client/views/format.h"
#include "client/views/text.h"
#include "client/views/ui.h"
#include "offer/offer.h"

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

// The target of a switch says "loading N%" as the Start page does, not "active" or "installed"
std::string state_word(const UiState& s, const ModelRow& r) {
    if (r.section == ModelRow::Section::Coming) return "";
    if (!s.switching_to.empty() && r.card->id == s.switching_to)
        return tr("status_loading") + " " + std::format("{:.0f}%", 100 * s.server.load_fraction());
    if (r.loaded) return "running";
    return r.section == ModelRow::Section::Installed ? "installed" : tr("row_to_download");
}

std::string needs_gb_text(double size_gb, bool one_memory) {
    if (one_memory) {
        const double need = size_gb / 0.78;
        if (need > 64.0) return "needs 96 GB";
        if (need > 48.0) return "needs 64 GB";
        if (need > 32.0) return "needs 48 GB";
        if (need > 24.0) return "needs 32 GB";
        if (need > 16.0) return "needs 24 GB";
        return "needs 16 GB";
    }
    if (size_gb > 32.0) return "needs 64 GB";
    if (size_gb > 16.0) return "needs 32 GB";
    return "needs 16 GB";
}

int parse_ratio_pct(const std::string& detail) {
    char* end = nullptr;
    const long passed = std::strtol(detail.c_str(), &end, 10);
    if (end == detail.c_str() || !std::string(end).starts_with(" of ")) return -1;
    char* end2 = nullptr;
    const long total = std::strtol(end + 4, &end2, 10);
    if (end2 == end + 4 || total <= 0) return -1;
    return static_cast<int>(std::lround(100.0 * static_cast<double>(passed) / static_cast<double>(total)));
}

int measured_avg_pct(const std::string& id) {
    const offer::ModelCard* card = offer::model_card(id);
    if (!card) return -1;
    int sum = 0, count = 0;
    for (const offer::LanguageVerdict& v : card->languages) {
        if (v.basis != offer::Basis::Measured) continue;
        if (const int pct = parse_ratio_pct(v.detail); pct >= 0) sum += pct, count++;
    }
    return count > 0 ? sum / count : -1;
}

int parse_first_pct(const std::string& text) {
    const size_t pos = text.find('%');
    if (pos == std::string::npos || pos == 0) return -1;
    size_t start = pos;
    while (start > 0 && ((text[start - 1] >= '0' && text[start - 1] <= '9') || text[start - 1] == '.')) --start;
    if (start == pos) return -1;
    char* end = nullptr;
    const double val = std::strtod(text.c_str() + start, &end);
    if (end != text.c_str() + pos || val < 0.0 || val > 100.0) return -1;
    return static_cast<int>(std::lround(val));
}

int measured_knowledge_pct(const std::string& id) {
    const offer::ModelCard* card = offer::model_card(id);
    if (!card) return -1;
    for (const offer::Remark& r : card->strengths) {
        if (r.basis != offer::Basis::Measured || r.text.contains("coding") || r.text.contains("VRAM") ||
            r.text.contains("resident"))
            continue;
        if (const int pct = parse_first_pct(r.text); pct >= 0) return pct;
    }
    return -1;
}

std::string knowledge_brief(const std::string& id) {
    const offer::ModelCard* card = offer::model_card(id);
    if (!card) return {};
    for (const offer::Remark& r : card->strengths)
        if (!r.brief.empty() && !r.text.contains("coding")) return r.brief;
    return {};
}

bool knowledge_filter_active(const UiState& s) {
    return s.filter.task > 0 && s.filter.task <= s.offer.tasks.size() &&
           s.offer.tasks[s.filter.task - 1].id == "knowledge";
}

int bars_for_pct(int pct) { return pct >= 85 ? 5 : pct >= 70 ? 4 : pct >= 55 ? 3 : pct >= 30 ? 2 : 1; }

void fill_quality(li::Item& m, const ModelCard& c, bool knowledge_task) {
    if (c.char_error_pct >= 0) {  // a document reader: the share of characters it reads right
        const int pct = static_cast<int>(std::lround(100.0 - c.char_error_pct));
        m.quality_bars = bars_for_pct(pct);
        m.quality_text = std::to_string(pct) + "%";
        return;
    }
    const bool has_knowledge = std::find(c.tasks.begin(), c.tasks.end(), "knowledge") != c.tasks.end();
    const bool has_coding = std::find(c.tasks.begin(), c.tasks.end(), "coding") != c.tasks.end();
    if (has_knowledge && (!has_coding || knowledge_task)) {
        if (const int pct = measured_knowledge_pct(c.id); pct >= 0) {
            m.quality_bars = bars_for_pct(pct);
            m.quality_text = std::to_string(pct) + "%";
            return;
        }
        if (const std::string brief = knowledge_brief(c.id); !brief.empty()) {
            m.quality_bars = 4;
            m.quality_text = brief;
            return;
        }
        m.quality_bars = !c.recommended_for.empty() ? 5 : 4;
        m.quality_text = "open";
        return;
    }
    if (const int pct = measured_avg_pct(c.id); pct >= 0) {
        m.quality_bars = bars_for_pct(pct);
        m.quality_text = std::to_string(pct) + "%";
        return;
    }
    if (!c.strong.empty()) {
        const size_t total = c.strong.size() + c.weak.size();
        const int pct = total > 0 ? static_cast<int>((c.strong.size() * 100) / total) : 80;
        m.quality_bars = std::max(2, bars_for_pct(pct));
        m.quality_text = std::to_string(pct) + "%";
        return;
    }
    m.quality_bars = !c.recommended_for.empty() ? 5 : 4;
    m.quality_text = "open";
}

// The names of the tasks a model is for: the tags the Status column no longer carries for a model not on the disk
std::string task_names(const UiState& s, const ModelCard& c) {
    std::string out;
    for (const std::string& id : c.tasks)
        for (const Task& t : s.offer.tasks)
            if (t.id == id) out += (out.empty() ? "" : ", ") + t.label;
    return out;
}

void fill_details(li::Item& m, const ModelCard& c, const std::string& tasks) {
    if (c.coming) {
        m.why = c.note;
        m.detail_summary = c.note;
        return;
    }
    if (c.char_error_pct >= 0) {  // a document reader: no coding or spoken languages, the measured error instead
        const std::string wrong = fdec(c.char_error_pct) + "% " + tr("card_chars_wrong");
        m.why = m.detail_summary = wrong;
        m.detail_note = m.license;
        m.facts.push_back({tr("card_reads"), wrong, install::Role::Ok});
        m.facts.push_back({tr("card_speed"), speed_sentence(c), install::Role::Plain});
        return;
    }
    m.why = c.strong.empty() ? "" : tr("card_good") + " " + join(c.strong);
    m.detail_summary = !c.strong.empty() ? tr("card_good") + " " + join(c.strong) : speed_sentence(c);
    // The languages that were not measured have their own row ("Still open"); a weakness is only what was measured
    const std::string weak = join(c.weak);
    m.detail_note = weak.empty() ? m.license : tr("card_weak") + " " + weak + " · " + m.license;
    m.facts.push_back({tr("card_good"), c.strong.empty() ? tr("card_open") : join(c.strong), install::Role::Ok});
    if (!tasks.empty()) m.facts.push_back({tr("card_tasks"), tasks, install::Role::Plain});
    if (!weak.empty()) m.facts.push_back({tr("card_weak"), weak, install::Role::Tight});
    if (!c.open.empty()) m.facts.push_back({tr("card_open_langs"), join(c.open), install::Role::Dim});
    m.facts.push_back({tr("card_speed"), speed_sentence(c), install::Role::Plain});
}

li::Item item_of(const UiState& s, const ModelRow& r, size_t index) {
    const ModelCard& c = *r.card;
    li::Item m;
    m.id = c.id.empty() ? "coming:" + c.name : c.id, m.name = c.name, m.purposes = c.tasks;
    m.recommended_for = c.recommended_for, m.alternative_for = c.alternative_for;
    m.status = c.coming ? li::Status::Coming : li::Status::Offered;
    m.size_gb = c.size_gb, m.speed = (c.decode_tok_s + c.decode_tok_s_hi) / (c.decode_tok_s_hi > 0 ? 2 : 1);
    m.speed_text = rate_text(c);
    m.fit = model_fit(s, c);
    if (m.fit == li::Fit::TooLarge) m.unfit_text = needs_gb_text(c.size_gb, s.offer.fits_by_class);
    fill_quality(m, c, knowledge_filter_active(s));
    m.added = static_cast<int>(index), m.state = state_word(s, r);
    m.installed = r.section == ModelRow::Section::Installed;
    m.active = r.loaded;
    m.license = c.license.empty() ? "" : c.license + (c.license_checked ? "" : ", " + tr("card_license_unchecked"));
    fill_details(m, c, task_names(s, c));
    return m;
}

}  // namespace

std::string model_needs_text(const UiState& s, const ModelCard& c) {
    return needs_gb_text(c.size_gb, s.offer.fits_by_class);
}

li::ListInput model_list_input(const UiState& s, const std::vector<ModelRow>& rows) {
    li::ListInput in;
    in.boxes = false;
    in.calm = true;
    in.group_installed = true;
    in.status_col = "Status";
    in.divider_label = tr("list_available_to_download");
    if (s.offer.fits_by_class) in.speed_col = "This Mac";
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
    // the filter line, the head of the list, the action line, and at 80 columns the rule with two detail lines
    return std::max(3, s.height - 5 - 3 - (s.width >= kModelsPaneFrom ? 0 : 3));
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
