// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The model page and the details of a model: the shared list (core/model_list.h) with the purposes above it, a detail
// line below it at 80 columns or a detail pane beside it on a wide terminal, and the sums of what is loaded.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>

#include "core/context_plan.h"
#include "core/describe.h"
#include "core/room.h"
#include "tui.h"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

namespace {

constexpr int kPaneFrom = 110;  // columns from which the detail pane stands beside the list

double gpu_gb(const Hardware& h, const Module* module) {
    if (module)
        if (const Gpu* picked = module->pick(h)) return static_cast<double>(picked->vram_total) / 1e9;
    const Gpu* best = nullptr;
    for (const Gpu& g : h.gpus)
        if (!g.integrated && (!best || g.vram_total > best->vram_total)) best = &g;
    if (best) return static_cast<double>(best->vram_total) / 1e9;
    return h.gpus.empty() ? 0 : static_cast<double>(h.gpus.front().vram_total) / 1e9;
}

// The text after "strong: " or "weak: "
std::string after_colon(const std::string& part) {
    const size_t at = part.find(':');
    return at == std::string::npos ? part : part.substr(at + 2);
}

// The model under the cursor; the first shown one before the list has been drawn
const list::Item* current_of(const list::ListInput& in, const list::ListState& st) {
    for (const list::Item& m : in.items)
        if (m.id == st.cursor_id) return &m;
    const std::vector<int> shown = list::order(in, st);
    return shown.empty() ? nullptr : &in.items[static_cast<size_t>(shown.front())];
}

list::Input input_of(const Event& e) {
    if (e == Event::ArrowUp) return {list::Input::Up, ""};
    if (e == Event::ArrowDown) return {list::Input::Down, ""};
    if (e == Event::PageUp) return {list::Input::PageUp, ""};
    if (e == Event::PageDown) return {list::Input::PageDown, ""};
    if (e == Event::Home) return {list::Input::Home, ""};
    if (e == Event::End) return {list::Input::End, ""};
    if (e == Event::Return) return {list::Input::Enter, ""};
    if (e == Event::Escape) return {list::Input::Esc, ""};
    if (e == Event::Backspace) return {list::Input::Backspace, ""};
    return {list::Input::Text, e.is_character() ? e.character() : ""};
}

// A line of the list as one element of `width` columns: plain cells in their roles, the cursor row as one selected bar
Element line_element(const list::Line& line, int width) {
    std::string text = list::text_of(line);
    text += std::string(static_cast<size_t>(std::max(0, width - list::text_width(text))), ' ');
    if (line.cursor) return ui::paint(text, Role::Selected);
    Elements parts;
    int used = 0;
    for (const list::Cell& c : line.cells) parts.push_back(ui::paint(c.text, c.role)), used += list::text_width(c.text);
    if (used < width) parts.push_back(ui::plain(std::string(static_cast<size_t>(width - used), ' ')));
    return hbox(std::move(parts));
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

// Parse a measured "N of M" ratio from an offer language verdict detail; returns -1 if none.
int parse_ratio_pct(const std::string& detail) {
    char* end = nullptr;
    const long passed = std::strtol(detail.c_str(), &end, 10);
    if (end == detail.c_str() || !std::string(end).starts_with(" of ")) return -1;
    char* end2 = nullptr;
    const long total = std::strtol(end + 4, &end2, 10);
    if (end2 == end + 4 || total <= 0) return -1;
    return static_cast<int>(std::lround(100.0 * static_cast<double>(passed) / static_cast<double>(total)));
}

int bars_for_pct(int avg) { return avg >= 85 ? 5 : avg >= 70 ? 4 : avg >= 55 ? 3 : avg >= 30 ? 2 : 1; }

int measured_avg(const offer::ModelCard& c, const std::vector<std::string>& filter) {
    int sum = 0, count = 0;
    for (const offer::LanguageVerdict& v : c.languages) {
        if (!filter.empty() && !contains(filter, v.language)) continue;
        if (v.basis != offer::Basis::Measured) continue;
        if (const int pct = parse_ratio_pct(v.detail); pct >= 0) sum += pct, count++;
    }
    return count > 0 ? sum / count : -1;
}

void fill_card_quality(list::Item& m, const offer::ModelCard& c, const std::vector<std::string>& chosen_langs) {
    if (contains(m.purposes, "knowledge") && !contains(m.purposes, "coding")) {
        m.quality_bars = 4;
        m.quality_text = c.id.contains("kolibri") ? "DE·EN" : c.id.contains("ministral") ? "EN·FR·ES·DE+" : "EN";
        return;
    }
    int avg = measured_avg(c, chosen_langs);
    if (avg < 0 && !chosen_langs.empty()) avg = measured_avg(c, {});
    if (avg >= 0) {
        m.quality_bars = bars_for_pct(avg);
        m.quality_text = std::to_string(avg) + " %";
        return;
    }
    m.quality_bars = !m.recommended_for.empty() ? 5 : 4;
    m.quality_text = "open";
}

std::string measured_breakdown(const offer::ModelCard& c) {
    std::string out;
    for (const offer::LanguageVerdict& v : c.languages) {
        if (v.basis != offer::Basis::Measured) continue;
        const int pct = parse_ratio_pct(v.detail);
        if (pct < 0) continue;
        std::string label = v.language;
        for (const offer::Language& l : offer::languages())
            if (l.id == v.language) label = l.label;
        out += (out.empty() ? "" : " · ") + std::format("{} {} %", label, pct);
    }
    return out;
}

void fill_item_purposes(list::Item& m, const offer::ModelCard& c, const HwBudget& budget) {
    for (const offer::Task& t : offer::tasks()) {
        const std::vector<std::string> models = fitting_models(t.id, budget);
        if (!contains(models, c.id)) continue;
        m.purposes.push_back(t.id);
        if (models.front() == c.id)
            m.recommended_for.push_back(t.id);
        else if (models.size() > 1 && models[1] == c.id)
            m.alternative_for.push_back(t.id);
    }
    if (m.purposes.empty()) m.purposes = c.tasks;
}

void fill_item_details(list::Item& m, const offer::ModelCard& c) {
    const VerdictParts v = verdict_parts(c);
    m.why = v.strong + (v.strong.empty() || v.weak.empty() ? "" : " · ") + v.weak;
    const std::string scores = measured_breakdown(c);
    m.detail_summary = !scores.empty() ? scores : (v.strong.empty() ? c.license.name : v.strong);
    m.detail_note = !v.weak.empty() ? v.weak + " · " + c.license.name : c.license.name;
    if (!v.strong.empty()) m.facts.push_back({"Strong", after_colon(v.strong), Role::Ok});
    if (!v.weak.empty()) m.facts.push_back({"Weak", after_colon(v.weak), Role::Tight});
    m.facts.push_back({"Speed", m.speed_text.empty() ? "not estimated" : m.speed_text + " decode, 16K", Role::Plain});
}

}  // namespace

list::Item Wizard::model_item(const offer::ModelCard& c, const std::string& dir, size_t index) const {
    list::Item m;
    m.id = c.id, m.name = c.name, m.size_gb = static_cast<double>(model_bytes(c.id)) / 1e9;
    fill_item_purposes(m, c, st_.match.budget);
    const Estimate e = model_estimate(c.id);
    m.speed = (e.decode.lo + e.decode.hi) / 2, m.speed_text = e.decode.hi > 0 ? speed_text(e) : "";
    m.fit = model_fit(c, st_.match.budget);
    if (m.fit == list::Fit::TooLarge) m.unfit_text = needs_gb_text(m.size_gb, st_.match.budget.one_memory);
    fill_card_quality(m, c, st_.selection.languages);
    m.added = static_cast<int>(index), m.license = c.license.text;
    m.marked = contains(st_.selection.models, c.id) && m.fit != list::Fit::TooLarge;
    m.state = model_split(c.id, dir).download == 0 ? "on disk" : "";
    fill_item_details(m, c);
    return m;
}

list::ListInput Wizard::model_input() const {
    if (models_override_) return *models_override_;
    list::ListInput in;
    in.calm = true;
    in.boxes = true;
    in.status_col = "Task";
    const std::string dir = models_dir_of(target_);
    for (const offer::Task& t : offer::tasks())
        in.purposes.push_back({t.id, t.label, list::purpose_brief(t.id), contains(st_.selection.tasks, t.id)});
    in.machine = st_.match.budget.one_memory ? std::format("{:.0f} GB unified memory", nominal_ram_gb(st_.h))
                                             : std::format("{:.0f} GB graphics memory, {:.0f} GB RAM",
                                                           gpu_gb(st_.h, st_.module), nominal_ram_gb(st_.h));
    const auto& cards = offer::model_cards();
    for (size_t i = 0; i < cards.size(); i++)
        if (cards[i].listed) in.items.push_back(model_item(cards[i], dir, i));
    return in;
}
Element Wizard::model_totals(const std::string& dir) const {
    const LoadSplit load = load_split(apply_selection(s(), st_.selection), dir);
    const std::string where = cols_ >= kPaneFrom ? " in " + ui::short_path(target_.dir()) : "";
    return hbox(
        {ui::dim(" To download "), ui::title(load_text(load)),
         ui::dim(std::format("   Free {}{}   {} at {:.0f} Mbit/s", size_text(static_cast<double>(st_.h.disk_free)),
                             where, duration_text(seconds_to_load(load.download)), kAssumedMbit))});
}

// Lines about models that are off or worth adding: at most two, so that the list keeps its rows
Elements Wizard::model_notes() const {
    Elements l;
    for (const std::string& id : unfit_)
        if (const offer::ModelCard* c = offer::model_card(id); c && !contains(st_.selection.models, id))
            l.push_back(ui::warn(ui::fit(std::format(" {} ({}) is off: not enough free disk", c->name,
                                                     size_text(static_cast<double>(model_bytes(c->id)))),
                                         cols_ - 2)));
    for (const std::string& id : models_to_consider(st_.selection, st_.match.budget))
        if (const offer::ModelCard* c = offer::model_card(id); c && !contains(unfit_, id))
            l.push_back(
                ui::warn(ui::fit(std::format(" {} is stronger in your languages: add it with the space bar ({})",
                                             c->name, size_text(static_cast<double>(model_bytes(c->id)))),
                                 cols_ - 2)));
    if (l.size() > 2) l.resize(2);
    return l;
}

Element Wizard::list_element(const list::ListView& v, int width) const {
    Elements rows = {line_element(v.head, width)};
    for (const list::Line& line : v.rows)
        rows.push_back(hbox({line_element(line, width - 2), ui::plain(" "), ui::paint(line.bar.text, line.bar.role)}));
    return vbox(std::move(rows));
}

Element Wizard::models_body() {
    const std::string dir = models_dir_of(target_);
    const list::ListInput in = model_input();
    const bool pane = cols_ >= kPaneFrom;
    const int list_w = pane ? std::clamp(cols_ - 42, 80, 100) : cols_;
    Elements notes = model_notes();
    if (!message_.empty()) notes.push_back(ui::warn(" " + message_));
    // title, head, rule and 2-line detail strip (no pane), sums
    const int rows = rows_ - 5 - 1 - 1 - 1 - (pane ? 0 : 3) - static_cast<int>(notes.size());
    const list::ListView v = list::layout(in, list_, list_w, std::max(3, rows));
    Elements out = {ui::title("Models — recommended pre-selected on top")};
    Element list = list_element(v, list_w);
    if (pane) {
        Elements side = {ui::plain("")};
        if (v.current)
            for (const list::Line& l : list::detail(*v.current, in, cols_ - list_w - 4))
                side.push_back(line_element(l, cols_ - list_w - 4));
        list = hbox({list, ui::plain(" "), separator(), ui::plain(" "), vbox(std::move(side)) | flex});
    }
    out.push_back(list | size(HEIGHT, EQUAL, std::max(3, rows) + 1));
    if (!pane) {
        out.push_back(ui::rule());
        if (v.current)
            for (const list::Line& l : list::detail_strip(*v.current, cols_)) out.push_back(line_element(l, cols_));
        else
            out.push_back(ui::blank()), out.push_back(ui::blank());
    }
    for (Element& e : notes) out.push_back(std::move(e));
    out.push_back(model_totals(dir));
    return vbox(std::move(out));
}

bool Wizard::key_model_row(const Event& e, const list::ListInput& in) {
    const list::Item* m = current_of(in, list_);
    if (!m) return false;
    if (e == Event::Character('i')) return view_ = View::Details, list_.cursor_id = m->id, true;
    if (!ui::is_space(e)) return false;
    if (m->fit == list::Fit::TooLarge) {
        message_ = m->name + ": " + (m->unfit_text.empty() ? "does not fit this machine" : m->unfit_text);
        return true;
    }
    if (toggle_model(st_.selection, m->id, st_.match.budget)) {
        message_.clear(), s() = apply_selection(s(), st_.selection), resolve_context(st_.module, s());
        return true;
    }
    message_ = "This model cannot be selected.";
    return true;
}

bool Wizard::key_models(const Event& e) {
    const list::ListInput in = model_input();
    if (!list_.typing && key_model_row(e, in)) return true;
    if (list::handle_key(in, list_, input_of(e))) return message_.clear(), true;
    if (e == Event::Return) return forward(), true;
    if (ui::is_back(e)) return back(), true;
    return true;
}

Estimate Wizard::model_estimate(const std::string& id) const {
    return st_.module ? st_.module->estimate(st_.h, s(), id) : Estimate{};
}

Element Wizard::details_body() const {
    const offer::ModelCard* c = offer::model_card(list_.cursor_id);
    if (!c) return ui::plain("");
    Elements l = {ui::title(std::format("{} · {}", c->name, size_text(static_cast<double>(model_bytes(c->id)))))};
    l.push_back(ui::blank());
    for (const std::string& line : speed_detail_lines(model_estimate(c->id)))
        for (Element& w : ui::wrap(line)) l.push_back(std::move(w));
    l.push_back(ui::blank());
    for (const std::string& line : detail_lines(*c))
        for (Element& w : ui::wrap(line)) l.push_back(std::move(w));
    return vbox(l);
}

}  // namespace tona::install
