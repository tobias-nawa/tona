// The model page and the details of a model: the shared list (core/model_list.h) with the purposes above it, a detail
// line below it at 80 columns or a detail pane beside it on a wide terminal, and the sums of what is loaded.
#include <algorithm>
#include <cmath>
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

double gpu_gb(const Hardware& h) {
    for (const Gpu& g : h.gpus)
        if (!g.integrated) return static_cast<double>(g.vram_total) / 1e9;
    return h.gpus.empty() ? 0 : static_cast<double>(h.gpus.front().vram_total) / 1e9;
}

// Rule of thumb, not a measurement: the experts sit in RAM and the rest in graphics memory, so RAM plus graphics memory
// minus 8 GB for the system holds the file; a Mac has one memory. A model of the offer runs on this class by
// definition, so it is never "too big": with less than 4 GB left for the context it is "tight".
list::Fit fit_of(const Hardware& h, double size_gb) {
    const double vram = gpu_gb(h);
    const double room = h.os == "macos" ? vram : nominal_ram_gb(h) + vram - 8;
    if (size_gb > room - 4) return list::Fit::Tight;
    return size_gb <= 0.9 * vram ? list::Fit::Vram : list::Fit::Ram;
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

}  // namespace

list::Item Wizard::model_item(const offer::ModelCard& c, const std::string& dir, size_t index) const {
    list::Item m;
    m.id = c.id, m.name = c.name, m.size_gb = static_cast<double>(model_bytes(c.id)) / 1e9;
    for (const offer::Task& t : offer::tasks()) {
        const offer::Offer* o = offer::offer_for(t.id, st_.match.cls);
        if (!o || (o->recommended != c.id && o->alternative != c.id)) continue;
        m.purposes.push_back(t.id);
        (o->recommended == c.id ? m.recommended_for : m.alternative_for).push_back(t.id);
    }
    const Estimate e = model_estimate(c.id);
    m.speed = (e.decode.lo + e.decode.hi) / 2, m.speed_text = e.decode.hi > 0 ? speed_text(e) : "";
    m.fit = fit_of(st_.h, m.size_gb);
    m.added = static_cast<int>(index), m.license = c.license.text;
    m.marked = contains(st_.selection.models, c.id);
    m.state = model_split(c.id, dir).download == 0 ? "on disk" : "";
    const VerdictParts v = verdict_parts(c);
    m.why = v.strong + (v.strong.empty() || v.weak.empty() ? "" : " · ") + v.weak;
    if (!v.strong.empty()) m.facts.push_back({"Strong", after_colon(v.strong), Role::Ok});
    if (!v.weak.empty()) m.facts.push_back({"Weak", after_colon(v.weak), Role::Tight});
    m.facts.push_back({"Speed", m.speed_text.empty() ? "not estimated" : m.speed_text + " decode, 16K", Role::Plain});
    return m;
}

list::ListInput Wizard::model_input() const {
    if (models_override_) return *models_override_;
    list::ListInput in;
    const std::string dir = models_dir_of(target_);
    for (const offer::Task& t : offer::tasks())
        in.purposes.push_back({t.id, t.label, list::purpose_brief(t.id), contains(st_.selection.tasks, t.id)});
    in.machine = std::format("{:.0f} GB graphics memory, {:.0f} GB RAM", gpu_gb(st_.h), nominal_ram_gb(st_.h));
    const auto& cards = offer::model_cards();
    for (size_t i = 0; i < cards.size(); i++) {
        bool offered = false;
        for (const offer::Task& t : offer::tasks())
            if (const offer::Offer* o = offer::offer_for(t.id, st_.match.cls))
                offered |= o->recommended == cards[i].id || o->alternative == cards[i].id;
        if (offered) in.items.push_back(model_item(cards[i], dir, i));
    }
    return in;
}

Element Wizard::purpose_chips() const {
    Elements parts = {ui::dim(" For ")};
    const auto& tasks = offer::tasks();
    for (size_t i = 0; i < tasks.size(); i++) {
        const offer::Task& t = tasks[i];
        const bool on = contains(st_.selection.tasks, t.id);
        const bool offered = t.available && offer::offer_for(t.id, st_.match.cls);
        const std::string label = std::format("{}{}{}", i + 1,
                                              !offered ? "–"
                                              : on     ? "■"
                                                       : "□",
                                              list::purpose_chip(t.id));
        parts.push_back(on ? ui::paint(label, Role::Accent) : ui::dim(label));
        parts.push_back(ui::plain("  "));
    }
    parts.push_back(ui::dim("– coming"));
    return hbox(std::move(parts));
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
    for (const std::string& id : models_to_consider(st_.selection, st_.match.cls))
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
    // chips, head, rule and detail line (no pane), sums, the speed line
    const int rows = rows_ - 5 - 1 - 1 - 2 - (pane ? 0 : 2) - static_cast<int>(notes.size());
    const list::ListView v = list::layout(in, list_, list_w, std::max(3, rows));
    Elements out = {purpose_chips()};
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
        out.push_back(v.current ? line_element(list::detail_line(*v.current, cols_), cols_) : ui::blank());
    }
    for (Element& e : notes) out.push_back(std::move(e));
    out.push_back(model_totals(dir));
    out.push_back(ui::dim(" " + speed_footer(st_.h.os == "macos")));
    return vbox(std::move(out));
}

bool Wizard::toggle_purpose(size_t index) {
    const auto& tasks = offer::tasks();
    if (index >= tasks.size()) return true;
    const offer::Task& t = tasks[index];
    if (!t.available || !offer::offer_for(t.id, st_.match.cls)) {
        message_ =
            t.label + (t.available ? " is not on " + this_machine(st_.h.os == "macos") + " yet." : " is coming.");
        return true;
    }
    toggle_task(st_.selection, t.id, st_.match.cls);
    s() = apply_selection(s(), st_.selection);
    resolve_context(st_.module, s());
    message_.clear();
    return true;
}

bool Wizard::key_model_row(const Event& e, const list::ListInput& in) {
    const list::Item* m = current_of(in, list_);
    if (!m) return false;
    if (e == Event::Character('i')) return view_ = View::Details, list_.cursor_id = m->id, true;
    if (!ui::is_space(e)) return false;
    if (toggle_model(st_.selection, m->id, st_.match.cls)) {
        message_.clear(), s() = apply_selection(s(), st_.selection), resolve_context(st_.module, s());
        return true;
    }
    message_ = "Switch on its purpose first (keys 1 to 6).";
    return true;
}

bool Wizard::key_models(const Event& e) {
    const list::ListInput in = model_input();
    const bool digit =
        e.is_character() && e.character().size() == 1 && e.character()[0] >= '1' && e.character()[0] <= '9';
    if (!list_.typing && digit) return toggle_purpose(static_cast<size_t>(e.character()[0] - '1'));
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
