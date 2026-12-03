// The first four pages: machine, tasks, languages, models, and the details of a model.
#include <algorithm>
#include <cmath>
#include <format>

#include "core/context_plan.h"
#include "core/describe.h"
#include "core/preflight.h"
#include "core/sys.h"
#include "tui.h"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

namespace {

constexpr double GIB = 1073741824.0;

Element machine_row(const std::string& label, const std::string& value, const std::string& mark, bool ok) {
    return hbox({ui::plain(ui::pad(label, 16) + ui::pad(value, 46)), ok ? ui::good(" " + mark) : ui::bad(" " + mark)});
}

const Gpu* shown_gpu(const Hardware& h) {
    for (const Gpu& g : h.gpus)
        if (!g.integrated) return &g;
    return h.gpus.empty() ? nullptr : &h.gpus.front();
}

std::string gpu_text(const Gpu* g) {
    if (!g) return "none found";
    const std::string name = g->name.empty() ? g->arch : g->name;
    // Apple names the chip "Apple M1 Max" already
    const std::string who = name.starts_with(g->vendor) ? name : g->vendor + " " + name;
    return std::format("{} · {:.0f} GB", who, std::round(static_cast<double>(g->vram_total) / GIB));
}

std::string model_names_of(const std::string& cls) {
    std::string out;
    for (const offer::Task& t : offer::tasks()) {
        const offer::Offer* o = offer::offer_for(t.id, cls);
        if (!o) continue;
        for (const std::string& id : {o->recommended, o->alternative})
            if (const offer::ModelCard* c = id.empty() ? nullptr : offer::model_card(id))
                out += (out.empty() ? "" : ", ") + c->name;
    }
    return out;
}

Element basis_element_for(const std::string& word, offer::Basis b) {
    return b == offer::Basis::Measured      ? ui::good(word)
           : b == offer::Basis::Provisional ? ui::warn(word)
                                            : ui::plain(word);
}

}  // namespace

Elements Wizard::machine_rows() {
    const Hardware& h = st_.h;
    const Gpu* g = shown_gpu(h);
    const bool gpu_ok = st_.module != nullptr;
    Elements l;
    l.push_back(machine_row("Graphics card", gpu_text(g), gpu_ok ? "ok" : "not supported", gpu_ok));
    l.push_back(machine_row("Processor", std::format("{} · {} {}", h.cpu, h.cores, "cores"), "ok", true));
    l.push_back(machine_row("Memory", std::format("{:.0f} GB", nominal_ram_gb(h)), "ok", true));
    l.push_back(machine_row(
        "Free disk", size_text(static_cast<double>(h.disk_free)) + " " + "under " + ui::short_path(target_.dir()), "ok",
        h.disk_free > 0));
    if (g && g->vram_used > 300'000'000)
        l.push_back(machine_row(
            "Screen",
            std::format("{} {:.1f} GB, {}", "uses", static_cast<double>(g->vram_used) / 1e9, "Tona leaves it room"),
            "ok", true));
    return l;
}

Element Wizard::support_row() const {
    const SupportNotice sup = hardware_support(st_.h, st_.module, st_.match);
    const Element badge = sup.level == SupportLevel::Supported      ? ui::good(sup.label)
                          : sup.level == SupportLevel::NotSupported ? ui::bad(sup.label)
                                                                    : ui::warn(sup.label);
    const int max_detail = std::max(0, 78 - 16 - static_cast<int>(sup.label.size()) - 3);
    return hbox({ui::plain(ui::pad("Support", 16)), badge, ui::dim(" · " + ui::fit(sup.detail, max_detail))});
}

Elements Wizard::preflight_rows() const {
    Elements l = {ui::title("Preflight")};
    for (const PreflightItem& item : preflight_checks(st_.h, st_.module, st_.match, s().port)) {
        const Element mark = item.ok ? ui::good("✓ ") : ui::bad("✗ ");
        l.push_back(hbox({mark, ui::plain(ui::pad(item.label, 14)), ui::dim(ui::fit(item.detail, 60))}));
    }
    return l;
}

Element Wizard::machine_body() {
    Elements l = {ui::title("Your machine"), support_row()};
    for (Element& r : machine_rows()) l.push_back(std::move(r));
    const Hardware& h = st_.h;
    if (const offer::HwClass* c = offer::find_hw_class(st_.match.cls)) {
        l.push_back(
            hbox({ui::plain(ui::pad("Your class", 16)), ui::title(class_title(*c, st_.match.exact, h.os == "macos"))}));
        l.push_back(ui::plain(ui::pad("Models", 16) + model_names_of(st_.match.cls)));
    } else if (st_.match.no_gpu) {
        l.push_back(hbox({ui::plain(ui::pad("Your class", 16)), ui::title("none, no GPU with a known memory size")}));
    }
    l.push_back(ui::blank());
    for (Element& r : preflight_rows()) l.push_back(std::move(r));
    for (const Note& n : st_.module ? st_.module->check(h, s()) : std::vector<Note>{})
        l.push_back(n.warn ? ui::bad(ui::fit("! " + n.text, 78)) : ui::warn(ui::fit("· " + n.text, 78)));
    return vbox(l);
}

Element Wizard::tasks_body() {
    Elements l = {ui::spread("What do you want to do?", "several possible"), ui::blank()};
    const std::vector<int> rows = task_rows();
    for (size_t i = 0; i < offer::tasks().size(); i++) {
        const offer::Task& t = offer::tasks()[i];
        const auto at = std::find(rows.begin(), rows.end(), static_cast<int>(i));
        const bool here = at != rows.end() && static_cast<int>(at - rows.begin()) == cursor_;
        const std::string head = ui::cursor(here) +
                                 (t.available ? ui::box(contains(st_.selection.tasks, t.id)) : "[–]") + " " +
                                 ui::pad(t.label, 24);
        if (t.available && at != rows.end()) {
            Element row = here ? ui::plain(head + t.help) : hbox({ui::plain(head), ui::dim(t.help)});
            l.push_back(ui::highlight(std::move(row), here));
        } else if (t.available) {
            l.push_back(
                ui::dim("[–] " + ui::pad(t.label, 24) + "not on " + this_machine(st_.h.os == "macos") + " yet"));
        } else {
            l.push_back(ui::dim(head + ui::fit(t.coming_note, 79 - 31)));
        }
    }
    if (!message_.empty()) l.push_back(ui::warn(message_));
    return vbox(l);
}

bool Wizard::key_tasks(const Event& e) {
    const std::vector<int> rows = task_rows();
    if (ui::is_down(e) && cursor_ + 1 < static_cast<int>(rows.size())) return ++cursor_, true;
    if (ui::is_up(e) && cursor_ > 0) return --cursor_, true;
    if (ui::is_space(e) && cursor_ < static_cast<int>(rows.size())) {
        toggle_task(st_.selection, offer::tasks()[rows[cursor_]].id, st_.match.cls);
        s() = apply_selection(s(), st_.selection);
        message_.clear();
        return true;
    }
    if (e == Event::Return) return forward(), true;
    if (ui::is_back(e)) return back(), true;
    return true;
}

Element Wizard::languages_body() const {
    Elements l = {ui::title("Which languages do you program in?"), ui::blank()};
    const auto& langs = offer::languages();
    for (size_t row = 0; row * 4 < langs.size(); row++) {
        Elements cols;
        for (size_t col = 0; col < 4 && row * 4 + col < langs.size(); col++) {
            const size_t i = row * 4 + col;
            const bool here = static_cast<int>(i) == cursor_;
            const std::string cell = ui::cursor(here) + ui::box(contains(st_.selection.languages, langs[i].id)) + " " +
                                     ui::pad(langs[i].label, 12);
            cols.push_back(ui::highlight_cell(cell, here));
        }
        l.push_back(hbox(std::move(cols)));
    }
    const std::vector<LanguageProposal> props = language_proposals(st_.selection, st_.match.cls);
    if (!props.empty()) {
        l.push_back(ui::blank());
        l.push_back(ui::title("Proposal for your choice"));
    }
    for (size_t i = 0; i < props.size() && i < 7; i++) {
        const offer::ModelCard* c = offer::model_card(props[i].model);
        std::string label;
        for (const offer::Language& lg : langs)
            if (lg.id == props[i].language) label = lg.label;
        const std::string word = level_text(props[i].level, props[i].basis);
        // weak is never the green of strong: the basis colours only a strong verdict
        const Element verdict = props[i].level == offer::Level::Open   ? ui::dim(word)
                                : props[i].level == offer::Level::Weak ? ui::warn(word)
                                                                       : basis_element_for(word, props[i].basis);
        l.push_back(hbox({ui::plain(ui::pad(label, 14) + "→  " + ui::pad(c ? c->name : props[i].model, 9)), verdict}));
    }
    if (props.size() > 7) l.push_back(ui::dim(std::format("… +{}", props.size() - 7)));
    return vbox(l);
}

bool Wizard::key_languages(const Event& e) {
    const int n = static_cast<int>(offer::languages().size());
    if (ui::is_right(e))
        cursor_ = std::min(cursor_ + 1, n - 1);
    else if (ui::is_left(e))
        cursor_ = std::max(cursor_ - 1, 0);
    else if (ui::is_down(e))
        cursor_ = std::min(cursor_ + 4, n - 1);
    else if (ui::is_up(e))
        cursor_ = std::max(cursor_ - 4, 0);
    else if (ui::is_space(e))
        toggle_language(st_.selection, offer::languages()[cursor_].id), s() = apply_selection(s(), st_.selection);
    else if (e == Event::Return)
        forward();
    else if (ui::is_back(e))
        back();
    return true;
}

}  // namespace tona::install
