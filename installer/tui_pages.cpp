// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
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

const Gpu* shown_gpu(const Hardware& h, const Module* module) {
    if (module)
        if (const Gpu* picked = module->pick(h)) return picked;
    const Gpu* best = nullptr;
    for (const Gpu& g : h.gpus)
        if (!g.integrated && (!best || g.vram_total > best->vram_total)) best = &g;
    return best ? best : (h.gpus.empty() ? nullptr : &h.gpus.front());
}

std::string gpu_text(const Gpu* g) {
    if (!g) return "none found";
    const std::string name = g->name.empty() ? g->arch : g->name;
    // Apple names the chip "Apple M1 Max" already
    const std::string who = name.starts_with(g->vendor) ? name : g->vendor + " " + name;
    return std::format("{} · {:.0f} GB", who, std::round(static_cast<double>(g->vram_total) / GIB));
}

std::string model_names_of(const HwBudget& budget) {
    std::vector<std::string> seen;
    std::string out;
    for (const offer::Task& t : offer::tasks()) {
        for (const std::string& id : fitting_models(t.id, budget)) {
            if (contains(seen, id)) continue;
            seen.push_back(id);
            if (const offer::ModelCard* c = offer::model_card(id)) out += (out.empty() ? "" : ", ") + c->name;
        }
    }
    return out;
}

}  // namespace

Elements Wizard::machine_rows() {
    const Hardware& h = st_.h;
    const Gpu* g = shown_gpu(h, st_.module);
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

Element Wizard::hardware_strip() const {
    const Hardware& h = st_.h;
    const Gpu* g = shown_gpu(h, st_.module);
    const std::string summary = h.os == "macos"
                                    ? std::format("{} · {} free · Port {} free", gpu_text(g),
                                                  size_text(static_cast<double>(h.disk_free)), s().port)
                                    : std::format("{} · {:.0f} GB RAM · {} free", gpu_text(g), nominal_ram_gb(h),
                                                  size_text(static_cast<double>(h.disk_free)));
    const std::string right = show_machine_ ? "Hardware check" : "Hardware ok";
    const int max_left = std::max(10, cols_ - 4 - static_cast<int>(right.size()) - 2);
    return hbox({ui::good("✓ "), ui::plain(ui::fit(summary, max_left)), filler(), ui::dim(right)});
}

Element Wizard::machine_body() {
    Elements l = {ui::title("Your machine"), support_row()};
    for (Element& r : machine_rows()) l.push_back(std::move(r));
    const Hardware& h = st_.h;
    if (const offer::HwClass* c = offer::find_hw_class(st_.match.cls)) {
        l.push_back(
            hbox({ui::plain(ui::pad("Your class", 16)), ui::title(class_title(*c, st_.match.exact, h.os == "macos"))}));
        l.push_back(ui::plain(ui::pad("Models", 16) + model_names_of(st_.match.budget)));
    } else if (st_.match.no_gpu) {
        l.push_back(hbox({ui::plain(ui::pad("Your class", 16)), ui::title("none, no GPU with a known memory size")}));
    } else if (const std::string names = model_names_of(st_.match.budget); !names.empty()) {
        l.push_back(ui::plain(ui::pad("Models", 16) + names));
    }
    l.push_back(ui::blank());
    for (Element& r : preflight_rows()) l.push_back(std::move(r));
    for (const Note& n : st_.module ? st_.module->check(h, s()) : std::vector<Note>{})
        l.push_back(n.warn ? ui::bad(ui::fit("! " + n.text, 78)) : ui::warn(ui::fit("· " + n.text, 78)));
    return vbox(l);
}

namespace {

Element welcome_banner() {
    return hbox({ui::tuna_mark(), ui::plain("  "),
                 vbox({ui::blank(), ui::title("Tona"), ui::dim("Local AI models, set up for your machine"), ui::blank(),
                       ui::blank()})});
}

void append_coding_languages(Elements& l, const Selection& sel, int n_tasks, int cursor) {
    l.push_back(ui::title("Coding languages"));
    const auto& langs = offer::languages();
    for (size_t row = 0; row * 4 < langs.size(); row++) {
        Elements cols;
        for (size_t col = 0; col < 4 && row * 4 + col < langs.size(); col++) {
            const size_t i = row * 4 + col;
            const bool here = n_tasks + static_cast<int>(i) == cursor;
            const std::string cell =
                ui::cursor(here) + ui::box(contains(sel.languages, langs[i].id)) + " " + ui::pad(langs[i].label, 12);
            cols.push_back(ui::highlight_cell(cell, here));
        }
        l.push_back(hbox(std::move(cols)));
    }
}

void append_knowledge_languages(Elements& l, const Selection& sel, int k_base, int cursor) {
    l.push_back(ui::title("Knowledge languages"));
    const auto& klangs = knowledge_languages();
    Elements kcols;
    for (size_t i = 0; i < klangs.size(); i++) {
        const bool here = k_base + static_cast<int>(i) == cursor;
        const std::string cell = ui::cursor(here) + ui::box(contains(sel.knowledge_languages, klangs[i].id)) + " " +
                                 ui::pad(klangs[i].label, 12);
        kcols.push_back(ui::highlight_cell(cell, here));
    }
    l.push_back(hbox(std::move(kcols)));
}

}  // namespace

Element Wizard::tasks_body() {
    const bool compact = interactive_ && rows_ < 26;
    Elements l;
    if (interactive_) {
        l.push_back(welcome_banner());
        if (!compact) l.push_back(ui::blank());
    }
    l.push_back(hardware_strip());
    if (!compact) l.push_back(ui::blank());
    l.push_back(ui::spread("What do you want to do?", "several possible"));
    const std::vector<int> rows = task_rows();
    const int n_tasks = static_cast<int>(rows.size());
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
    if (!compact) l.push_back(ui::blank());
    append_coding_languages(l, st_.selection, n_tasks, cursor_);
    if (!compact) l.push_back(ui::blank());
    append_knowledge_languages(l, st_.selection, n_tasks + static_cast<int>(offer::languages().size()), cursor_);
    if (!message_.empty()) l.push_back(ui::warn(message_));
    return vbox(l);
}

namespace {

void toggle_tasks_cursor(Selection& sel, const std::vector<int>& rows, int cursor, const HwBudget& budget) {
    const int n_tasks = static_cast<int>(rows.size());
    const int n_langs = static_cast<int>(offer::languages().size());
    if (cursor < n_tasks)
        toggle_task(sel, offer::tasks()[rows[cursor]].id, budget);
    else if (cursor < n_tasks + n_langs)
        toggle_language(sel, offer::languages()[static_cast<size_t>(cursor - n_tasks)].id);
    else
        toggle_knowledge_language(sel, knowledge_languages()[static_cast<size_t>(cursor - n_tasks - n_langs)].id);
}

}  // namespace

bool Wizard::key_tasks(const Event& e) {
    const std::vector<int> rows = task_rows();
    const int n_tasks = static_cast<int>(rows.size());
    const int n_langs = static_cast<int>(offer::languages().size());
    const int total = n_tasks + n_langs + static_cast<int>(knowledge_languages().size());
    if (ui::is_right(e) && cursor_ + 1 < total) return ++cursor_, true;
    if (ui::is_left(e) && cursor_ > 0) return --cursor_, true;
    if (ui::is_down(e)) {
        const int step = cursor_ >= n_tasks && cursor_ < n_tasks + n_langs ? 4 : 1;
        return cursor_ = std::min(total - 1, cursor_ + step), true;
    }
    if (ui::is_up(e)) {
        const int step = cursor_ >= n_tasks + 4 && cursor_ < n_tasks + n_langs ? 4 : 1;
        return cursor_ = std::max(0, cursor_ - step), true;
    }
    if (ui::is_space(e)) {
        toggle_tasks_cursor(st_.selection, rows, cursor_, st_.match.budget);
        s() = apply_selection(s(), st_.selection);
        return message_.clear(), true;
    }
    if (e == Event::Return) return forward(), true;
    if (ui::is_back(e)) return back(), true;
    return true;
}

}  // namespace tona::install
