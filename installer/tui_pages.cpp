// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Step 1 (Languages & Coding) and the automatic Hardware screen shown only on preflight warnings.
#include <algorithm>
#include <cmath>
#include <format>

#include "core/context_plan.h"
#include "core/describe.h"
#include "core/preflight.h"
#include "core/setup/recommend.h"
#include "core/start.h"
#include "core/sys.h"
#include "ftxui/screen/string.hpp"
#include "tui.h"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

namespace {

constexpr const char* kUnfinishedNote = "The last setup did not finish. This one goes on with the same choices.";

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

std::string gpu_label(const Gpu* g) {
    if (!g) return "none found";
    const std::string name = g->name.empty() ? g->arch : g->name;
    // Apple names the chip "Apple M1 Max" already
    return name.starts_with(g->vendor) ? name : g->vendor + " " + name;
}

// A card where no model keeps a context a coding agent can work in (core/setup/kv_plan.h): what is missing, in plain
// words
std::string no_model_note(const HwBudget& b) {
    if (!b.has_gpu || b.one_memory || !fitting_models("coding", b).empty() || !fitting_models("knowledge", b).empty())
        return "";
    HwBudget more = b;
    for (int gb = static_cast<int>(b.vram_gb) + 1; gb <= 64; gb++) {
        more.vram_gb = gb;
        if (!fitting_models("coding", more).empty())
            return std::format(
                "No model fits this machine: with {:.0f} GB of graphics memory and {:.0f} GB of RAM every "
                "model would keep less than 32K of context, too little for a coding agent. A card with "
                "{} GB of graphics memory would do.",
                b.vram_gb, b.ram_gb, gb);
    }
    return std::format(
        "No model fits this machine: with {:.0f} GB of graphics memory and {:.0f} GB of RAM every model "
        "would keep less than 32K of context.",
        b.vram_gb, b.ram_gb);
}

std::string gpu_text(const Gpu* g) {
    if (!g) return "none found";
    return std::format("{} · {:.0f} GB", gpu_label(g), nominal_vram_gb(g->vram_total));
}

void append_spoken_chips(Elements& l, const Selection& sel, bool expanded, int cursor, int max_w) {
    l.push_back(ui::title("Spoken languages"));
    const auto& klangs = knowledge_languages();
    const std::vector<size_t> vis = visible_spoken_indices(sel, expanded);
    const size_t total = vis.size() + 1;  // +1 for "+ More" / "- Less"
    Elements row;
    int used = 0;
    for (size_t i = 0; i < total; ++i) {
        const bool here = static_cast<int>(i) == cursor;
        std::string cell;
        if (i < vis.size()) {
            const auto& kl = klangs[vis[i]];
            cell = ui::cursor(here) + ui::box(contains(sel.knowledge_languages, kl.id)) + " " + kl.label + " ";
        } else {
            cell = ui::cursor(here) + (expanded ? "- Less" : "+ More");
        }
        const int w = string_width(cell);
        if (!row.empty() && used + w > max_w) {
            l.push_back(hbox(std::move(row)));
            row.clear();
            used = 0;
        }
        row.push_back(i == vis.size() && !here ? ui::dim(cell) : ui::highlight_cell(cell, here));
        used += w;
    }
    if (!row.empty()) l.push_back(hbox(std::move(row)));
}

void append_coding_chips(Elements& l, const Selection& sel, int base, int cursor) {
    l.push_back(hbox({ui::title("Coding languages"), ui::dim(" (optional)")}));
    const auto& chips = coding_chips();
    for (size_t row = 0; row * 4 < chips.size(); row++) {
        Elements cols;
        for (size_t col = 0; col < 4 && row * 4 + col < chips.size(); col++) {
            const size_t i = row * 4 + col;
            const bool here = base + static_cast<int>(i) == cursor;
            const std::string cell =
                ui::cursor(here) + ui::box(coding_chip_on(sel, i)) + " " + ui::pad(chips[i].label, 11);
            cols.push_back(ui::highlight_cell(cell, here));
        }
        l.push_back(hbox(std::move(cols)));
    }
}

// The one row after the coding chips: knowledge, off on a first run
void append_knowledge_row(Elements& l, const Selection& sel, int index, int cursor) {
    l.push_back(hbox({ui::title("Knowledge"), ui::dim(" (optional)")}));
    const bool here = index == cursor;
    l.push_back(ui::highlight_cell(
        ui::cursor(here) + ui::box(contains(sel.tasks, "knowledge")) + " General questions and research", here));
}

}  // namespace

Elements Wizard::machine_rows() {
    const Hardware& h = st_.h;
    const Gpu* g = shown_gpu(h, st_.module);
    const bool gpu_ok = st_.module != nullptr;
    // warns only: Enter goes on, the model page blocks what does not fit. Same formula as there.
    const bool disk_ok = enough_disk(h, selected_download());
    Elements l;
    l.push_back(machine_row("Graphics card", gpu_text(g), gpu_ok ? "ok" : "not supported", gpu_ok));
    l.push_back(machine_row("Processor", std::format("{} · {} {}", h.cpu, h.cores, "cores"), "ok", true));
    const bool ram_ok = enough_ram(h);
    l.push_back(machine_row("Memory", std::format("{:.0f} GB", nominal_ram_gb(h)), ram_ok ? "ok" : "low", ram_ok));
    l.push_back(machine_row(
        "Free disk", size_text(static_cast<double>(h.disk_free)) + " under " + ui::short_path(models_dir_of(target_)),
        disk_ok ? "ok" : "low", disk_ok));
    if (g && g->vram_used > 300'000'000) {
        // The card's memory in use is the whole card (the desktop and a running Tona server included), not the setup's.
        // "Room" is the card's free memory now; a VRAM limit the model cannot start with is not "ok" beside it
        bool too_small = false;
        for (const Note& n : st_.module ? st_.module->check(h, s()) : std::vector<Note>{})
            too_small |= n.warn && (n.text.starts_with("VRAM limit") || n.text.starts_with(kBusyCardPrefix));
        const double free_gb = static_cast<double>(std::max<int64_t>(0, g->vram_total - g->vram_used)) / 1e9;
        l.push_back(machine_row("In use",
                                std::format("{:.1f} GB by other programs, {:.1f} GB free now",
                                            static_cast<double>(g->vram_used) / 1e9, free_gb),
                                too_small ? "low" : "ok", !too_small));
    }
    return l;
}

Element Wizard::support_row() const {
    const SupportNotice sup = hardware_support(st_.h, st_.module, st_.match);
    const Element badge = sup.level == SupportLevel::Supported      ? ui::good(sup.label)
                          : sup.level == SupportLevel::NotSupported ? ui::bad(sup.label)
                                                                    : ui::warn(sup.label);
    // The detail wraps under itself: it names the reason, and a cut reason leaves the reader guessing
    const int indent = 16 + static_cast<int>(sup.label.size()) + 3;
    const std::vector<std::string> lines = ui::wrap_lines(sup.detail, std::max(30, cols_ - 2 - indent));
    Elements rows = {hbox(
        {ui::plain(ui::pad("Support", 16)), badge, ui::dim(" · " + (lines.empty() ? std::string() : lines.front()))})};
    for (size_t i = 1; i < lines.size(); i++)
        rows.push_back(ui::dim(std::string(static_cast<size_t>(indent), ' ') + lines[i]));
    return vbox(std::move(rows));
}

Elements Wizard::preflight_rows() const {
    Elements l = {ui::title("Preflight")};
    for (const PreflightItem& item : preflight_checks(st_.h, st_.module, st_.match, s().port, selected_download())) {
        const Element mark = item.ok ? ui::good("✓ ") : ui::bad("✗ ");
        l.push_back(hbox({mark, ui::plain(ui::pad(item.label, 14)), ui::dim(ui::fit(item.detail, 64))}));
    }
    return l;
}

Element Wizard::hardware_strip() const {
    const Hardware& h = st_.h;
    const Gpu* g = shown_gpu(h, st_.module);
    const double vram_gb = g ? nominal_vram_gb(g->vram_total) : 0.0;
    const std::string summary =
        h.os == "macos" ? std::format("{} · {:.0f} GB unified", gpu_label(g), nominal_ram_gb(h))
                        : std::format("{} ({:.0f} GB VRAM) · {:.0f} GB RAM", gpu_label(g), vram_gb, nominal_ram_gb(h));
    // A "!" says there is something to check; the words say where it stands
    const std::string why = " · Esc: what to check";
    const int max_w = std::max(10, cols_ - 4 - (show_machine_ ? string_width(why) : 0));
    Elements cells = {show_machine_ ? ui::warn("! ") : ui::good("✓ "), ui::plain(ui::fit(summary, max_w))};
    if (show_machine_) cells.push_back(ui::dim(why));
    return hbox(std::move(cells));
}

Element Wizard::machine_body() {
    Elements l = {ui::title("Your machine"), support_row()};
    for (Element& r : machine_rows()) l.push_back(std::move(r));
    const Hardware& h = st_.h;
    if (const offer::HwClass* c = offer::find_hw_class(st_.match.cls)) {
        l.push_back(hbox(
            {ui::plain(ui::pad("Model class", 16)), ui::title(class_title(*c, st_.match.exact, h.os == "macos"))}));
    } else if (st_.match.no_gpu) {
        l.push_back(hbox({ui::plain(ui::pad("Model class", 16)), ui::title("none, no GPU with a known memory size")}));
    }
    l.push_back(ui::blank());
    if (st_.unfinished) l.push_back(ui::warn(kUnfinishedNote));
    for (Element& r : preflight_rows()) l.push_back(std::move(r));
    // a note wraps under its mark: the cause and the way out are at its end
    for (const Note& n : st_.module ? st_.module->check(h, s()) : std::vector<Note>{})
        for (const std::string& line : ui::wrap_lines((n.warn ? "! " : "· ") + n.text, std::max(60, cols_ - 2)))
            l.push_back(n.warn ? ui::bad(line) : ui::warn(line));
    if (!message_.empty())
        for (const std::string& line : ui::wrap_lines(message_, std::max(40, cols_ - 2))) l.push_back(ui::bad(line));
    return vbox(l);
}

Element Wizard::tasks_body() {
    const int n_spoken = static_cast<int>(visible_spoken_indices(st_.selection, more_languages_).size()) + 1;
    Elements l;
    l.push_back(ui::title("Set up tona"));
    l.push_back(hardware_strip());
    if (st_.unfinished) l.push_back(ui::warn(kUnfinishedNote));
    // A second run says what is there already: it is not a first install
    if (const std::string v = installed_version(target_); !v.empty())  // one readlink, only on this page
        l.push_back(ui::dim("Installed: tona " + v + (st_.had_conf ? ", your choices from the last setup" : "")));
    if (const std::string why = no_model_note(st_.match.budget); !why.empty())
        for (const std::string& line : ui::wrap_lines("! " + why, std::max(40, cols_ - 2))) l.push_back(ui::bad(line));
    l.push_back(ui::blank());
    append_spoken_chips(l, st_.selection, more_languages_, cursor_, cols_);
    l.push_back(ui::blank());
    append_coding_chips(l, st_.selection, n_spoken, cursor_);
    l.push_back(ui::blank());
    append_knowledge_row(l, st_.selection, n_spoken + static_cast<int>(coding_chips().size()), cursor_);
    if (!message_.empty()) {
        l.push_back(ui::blank());
        l.push_back(ui::warn(message_));
    }
    return vbox(l);
}

namespace {

int move_step1_cursor(int cursor, int n_spoken, int total, const Event& e) {
    if (e == Event::Tab) return (cursor + 1) % total;
    if (e == Event::TabReverse) return (cursor + total - 1) % total;
    if (ui::is_right(e)) return std::min(total - 1, cursor + 1);
    if (ui::is_left(e)) return std::max(0, cursor - 1);
    if (ui::is_down(e)) return cursor < n_spoken ? n_spoken + std::min(cursor, 3) : std::min(total - 1, cursor + 4);
    if (ui::is_up(e)) {
        if (cursor >= n_spoken && cursor < n_spoken + 4) return std::min(n_spoken - 1, cursor - n_spoken);
        return cursor >= n_spoken + 4 ? cursor - 4 : cursor;
    }
    return -1;
}

}  // namespace

bool Wizard::key_tasks(const Event& e) {
    const std::vector<size_t> vis = visible_spoken_indices(st_.selection, more_languages_);
    const int more_idx = static_cast<int>(vis.size());
    const int n_spoken = more_idx + 1;
    const int n_chips = static_cast<int>(coding_chips().size());
    const int total = n_spoken + n_chips + 1;  // the chips and the knowledge row
    if (const int moved = move_step1_cursor(cursor_, n_spoken, total, e); moved >= 0) return cursor_ = moved, true;
    if (ui::is_space(e) || (e == Event::Return && cursor_ == more_idx)) {
        if (cursor_ == more_idx) {
            more_languages_ = !more_languages_;
            cursor_ =
                std::min(cursor_, static_cast<int>(visible_spoken_indices(st_.selection, more_languages_).size()));
            return true;
        }
        if (cursor_ < more_idx)
            toggle_knowledge_language(st_.selection, knowledge_languages()[vis[static_cast<size_t>(cursor_)]].id);
        else if (cursor_ < n_spoken + n_chips)
            toggle_coding_chip(st_.selection, static_cast<size_t>(cursor_ - n_spoken), st_.match.budget);
        else
            toggle_task(st_.selection, "knowledge", st_.match.budget);
        sync_selection_settings();
        return message_.clear(), true;
    }
    if (e == Event::Return) return forward(), true;
    if (ui::is_back(e)) return back(), true;
    return true;
}

}  // namespace tona::install
