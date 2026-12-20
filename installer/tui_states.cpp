// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The review page (the model tables are in tui_pick.cpp) and the non-page states:
// no suitable GPU, not enough space, download failed, help.
#include <algorithm>
#include <cmath>
#include <format>
#include <sstream>

#include "core/context_plan.h"
#include "core/describe.h"
#include "core/licence.h"
#include "core/preflight.h"
#include "tui.h"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

Element plan_line(const std::string& prefix, const std::string& text) {
    const size_t at = text.find("(already here)");
    if (at == std::string::npos) return hbox({ui::dim(prefix), ui::plain(text)});
    return hbox({ui::dim(prefix), ui::plain(text.substr(0, at)), ui::good(text.substr(at))});
}

// The numbered steps of the plan; a step without text (the drafter, part of its model) has no row
Elements Wizard::plan_rows() const {
    Elements l;
    size_t number = 0;
    for (size_t i = 0; i < plan_.size(); i++) {
        const std::string label = step_label(i);
        if (label.empty()) continue;
        const std::string text = label + (plan_[i].done && !label.contains("already here") ? " (done)" : "");
        number++;
        const std::vector<std::string> lines = ui::wrap_lines(text, 72);
        for (size_t k = 0; k < lines.size(); k++)
            l.push_back(plan_line(k == 0 ? std::format("{:>2}. ", number) : "    ", lines[k]));
    }
    return l;
}

// What the install will do, in order, before Enter starts it
Element Wizard::plan_body() const {
    Elements l = {ui::title("What setup will do"), ui::blank()};
    for (Element& row : plan_rows()) l.push_back(std::move(row));
    if (target_.release) {
        l.push_back(ui::blank());
        for (const std::string& w : ui::wrap_lines("Then the last page asks about the desktop launcher, the update "
                                                   "checks, and PATH when it needs a change.",
                                                   76))
            l.push_back(ui::dim(w));
    }
    return vbox(std::move(l));
}

Element Wizard::review_body() {
    if (installing_) return finishing() ? finish_body() : step_rows();
    return pick_body();
}

bool Wizard::key_review_installing(const Event& e) {
    if (finishing()) return key_finish(e);
    if (e == Event::Character('l')) show_log_ = !show_log_;
    if (!finished_) return true;
    if (result_ != 0) return e == Event::Return ? (leave(), true) : true;  // stopped: the next run goes on
    if (e == Event::Return) leave();
    if (e == Event::Character('k')) show_api_key_ = !show_api_key_;
    return true;
}

bool Wizard::key_review(const Event& e) {
    if (installing_) return key_review_installing(e);
    if (e.is_mouse()) return mouse_pick(e);
    if (key_pick(e)) return true;
    if (e == Event::Character('o'))
        return options_changed(), cursor_ = 0, view_ = View::Options, message_.clear(), true;
    if (e == Event::Character('w')) {  // the steps the install will run, before it starts
        sync_selection_settings();
        make_plan();
        return view_ = View::Plan, true;
    }
    if (e == Event::Character('e'))
        return before_advanced_ = View::Pages, adv_cursor_ = 0, view_ = View::Advanced, message_.clear(), true;
    if (e == Event::Character('i')) {
        const PickPage page = pick_page();
        if (cursor_ < static_cast<int>(page.rows.size()))
            return list_.cursor_id = page.rows[static_cast<size_t>(cursor_)].card->id, before_details_ = View::Pages,
                   view_ = View::Details, true;
        return true;
    }
    if (e == Event::Return) {
        if (st_.selection.models.empty()) return message_ = "Tick at least one model.", true;
        sync_selection_settings();
        options_changed();
        check_space();
        if (view_ == View::NoSpace) return true;
        if (begin_policy_review()) return true;
        return start_install(), true;
    }
    if (ui::is_back(e)) return back(), true;
    return true;
}

Element Wizard::help_body() {
    const auto k = [](const char* key, const std::string& what) { return ui::plain(ui::pad(key, 14) + what); };
    return vbox({ui::title("Help"), ui::blank(), k("↑↓←→ / Tab", "move between choices"),
                 k("Space", "toggle a choice on or off"), k("Enter", "continue or install"),
                 k("o  e", "options / advanced engine tuning"), k("i  w", "model details / the steps of the install"),
                 k("Esc ⌫", "back, leave a field"), k("?  q", "this help / quit"), ui::blank(), ui::title("Words"),
                 ui::plain("token          word piece, about ¾ of a word"),
                 ui::plain("write (decode) how fast the answer appears"),
                 ui::plain("read (prefill) how fast tona reads your prompt"),
                 ui::plain("speed          estimate for this machine, explained in:"),
                 ui::plain("               " + ui::docs_link("docs/use/installer.md#speed-estimate"))});
}

Element Wizard::no_gpu_body() {
    Elements l;
    if (report_) {
        // the report alone: it is long, and the rows of the machine above it are in it
        l.push_back(ui::title("Report for developers"));
        std::stringstream text(hardware_text(st_.h, nullptr));
        for (std::string row; std::getline(text, row);)
            for (const std::string& w : ui::wrap_lines(row, std::max(60, cols_ - 2))) l.push_back(ui::dim(w));
    } else {
        l = {ui::title("Your machine"), support_row()};
        for (Element& r : machine_rows()) l.push_back(std::move(r));
        l.push_back(ui::bad("Tona has no backend for this graphics card yet."));
        for (Element& r : preflight_rows()) l.push_back(std::move(r));
    }
    l.push_back(ui::blank());
    l.push_back(ui::title("What you can do now"));
    l.push_back(ui::highlight(ui::plain(ui::cursor(true) + "Quit, nothing is installed"), true));
    for (Element& w :
         ui::wrap("Supported: AMD Radeon RX 7700 XT, 7800 XT, 9060 XT, 9070, R9700; NVIDIA RTX 30, 40 and 50 "
                  "series; Apple silicon."))
        l.push_back(std::move(w));
    // the report page does not send the reader to the key that opened it
    l.push_back(ui::dim(report_ ? "tona changed nothing. Developers: docs/backends/README.md"
                                : "tona changed nothing. Report for developers: key b (docs/backends/README.md)"));
    return vbox(l);
}

bool Wizard::key_no_gpu(const Event& e) {
    if (e == Event::Return || ui::is_back(e)) return leave(), true;
    if (e == Event::Character('b')) report_ = !report_;
    return true;
}

Element Wizard::no_space_body() {
    const uint64_t load = bytes_to_load(s(), models_dir_of(target_));
    Elements l = {ui::title("Your models"),
                  ui::bad("Not enough space:"),
                  ui::plain(disk_need_text(load, static_cast<uint64_t>(std::max<int64_t>(0, st_.h.disk_free))) + "."),
                  ui::dim("The buffer is room for conversations on the SSD."),
                  ui::blank(),
                  ui::title("What you can do")};
    for (size_t i = 0; i < space_opts_.size(); i++) {
        const bool here = static_cast<int>(i) == cursor_;
        // Wrapped, not cut: what comes "not now" is at the end of the line
        const std::vector<std::string> lines = ui::wrap_lines(space_opts_[i].label, std::max(20, cols_ - 4));
        for (size_t k = 0; k < lines.size(); k++)
            l.push_back(ui::highlight(ui::plain((k == 0 ? ui::cursor(here) : "  ") + lines[k]), here));
        if (!space_opts_[i].note.empty()) l.push_back(ui::dim("    " + space_opts_[i].note));
    }
    if (space_opts_.empty()) l.push_back(ui::warn("None of it fits. Free some space, then p."));
    l.push_back(ui::blank());
    l.push_back(ui::dim("Nothing is downloaded before it fits."));
    return vbox(l);
}

void Wizard::check_space() {
    const std::string dir = models_dir_of(target_);
    if (target_.release && places_.empty()) places_ = find_places(dir);
    if (fits(s(), dir, static_cast<uint64_t>(st_.h.disk_free))) return;
    SpaceContext ctx;
    ctx.free_bytes = static_cast<uint64_t>(st_.h.disk_free), ctx.models_dir = dir, ctx.places = places_;
    space_opts_ = space_options(s(), st_.selection, st_.match.budget, ctx);
    view_ = View::NoSpace, cursor_ = 0;
}

int64_t Wizard::read_free_disk() const { return disk_probe_ ? disk_probe_() : free_disk_bytes(models_dir_of(target_)); }

void Wizard::recheck_space() {
    if (const int64_t free = read_free_disk(); free >= 0) st_.h.disk_free = free;
    view_ = View::Pages;
    check_space();
}

// Too little space is on the screen: the check of the machine page, "Need ... more" under the models, or the page of
// its own. Not during the run, whose own downloads change the number.
bool Wizard::disk_short() const {
    if (installing_) return false;
    if (view_ == View::NoSpace) return true;
    if (view_ != View::Pages) return false;
    return page_ == Page::Machine ? !enough_disk(st_.h, selected_download())
                                  : page_ == Page::Review && pick_short_of_space();
}

// The free space is read once at the start. While a page says there is too little, it is read again every few seconds,
// so space the user frees shows without a restart. With enough space nothing is read and nothing wakes the screen.
void Wizard::refresh_free_disk() {
    disk_watch_ = disk_short();
    const auto now = std::chrono::steady_clock::now();
    if (!disk_watch_ || !disk_probe_ || now - disk_read_at_ < disk_every_) return;
    disk_read_at_ = now;
    const int64_t free = disk_probe_();
    if (free < 0 || free == st_.h.disk_free) return;
    st_.h.disk_free = free;
    if (view_ == View::NoSpace) {
        // back on the page when it fits now, else the choices for the new number with the cursor where it was
        const int at = cursor_;
        view_ = View::Pages, cursor_ = 0;
        check_space();
        if (view_ == View::NoSpace) cursor_ = std::clamp(at, 0, std::max(0, static_cast<int>(space_opts_.size()) - 1));
    }
    disk_watch_ = disk_short();
}

void Wizard::apply_space_option(size_t i) {
    const SpaceOption& o = space_opts_[i];
    st_.selection = o.selection;
    sync_selection_settings();
    if (!o.place.empty()) {
        target_.models_dir = o.place + "/models";
        s().models_dir = target_.models_dir;
        for (const Place& p : places_)
            if (o.place == p.path + "/tona") st_.h.disk_free = static_cast<int64_t>(p.free_bytes);
    }
    view_ = View::Pages, cursor_ = 0;
    check_space();
}

bool Wizard::key_no_space(const Event& e) {
    const int n = static_cast<int>(space_opts_.size());
    if (ui::is_down(e) && cursor_ + 1 < n) return ++cursor_, true;
    if (ui::is_up(e) && cursor_ > 0) return --cursor_, true;
    if (e == Event::Return && cursor_ < n) return apply_space_option(static_cast<size_t>(cursor_)), true;
    if (e == Event::Character('p')) return recheck_space(), true;
    if (ui::is_back(e)) return view_ = View::Pages, cursor_ = 0, true;
    return true;
}

// The names for `tona setup --models` of the downloads that failed (the model of the setup when none is named)
std::string Wizard::failed_models() {
    std::string names;
    {
        std::lock_guard lk(log_mu_);
        for (size_t i = 0; i < plan_.size() && i < state_.size(); i++) {
            const std::string id = state_[i] == StepState::Failed ? model_of_step_title(plan_[i].title) : "";
            if (!id.empty()) names += (names.empty() ? "" : ",") + id;
        }
    }
    return names.empty() ? s().model : names;
}

// The failed step of the plan and what it said; nothing else of the run: the page must leave room for its choices
Element Wizard::failed_body() {
    Elements l = {ui::title("Here we go"), ui::bad("Download failed")};
    if (show_log_) {
        std::lock_guard lk(log_mu_);
        const int rows = std::max(4, rows_ - 4 - 9);  // title, message, hint, blank, title, two choices, hint
        for (const std::string& row : log_tail(log_, std::max(ui::kWidth - 1, cols_ - 1), rows))
            l.push_back(ui::dim(row));
    } else {
        std::lock_guard lk(log_mu_);
        for (size_t i = 0; i < plan_.size(); i++)
            if (state_[i] == StepState::Failed)
                for (Element& r : step_row(i)) l.push_back(std::move(r));
        if (step_out_.empty() && !log_.empty())
            for (const std::string& w : ui::wrap_lines(log_.back(), std::max(60, cols_ - 4))) l.push_back(ui::bad(w));
    }
    l.push_back(ui::dim("What is there stays and is verified."));
    l.push_back(ui::blank());
    l.push_back(ui::title("What you can do"));
    const char* const en[] = {"Resume", "Quit; the next tona setup goes on"};
    for (int i = 0; i < 2; i++) l.push_back(ui::highlight(ui::plain(ui::cursor(i == cursor_) + en[i]), i == cursor_));
    l.push_back(ui::dim("Same from a shell: tona setup --models " + failed_models() + " --yes"));
    return vbox(l);
}

bool Wizard::key_failed(const Event& e) {
    if (ui::is_down(e) && cursor_ < 1) return ++cursor_, true;
    if (ui::is_up(e) && cursor_ > 0) return --cursor_, true;
    if (e == Event::Character('l')) return show_log_ = !show_log_, true;
    if (e == Event::Return) {
        if (cursor_ == 1) return leave(), true;
        if (worker_.joinable()) worker_.join();
        fetch_failed_ = false, show_log_ = false, view_ = View::Pages;
        return start_install(), true;
    }
    return true;
}

}  // namespace tona::install
