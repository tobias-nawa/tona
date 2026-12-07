// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Wizard core: the frame around the pages, navigation and the keys that mean the same everywhere. The pages are in
// tui_pages.cpp, tui_room.cpp and tui_states.cpp, the installation thread in tui_install.cpp.
#include "tui.h"

#include <algorithm>
#include <cstdio>
#include <format>
#include <utility>

#include "core/pkgs.h"
#include "core/preflight.h"
#include "ftxui/screen/terminal.hpp"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

Wizard::Wizard(Start start, Options opts, Target target)
    : target_(std::move(target)), opts_(std::move(opts)), st_(std::move(start)) {
    pk_ = check_packages(st_.h, st_.module ? st_.module->packages(st_.h) : std::vector<Package>{}, target_.release);
    server_only_ = s().use == "server";
    priority_ = priority_from_id(s().priority);
    if (!st_.module) {
        view_ = View::NoGpu;
    } else {
        const auto checks = preflight_checks(st_.h, st_.module, st_.match, s().port);
        bool warn = false;
        for (const Note& n : st_.module->check(st_.h, s())) warn |= n.warn;
        show_machine_ = !preflight_all_ok(checks) || warn;
        page_ = show_machine_ ? Page::Machine : Page::Tasks;
    }
}

Wizard::~Wizard() {
    if (worker_.joinable()) worker_.join();
}

std::string Wizard::page_name(Page p) const {
    switch (p) {
        case Page::Machine:
            return "Hardware";
        case Page::Tasks:
            return "1 Tasks & Languages";
        case Page::Models:
            return "2 Models";
        case Page::Options:
            return "3 Options";
        case Page::Review:
            return "4 Review";
    }
    return "";
}

Element Wizard::crumbs() {
    Elements parts;
    for (Page p : page_order(st_.selection, show_machine_)) {
        if (!parts.empty()) parts.push_back(ui::dim(" › "));
        parts.push_back(p == page_ ? ui::pill(page_name(p)) : ui::dim(page_name(p)));
    }
    return hbox(parts);
}

Element Wizard::frame(const Element& content, Element keys) {
    // while the steps run and after them the pages are behind us: no step count of the pages, no crumbs
    if (installing_ && page_ == Page::Review && view_ == View::Pages) {
        const auto [head, tail] = run_header();
        Element top = finishing_now() ? ui::spread_good(head, tail, cols_) : ui::spread(head, tail, cols_);
        return vbox(
            {std::move(top), ui::rule(), content | size(HEIGHT, EQUAL, rows_ - 4), ui::rule(), std::move(keys)});
    }
    const std::vector<Page> order = page_order(st_.selection, show_machine_);
    const auto at = std::find(order.begin(), order.end(), page_);
    const std::string step = std::format("{}/{}", at - order.begin() + 1, order.size());
    return vbox({ui::spread("Set up Tona", "tona setup  " + step, cols_), crumbs(), ui::rule(),
                 content | size(HEIGHT, EQUAL, rows_ - 5), ui::rule(), std::move(keys)});
}

Element Wizard::too_small(int w, int h) {
    return vbox({ui::bad("The terminal is too small."), ui::plain("Tona needs at least 80 × 24 characters."),
                 ui::plain(std::format("{} {} × {}.", "Right now it is", w, h)),
                 ui::plain("Make the window larger and it goes on at once."), ui::dim("q  close")});
}

Element Wizard::body() {
    switch (view_) {
        case View::Details:
            return details_body();
        case View::Advanced:
            return advanced_body();
        case View::Help:
            return help_body();
        case View::NoGpu:
            return no_gpu_body();
        case View::NoSpace:
            return no_space_body();
        case View::Failed:
            return failed_body();
        case View::Pages:
            break;
    }
    switch (page_) {
        case Page::Machine:
            return machine_body();
        case Page::Tasks:
            return tasks_body();
        case Page::Models:
            return models_body();
        case Page::Options:
            return options_body();
        case Page::Review:
            return review_body();
    }
    return ui::blank();
}

namespace {

// The key hints of every page and state: bold key plus dimmed description
enum KeyLine {
    kHelp,
    kDetails,
    kAdvanced,
    kNoGpu,
    kNoSpace,
    kFailed,
    kMachine,
    kTasks,
    kModels,
    kSearch,
    kOptions,
    kReviewReady,
    kReviewRunning,
    kReviewDone,
    kFinish
};

const std::vector<ui::KeyHint>& hints_for(int k) {
    static const std::vector<ui::KeyHint> kTable[] = {
        {{"Esc", "back"}},
        {{"Esc", "back"}, {"?", "help"}},
        {{"↑↓", "row"}, {"←→", "choice"}, {"", "type a number"}, {"Esc", "back"}, {"?", "help"}},
        {{"↑↓", "choose"}, {"Enter", "go on"}, {"b", "report"}, {"?", "help"}, {"q", "quit"}},
        {{"↑↓", "choose"}, {"Enter", "take"}, {"p", "check again"}, {"Esc", "back"}, {"?", "help"}},
        {{"↑↓", "choose"}, {"Enter", "run"}, {"l", "log"}, {"?", "help"}},
        {{"Enter", "next"}, {"?", "help"}, {"q", "quit"}},
        {{"←↑↓→", "choose"}, {"Space", "on/off"}, {"Enter", "next"}, {"?", "help"}},
        {{"↑↓", "move"},
         {"Space", "on/off"},
         {"/", "search"},
         {"s", "sort"},
         {"i", "details"},
         {"Enter", "next"},
         {"Esc", "back"},
         {"?", "help"}},
        {{"", "type to search"}, {"↑↓", "choose"}, {"Enter", "keep"}, {"Esc", "clear"}},
        {{"↑↓", "row"}, {"←→", "choice"}, {"e", "more"}, {"Enter", "next"}, {"Esc", "back"}, {"?", "help"}},
        {{"Enter", "install"}, {"e", "more"}, {"Esc", "back"}, {"?", "help"}},
        {{"l", "log"}, {"Ctrl+C", "ends after the step; a download resumes where it left off"}},
        {{"Enter", "finish"}, {"k", "key"}, {"l", "log"}},
        {{"↑↓", "choose"}, {"Space", "on/off"}, {"Enter", "apply"}},
    };
    return kTable[k];
}

}  // namespace

int Wizard::page_keys() const {
    switch (page_) {
        case Page::Machine:
            return kMachine;
        case Page::Tasks:
            return kTasks;
        case Page::Models:
            return kModels;
        case Page::Options:
            return kOptions;
        case Page::Review:
            break;
    }
    return !installing_ ? kReviewReady : finishing_now() ? kFinish : finished_ ? kReviewDone : kReviewRunning;
}

Element Wizard::keys_element() {
    int k = kMachine;
    switch (view_) {
        case View::Help:
            k = kHelp;
            break;
        case View::Details:
            k = kDetails;
            break;
        case View::Advanced:
            k = kAdvanced;
            break;
        case View::NoGpu:
            k = kNoGpu;
            break;
        case View::NoSpace:
            k = kNoSpace;
            break;
        case View::Failed:
            k = kFailed;
            break;
        case View::Pages:
            k = searching() ? kSearch : page_keys();
            break;
    }
    return ui::key_hints(hints_for(k));
}

// The installation thread cannot touch the view; the screen follows its flag here
void Wizard::sync_view() {
    if (fetch_failed_ && finished_ && page_ == Page::Review && view_ == View::Pages) view_ = View::Failed, cursor_ = 0;
}

Element Wizard::render() {
    sync_view();
    const Dimensions d = Terminal::Size();
    if (d.dimx < ui::kWidth || d.dimy < ui::kHeight) return too_small(d.dimx, d.dimy);
    cols_ = d.dimx, rows_ = d.dimy;
    return frame(body(), keys_element());
}

std::vector<int> Wizard::task_rows() const {
    std::vector<int> rows;
    for (size_t i = 0; i < offer::tasks().size(); i++)
        if (offer::tasks()[i].available && !fitting_models(offer::tasks()[i].id, st_.match.budget).empty())
            rows.push_back(static_cast<int>(i));
    return rows;
}

void Wizard::enter_page(Page p) {
    page_ = p, cursor_ = 0, message_.clear(), view_ = View::Pages;
    if (p == Page::Models) list_ = list::ListState{};
    if (p == Page::Options) options_changed();
    if (p == Page::Review) plan_ = plan_steps(st_.h, s(), target_);
}

// Per language once: a later visit keeps what the user switched off on the model page
void Wizard::adopt_language_models() {
    Selection fresh = st_.selection;
    fresh.languages.clear();
    for (const std::string& l : st_.selection.languages)
        if (!contains(seen_languages_, l)) fresh.languages.push_back(l);
    fresh.knowledge_languages.clear();
    for (const std::string& l : st_.selection.knowledge_languages)
        if (!contains(seen_knowledge_languages_, l)) fresh.knowledge_languages.push_back(l);
    seen_languages_ = st_.selection.languages;
    seen_knowledge_languages_ = st_.selection.knowledge_languages;
    const std::string dir = models_dir_of(target_);
    for (const std::string& id : proposed_models(fresh, st_.match.budget)) {
        if (contains(st_.selection.models, id)) continue;
        Selection trial = st_.selection;
        toggle_model(trial, id, st_.match.budget);
        if (fits(apply_selection(s(), trial), dir, static_cast<uint64_t>(st_.h.disk_free)))
            st_.selection = trial;
        else if (!contains(unfit_, id))
            unfit_.push_back(id);
    }
    s() = apply_selection(s(), st_.selection);
}

void Wizard::forward() {
    if (page_ == Page::Tasks) {
        if (st_.selection.tasks.empty()) {
            message_ = "Choose at least one task.";
            return;
        }
        adopt_language_models();
    }
    if (page_ == Page::Models) {
        if (st_.selection.models.empty()) {
            message_ = "Choose at least one model.";
            return;
        }
        s() = apply_selection(s(), st_.selection);
        check_space();
        if (view_ == View::NoSpace) return;
    }
    if (page_ != Page::Review) enter_page(next_page(page_, st_.selection, show_machine_));
}

void Wizard::back() {
    if (installing_ && !finished_) return;
    const Page first = page_order(st_.selection, show_machine_).front();
    if (page_ != first) enter_page(prev_page(page_, st_.selection, show_machine_));
}

// Keys with the same meaning on every page and state
bool Wizard::key_common(const Event& e) {
    if (e == Event::Character('?') && view_ != View::Help) {
        before_help_ = view_;
        view_ = View::Help;
        return true;
    }
    if (view_ == View::Help) {
        if (e == Event::Escape || e == Event::Character('?') || e == Event::Backspace) view_ = before_help_;
        return true;
    }
    if (e == Event::Character('q')) {
        if (installing_ && !finished_) {
            message_ =
                "Still running. Ctrl+C ends after the current step; what is loaded stays and the next run goes on.";
            return true;
        }
        leave();
        return true;
    }
    return false;
}

// Keys of a state that covers the pages
bool Wizard::on_view_event(const Event& e) {
    switch (view_) {
        case View::Advanced:
            return key_advanced(e);
        case View::NoGpu:
            return key_no_gpu(e);
        case View::NoSpace:
            return key_no_space(e);
        case View::Failed:
            return key_failed(e);
        case View::Details:
            if (ui::is_back(e) || e == Event::Character('i')) view_ = View::Pages;
            return true;
        case View::Help:
        case View::Pages:
            break;
    }
    return true;
}

bool Wizard::on_event(const Event& e) {
    sync_view();
    const Dimensions d = Terminal::Size();
    if (d.dimx < ui::kWidth || d.dimy < ui::kHeight) return e == Event::Character('q') ? (leave(), true) : true;
    if (editing_) return view_ == View::Advanced ? key_advanced(e) : key_options(e);
    if (searching()) return key_models(e);  // q and ? are text in the search field
    if (key_common(e)) return true;
    if (view_ != View::Pages) return on_view_event(e);
    switch (page_) {
        case Page::Machine:
            if (e == Event::Return) forward();
            return true;
        case Page::Tasks:
            return key_tasks(e);
        case Page::Models:
            return key_models(e);
        case Page::Options:
            return key_options(e);
        case Page::Review:
            return key_review(e);
    }
    return false;
}

int Wizard::run() {
    interactive_ = true;
    auto ui_component =
        Renderer([this] { return render(); }) | CatchEvent([this](const Event& e) { return on_event(e); });
    screen_.Loop(ui_component);
    if (worker_.joinable()) worker_.join();
    return result_;
}

}  // namespace tona::install

int run_tui(const tona::install::Options& o, const tona::install::Target& target) {
    using namespace tona::install;
    Start st;
    FlowError err;
    if (!make_start(o, target, true, st, err)) {
        std::fprintf(stderr, "tona setup: %s\n", err.text.c_str());
        return err.code;
    }
    Wizard w(std::move(st), o, target);
    return w.run();
}
