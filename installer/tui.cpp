// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Wizard core: the frame around the 2-step pages, navigation and the keys that mean the same everywhere.
// Step 1 & Hardware live in tui_pages.cpp, all-models picker in tui_models.cpp, options/advanced in tui_room.cpp,
// Step 2 & states in tui_states.cpp, installation thread in tui_install.cpp.
#include "tui.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <format>
#include <mutex>
#include <thread>
#include <utility>

#include "core/catalog.h"
#include "core/config.h"
#include "core/context_plan.h"
#include "core/pkgs.h"
#include "core/port.h"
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
    if (st_.had_conf) {
        const double planned_ram = room_plan(st_.h, server_only_, priority_, s().vram_gb).tona;
        ram_custom_ = std::abs(s().ram_gb - planned_ram) > 0.05;
        drafter_custom_ = !s().model.empty() && s().drafter != default_drafter(s().model, s()) &&
                          (s().drafter == "none" || !drafter_entry_id(s().drafter, s().model).empty());
    }
    // A fresh start with nothing named (a file without models counts as fresh): the first-run selection of `tona setup
    // --yes` (already applied by make_start, and applied here for a Start that was built by hand)
    if (!opts_.names_something() && !st_.conf_models) {
        st_.selection = guided_defaults(std::move(st_.selection), st_.match.budget);
        sync_selection_settings();
    }
    probe_running_server();
    if (!st_.module) {
        view_ = View::NoGpu;
    } else {
        const auto checks = preflight_checks(st_.h, st_.module, st_.match, s().port, selected_download());
        bool warn = false;
        for (const Note& n : st_.module->check(st_.h, s())) warn |= n.warn;
        show_machine_ = !preflight_all_ok(checks) || warn;
        page_ = show_machine_ ? Page::Machine : Page::Tasks;
    }
}

Wizard::~Wizard() {
    if (policy_worker_.joinable()) policy_worker_.join();
    if (worker_.joinable()) worker_.join();
}

std::string Wizard::page_name(Page p) const {
    switch (p) {
        case Page::Machine:
            return "Hardware";
        case Page::Tasks:
            return "1 Languages & Coding";
        case Page::Review:
            return "2 Recommended";
    }
    return "";
}

Element Wizard::frame(const Element& content, Element keys) {
    if (installing_ && page_ == Page::Review && view_ == View::Pages) {
        const auto [head, tail] = run_header();
        Element top = finishing_now() ? ui::spread_good(head, tail, cols_) : ui::spread(head, tail, cols_);
        return vbox(
            {std::move(top), ui::rule(), content | size(HEIGHT, EQUAL, rows_ - 4), ui::rule(), std::move(keys)});
    }
    // The page without a supported card is no step of the setup: nothing follows it, so it carries no counter
    const std::string step = view_ == View::NoGpu ? "" : page_counter(page_, page_order(st_.selection, show_machine_));
    const bool step1 = page_ == Page::Tasks && view_ == View::Pages;
    Element top = step1 ? ui::spread("tona setup", step, cols_)
                        : ui::spread("Set up tona", step.empty() ? "tona setup" : "tona setup  " + step, cols_);
    return vbox({std::move(top), ui::rule(), content | size(HEIGHT, EQUAL, rows_ - 4), ui::rule(), std::move(keys)});
}

Element Wizard::too_small(int w, int h) {
    return vbox({ui::bad("The terminal is too small."), ui::plain("tona needs at least 80 × 24 characters."),
                 ui::plain(std::format("{} {} × {}.", "Right now it is", w, h)),
                 ui::plain("Make the window larger and it goes on at once."), ui::dim("q  close")});
}

Element Wizard::body() {
    switch (view_) {
        case View::Options:
            return options_body();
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
        case View::Policy:
            return policy_body();
        case View::Failed:
            return failed_body();
        case View::Plan:
            return plan_body();
        case View::Pages:
            break;
    }
    switch (page_) {
        case Page::Machine:
            return machine_body();
        case Page::Tasks:
            return tasks_body();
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
    kPolicy,
    kFailed,
    kMachine,
    kMachineStopped,  // the GPU cannot be reached: Enter explains and does not go on
    kTasks,
    kModels,
    kSearch,
    kOptions,
    kReviewReady,
    kReviewRunning,
    kReviewDone,
    kReviewStopped,
    kReviewLog,
    kDetailsLong,
    kFinish,
    kPolicyFailed,
    kPolicyLoading,
    kReviewDoneNoKey  // no API key row on the page, so no [k]
};

const std::vector<ui::KeyHint>& hints_for(int k) {
    static const std::vector<ui::KeyHint> kTable[] = {
        {{"Esc/?", "back"}},
        {{"Esc", "back"}, {"?", "help"}},
        {{"↑↓", "row"}, {"←→", "choice"}, {"", "type a number"}, {"Esc", "back"}, {"?", "help"}},
        {{"b", "report"}, {"?", "help"}, {"Enter/q", "quit"}},
        {{"↑↓", "choose"}, {"Enter", "take"}, {"p", "check again"}, {"Esc", "back"}, {"?", "help"}},
        {{"Enter/y", "accept and install"}, {"Esc/n", "back"}, {"?", "help"}},
        {{"↑↓", "choose"}, {"Enter", "run"}, {"l", "log"}, {"?", "help"}},
        {{"Enter", "continue"}, {"?", "help"}, {"q", "quit"}},
        {{"?", "help"}, {"q", "quit"}},
        {{"Enter", "continue"}, {"Space", "toggle"}, {"↑↓←→/Tab", "move"}, {"q", "quit"}},
        {{"↑↓", "move"}, {"Space", "toggle"}, {"/", "search"}, {"s", "sort"}, {"i", "details"}, {"Esc", "done"}},
        {{"", "type to search"}, {"↑↓", "choose"}, {"Enter", "keep"}, {"Esc", "clear"}},
        {{"↑↓", "row"}, {"←→/Space", "change"}, {"e", "more"}, {"Esc", "back"}},
        {{"Enter", "install"}, {"Space", "tick"}, {"↑↓", "move"}, {"o", "options"}, {"w", "steps"}, {"Esc", "back"}},
        {{"l", "log"}, {"Ctrl+C", "stops now; finished downloads stay, the next run goes on"}},
        {{"Enter", "finish"}, {"k", "key"}, {"l", "log"}},
        {{"Enter/q", "quit"}, {"l", "log"}, {"?", "help"}},
        {{"Enter", "finish"}, {"l", "back"}},
        {{"↑↓", "scroll"}, {"Esc", "back"}, {"?", "help"}},
        {{"↑↓", "choose"}, {"Space", "on/off"}, {"Enter/q/Esc", "apply"}},
        {{"r", "retry"}, {"Esc/n", "back"}, {"?", "help"}},
        {{"Esc/n", "back"}, {"?", "help"}},
        {{"Enter", "finish"}, {"l", "log"}},
    };
    return kTable[k];
}

}  // namespace

int Wizard::page_keys() const {
    switch (page_) {
        case Page::Machine:
            return gpu_access_fix(st_.h, st_.module).empty() ? kMachine : kMachineStopped;
        case Page::Tasks:
            return kTasks;
        case Page::Review:
            break;
    }
    if (!installing_) return kReviewReady;
    if (finishing_now()) return kFinish;
    if (!finished_) return kReviewRunning;
    if (result_ != 0) return kReviewStopped;
    if (show_log_) return kReviewLog;
    return s().api_key || s().network ? kReviewDone : kReviewDoneNoKey;
}

// The licence page offers what acts in its state: accept when the terms are in, retry when they could not be fetched
int Wizard::policy_keys() const {
    std::lock_guard lk(log_mu_);
    return policy_.state == PolicyLoad::Failed    ? kPolicyFailed
           : policy_.state == PolicyLoad::Loading ? kPolicyLoading
                                                  : kPolicy;
}

Element Wizard::keys_element() {
    int k = kMachine;
    switch (view_) {
        case View::Options:
            k = kOptions;
            break;
        case View::Help:
            k = kHelp;
            break;
        case View::Details:
            k = details_overflow() > 0 ? kDetailsLong : kDetails;
            break;
        case View::Plan:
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
        case View::Policy:
            k = policy_keys();
            break;
        case View::Failed:
            k = kFailed;
            break;
        case View::Pages:
            k = page_keys();
            break;
    }
    return ui::key_hints(hints_for(k));
}

// The installation thread cannot touch the view; the screen follows its flag here
void Wizard::sync_view() {
    if (fetch_failed_ && finished_ && page_ == Page::Review && view_ == View::Pages)
        view_ = View::Failed, enter_failed();
}

Element Wizard::render() {
    sync_view();
    refresh_free_disk();
    const Dimensions d = Terminal::Size();
    if (d.dimx < ui::kWidth || d.dimy < ui::kHeight) return too_small(d.dimx, d.dimy);
    cols_ = d.dimx, rows_ = d.dimy;
    return frame(body(), keys_element());
}

std::string Wizard::step1_signature() const {
    return join_list(st_.selection.tasks) + "|" + join_list(st_.selection.knowledge_languages) + "|" +
           join_list(st_.selection.languages);
}

Settings Wizard::selected_settings() const {
    Settings next = apply_selection(s(), st_.selection);
    // With offer data, no tick means no model (0 GB, 0 models); the module's default stays only without offer data
    if (st_.selection.models.empty() && !offer::model_cards().empty()) next.model.clear(), next.models.clear();
    const bool valid_custom = s().drafter == "none" || !drafter_entry_id(s().drafter, next.model).empty();
    if (drafter_custom_ && next.model == s().model && valid_custom) next.drafter = s().drafter;
    return next;
}

void Wizard::sync_selection_settings() {
    const std::string prev_model = s().model;
    s() = selected_settings();
    if (s().model != prev_model) drafter_custom_ = false;
}

void Wizard::sync_step2_models(bool force) {
    const std::string sig = step1_signature();
    if (!force && sig == step1_sig_ && !recs_.empty()) return;
    const bool first_with_explicit = step1_sig_.empty() && (opts_.names_something() || st_.conf_models);
    step1_sig_ = sig;
    // A recording needs a model whatever was chosen on page 1: the audio table is always there with one model ticked
    Selection with_audio = st_.selection;
    if (!contains(with_audio.tasks, "transcription")) with_audio.tasks.emplace_back("transcription");
    recs_ = recommend_for_setup(with_audio, st_.match.budget);
    if (!first_with_explicit) {
        st_.selection.models.clear();
        for (const SetupRec& r : recs_)
            if (r.preselected) st_.selection.models.push_back(r.model_id);
        if (st_.selection.models.empty() && !recs_.empty()) st_.selection.models.push_back(recs_.front().model_id);
        sync_selection_settings();
        resolve_context(st_.module, s());
    }
    // The defaults of a first run (a model for audio, speaker labels) apply unless the models were named on the command
    // line or an earlier setup wrote its models: what it left unticked stays unticked
    const bool chosen = first_with_explicit && (!opts_.named.models.empty() || st_.conf_models);
    if (!chosen) tick_audio_defaults();
}

void Wizard::enter_page(Page p) {
    page_ = p, cursor_ = 0, message_.clear(), view_ = View::Pages;
    if (p == Page::Review) {
        sync_step2_models(false);
        options_changed();
        make_plan();
    }
}

void Wizard::forward() {
    if (page_ == Page::Tasks && st_.selection.knowledge_languages.empty() && st_.selection.languages.empty()) {
        message_ = "Choose at least one spoken language.";
        return;
    }
    if (page_ != Page::Review) enter_page(next_page(page_, st_.selection, show_machine_));
}

// Enter on the Machine page goes on, except where the GPU cannot be reached: the setup would end in a server that
// cannot start, so the page names what to do instead of letting Enter pass as if all were well.
void Wizard::leave_machine_page() {
    const std::string fix = gpu_access_fix(st_.h, st_.module);
    if (fix.empty()) {
        forward();
        return;
    }
    // The line above names the step; the answer to Enter says why the page stays
    message_ = "tona cannot use the graphics card yet. Do the step above, then start tona setup again.";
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
        // On the last question page q means Enter: leaving there must not drop the rows the user ticked
        if (finishing()) return key_finish(Event::Return);
        if (installing_ && !finished_) {
            message_ = "Still running. Ctrl+C stops now; finished downloads stay, the next run goes on.";
            return true;
        }
        quit();
        return true;
    }
    return false;
}

// Keys of an overlay view
bool Wizard::key_details(const Event& e) {
    if (ui::is_back(e) || e == Event::Character('i')) view_ = before_details_, details_top_ = 0;
    if (ui::is_up(e)) details_top_ = std::max(0, details_top_ - 1);
    if (ui::is_down(e)) details_top_ = std::min(details_overflow(), details_top_ + 1);
    return true;
}

bool Wizard::on_view_event(const Event& e) {
    switch (view_) {
        case View::Options:
            return key_options(e);
        case View::Advanced:
            return key_advanced(e);
        case View::NoGpu:
            return key_no_gpu(e);
        case View::NoSpace:
            return key_no_space(e);
        case View::Policy:
            return key_policy(e);
        case View::Failed:
            return key_failed(e);
        case View::Details:
            return key_details(e);
        case View::Plan:
            if (ui::is_back(e) || e == Event::Character('w')) view_ = View::Pages;
            return true;
        case View::Help:
        case View::Pages:
            break;
    }
    return true;
}

bool Wizard::on_event(const Event& e) {
    sync_view();
    if (e == Event::Custom) return true;  // a wake-up of the screen (progress, the free space), not a key
    const Dimensions d = Terminal::Size();
    if (d.dimx < ui::kWidth || d.dimy < ui::kHeight) return e == Event::Character('q') ? (quit(), true) : true;
    if (editing_) return view_ == View::Advanced ? key_advanced(e) : key_options(e);
    if (searching()) return key_models(e);  // q and ? are text in the search field
    if (key_common(e)) return true;
    if (view_ != View::Pages) return on_view_event(e);
    switch (page_) {
        case Page::Machine:
            if (e == Event::Return) leave_machine_page();
            return true;
        case Page::Tasks:
            return key_tasks(e);
        case Page::Review:
            return key_review(e);
    }
    return false;
}

// The screen ended (Ctrl+C) while the installation still ran: end its download at the next chunk instead of waiting for
// the whole transfer. The partial file stays and the next run resumes it.
bool Wizard::stop_running_install() {
    const bool stopped = installing_ && !finished_;
    if (stopped) download_stop() = true;
    return stopped;
}

int Wizard::run() {
    interactive_ = true;
    auto ui_component =
        Renderer([this] { return render(); }) | CatchEvent([this](const Event& e) { return on_event(e); });
    if (!disk_probe_) disk_probe_ = [this] { return free_disk_bytes(models_dir_of(target_)); };
    // Wakes the screen for a new reading of the free space, and only while a page shows too little of it
    std::mutex mu;
    std::condition_variable wake;
    bool done = false;
    std::thread ticker([&] {
        std::unique_lock lk(mu);
        while (!wake.wait_for(lk, disk_every_, [&] { return done; }))
            if (disk_watch_) screen_.PostEvent(Event::Custom);
    });
    download_stop() = false;
    screen_.Loop(ui_component);
    const bool stopped = stop_running_install();
    {
        const std::lock_guard lk(mu);
        done = true;
    }
    wake.notify_one();
    ticker.join();
    if (worker_.joinable()) worker_.join();
    if (!exit_message().empty()) std::puts(exit_message().c_str());
    if (stopped) std::fputs(download_stopped_text().c_str(), stdout);
    return exit_code();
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
