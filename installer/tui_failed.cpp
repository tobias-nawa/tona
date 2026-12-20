// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The page after a download stopped the installation: what failed, and what to do first for that kind of failure.
#include <algorithm>
#include <format>

#include "tui.h"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

FailPlan failed_plan(FailureKind kind, bool space_fits) {
    switch (kind) {
        case FailureKind::Gated:
            // A token is read when tona starts: no retry in this run can work, so none is offered
            return {{FailChoice::QuitSetToken, FailChoice::Untick}, 0};
        case FailureKind::DiskFull:
            // "Resume" only when the free space, read again, holds the rest; else the way to space or another folder
            return {{space_fits ? FailChoice::Resume : FailChoice::FreeSpace, FailChoice::Quit}, 0};
        case FailureKind::NoPermission:
            return {{FailChoice::QuitFixPermissions, FailChoice::Resume}, 0};
        case FailureKind::HashMismatch:
            return {{FailChoice::DownloadAgain, FailChoice::Quit}, 0};
        case FailureKind::Network:
        case FailureKind::Other:
        case FailureKind::None:
            break;
    }
    return {{FailChoice::Resume, FailChoice::Quit}, 0};
}

std::string failed_choice_label(FailChoice c) {
    switch (c) {
        case FailChoice::Resume:
            return "Resume";
        case FailChoice::DownloadAgain:
            return "Download again";
        case FailChoice::FreeSpace:
            return "Free space or choose another folder; the free space is read again";
        case FailChoice::Untick:
            return "Go back and untick this model";
        case FailChoice::Quit:
            return "Quit; the next tona setup goes on";
        case FailChoice::QuitSetToken:
            return "Quit, set HF_TOKEN, then run tona setup again";
        case FailChoice::QuitFixPermissions:
            return "Quit, fix the permissions of the models folder, then run tona setup again";
    }
    return "";
}

std::string failed_files_sentence(FailureKind kind, bool bytes_kept) {
    if (kind == FailureKind::HashMismatch)
        return "The file did not match and was removed; the next try starts from the beginning.";
    // nothing is said about files when nothing was downloaded (a refused gated repository, a full drive at the start)
    if (!bytes_kept) return "";
    return "What was downloaded so far stays and is checked again before it is used.";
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

// Called once when the page opens: a full drive is measured again, so that "Resume" is preselected only when the
// space the user freed since the failure is enough
void Wizard::enter_failed() {
    bool fits_now = false;
    if (failure_ == FailureKind::DiskFull) {
        if (const int64_t free = read_free_disk(); free >= 0) st_.h.disk_free = free;
        fits_now = fits(s(), models_dir_of(target_), static_cast<uint64_t>(st_.h.disk_free));
    }
    fail_plan_ = failed_plan(failure_, fits_now);
    bytes_kept_ = false;
    for (const std::string& id : split_list(failed_models()))
        if (const CatalogEntry* e = find_entry(id))
            bytes_kept_ = bytes_kept_ || bytes_on_disk(*e, models_dir_of(target_)) > 0;
    cursor_ = fail_plan_.preselect;
}

// "Step 3 of 5 failed": the position among the steps that have a row of their own (the drafter is part of its model)
std::string Wizard::failed_step_text() {
    std::lock_guard lk(log_mu_);
    size_t shown = 0, at = 0;
    for (size_t i = 0; i < plan_.size() && i < state_.size(); i++) {
        if (step_label(i).empty()) continue;
        shown++;
        if (state_[i] == StepState::Failed) at = shown;
    }
    return at ? std::format("Step {} of {} failed", at, shown) : "";
}

// The failed step and what it said, or the tail of the log
Elements Wizard::failed_details() {
    Elements l;
    std::lock_guard lk(log_mu_);
    if (show_log_) {
        const int rows = std::max(4, rows_ - 4 - 11);  // title, step, sentence, blank, title, choices, hint
        for (const std::string& row : log_tail(log_, std::max(ui::kWidth - 1, cols_ - 1), rows))
            l.push_back(ui::dim(row));
        return l;
    }
    for (size_t i = 0; i < plan_.size(); i++)
        if (state_[i] == StepState::Failed)
            for (Element& r : step_row(i)) l.push_back(std::move(r));
    if (step_out_.empty() && !log_.empty())
        for (const std::string& w : ui::wrap_lines(log_.back(), std::max(60, cols_ - 4))) l.push_back(ui::bad(w));
    return l;
}

// The page must leave room for its choices
Element Wizard::failed_body() {
    if (fail_plan_.choices.empty()) enter_failed();
    Elements l = {ui::title("Download failed")};
    if (const std::string step = failed_step_text(); !step.empty()) l.push_back(ui::bad(step));
    for (Element& e : failed_details()) l.push_back(std::move(e));
    if (const std::string kept = failed_files_sentence(failure_, bytes_kept_); !kept.empty())
        l.push_back(ui::dim(kept));
    l.push_back(ui::blank());
    l.push_back(ui::title("What you can do"));
    for (size_t i = 0; i < fail_plan_.choices.size(); i++) {
        const bool here = static_cast<int>(i) == cursor_;
        const std::vector<std::string> lines =
            ui::wrap_lines(failed_choice_label(fail_plan_.choices[i]), std::max(20, cols_ - 4));
        for (size_t k = 0; k < lines.size(); k++)
            l.push_back(ui::highlight(ui::plain((k == 0 ? ui::cursor(here) : "  ") + lines[k]), here));
    }
    const std::string with_token = failure_ == FailureKind::Gated ? " (with HF_TOKEN set)" : "";
    l.push_back(ui::dim("Same from a shell" + with_token + ": tona setup --models " + failed_models() + " --yes"));
    return vbox(l);
}

// Back to the pages: the installation thread is over and the screen follows the plan again
void Wizard::leave_failed() {
    if (worker_.joinable()) worker_.join();
    fetch_failed_ = false, show_log_ = false, installing_ = false, finished_ = false;
    fail_plan_ = {};
}

bool Wizard::act_failed(FailChoice c) {
    switch (c) {
        case FailChoice::Quit:
        case FailChoice::QuitSetToken:
        case FailChoice::QuitFixPermissions:
            leave();
            return true;
        case FailChoice::Resume:
        case FailChoice::DownloadAgain:
            leave_failed(), view_ = View::Pages;
            start_install();
            return true;
        case FailChoice::Untick:
            leave_failed(), enter_page(Page::Tasks);
            message_ = "Untick the model that could not be downloaded, then go on to the last page.";
            return true;
        case FailChoice::FreeSpace:
            // The page of the choices for too little space; once the number fits, the run starts again from there
            leave_failed(), enter_page(Page::Review), recheck_space();
            if (view_ != View::NoSpace) start_install();
            return true;
    }
    return true;
}

bool Wizard::key_failed(const Event& e) {
    const int n = static_cast<int>(fail_plan_.choices.size());
    if (ui::is_down(e) && cursor_ + 1 < n) return ++cursor_, true;
    if (ui::is_up(e) && cursor_ > 0) return --cursor_, true;
    if (e == Event::Character('l')) return show_log_ = !show_log_, true;
    if (e == Event::Return && cursor_ < n) return act_failed(fail_plan_.choices[static_cast<size_t>(cursor_)]);
    return true;
}

}  // namespace tona::install
