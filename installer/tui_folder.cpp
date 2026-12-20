// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Options > Directory: the folder the models are downloaded into, typed by the user. Only a release installation has
// the choice (a checkout keeps its models in work/models); the install folder itself is shown, not edited.
#include <filesystem>
#include <format>

#include "core/config.h"
#include "core/space.h"
#include "core/sys.h"
#include "tui.h"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

namespace {

constexpr int kFolderWidth = 50;

// "~/models" and "~" mean the home folder of the user, as in a shell
std::string expand_home(const std::string& typed) {
    if (typed == "~") return home();
    if (typed.starts_with("~/") || typed.starts_with("~\\")) return home() + typed.substr(1);
    return typed;
}

}  // namespace

bool Wizard::models_dir_editable() const { return target_.release; }

bool Wizard::options_on_folder() const { return models_dir_editable() && cursor_ == kFolderRow; }

void Wizard::start_models_dir_edit() {
    message_.clear();
    if (!models_dir_editable()) {
        message_ = "In a checkout the models go to work/models of the checkout.";
        return;
    }
    editing_ = true, edit_ = models_dir_of(target_);
}

void Wizard::apply_models_dir() {
    std::string typed = edit_;
    while (!typed.empty() && typed.back() == ' ') typed.pop_back();
    const std::string dir = absolute_dir(expand_home(typed));
    if (const std::string problem = models_dir_problem(target_.root, dir); !problem.empty()) {
        message_ = problem;  // the field stays open: the user fixes the path
        return;
    }
    target_.models_dir = dir, s().models_dir = dir;
    places_.clear();
    if (const int64_t free = read_free_disk(); free >= 0) st_.h.disk_free = free;
    editing_ = false, message_.clear();
}

bool Wizard::key_models_dir(const Event& e) {
    // Enter on the row opens the field; it does not leave the page
    if (!editing_) return e == Event::Return && models_dir_editable() ? (start_models_dir_edit(), true) : false;
    if (e == Event::Escape) return editing_ = false, message_.clear(), true;
    if (e == Event::Return) return apply_models_dir(), true;
    if (e == Event::Backspace) return edit_.empty() ? true : (edit_.pop_back(), true);
    if (e.is_character()) return message_.clear(), edit_ += e.character(), true;
    return true;
}

Element Wizard::models_dir_value(bool here) {
    if (editing_) return ui::plain(ui::fit(edit_ + "_", kFolderWidth + 8));
    const std::string shown = ui::fit(ui::short_path(models_dir_of(target_)), kFolderWidth);
    if (!models_dir_editable()) return ui::plain(shown);
    const std::string free = st_.h.disk_free >= 0 ? std::format("  {} free", size_text(double(st_.h.disk_free))) : "";
    return here ? ui::plain(shown + free) : hbox({ui::plain(shown), ui::dim(free)});
}

Element Wizard::install_dir_line() {
    const std::string where = target_.release ? target_.root : target_.repo;
    return ui::dim(ui::pad("", 22) + (target_.release ? "install folder " : "checkout ") +
                   ui::fit(ui::short_path(where), 24) + (target_.release ? " (--install-dir)" : ""));
}

}  // namespace tona::install
