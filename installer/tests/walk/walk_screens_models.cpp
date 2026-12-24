// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The model page (Step 2) and what hangs off it: details, options, advanced settings, the drive that is too small, the
// licence page.
#include "tests/walk/walk_screens.h"

namespace tona::walk {

namespace {

std::string repeat(const std::string& word, int n) {
    std::string out;
    for (int i = 0; i < n; i++) out += word;
    return out;
}

in::Hardware pc_tight_disk() {
    in::Hardware h = pc_16gb();
    h.disk_free = static_cast<int64_t>(30e9);
    return h;
}

in::Hardware pc_full_disk() {
    in::Hardware h = pc_16gb();
    h.disk_free = static_cast<int64_t>(2e9);
    return h;
}

}  // namespace

std::vector<Screen> model_screens() {
    std::vector<Screen> v;
    v.push_back(after("models/default", pc_16gb, "enter"));
    v.push_back(after("models/small-pc", pc_small, "enter"));
    v.push_back(after("models/nvidia", pc_nvidia, "enter"));
    v.push_back(after("models/mac", mac, "enter"));
    v.push_back(after("models/scrolled", pc_16gb, "enter down down down down down down down down down down down"));
    v.push_back(after("models/german-french", pc_16gb, "right space right space enter"));
    v.push_back(after("models/coding", pc_16gb, "down space enter"));
    v.push_back(after("models/coding-knowledge", pc_16gb, "down down down space enter"));
    v.push_back(after("models/coding-detail", pc_16gb, "down space enter down down"));
    v.push_back(after("models/detail-line", pc_16gb, "enter down"));
    v.push_back(after("models/second-ticked", pc_16gb, "enter down space"));
    v.push_back(after("models/help", pc_16gb, "enter ?"));
    v.push_back(after("models/details", pc_16gb, "enter i"));
    v.back().scores = true;   // the strengths of a model quote its test results ("58/78")
    v.back().scrolls = true;  // more lines than a small terminal has rows: the arrows scroll
    v.push_back(after("models/details-audio", pc_16gb, "enter down down down down i"));
    v.push_back(after("models/details-scrolled", pc_16gb, "enter i down down down down"));
    v.back().scores = true;
    v.back().scrolls = true;
    v.back().small_only = true;  // at 120x40 the page fits and the keys scroll nothing
    v.push_back(after("models/steps", pc_16gb, "enter w"));
    v.push_back(after("mac/steps", mac, "enter w"));
    v.push_back(after("models/options", pc_16gb, "enter o"));
    v.push_back(after("models/options-key-off", pc_16gb, "enter o down down down down down down down down down space"));
    v.push_back(after("models/options-help", pc_16gb, "enter o ?"));
    v.push_back(after("models/options-room", pc_16gb, "enter o down down"));
    v.push_back(after("models/options-directory-row", pc_16gb, "enter o down down down"));
    v.push_back(after("models/options-directory", pc_16gb, "enter o down down down enter"));
    v.back().probe_keys = false;  // a text field: every character acts, the footer says "type the folder"
    v.push_back(after("models/options-directory-empty", pc_16gb,
                      "enter o down down down enter " + repeat("backspace ", 160) + "enter"));
    v.back().probe_keys = false;  // as models/options-directory
    v.push_back(after("models/mac-options", mac, "enter o"));
    v.push_back(after("models/advanced", pc_16gb, "enter e"));
    v.push_back(after("models/short-of-space", pc_tight_disk, "enter down space"));
    v.push_back(after("space/not-enough", pc_tight_disk, "enter down space enter"));
    v.push_back(after("space/nothing-fits", pc_full_disk, "enter enter enter"));
    v.push_back(after("space/help", pc_tight_disk, "enter down space enter ?"));
    return v;
}

}  // namespace tona::walk
