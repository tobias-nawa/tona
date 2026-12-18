// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The screen list of `tona` after the install: every page, dialog and server state a person can reach, each with the
// steps that reach it (keys, and the server or updater state a running program would have). A screen that is not in
// this list is not checked, so test_screen_walk.cpp compares the list with the enums of the UI: a new page, dialog,
// question or server state without an entry fails the test.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "client/tests/walk/walk_world.h"

namespace tona::walk {

struct Screen {
    using Reach = std::function<client::UiState(const World&)>;
    Screen(std::string p, Reach r, bool is_error = false, std::vector<std::string> names = {}, int fixed_w = 0,
           int fixed_h = 0)
        : path(std::move(p)), reach(std::move(r)), error(is_error), what(std::move(names)), w(fixed_w), h(fixed_h) {}

    std::string path;  // "start/idle": the group, then the name; the snapshot is <path>.txt
    Reach reach;
    bool error = false;             // an error screen: it names `what` and one next action
    std::vector<std::string> what;  // error screens: texts that must be on the screen
    int w = 0, h = 0;               // a fixed size (the too-small page); 0: the three sizes of the walker
};

std::vector<Screen> start_screens();
std::vector<Screen> page_screens();    // Models, Agents, Settings
std::vector<Screen> dialog_screens();  // Help, Close, the questions, the use policy
std::vector<Screen> fault_screens();   // the server or the release page misbehaves
std::vector<Screen> all_screens();

// What the program does for an action that is not a key press on the screen (the log toggles the log)
void apply_toggle_log(client::UiState& s, const client::Action& a);

}  // namespace tona::walk
