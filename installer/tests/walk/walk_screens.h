// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The screen list of `tona setup`: every page, overlay and state a person can reach, each with the keys (and the
// network state of a running install) that reach it. A screen that is not in this list is not checked, so the walker
// compares the list with the enums of the wizard (walk_check.cpp): a new page or view without an entry fails to
// compile.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "tests/walk/walk_world.h"

namespace tona::walk {

struct Screen {
    Screen(std::string p, Reach r, bool is_error = false, std::vector<std::string> names = {},
           std::vector<std::string> own = {}, bool keys = true)
        : path(std::move(p)),
          reach(std::move(r)),
          error(is_error),
          what(std::move(names)),
          self(std::move(own)),
          probe_keys(keys) {}

    std::string path;  // "models/details": the group, then the name; the snapshots are <path>.txt (120x40) and
                       // small/<path>.txt (80x24)
    Reach reach;
    bool error = false;             // an error screen: it names `what` and one next action
    std::vector<std::string> what;  // error screens: texts that must be on the screen
    std::vector<std::string> self;  // phrases that would point at this very screen
    bool scores = false;            // the text of the offer data has "58/78" in it: not a score of the screen
    bool scrolls = false;           // the page has more lines than the screen and scrolls
    bool small_only = false;        // stored at 80x24 only: a larger terminal shows the same as the screen before it
    bool probe_keys = true;         // false: the keys were probed on a screen with the same footer
};

std::vector<Screen> welcome_screens();  // Hardware, welcome (Step 1), the machine without a backend
std::vector<Screen> model_screens();    // the model page and what hangs off it, the licence page
std::vector<Screen> run_screens();      // download, verify, the Finish page, done
std::vector<Screen> fault_screens();    // the release and the model download misbehave, old and existing installs
std::vector<Screen> all_screens();

// The machines of the walker: a PC with a 16 GB card, a 12 GB NVIDIA card, a Mac, a small PC, a card without a backend
in::Hardware pc_16gb();
in::Hardware pc_nvidia();
in::Hardware mac();
in::Hardware pc_without_driver_access();
in::Hardware pc_small();
in::Hardware pc_8gb();
in::Hardware pc_old_card();

// A rig on `hw` after `k`
std::unique_ptr<Rig> rig_after(World& w, in::Hardware hw, const std::string& k, Net net = Net::Ok);

// A screen that is `hw` after the keys `k`
Screen after(const std::string& path, const std::function<in::Hardware()>& hw, const std::string& k, Net net = Net::Ok);

}  // namespace tona::walk
