// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The checks of the screen walker of `tona setup`: each screen of the list at three sizes with and without color, the
// keys of the footer, the snapshot, and the list against the enums of the wizard.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "testing/screen_check.h"
#include "tests/walk/walk_screens.h"

namespace tona::walk {

struct Size {
    int w, h;
};
inline constexpr Size kSizes[] = {{80, 24}, {120, 40}, {200, 60}};
inline constexpr Size kSnapshotSize = {120, 40};

// Where a screen of the list ended up: the page, the view and the text at the snapshot size
struct Reached {
    in::Page page{};
    in::View view{};
    std::string text;
};

// One frame of a rig as drawn at its size, with ANSI colors or without (NO_COLOR)
test::screen::Frame frame_of(Rig& rig, const std::string& name, Size size, bool color);

// Checks every size of one screen; the snapshot at 120x40 is compared with (or written to) `snapshots`
test::screen::Findings walk_screen(const Screen& screen, World& world, const std::filesystem::path& snapshots,
                                   bool update, Reached& reached);

// Every key of the footer acts, every key that acts is listed (footer, help page or the page itself)
test::screen::Findings check_keys(const Screen& screen, World& world);

// Every page, view and step state of the wizard has a screen in the list
test::screen::Findings check_coverage(const std::vector<Screen>& screens, const std::vector<Reached>& reached);

}  // namespace tona::walk
