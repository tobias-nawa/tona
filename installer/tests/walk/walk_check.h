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
inline constexpr Size kSmallSize = {80, 24};  // the terminal people start with: its snapshots are under small/

// Where a screen of the list ended up: the page, the view and the text at the snapshot size
struct Reached {
    in::Page page{};
    in::View view{};
    std::string text;
    std::string snapshot, small_snapshot;  // the stored text at 120x40 and at 80x24; empty: not stored
};

// The path of the snapshot of `screen` at 80x24, relative to the snapshot folder
inline std::string small_snapshot_path(const Screen& screen) { return "small/" + screen.path + ".txt"; }

// One frame of a rig as drawn at its size, with ANSI colors or without (NO_COLOR)
test::screen::Frame frame_of(Rig& rig, const std::string& name, Size size, bool color);

// Checks every size of one screen; the snapshots at 120x40 and at 80x24 are compared with (or written to) `snapshots`
test::screen::Findings walk_screen(const Screen& screen, World& world, const std::filesystem::path& snapshots,
                                   bool update, Reached& reached);

// Every key of the footer acts, every key that acts is listed (footer, help page or the page itself)
test::screen::Findings check_keys(const Screen& screen, World& world);

// No two stored snapshots of the same size are byte-identical: a screen of the list shows what its name says
test::screen::Findings check_distinct(const std::vector<Screen>& screens, const std::vector<Reached>& reached);

// Every page, view and step state of the wizard has a screen in the list
test::screen::Findings check_coverage(const std::vector<Screen>& screens, const std::vector<Reached>& reached);

}  // namespace tona::walk
