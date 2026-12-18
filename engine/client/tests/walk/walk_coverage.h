// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The screen list against the states of the UI: every tab, dialog, question, use-policy state, server state and update
// state has a screen in the list. A new enumerator does not compile here until it is named below, and does not pass
// until a screen reaches it.
#pragma once

#include <vector>

#include "client/tests/walk/walk_screens.h"
#include "testing/screen_check.h"

namespace tona::walk {

// Findings for what the screens (and the states they reach, in the same order) leave out
test::screen::Findings check_screen_list(const std::vector<Screen>& screens,
                                         const std::vector<client::UiState>& reached);

}  // namespace tona::walk
