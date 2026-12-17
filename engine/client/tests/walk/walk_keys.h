// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The key checks of the screen walker: every key the footer shows acts on that screen, every key that acts is listed
// (in the footer or on the help page), and every key the help page lists for a page acts there.
#pragma once

#include <string>
#include <vector>

#include "client/views/ui.h"
#include "testing/screen_check.h"

namespace tona::walk {

// Keys behind a label of the footer or the help page ("↑↓", "Enter", "f t m", "1-4"); empty for a label that is text
std::vector<client::Key> keys_of_label(const std::string& label);

// Findings for the screen at its size: listed keys without an effect, and effects of keys that are not listed
test::screen::Findings check_keys(const client::UiState& s, const std::string& name);

}  // namespace tona::walk
