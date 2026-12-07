// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Shared by the page tests of the centre: the text of a page as a person sees it, the size check, the screen dump
#pragma once
#include <cstdlib>
#include <iostream>
#include <regex>
#include <string>

#include "client/tests/client_testkit.h"
#include "client/views/screen.h"
#include "client/views/term.h"

namespace tona::test {

// The text as a person sees it: every escape sequence removed
inline std::string plain(const client::Lines& lines) {
    static const std::regex escape("\x1b\\[[0-9;]*m");
    std::string s;
    for (const std::string& l : lines) s += std::regex_replace(l, escape, "") + "\n";
    return s;
}

inline void dump(const char* title, const client::Lines& lines) {
    if (std::getenv("TONA_DUMP_SCREENS")) std::cout << "=== " << title << " ===\n" << plain(lines) << "\n";
}

// Every line is exactly as wide as the terminal and there are as many lines as it has rows
inline void expect_fits(const client::Lines& lines, int w, int h) {
    EXPECT((int)lines.size() == h);
    for (const std::string& l : lines) EXPECT(tona::top::width(l) == w);
}

inline client::UiState view_state(const char* status, const std::string& data) { return test_state(status, data); }

}  // namespace tona::test
