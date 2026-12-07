// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The color roles of both terminal programs (tona setup and tona). A page names a role, never a color; this file maps
// the role to one of the 16 ANSI colors, so every terminal has it. A role is only a second signal: a glyph or a word
// always stands next to it, and without color (NO_COLOR) only bold, dim and inverse are left.
#pragma once

#include <string>

namespace tona::install {

enum class Role {
    Plain,
    Title,     // bold
    Accent,    // selection hints, recommendation, bars
    Dim,       // secondary text
    Ok,        // fits, ready, measured
    Tight,     // little room: yellow
    Bad,       // does not fit, failed: red
    Star,      // the recommended mark
    New,       // a model that is new
    Selected,  // the row under the cursor
    Active,    // the active tab or step: bold, on the selection color
};

// What a role looks like: colors are ANSI indexes 0-15 (-1: the terminal's own)
struct Style {
    int fg = -1, bg = -1;
    bool bold = false, dim = false, inverse = false;
    bool operator==(const Style&) const = default;
};

// True on classic Windows conhost.exe / PowerShell Blue (#012456), where blue selection bars blend into the background,
// or when NO_COLOR is set. The parameterized overload is pure for deterministic cross-platform tests.
bool use_inverted_selection(bool is_windows, const char* wt_session, const char* term_program,
                            const char* no_color = nullptr);
bool use_inverted_selection();

// `color` false (NO_COLOR): no foreground or background, `Selected` becomes inverse.
// `inverted_selection` true: `Selected` and `Active` use reverse video instead of a blue background.
Style style_of(Role r, bool color = true, bool inverted_selection = false);

// The SGR sequence of a style ("\x1b[1;36m"), empty for a plain style
std::string sgr_of(const Style& s);

}  // namespace tona::install
