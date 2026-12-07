// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/ui/theme.h"

#include <string>

namespace tona::install {

namespace {

// 16-color palette: 2 green, 3 yellow, 1 red, 6 cyan, 11 bright yellow, 12 bright blue, 15 bright white, 4 blue
Style colored(Role r) {
    switch (r) {
        case Role::Plain:
            return {};
        case Role::Title:
            return {.bold = true};
        case Role::Accent:
            return {.fg = 6};
        case Role::Dim:
            return {.dim = true};
        case Role::Ok:
            return {.fg = 2};
        case Role::Tight:
            return {.fg = 3};
        case Role::Bad:
            return {.fg = 1};
        case Role::Star:
            return {.fg = 11};
        case Role::New:
            return {.fg = 12};
        case Role::Selected:
            return {.fg = 15, .bg = 4};
        case Role::Active:
            return {.fg = 15, .bg = 4, .bold = true};
    }
    return {};
}

}  // namespace

Style style_of(Role r, bool color) {
    Style s = colored(r);
    if (color) return s;
    s.fg = s.bg = -1;
    // without color the cursor row stays visible and a mark keeps its weight
    if (r == Role::Selected || r == Role::Active) s.inverse = true;
    if (r == Role::Star || r == Role::Bad) s.bold = true;
    return s;
}

namespace {

std::string color_code(int index, bool background) {
    const int base = index < 8 ? (background ? 40 : 30) : (background ? 100 : 90);
    return std::to_string(base + index % 8);
}

}  // namespace

std::string sgr_of(const Style& s) {
    std::string out;
    const auto add = [&out](const std::string& code) { out += (out.empty() ? "" : ";") + code; };
    if (s.bold) add("1");
    if (s.dim) add("2");
    if (s.inverse) add("7");
    if (s.fg >= 0) add(color_code(s.fg, false));
    if (s.bg >= 0) add(color_code(s.bg, true));
    return out.empty() ? out : "\x1b[" + out + "m";
}

}  // namespace tona::install
