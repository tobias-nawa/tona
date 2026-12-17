// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The key checks of the screen walker of `tona setup`: every key the footer shows acts on that screen, and every key
// that acts is listed (footer, help page, or the page itself: "[k] reveal", "key b", "(l)").
#include <algorithm>
#include <cctype>
#include <regex>
#include <set>
#include <sstream>

#include "tests/walk/walk_check.h"
#include "tui_widgets.h"

namespace tona::walk {

namespace sc = tona::test::screen;
using ftxui::Event;

namespace {

std::vector<Event> keys_of_label(const std::string& label);

// "↑↓/Tab": each part by itself
std::vector<Event> keys_of_parts(const std::string& label) {
    std::vector<Event> k;
    std::stringstream ss(label);
    for (std::string part; std::getline(ss, part, '/');)
        for (const Event& e : keys_of_label(part)) k.push_back(e);
    return k;
}

// A key by the name its label has in the footer and on the help page; the vim keys are the arrows
std::vector<Event> keys_of_label(const std::string& label) {
    static const std::vector<std::pair<std::string, std::vector<Event>>> named = {
        {"↑↓", {Event::ArrowUp, Event::ArrowDown, Event::Character('k'), Event::Character('j')}},
        {"←→", {Event::ArrowLeft, Event::ArrowRight, Event::Character('h'), Event::Character('l')}},
        {"Enter", {Event::Return}},
        {"Esc", {Event::Escape, Event::Backspace}},
        {"⌫", {Event::Backspace}},
        {"Tab", {Event::Tab, Event::TabReverse}},  // Shift+Tab goes back
        {"Space", {Event::Character(' ')}}};
    for (const auto& [name, keys] : named)
        if (label == name) return keys;
    if (label == "↑↓←→") return keys_of_parts("↑↓/←→");
    if (label.size() == 1 && label[0] >= 0x20) {
        // a letter in a footer stands for both cases: nobody has to look at Caps Lock to accept or go back
        const char up = static_cast<char>(std::toupper(static_cast<unsigned char>(label[0])));
        return up == label[0] ? std::vector<Event>{Event::Character(label[0])}
                              : std::vector<Event>{Event::Character(label[0]), Event::Character(up)};
    }
    if (label.size() > 1 && label.contains('/')) return keys_of_parts(label);
    return {};  // text ("type a number"), Ctrl+C: a signal, not a key of a page
}

std::string show(const Event& e) {
    if (e == Event::Return) return "Enter";
    if (e == Event::Escape) return "Esc";
    if (e == Event::Backspace) return "Backspace";
    if (e == Event::Tab) return "Tab";
    if (e == Event::TabReverse) return "Shift+Tab";
    if (e == Event::ArrowUp) return "Up";
    if (e == Event::ArrowDown) return "Down";
    if (e == Event::ArrowLeft) return "Left";
    if (e == Event::ArrowRight) return "Right";
    return e.is_character() ? "\"" + e.character() + "\"" : "a special key";
}

std::vector<Event> probe_keys() {
    std::vector<Event> keys;
    for (int c = 0x20; c < 0x7f; c++) keys.push_back(Event::Character(static_cast<char>(c)));
    for (const Event& e : {Event::ArrowUp, Event::ArrowDown, Event::ArrowLeft, Event::ArrowRight, Event::Return,
                           Event::Escape, Event::Backspace, Event::Tab, Event::TabReverse})
        keys.push_back(e);
    return keys;
}

// What a key does: another screen, or the program ends
struct Look {
    std::string text;
    bool done = false;
    bool operator==(const Look&) const = default;
};

Look look(Rig& rig) { return {rig.screen(), rig.wizard().done()}; }

std::vector<std::string> footer_of(Rig& rig) {
    const std::string text = rig.screen();
    std::vector<std::string> rows;
    std::stringstream ss(text);
    for (std::string l; std::getline(ss, l);) rows.push_back(l);
    return {rows.empty() ? "" : rows.back()};
}

// Keys of the help page: the first column of its rows above "Words"
std::vector<Event> help_keys(const Screen& screen, World& world) {
    const std::unique_ptr<Rig> rig = screen.reach(world);
    if (!rig->screen().contains("Words")) rig->keys("?");  // the help page itself is open on the help screens
    std::vector<Event> keys;
    std::stringstream ss(rig->screen());
    for (std::string line; std::getline(ss, line);) {
        if (line.starts_with("Words")) break;
        const std::string key_column = sc::slice_columns(line, 0, 14);
        std::stringstream words(key_column);
        for (std::string w; words >> w;)
            for (const Event& e : keys_of_label(w)) keys.push_back(e);
    }
    return keys;
}

// "[k] reveal", "key b", "(l)" in the text of the screen name a key
std::vector<Event> inline_keys(const std::string& text) {
    static const std::regex named("\\[([^ x])\\]|\\bkey ([a-z?/])\\b|\\(([a-z])\\)|\\bthen ([a-z])\\.");
    std::vector<Event> keys;
    for (std::sregex_iterator it(text.begin(), text.end(), named), end; it != end; ++it)
        for (size_t g = 1; g < it->size(); g++)
            if ((*it)[g].matched) keys.push_back(Event::Character((*it)[g].str()[0]));
    return keys;
}

bool contains(const std::vector<Event>& keys, const Event& e) { return std::ranges::find(keys, e) != keys.end(); }

// Does `key` do anything on the screen as it is reached? A fresh rig each time: a key may change the state
bool acts_on_fresh(const Screen& screen, World& world, const Event& key) {
    const std::unique_ptr<Rig> rig = screen.reach(world);
    const Look before = look(*rig);
    rig->wizard().press(key);
    return !(look(*rig) == before);
}

}  // namespace

sc::Findings check_keys(const Screen& screen, World& world) {
    sc::Findings out;
    world.width = kSnapshotSize.w, world.height = kSnapshotSize.h;
    std::vector<Event> listed;
    std::string text;
    std::vector<sc::FooterPiece> footer;
    {
        const std::unique_ptr<Rig> rig = screen.reach(world);
        text = rig->screen();
        footer = sc::footer_pieces(footer_of(*rig).front());
    }
    for (const sc::FooterPiece& p : footer) {
        const std::vector<Event> keys = keys_of_label(p.key);
        if (keys.empty()) continue;
        listed.insert(listed.end(), keys.begin(), keys.end());
        const bool acts = std::ranges::any_of(keys, [&](const Event& k) { return acts_on_fresh(screen, world, k); });
        if (!acts)
            out.push_back(screen.path + ": the footer shows \"" + p.key + " " + p.text + "\", which does nothing here");
    }
    for (const Event& e : help_keys(screen, world)) listed.push_back(e);
    for (const Event& e : inline_keys(text)) listed.push_back(e);
    // A key that does nothing leaves the state as it is: the probes go on with the same rig until one acts
    std::unique_ptr<Rig> rig = screen.reach(world);
    for (const Event& key : probe_keys()) {
        if (contains(listed, key)) continue;
        const Look before = look(*rig);
        rig->wizard().press(key);
        if (look(*rig) == before) continue;
        out.push_back(screen.path + ": the key " + show(key) +
                      " acts but is neither in the footer nor on the help page");
        rig.reset();  // one rig at a time
        rig = screen.reach(world);
    }
    return out;
}

}  // namespace tona::walk
