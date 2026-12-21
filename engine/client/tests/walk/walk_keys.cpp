// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/tests/walk/walk_keys.h"

#include <algorithm>
#include <regex>
#include <sstream>

#include "client/views/text.h"
#include "client/views/view.h"

namespace tona::walk {

using namespace tona::client;
namespace sc = tona::test::screen;

namespace {

std::string plain_of(const Lines& lines) {
    std::string s;
    for (const std::string& l : lines) s += sc::strip_sgr(l) + "\n";
    return s;
}

// Does the key do anything here: an action for the program, or another screen
bool acts(const UiState& s, Key key) {
    UiState before = s, after = s;
    before.message.clear(), after.message.clear();
    const Action a = handle_key(after, key);
    return a.kind != ActionKind::None || plain_of(render(after)) != plain_of(render(before)) || !after.message.empty();
}

bool any_acts(const UiState& s, const std::vector<Key>& keys) {
    return std::ranges::any_of(keys, [&](Key k) { return acts(s, k); });
}

// The footer line of the screen: its labels with their text
std::vector<sc::FooterPiece> footer_of(const UiState& s) {
    const Lines lines = render(s);
    return sc::footer_pieces(sc::strip_sgr(lines.back()));
}

// The key labels of the help page of the tab: "On this page" and "Everywhere" as separate lists
struct HelpKeys {
    std::vector<std::string> page, everywhere;
};

std::vector<std::string> words_of(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream ss(text);
    for (std::string w; ss >> w;) out.push_back(w);
    return out;
}

HelpKeys help_keys(const UiState& s) {
    UiState h = s;
    h.modal = Modal::Help;
    const Lines rows = view_help(h, h.height - 4);
    HelpKeys out;
    std::vector<std::string>* into = nullptr;
    for (const std::string& raw : rows) {
        const std::string line = sc::strip_sgr(raw);
        if (line.contains(tr("help_here")))
            into = &out.page;
        else if (line.contains(tr("help_everywhere")))
            into = &out.everywhere;
        else if (line.contains(tr("help_words")))
            into = nullptr;
        else if (into && line.starts_with("   ")) {
            // the key column is 8 wide from column 3; a second pair of columns starts at column 35
            for (const std::string& w : words_of(sc::slice_columns(line, 3, 8))) into->push_back(w);
            for (const std::string& w : words_of(sc::slice_columns(line, into == &out.everywhere ? 35 : 39, 8)))
                if (sc::columns(line) > 40) into->push_back(w);
        }
    }
    return out;
}

void add_keys(std::vector<Key>& to, const std::vector<std::string>& labels) {
    for (const std::string& l : labels)
        for (const Key& k : keys_of_label(l)) to.push_back(k);
}

std::string show(Key k) {
    switch (k.code) {
        case KeyCode::Char:
            return std::string(1, k.ch);
        case KeyCode::Enter:
            return "Enter";
        case KeyCode::Esc:
            return "Esc";
        case KeyCode::Tab:
            return "Tab";
        case KeyCode::Up:
            return "Up";
        case KeyCode::Down:
            return "Down";
        case KeyCode::Left:
            return "Left";
        case KeyCode::Right:
            return "Right";
        default:
            return "key " + std::to_string((int)k.code);
    }
}

// "[v] show" in the text of the page lists v
void add_inline_keys(std::vector<Key>& to, const UiState& s) {
    static const std::regex bracket("\\[(.)\\]");
    const std::string text = plain_of(render(s));
    for (std::sregex_iterator it(text.begin(), text.end(), bracket), end; it != end; ++it)
        to.push_back({KeyCode::Char, (*it)[1].str()[0]});
}

std::vector<Key> probe_keys() {
    std::vector<Key> keys;
    for (int c = 0x20; c < 0x7f; c++) keys.push_back({KeyCode::Char, (char)c});
    // PageUp, PageDown, Home, End and Shift+Tab are the ordinary keys of every list and form: not listed anywhere
    for (KeyCode c : {KeyCode::Up, KeyCode::Down, KeyCode::Left, KeyCode::Right, KeyCode::Enter, KeyCode::Esc,
                      KeyCode::Backspace, KeyCode::Tab})
        keys.push_back({c, 0});
    return keys;
}

}  // namespace

std::vector<Key> keys_of_label(const std::string& label) {
    if (label == "↑↓") return {{KeyCode::Up, 0}, {KeyCode::Down, 0}};
    if (label == "←→") return {{KeyCode::Left, 0}, {KeyCode::Right, 0}};
    if (label == "Enter") return {{KeyCode::Enter, 0}};
    if (label == "Esc") return {{KeyCode::Esc, 0}, {KeyCode::Backspace, 0}};
    if (label == "⌫") return {{KeyCode::Backspace, 0}};
    if (label == "Tab") return {{KeyCode::Tab, 0}};
    if (label == "Space") return {{KeyCode::Char, ' '}};
    if (label == "0-9") {
        std::vector<Key> digits;
        for (char c = '0'; c <= '9'; c++) digits.push_back({KeyCode::Char, c});
        return digits;
    }
    if (label == "1-4") return {{KeyCode::Char, '1'}, {KeyCode::Char, '2'}, {KeyCode::Char, '3'}, {KeyCode::Char, '4'}};
    if (label.size() == 1 && label[0] >= 0x20) return {{KeyCode::Char, label[0]}};
    return {};
}

sc::Findings check_keys(const UiState& s, const std::string& name) {
    sc::Findings out;
    if (s.width < kMinWidth || s.height < kMinHeight) return out;
    std::vector<Key> listed;
    for (const sc::FooterPiece& p : footer_of(s)) {
        const std::vector<Key> keys = keys_of_label(p.key);
        if (keys.empty()) continue;  // a label that is text ("type to search")
        listed.insert(listed.end(), keys.begin(), keys.end());
        if (!any_acts(s, keys))
            out.push_back(name + ": the footer shows \"" + p.key + " " + p.text + "\", which does nothing here");
    }
    if (in_text_field(s) || s.modal != Modal::None) return out;  // in a text field every key is text
    const HelpKeys help = help_keys(s);
    add_keys(listed, help.page);
    add_keys(listed, help.everywhere);
    add_inline_keys(listed, s);
    for (const Key& k : probe_keys())
        if (std::ranges::find(listed, k) == listed.end() && acts(s, k))
            out.push_back(name + ": the key \"" + show(k) +
                          "\" acts but is neither in the footer nor on the help page");
    return out;
}

}  // namespace tona::walk
