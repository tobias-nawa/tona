// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Checks on a rendered terminal screen, as text: shared by the screen walker of `tona` (engine/client/tests/walk/) and
// the one of `tona setup` (installer/tests/). No terminal and no UI code in here: a screen is its lines, as drawn.
// Every check returns findings (one sentence each); an empty list is a pass.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace tona::test::screen {

namespace fs = std::filesystem;
using Findings = std::vector<std::string>;

// One screen as drawn at one size, with or without color. `lines` may carry SGR sequences (ESC [ ... m).
struct Frame {
    std::string name;
    int w = 0, h = 0;
    bool color = true;
    std::vector<std::string> lines;
};

// Drops ESC [ digits and semicolons m. A scanner and not std::regex: the walkers call it for every key of every screen,
// and std::regex under a sanitizer was three quarters of the time of the whole walk.
inline std::string strip_sgr(const std::string& line) {
    std::string out;
    out.reserve(line.size());
    for (size_t i = 0; i < line.size();) {
        if (line[i] == '\x1b' && i + 1 < line.size() && line[i + 1] == '[') {
            size_t j = i + 2;
            while (j < line.size() && ((line[j] >= '0' && line[j] <= '9') || line[j] == ';')) j++;
            if (j < line.size() && line[j] == 'm') {
                i = j + 1;
                continue;
            }
        }
        out.push_back(line[i++]);
    }
    return out;
}

// East Asian wide characters take two cells of a terminal
inline bool is_wide(unsigned cp) {
    struct Range {
        unsigned from, to;
    };
    static constexpr Range kWide[] = {{0x1100, 0x115f}, {0x2e80, 0xa4cf}, {0xac00, 0xd7a3}, {0xf900, 0xfaff},
                                      {0xfe30, 0xfe6f}, {0xff00, 0xff60}, {0xffe0, 0xffe6}};
    return std::ranges::any_of(kWide, [cp](const Range& r) { return cp >= r.from && cp <= r.to; });
}

// Columns of a plain line: one per UTF-8 character, two for the wide ones (the language names of the setup wizard:
// 日本語, 中文, 한국어)
inline int columns(const std::string& plain) {
    int n = 0;
    for (size_t i = 0; i < plain.size();) {
        const unsigned char c = static_cast<unsigned char>(plain[i]);
        const size_t len = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
        unsigned cp = len == 1 ? c : c & (0xffu >> (len + 1));
        for (size_t k = 1; k < len && i + k < plain.size(); k++) cp = (cp << 6) | (plain[i + k] & 0x3fu);
        n += is_wide(cp) ? 2 : 1;
        i += len;
    }
    return n;
}

// `n` columns of a plain line from column `start` (the line is shorter: what is there)
inline std::string slice_columns(const std::string& plain, int start, int n) {
    std::string out;
    int col = -1;
    for (const char c : plain) {
        if (((unsigned char)c & 0xc0) != 0x80) col++;
        if (col >= start && col < start + n) out += c;
    }
    return out;
}

inline std::vector<std::string> plain_lines(const Frame& f) {
    std::vector<std::string> out;
    out.reserve(f.lines.size());
    for (const std::string& l : f.lines) out.push_back(strip_sgr(l));
    return out;
}

inline std::string plain_text(const Frame& f) {
    std::string s;
    for (const std::string& l : plain_lines(f)) s += l + "\n";
    return s;
}

inline std::string where(const Frame& f, size_t row) {
    return f.name + " " + std::to_string(f.w) + "x" + std::to_string(f.h) + (f.color ? "" : " NO_COLOR") + " row " +
           std::to_string(row + 1);
}

// Nothing wider than the terminal, and not more rows than it has. `exact`: the program fills the whole screen
inline Findings check_fits(const Frame& f, bool exact) {
    Findings out;
    const std::vector<std::string> rows = plain_lines(f);
    if ((int)rows.size() > f.h || (exact && (int)rows.size() != f.h))
        out.push_back(f.name + ": " + std::to_string(rows.size()) + " rows on a terminal of " + std::to_string(f.h));
    for (size_t i = 0; i < rows.size(); i++) {
        const int w = columns(rows[i]);
        if (w > f.w || (exact && w != f.w))
            out.push_back(where(f, i) + ": " + std::to_string(w) + " columns on a terminal of " + std::to_string(f.w));
    }
    return out;
}

inline Findings check_not_empty(const Frame& f) {
    for (const std::string& l : plain_lines(f))
        if (l.find_first_not_of(" ─│┌┐└┘") != std::string::npos) return {};
    return {f.name + ": the screen is empty"};
}

// No color sequence at all under NO_COLOR (bold, dim, inverse and reset stay)
inline Findings check_no_color(const Frame& f) {
    static const std::regex color("\x1b\\[[0-9;]*(3[0-9]|4[0-9]|9[0-7]|10[0-7])[0-9;]*m");
    for (size_t i = 0; i < f.lines.size(); i++)
        if (std::regex_search(f.lines[i], color)) return {where(f, i) + ": a color sequence under NO_COLOR"};
    return {};
}

// The words must say everything: the screen with color and without it reads the same
inline Findings check_same_words(const Frame& with_color, const Frame& bare) {
    const std::vector<std::string> a = plain_lines(with_color), b = plain_lines(bare);
    if (a == b) return {};
    for (size_t i = 0; i < std::max(a.size(), b.size()); i++)
        if (i >= a.size() || i >= b.size() || a[i] != b[i]) return {where(bare, i) + ": text differs with NO_COLOR"};
    return {};
}

// The text of the frame without the words of a path: a folder on disk is named by its id, and that is a real path to
// show. A path that wraps goes on in the first word of the next row. The word after `--models` is the id a user types
// in a shell command; the command only works with that spelling.
inline std::string without_paths(const Frame& f) {
    std::string out;
    bool carry = false;
    for (const std::string& row : plain_lines(f)) {
        std::string kept;
        size_t i = 0;
        bool first = true, last_in_path = false, after_models = false;
        while (i < row.size()) {
            const size_t end = std::min(row.find(' ', i), row.size());
            const std::string word = row.substr(i, end - i);
            const bool path = word.contains('/') || word.contains('\\') || (first && carry) || after_models;
            after_models = word == "--models";
            if (!path) kept += word + " ";
            last_in_path = path && end == row.size();
            first = word.empty() ? first : false;
            i = end + 1;
        }
        carry = last_in_path;
        out += kept + "\n";
    }
    return out;
}

// A model name from the offer data must not appear as an internal id or a file name
inline Findings check_no_internal_ids(const Frame& f, const std::vector<std::string>& ids) {
    Findings out;
    const std::string text = without_paths(f);
    for (const std::string& id : ids)
        if (!id.empty() && text.contains(id)) out.push_back(f.name + ": internal id \"" + id + "\"");
    if (text.contains(".gguf")) out.push_back(f.name + ": a model file name (.gguf)");
    return out;
}

// "14/20" is a score, not a text: N/M with digits on both sides and nothing else around it
inline Findings check_no_scores(const Frame& f) {
    static const std::regex score("(^|[^0-9A-Za-z/.])[0-9]+/[0-9]+($|[^0-9A-Za-z/])");
    Findings out;
    const std::vector<std::string> rows = plain_lines(f);
    for (size_t i = 0; i < rows.size(); i++)
        if (std::regex_search(rows[i], score)) out.push_back(where(f, i) + ": an N/M score");
    return out;
}

// A limit of "0 GB" (an empty value of an old config shown as a number)
inline Findings check_no_zero_limit(const Frame& f) {
    static const std::regex zero("(◀|^|[ ])0 (GB|MB|tokens) ?(▶|$)");
    Findings out;
    const std::vector<std::string> rows = plain_lines(f);
    for (size_t i = 0; i < rows.size(); i++)
        if (std::regex_search(rows[i], zero)) out.push_back(where(f, i) + ": a limit of 0");
    return out;
}

// Each text is on the screen in full, even when it wraps over lines of a box: the text without blanks, line breaks and
// box edges must contain it without blanks
inline Findings check_text_whole(const Frame& f, const std::vector<std::string>& texts) {
    const auto squeeze = [](const std::string& in) {
        std::string out;
        for (size_t i = 0; i < in.size(); i++) {
            if (in[i] == ' ' || in[i] == '\n') continue;
            if (in.compare(i, 3, "│") == 0) {
                i += 2;
                continue;
            }
            out += in[i];
        }
        return out;
    };
    Findings out;
    const std::string all = squeeze(plain_text(f));
    for (const std::string& t : texts)
        if (!t.empty() && !all.contains(squeeze(t))) out.push_back(f.name + ": \"" + t + "\" is cut");
    return out;
}

// A hint that sends the reader to the screen they are on ("see the log" inside the log)
inline Findings check_no_self_hint(const Frame& f, const std::vector<std::string>& phrases) {
    Findings out;
    const std::string text = plain_text(f);
    for (const std::string& p : phrases)
        if (text.contains(p)) out.push_back(f.name + ": points at itself (\"" + p + "\")");
    return out;
}

// An error screen names what failed (each of `what`) and one next action (a key, a command or a verb from `next`)
inline Findings check_error_screen(const Frame& f, const std::vector<std::string>& what, const std::regex& next) {
    Findings out;
    const std::string text = plain_text(f);
    for (const std::string& w : what)
        if (!text.contains(w)) out.push_back(f.name + ": does not name \"" + w + "\"");
    if (!std::regex_search(text, next)) out.push_back(f.name + ": names no next action");
    return out;
}

// A page with a movable cursor shows which row the cursor is on in characters, not only in color or inverse video:
// the same page with the cursor on two different rows differs in the rows of the list. `row_from` to `row_to` (rows)
// and the first `cols` columns are the list; the counter, the detail pane and the hint line move with the cursor and
// do not count. The text is compared without color sequences, so the check holds with color and under NO_COLOR.
inline Findings check_cursor_visible(const Frame& a, const Frame& b, int row_from, int row_to, int cols) {
    const std::vector<std::string> x = plain_lines(a), y = plain_lines(b);
    for (int i = row_from; i < row_to; i++) {
        const size_t r = static_cast<size_t>(i);
        const std::string left = r < x.size() ? slice_columns(x[r], 0, cols) : "";
        const std::string right = r < y.size() ? slice_columns(y[r], 0, cols) : "";
        if (left != right) return {};
    }
    return {a.name + " " + std::to_string(a.w) + "x" + std::to_string(a.h) + (a.color ? "" : " NO_COLOR") +
            ": the cursor moved to another row (" + b.name + ") and the list rows did not change: no character " +
            "marks the cursor row"};
}

inline int trailing_blanks(const std::string& plain) {
    const size_t last = plain.find_last_not_of(' ');
    return columns(plain) - (last == std::string::npos ? 0 : columns(plain.substr(0, last + 1)));
}

// The text before a cut mark: up to 8 characters, not into the previous column (two spaces end it)
inline std::string stem_before(const std::string& row, size_t at) {
    size_t from = at;
    for (int n = 0; n < 8 && from > 0; n++) {
        do from--;
        while (from > 0 && ((unsigned char)row[from] & 0xc0) == 0x80);
    }
    std::string stem = row.substr(from, at - from);
    if (const size_t gap = stem.rfind("  "); gap != std::string::npos) stem = stem.substr(gap + 2);
    return stem;
}

// Columns the full text needs beyond `stem` in `all` (the big screen), or -1 when it is not there or is cut there too
inline int extra_columns(const std::string& all, const std::string& stem) {
    const size_t hit = all.find(stem);
    if (hit == std::string::npos || all.compare(hit + stem.size(), 3, "…") == 0) return -1;
    size_t end = hit + stem.size();
    while (end < all.size() && all[end] != '\n' && !(all[end] == ' ' && end + 1 < all.size() && all[end + 1] == ' '))
        end++;
    return columns(all.substr(hit, end - hit)) - columns(stem);
}

// A "…" or "..." that cuts text although the full text would fit on the line. `wide` is the same screen on a big
// terminal: it holds the full text. The cut is avoidable when the line has as many free columns at its end as the
// text needs more.
inline Findings check_no_avoidable_cut(const Frame& f, const Frame& wide) {
    Findings out;
    const std::vector<std::string> rows = plain_lines(f);
    const std::string all = plain_text(wide);
    for (size_t i = 0; i < rows.size(); i++) {
        for (const char* mark : {"…", "..."}) {
            const size_t at = rows[i].find(mark);
            if (at == std::string::npos) continue;
            // a cut ends its text: "abcd...wxyz" (a masked key) is not one
            const size_t after = at + std::string(mark).size();
            if (after < rows[i].size() && rows[i][after] != ' ') continue;
            const std::string stem = stem_before(rows[i], at);
            if (columns(stem) < 3) continue;
            const int more = extra_columns(all, stem);
            if (more > 0 && more - columns(mark) <= trailing_blanks(rows[i]))
                out.push_back(where(f, i) + ": cut with \"" + mark + "\" after \"" + stem + "\" although it fits");
        }
    }
    return out;
}

// Text that runs to the last column and stops in the middle of a word, with no mark: the terminal cut it. `wide` is the
// same screen on a big terminal: the word goes on there.
inline Findings check_no_hard_cut(const Frame& f, const Frame& wide) {
    Findings out;
    const std::vector<std::string> rows = plain_lines(f);
    const std::string all = plain_text(wide);
    for (size_t i = 0; i < rows.size(); i++) {
        if (columns(rows[i]) != f.w || rows[i].empty()) continue;
        const std::string& row = rows[i];
        const auto is_word = [](char c) { return std::isalnum((unsigned char)c) != 0; };
        if (!is_word(row.back())) continue;
        // the last two words: a one-letter word ("tries a") is no stem of its own
        // and a one-character last word ("2 / 2" in a header) takes a third one: "/ 2" is inside "/ 21.7" elsewhere
        size_t start = row.find_last_of(' ');
        const bool single = start != std::string::npos && start + 2 == row.size();
        if (start != std::string::npos && start > 0) start = row.find_last_of(' ', start - 1);
        if (single && start != std::string::npos && start > 0) start = row.find_last_of(' ', start - 1);
        const std::string word = row.substr(start == std::string::npos ? 0 : start + 1);
        for (size_t at = all.find(word); at != std::string::npos; at = all.find(word, at + 1))
            if (at + word.size() < all.size() && is_word(all[at + word.size()])) {
                out.push_back(where(f, i) + ": text cut in the middle of \"" + word + "\"");
                break;
            }
    }
    return out;
}

// The rows of a choice list: the lines after the line that says `header`, up to the next empty line, each without its
// leading spaces and marker (the cursor "▸ ")
inline std::vector<std::string> choice_rows(const Frame& f, const std::string& header) {
    std::vector<std::string> out;
    bool in_list = false;
    for (std::string row : plain_lines(f)) {
        const size_t first = row.find_first_not_of(' ');
        row = first == std::string::npos ? std::string() : row.substr(first);
        if (row.starts_with("▸")) row = row.substr(std::string("▸").size()), row.erase(0, row.find_first_not_of(' '));
        row.erase(row.find_last_not_of(' ') + 1);
        if (!in_list)
            in_list = row == header;
        else if (row.empty())
            break;
        else
            out.push_back(row);
    }
    return out;
}

// A row that runs to the last column with an open "(" and no ")": on the wide screen the same words are followed by
// ")", so the terminal cut the closing bracket off (check_no_hard_cut only sees cuts inside a word).
inline Findings check_no_lost_bracket(const Frame& f, const Frame& wide) {
    Findings out;
    const std::vector<std::string> rows = plain_lines(f);
    const std::string all = plain_text(wide);
    for (size_t i = 0; i < rows.size(); i++) {
        const std::string& row = rows[i];
        if (columns(row) != f.w || row.empty() ||
            std::count(row.begin(), row.end(), '(') <= std::count(row.begin(), row.end(), ')'))
            continue;
        // and a one-character last word ("2 / 2" in a header) takes a third one: "/ 2" is inside "/ 21.7" elsewhere
        size_t start = row.find_last_of(' ');
        const bool single = start != std::string::npos && start + 2 == row.size();
        if (start != std::string::npos && start > 0) start = row.find_last_of(' ', start - 1);
        if (single && start != std::string::npos && start > 0) start = row.find_last_of(' ', start - 1);
        const std::string tail = row.substr(start == std::string::npos ? 0 : start + 1);
        if (all.contains(tail + ")")) out.push_back(where(f, i) + ": closing bracket cut off after \"" + tail + "\"");
    }
    return out;
}

// A screen that offers choices on a big terminal (the rows after `header`) offers all of them on a small one: the
// choices come before the text around them, so a long message cannot push them off the screen
inline Findings check_choices_kept(const Frame& f, const Frame& wide, const std::string& header) {
    Findings out;
    const std::vector<std::string> want = choice_rows(wide, header), have = choice_rows(f, header);
    for (const std::string& row : want)
        if (std::ranges::find(have, row) == have.end())
            out.push_back(f.name + " " + std::to_string(f.w) + "x" + std::to_string(f.h) + ": the choice \"" + row +
                          "\" is not on the screen");
    return out;
}

// The key labels of a footer line: pieces are separated by two spaces, each is "<key> <text>"
struct FooterPiece {
    std::string key, text;
};
inline std::vector<FooterPiece> footer_pieces(const std::string& plain) {
    std::vector<FooterPiece> out;
    size_t pos = plain.find_first_not_of(' ');
    while (pos != std::string::npos && pos < plain.size()) {
        size_t end = plain.find("  ", pos);
        if (end == std::string::npos) end = plain.size();
        const std::string piece = plain.substr(pos, end - pos);
        const size_t sp = piece.find(' ');
        out.push_back({piece.substr(0, sp), sp == std::string::npos ? "" : piece.substr(sp + 1)});
        pos = plain.find_first_not_of(' ', end);
    }
    return out;
}

// Snapshots: one text file per screen under `dir`. `update` writes them instead of comparing.
inline std::string read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

inline std::string line_diff(const std::string& want, const std::string& got) {
    const auto split = [](const std::string& s) {
        std::vector<std::string> v;
        std::stringstream ss(s);
        for (std::string l; std::getline(ss, l);) v.push_back(l);
        return v;
    };
    const std::vector<std::string> a = split(want), b = split(got);
    std::string out;
    int shown = 0;
    for (size_t i = 0; i < std::max(a.size(), b.size()) && shown < 12; i++) {
        const std::string x = i < a.size() ? a[i] : "<no line>", y = i < b.size() ? b[i] : "<no line>";
        if (x == y) continue;
        out += "  line " + std::to_string(i + 1);
        out += "\n    snapshot: |" + x;
        out += "|\n    screen:   |" + y;
        out += "|\n";
        shown++;
    }
    return out;
}

// The snapshots are the Linux screens. macOS and Windows show their own names and paths ("this Mac", the log file), so
// there every screen gets all checks above but no snapshot comparison.
#if defined(__linux__)
inline constexpr bool kCompareSnapshots = true;
#else
inline constexpr bool kCompareSnapshots = false;
#endif

// The port of a test server is a different one each run: the snapshot keeps the word, not the number
inline std::string without_ports(const std::string& text) {
    static const std::regex port(R"(127\.0\.0\.1:[0-9]{5})");  // a test server takes a port of the ephemeral range
    return std::regex_replace(text, port, "127.0.0.1:PORT");
}

inline Findings check_snapshot(const fs::path& dir, const std::string& rel, const std::string& screen, bool update) {
    const std::string text = without_ports(screen);
    const fs::path file = dir / rel;
    if (update) {
        fs::create_directories(file.parent_path());
        std::ofstream(file, std::ios::binary) << text;
        return {};
    }
    if (!kCompareSnapshots) return {};
    if (!fs::exists(file)) return {rel + ": no snapshot yet (run the test with TONA_UPDATE_SCREENS=1 to write it)"};
    const std::string want = read_file(file);
    if (want == text) return {};
    return {rel + ": the screen differs from its snapshot (TONA_UPDATE_SCREENS=1 rewrites it):\n" +
            line_diff(want, text)};
}

// Snapshot files under `dir` that no screen of the list writes: a removed screen leaves its file behind
inline Findings stale_snapshots(const fs::path& dir, const std::vector<std::string>& known, bool update) {
    Findings out;
    if (!fs::exists(dir)) return out;
    for (const fs::directory_entry& e : fs::recursive_directory_iterator(dir)) {
        if (!e.is_regular_file()) continue;
        const std::string rel = fs::relative(e.path(), dir).generic_string();
        if (std::ranges::find(known, rel) != known.end()) continue;
        if (update)
            fs::remove(e.path());
        else
            out.push_back(rel + ": a snapshot of a screen that is not in the list");
    }
    return out;
}

}  // namespace tona::test::screen
