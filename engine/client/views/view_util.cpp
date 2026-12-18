// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstdlib>

#include "client/views/format.h"
#include "client/views/term.h"
#include "client/views/text.h"
#include "client/views/view.h"

namespace tona::client {

namespace {

bool non_empty(const char* s) { return s != nullptr && *s != '\0'; }

}  // namespace

bool use_inverted_selection(bool is_windows, const char* wt_session, const char* term_program, const char* no_color) {
    if (non_empty(no_color)) return true;
    // Classic Windows conhost.exe (PowerShell Blue #012456) leaves WT_SESSION and TERM_PROGRAM unset.
    return is_windows && !non_empty(wt_session) && !non_empty(term_program);
}

bool use_inverted_selection() {
#ifdef _WIN32
    constexpr bool kWindows = true;
#else
    constexpr bool kWindows = false;
#endif
    return use_inverted_selection(kWindows, std::getenv("WT_SESSION"), std::getenv("TERM_PROGRAM"),
                                  std::getenv("NO_COLOR"));
}

// The colors come from the roles of core/theme.h; screen.cpp strips them when NO_COLOR is set
std::string paint_role(install::Role r, const std::string& s) {
    install::Style st = install::style_of(r);
    if (use_inverted_selection() && (r == install::Role::Selected || r == install::Role::Active)) {
        st.fg = st.bg = -1;
        st.inverse = true;
    }
    const std::string on = install::sgr_of(st);
    return on.empty() ? s : on + s + top::kReset;
}
std::string dim(const std::string& s) { return paint_role(install::Role::Dim, s); }
std::string bold(const std::string& s) { return paint_role(install::Role::Title, s); }
std::string paint_ok(const std::string& s) { return paint_role(install::Role::Ok, s); }
std::string paint_warn(const std::string& s) { return paint_role(install::Role::Tight, s); }
std::string paint_bad(const std::string& s) { return paint_role(install::Role::Bad, s); }
std::string paint_info(const std::string& s) { return paint_role(install::Role::Accent, s); }
std::string paint_active(const std::string& s) { return paint_role(install::Role::Active, s); }

namespace {

// Removes CSI escape sequences so a selected row's blue background runs uninterrupted across all columns
std::string strip_ansi(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[') {
            i += 2;
            while (i < s.size() && (s[i] < '@' || s[i] > '~')) i++;
            continue;
        }
        out += s[i];
    }
    return out;
}

std::string pad_plain(const std::string& s, int w) {
    std::string out;
    int n = 0;
    for (size_t i = 0; i < s.size(); i++) {
        if (((unsigned char)s[i] & 0xc0) != 0x80) {
            if (n == w) break;
            n++;
        }
        out += s[i];
    }
    return out + std::string(static_cast<size_t>(std::max(0, w - n)), ' ');
}

}  // namespace

std::string paint_selected(const std::string& s, int w) {
    return paint_role(install::Role::Selected, pad_plain(strip_ansi(s), w));
}

std::string rule_line(int w) { return " " + dim(top::repeat("─", std::max(0, w - 2))); }

std::string lr_line(const std::string& left, const std::string& right, int width) {
    if (right.empty()) return left;
    const int gap = width - 1 - top::width(left) - top::width(right);
    return left + std::string(static_cast<size_t>(std::max(2, gap)), ' ') + right;
}

std::string hint_row(const KeyHints& hints) {
    std::string row = " ";
    for (const auto& [key, text] : hints) row += bold(key) + " " + dim(text) + "  ";
    return row;
}

std::string section_row(const std::string& title) { return " " + bold(title); }

std::string log_title(const UiState& s) {
    if (s.log_source.empty()) return tr("sec_log");
    std::string title = fill(tr("sec_log_of"), s.log_source);
    // A long path would wrap the title: the file name says which log it is
    if (top::width(title) > s.width - 2) {
        const size_t sep = s.log_source.find_last_of("/\\");
        title = fill(tr("sec_log_of"), sep == std::string::npos ? s.log_source : s.log_source.substr(sep + 1));
    }
    return top::width(title) > s.width - 2 ? cell(title, s.width - 2) : title;
}

namespace {

// A word wider than the line (a path) keeps its start and its end around an ellipsis: both say something, and the
// terminal does not cut it in the middle of a word without a mark
std::string squeeze_words(const std::string& line, int w) {
    std::string out;
    for (size_t pos = 0; pos <= line.size();) {
        const size_t space = line.find(' ', pos);
        const std::string word = line.substr(pos, space == std::string::npos ? std::string::npos : space - pos);
        if (top::width(word) > w && w > 3) {
            const int tail = (w - 1) / 2;
            size_t from = word.size();
            for (int n = 0; n < tail && from > 0; n++)
                for (from--; from > 0 && ((unsigned char)word[from] & 0xc0) == 0x80;) from--;  // whole characters
            out += top::fit(word, w - 1 - tail) + "…" + word.substr(from);
        } else {
            out += word;
        }
        if (space == std::string::npos) break;
        out += ' ';
        pos = space + 1;
    }
    return out;
}

}  // namespace

Lines log_tail_rows(const std::vector<std::string>& log, int room, int w) {
    Lines out;
    for (size_t i = log.size(); i-- > 0 && (int)out.size() < room;) {
        Lines rows = wrap_lines(squeeze_words(log[i], w), w);
        // A line that does not fit whole is shown only when it is the newest: its end says what went wrong
        if ((int)(out.size() + rows.size()) > room) {
            if (!out.empty()) break;
            rows.erase(rows.begin(), rows.end() - std::min<ptrdiff_t>((ptrdiff_t)rows.size(), room));
        }
        for (std::string& r : rows) r = "   " + dim(r);
        out.insert(out.begin(), rows.begin(), rows.end());
    }
    return out;
}

namespace {

// A word wider than the line (an address) in pieces of `w` columns: all of it stays readable and can be copied
Lines pieces_of(const std::string& word, int w) {
    Lines out;
    std::string piece;
    for (size_t i = 0; i < word.size();) {
        size_t len = 1;
        while (i + len < word.size() && ((unsigned char)word[i + len] & 0xc0) == 0x80) len++;  // one UTF-8 character
        if (top::width(piece) + 1 > w) out.push_back(piece), piece.clear();
        piece += word.substr(i, len);
        i += len;
    }
    out.push_back(piece);
    return out;
}

}  // namespace

Lines wrap_lines(const std::string& text, int w) {
    Lines out;
    std::string line;
    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t space = text.find(' ', pos);
        const std::string word = text.substr(pos, space == std::string::npos ? std::string::npos : space - pos);
        if (top::width(word) > w && w > 0) {
            if (!line.empty()) out.push_back(line), line.clear();
            Lines parts = pieces_of(word, w);
            line = parts.back();
            parts.pop_back();
            out.insert(out.end(), parts.begin(), parts.end());
        } else {
            if (!line.empty() && top::width(line) + 1 + top::width(word) > w) out.push_back(line), line.clear();
            line += (line.empty() ? "" : " ") + word;
        }
        if (space == std::string::npos) break;
        pos = space + 1;
    }
    out.push_back(line);
    return out;
}

Lines box_lines(const std::string& title, const Lines& body, int inner) {
    Lines out;
    const std::string t = " " + title + " ";
    out.push_back(dim("┌─") + bold(t) + dim(top::repeat("─", std::max(0, inner - 1 - top::width(t))) + "┐"));
    for (const std::string& row : body) out.push_back(dim("│") + " " + top::fit(row, inner - 2) + " " + dim("│"));
    out.push_back(dim("└" + top::repeat("─", inner) + "┘"));
    return out;
}

void overlay(Lines& screen, const Lines& box, int top_row, int left) {
    for (size_t i = 0; i < box.size(); i++) {
        const size_t row = (size_t)top_row + i;
        if (row >= screen.size()) break;
        screen[row] = std::string((size_t)left, ' ') + box[i];
    }
}

}  // namespace tona::client
