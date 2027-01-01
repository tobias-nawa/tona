// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The model list of both terminal programs: `tona setup` (what to download) and `tona` (what to start). It decides
// everything about the list except how a cell is drawn: groups with counts, one score for sort and search, the cursor
// (by model id, so it stays on its model when the order changes), the window of rows around the cursor, the scrollbar
// and the search. A program turns the cells (text and role, core/theme.h) into FTXUI elements or ANSI lines.
//
// The score of a model is purpose x fit x verdict (docs: issue #51). It orders the "recommended" sort and the search
// results, so the order never jumps between the two.
#pragma once

#include <string>
#include <vector>

#include "core/ui/theme.h"

namespace tona::install::list {

enum class Fit { Vram, Ram, Tight, TooLarge };     // all in graphics memory, experts stream from RAM, little room, no
enum class Status { Offered, Candidate, Coming };  // built in, being built in, announced
enum class Rank { None, Alternative, Recommended };
enum class Group { Recommended, AlsoFits, Coming, OtherPurposes, TooLarge };
enum class Sort { Recommended, Size, Speed, Newest, Name };
constexpr int kGroups = 5;
constexpr int kSorts = 5;

// One line of the detail pane: a label and a value
struct Fact {
    std::string label, value;
    Role role = Role::Plain;
};

struct Item {
    std::string id, name;
    std::vector<std::string> purposes;  // task ids
    std::vector<std::string> recommended_for,
        alternative_for;  // task ids this model is the pick or the alternative for
    Status status = Status::Offered;
    Fit fit = Fit::Ram;
    double size_gb = 0;
    double speed = 0;        // decode tok/s, 0: unknown (sort key)
    std::string speed_text;  // what the row shows; empty: not measured
    std::string unfit_text;  // shown in the speed column when fit == Fit::TooLarge (e.g. "needs 64 GB")
    int quality_bars = 0;    // 0..5 filled blocks for the Quality column
    std::string quality_text;
    int added = 0;  // order of arrival, larger is newer
    bool is_new = false;
    bool marked = false;         // the user switched it on
    bool installed = false;      // on disk (calm mode with group_installed puts installed models above the divider)
    bool active = false;         // currently loaded on the server (sorted first above other installed models)
    std::string state;           // one word at the end of the row ("running", "installed"); may be empty
    std::string issue;           // "#49" for a model that is being built in
    std::string license, why;    // `why`: the one line shown under the list
    std::string detail_summary;  // line 1 of the quiet 2-line detail strip
    std::string detail_note;     // line 2 of the quiet 2-line detail strip
    std::vector<Fact> facts;     // the rest of the detail pane
};

struct Purpose {
    std::string id, label;
    std::string brief;  // the short word in the list column ("code"); empty: the id
    bool on = false;
};

// What the list shows: the models, the purposes the user chose and the machine
struct ListInput {
    std::vector<Item> items;
    std::vector<Purpose> purposes;
    std::string machine;  // "16 GB VRAM, 64 GB RAM": the detail pane says what "fits" refers to
    bool boxes = true;    // a [x] column for the models the user switches on; false where nothing is switched
    bool calm = false;    // 1-list calm layout: Quality before Speed and Size, hairline separator after recommended
    bool group_installed = false;  // calm mode: active first, then installed, then divider, then available to download
    std::string divider_label;     // names the rows under the rule that ends the top group (calm mode)
    std::string status_col = "Task";    // header for the last column in calm mode ("Task" or "Status")
    std::string speed_col = "This PC";  // header of the speed column in calm mode ("This Mac" on a Mac)
};

// What survives between two frames
struct ListState {
    Sort sort = Sort::Recommended;
    std::string query;
    bool typing = false;  // the search field has the keys
    bool hide_big = false;
    std::string cursor_id;
    int scroll = 0;  // first row of the window (rows count headers)
    int rows = 10;   // rows of the window in the last frame: the step of Page Up and Page Down
};

// A key, independent of the terminal library
struct Input {
    enum Code { Up, Down, PageUp, PageDown, Home, End, Enter, Esc, Backspace, Text } code = Text;
    std::string text;  // Text: what was typed (one UTF-8 character)
};

// How a file of `size_gb` sits on a machine: all in graphics memory (up to 90 % of it), experts in RAM, or tight (less
// than 4 GB left for the context). Rule of thumb, not a measurement: the experts sit in RAM and the rest in graphics
// memory, so RAM plus graphics memory minus 8 GB holds the file; `one_memory` (a Mac) counts the graphics memory
// alone. A model of the offer runs on its class by definition (`offered`): it is never "too large". Unknown memory
// (ram_gb <= 0) is "experts in RAM".
Fit fit_for(double size_gb, double ram_gb, double vram_gb, bool one_memory, bool offered);

// How a model sits on the machine in the words of the detail pane ("all in graphics memory")
const char* fit_words(Fit f);

Rank rank_of(const Item& m, const std::vector<Purpose>& purposes);
bool for_chosen_purpose(const Item& m, const std::vector<Purpose>& purposes);
double score(const Item& m, const std::vector<Purpose>& purposes);
Group group_of(const Item& m, const std::vector<Purpose>& purposes);
const char* group_label(Group g);
const char* sort_label(Sort s);
// Every token of `query` (split at spaces, any case) is in the name, id, purposes or license of the model
bool matches(const Item& m, const std::string& query);

// Indexes of the shown items in the order of the screen: by group, then by the sort
std::vector<int> order(const ListInput& in, const ListState& st);

// Takes a key for the list: cursor, Page Up/Down, Home/End, `/` search, typing, Esc, `s` sort, `h` hide too large.
// False for a key that is not the list's (the page decides). While the search has the keys, text is for the search.
bool handle_key(const ListInput& in, ListState& st, const Input& key);

// A piece of text with its role. Text is padded to its column by the list: a program only joins the cells.
struct Cell {
    std::string text;
    Role role = Role::Plain;
};
struct Line {
    std::vector<Cell> cells;
    bool cursor = false;  // the row of the cursor: a program draws the whole row selected
    Cell bar;             // the scrollbar column of this row
};

struct ListView {
    Line head;               // search, sort, position
    std::vector<Line> rows;  // exactly the rows asked for, empty ones included
    const Item* current = nullptr;
    int count = 0;     // items shown
    int position = 0;  // 1-based position of the cursor among them, 0 when none
};

// The list `width` columns wide in `rows` rows (head not counted). Moves st.scroll so that the cursor is in view and
// puts the cursor on a shown model. Only the rows of the window are formatted.
ListView layout(const ListInput& in, ListState& st, int width, int rows);

// The short words of a task id: the column in the list ("code") and the chip above it ("Coding")
std::string purpose_brief(const std::string& id);
std::string purpose_chip(const std::string& id);
// The text of a line without roles
std::string text_of(const Line& line);

// Width in columns of a text (every glyph used here is narrow)
int text_width(const std::string& s);
std::string pad(const std::string& s, int width);       // cut with an ellipsis or fill with spaces
std::string pad_left(const std::string& s, int width);  // the same, right aligned

// The detail pane: name, verdict, then the facts. At most `width` columns per line.
std::vector<Line> detail(const Item& m, const ListInput& in, int width);
// The one line under the list at 80 columns
Line detail_line(const Item& m, int width);
// The quiet 2-line detail strip under the calm model list
std::vector<Line> detail_strip(const Item& m, int width);

}  // namespace tona::install::list
