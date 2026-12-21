// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "tests/walk/walk_check.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <regex>
#include <set>
#include <sstream>

#include "core/catalog.h"
#include "offer/offer.h"
#include "tui_widgets.h"

namespace tona::walk {

namespace sc = tona::test::screen;
namespace fs = std::filesystem;

namespace {

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream ss(text);
    for (std::string l; std::getline(ss, l);) out.push_back(l.ends_with('\r') ? l.substr(0, l.size() - 1) : l);
    return out;
}

// The ids of the catalog and of the offer data: a person never reads one of them
const std::vector<std::string>& internal_ids() {
    static const std::vector<std::string> ids = [] {
        std::vector<std::string> v;
        for (const in::CatalogEntry& e : in::embedded_catalog()) v.push_back(e.id);
        for (const offer::ModelCard& c : offer::model_cards()) v.push_back(c.id);
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        return v;
    }();
    return ids;
}

// The sandbox folder and the ports of the servers differ from run to run; the snapshot names neither
std::string without_run_data(std::string row, const std::string& home) {
    static const std::regex port(R"(127\.0\.0\.1:[0-9]+)");
    for (size_t at = row.find(home); !home.empty() && at != std::string::npos; at = row.find(home, at + 1))
        row.replace(at, home.size(), "~");
    return std::regex_replace(row, port, "127.0.0.1:PORT");
}

// The text of a plain screen as a snapshot: no trailing blanks, no trailing empty rows, one line feed at the end
std::string snapshot_text(const sc::Frame& f, const std::string& home) {
    std::vector<std::string> rows = sc::plain_lines(f);
    for (std::string& r : rows) r = without_run_data(r, home), r.erase(r.find_last_not_of(' ') + 1);
    while (!rows.empty() && rows.back().empty()) rows.pop_back();
    std::string out;
    for (const std::string& r : rows) out += r + "\n";
    return out;
}

// A row that ends in a cut mark with room for more behind it: the program cut the text where the terminal has space
void check_cut_with_room(const sc::Frame& f, sc::Findings& out) {
    const std::vector<std::string> rows = sc::plain_lines(f);
    for (size_t i = 0; i < rows.size(); i++) {
        std::string row = rows[i];
        row.erase(row.find_last_not_of(' ') + 1);
        const bool cut = row.ends_with("…");
        if (cut && sc::columns(rows[i]) - sc::columns(row) >= 8)
            out.push_back(sc::where(f, i) + ": cut with a mark although " +
                          std::to_string(sc::columns(rows[i]) - sc::columns(row)) + " columns are free");
    }
}

// The page needs more rows than the terminal gives it: its last lines (often the choices) are not on the screen
void check_content_fits(Rig& rig, const Screen& screen, Size size, sc::Findings& out) {
    rig.wizard().set_size(size.w, size.h);
    const int need = rig.wizard().body_rows();
    if (!screen.scrolls && need > size.h - 4)
        out.push_back(screen.path + " " + std::to_string(size.w) + "x" + std::to_string(size.h) + ": the page needs " +
                      std::to_string(need) + " rows and has " + std::to_string(size.h - 4) + ": the bottom is cut");
}

void check_frame(const sc::Frame& f, const Screen& screen, sc::Findings& out) {
    const auto add = [&out](const sc::Findings& found) { out.insert(out.end(), found.begin(), found.end()); };
    add(sc::check_fits(f, true));
    add(sc::check_not_empty(f));
    add(sc::check_no_internal_ids(f, internal_ids()));
    if (!screen.scores) add(sc::check_no_scores(f));
    add(sc::check_no_zero_limit(f));
    check_cut_with_room(f, out);
    if (!f.color) add(sc::check_no_color(f));
    if (!screen.self.empty()) add(sc::check_no_self_hint(f, screen.self));
    // "Step failed (status 1): (minisign signature, then SHA-256 ...)": the description of a step as if it were a
    // command
    static const std::regex as_command(R"(Step failed \(status [0-9]+\): \()");
    if (std::regex_search(sc::plain_text(f), as_command))
        out.push_back(f.name + ": a step that ran inside the installer is named as a command");
    if (screen.error) {
        static const std::regex next("(Enter|Esc|Quit|Resume|Free some|Check your|Make sure|Run |run |try|Try|again)");
        add(sc::check_error_screen(f, screen.what, next));
    }
}

}  // namespace

sc::Frame frame_of(Rig& rig, const std::string& name, Size size, bool color) {
    tona::test::set_env("NO_COLOR", color ? "" : "1");
    rig.wizard().set_size(size.w, size.h);
    (void)rig.screen();  // the installation thread cannot change the view itself: this does
    sc::Frame f{name, size.w, size.h, color, split_lines(rig.wizard().screen_image().ToString())};
    return f;
}

sc::Findings walk_screen(const Screen& screen, World& world, const fs::path& snapshots, bool update, Reached& reached) {
    sc::Findings out;
    const auto add = [&out](const sc::Findings& found) { out.insert(out.end(), found.begin(), found.end()); };
    world.width = kSizes[2].w, world.height = kSizes[2].h;
    sc::Frame wide;
    {
        const std::unique_ptr<Rig> rig = screen.reach(world);
        wide = frame_of(*rig, screen.path, kSizes[2], true);
    }
    for (const Size size : kSizes) {
        world.width = size.w, world.height = size.h;
        const std::unique_ptr<Rig> rig = screen.reach(world);
        const sc::Frame colored = frame_of(*rig, screen.path, size, true);
        const sc::Frame bare = frame_of(*rig, screen.path, size, false);
        if (const char* dump = std::getenv("TONA_WALK_DUMP"); dump && screen.path == dump)
            std::cout << "=== " << screen.path << " " << size.w << "x" << size.h << " ===\n" << sc::plain_text(colored);
        check_content_fits(*rig, screen, size, out);
        check_frame(colored, screen, out);
        check_frame(bare, screen, out);
        add(sc::check_same_words(colored, bare));
        add(sc::check_no_avoidable_cut(colored, wide));
        add(sc::check_no_hard_cut(colored, wide));
        add(sc::check_no_lost_bracket(colored, wide));
        const bool large = size.w == kSnapshotSize.w && size.h == kSnapshotSize.h;
        const bool small = size.w == kSmallSize.w && size.h == kSmallSize.h;
        if (large || small) {
            const std::string text = snapshot_text(colored, rig->home().string());
            if (large || screen.small_only) reached.page = rig->wizard().page(), reached.view = rig->wizard().view();
            if (large || screen.small_only) reached.text = sc::plain_text(colored);
            if (large && !screen.small_only) {
                reached.snapshot = text;
                add(sc::check_snapshot(snapshots, screen.path + ".txt", text, update));
            }
            if (small) {
                reached.small_snapshot = text;
                add(sc::check_snapshot(snapshots, small_snapshot_path(screen), text, update));
            }
        }
    }
    tona::test::set_env("NO_COLOR", "");
    return out;
}

}  // namespace tona::walk
