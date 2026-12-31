// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The screen walker of `tona`: every page, dialog and server state a person can reach after the install, at 80x24,
// 120x40 and 200x60, with color and with NO_COLOR, with the checks of testing/screen_check.h, the key checks and a
// text snapshot of each screen at 120x40 (client/tests/screens/). TONA_UPDATE_SCREENS=1 rewrites the snapshots.
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <set>

#include "client/tests/walk/walk_coverage.h"
#include "client/tests/walk/walk_keys.h"
#include "client/tests/walk/walk_screens.h"
#include "client/views/screen.h"
#include "client/views/text.h"
#include "client/views/view.h"
#include "testing/sanitizer.h"
#include "testing/screen_check.h"
#include "testing/test_support.h"

using namespace tona::client;
using namespace tona::walk;
namespace sc = tona::test::screen;

namespace {

struct Size {
    int w, h;
};
constexpr Size kSizes[] = {{80, 24}, {120, 40}, {200, 60}};
constexpr Size kSnapshotSize = {120, 40};

sc::Findings g_findings;

void add(const sc::Findings& found) { g_findings.insert(g_findings.end(), found.begin(), found.end()); }

sc::Frame frame_of(const Screen& screen, UiState s, Size size, bool color) {
    s.width = size.w, s.height = size.h;
    tona::test::set_env("NO_COLOR", color ? "" : "1");
    sc::Frame f{screen.path, size.w, size.h, color, render(s)};
    if (!color)
        for (std::string& l : f.lines) l = strip_color(l);
    return f;
}

// The text checks of one frame
void check_frame(const sc::Frame& f, const UiState& s, const Screen& screen, const World& world) {
    add(sc::check_fits(f, true));
    add(sc::check_not_empty(f));
    add(sc::check_no_internal_ids(f, world.internal_ids));
    add(sc::check_no_scores(f));
    add(sc::check_no_zero_limit(f));
    if (!f.color) add(sc::check_no_color(f));
    if (s.modal == Modal::Confirm && s.ask == Ask::Download)  // the address of the licence is the point of the dialog
        if (const ModelCard* card = s.offer.find(s.ask_arg))
            add(sc::check_text_whole(f, {card->license_name, card->license_url}));
    if (s.show_log) add(sc::check_no_self_hint(f, {"Read the log", "see the log", "see log", "Key l", "[l]"}));
    if (screen.error && f.w >= kMinWidth)
        add(sc::check_error_screen(f, screen.what,
                                   std::regex("(Enter|Esc|Key [a-z]|tona [a-z]+|try|retry|Try|again|run)")));
    else if (f.w >= kMinWidth)
        add(sc::check_error_screen(f, screen.what, std::regex("")));
}

UiState walk_screen(const Screen& screen, const World& world, const std::filesystem::path& snapshots, bool update) {
    UiState s = screen.reach(world);
    std::vector<Size> sizes(std::begin(kSizes), std::end(kSizes));
    if (screen.w > 0) sizes = {{screen.w, screen.h}};
    const sc::Frame wide = frame_of(screen, s, kSizes[2], true);
    for (const Size size : sizes) {
        const sc::Frame colored = frame_of(screen, s, size, true), bare = frame_of(screen, s, size, false);
        if (const char* dump = std::getenv("TONA_WALK_DUMP"); dump && screen.path == dump)
            std::cout << "=== " << screen.path << " " << size.w << "x" << size.h << " ===\n" << sc::plain_text(colored);
        check_frame(colored, s, screen, world);
        check_frame(bare, s, screen, world);
        add(sc::check_same_words(colored, bare));
        add(sc::check_choices_kept(colored, wide, tr("down_options")));
        add(sc::check_no_avoidable_cut(colored, wide));
        add(sc::check_no_hard_cut(colored, wide));
        UiState at_size = s;
        at_size.width = size.w, at_size.height = size.h;
        tona::test::set_env("NO_COLOR", "");
        // Every key at every size is 100 renders of the page; under a sanitizer that is most of the walk. The keys
        // still run on every screen, at the size of the snapshots only (the other sizes are checked without it).
        if (!tona::test::kAddressSanitized || (size.w == kSnapshotSize.w && size.h == kSnapshotSize.h))
            add(check_keys(at_size, screen.path + " " + std::to_string(size.w) + "x" + std::to_string(size.h)));
        if (size.w == kSnapshotSize.w && size.h == kSnapshotSize.h)
            add(sc::check_snapshot(snapshots, screen.path + ".txt", sc::plain_text(colored), update));
    }
    return s;
}

// Two screens of the same page with the cursor on different rows, and where the list is on them. The list rows must
// differ, with color and without (check_cursor_visible): the walk finds the pages whose cursor only shows in color.
struct CursorPair {
    const char *first, *second;
    bool models;  // the list is the rows of the Models page and its columns; else the page between header and footer
};
constexpr CursorPair kCursorPairs[] = {
    {"models/list", "models/list-second", true},
    {"models/mac-list", "models/mac-list-second", true},
    {"settings/page", "settings/room-second", false},
    {"start/down", "start/down-retry", false},
    {"dialogs/close", "dialogs/close-stop-selected", false},
};

void check_cursor_pairs(const std::vector<Screen>& screens, const std::vector<UiState>& reached) {
    const auto find = [&](const std::string& path) -> size_t {
        for (size_t i = 0; i < screens.size(); i++)
            if (screens[i].path == path) return i;
        add({"cursor check: no screen \"" + path + "\""});
        return screens.size();
    };
    for (const CursorPair& pair : kCursorPairs) {
        const size_t a = find(pair.first), b = find(pair.second);
        if (a == screens.size() || b == screens.size()) continue;
        for (const Size size : kSizes) {
            UiState s = reached[a];
            s.width = size.w, s.height = size.h;
            const int from = pair.models ? 4 : 2;
            const int to = pair.models ? from + models_list_rows(s) + 1 : size.h - 2;
            const int cols = pair.models ? models_list_width(s) - 2 : size.w;
            for (const bool color : {true, false})
                add(sc::check_cursor_visible(frame_of(screens[a], reached[a], size, color),
                                             frame_of(screens[b], reached[b], size, color), from, to, cols));
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    return tona::test::run("screen_walk", [argc, argv] {
        const std::string data = argc > 1 ? argv[1] : ".";
        const std::filesystem::path snapshots = argc > 2 ? argv[2] : "screens";
        const bool update = std::getenv("TONA_UPDATE_SCREENS") != nullptr;
        tona::test::set_env("TZ", "UTC");
        const tona::test::TempDir home("walk-home");  // nothing of a real install is read or written
        tona::test::set_home(home.path());
        const auto t0 = std::chrono::steady_clock::now();
        if (tona::test::kAddressSanitized)
            tona::test::note_skipped_under_asan("the key probes at the sizes other than the snapshot size",
                                                "each probe renders the page about 100 times");
        const World world(data);
        const std::vector<Screen> screens = all_screens();
        std::vector<std::string> paths;
        std::vector<UiState> reached;
        for (const Screen& screen : screens) {
            paths.push_back(screen.path + ".txt");
            reached.push_back(walk_screen(screen, world, snapshots, update));
        }
        add(check_screen_list(screens, reached));
        check_cursor_pairs(screens, reached);
        add(sc::stale_snapshots(snapshots, paths, update));
        for (const std::string& f : g_findings) std::cerr << f << "\n";
        EXPECT(g_findings.empty());
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << screens.size() << " screens, " << g_findings.size() << " findings, " << secs << " s\n";
    });
}
