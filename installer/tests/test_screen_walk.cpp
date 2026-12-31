// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The screen walker of `tona setup`: every page, overlay and state a person can reach in the wizard, at 80x24, 120x40
// and 200x60, with color and with NO_COLOR, with the checks of testing/screen_check.h, the key checks, and a text
// snapshot of each screen at 120x40 and at 80x24 (installer/tests/screens/, the small ones under small/).
// TONA_UPDATE_SCREENS=1 rewrites the snapshots; TONA_WALK_DUMP=<screen> prints one. Usage: test_screen_walk SHIMS_DIR
// SNAPSHOT_DIR
#include <chrono>
#include <cstdlib>
#include <iostream>

#include "testing/test_support.h"
#include "tests/walk/walk_check.h"

using namespace tona::walk;
namespace sc = tona::test::screen;

int main(int argc, char** argv) {
    return tona::test::run("screen_walk", [argc, argv] {
        if (argc < 3) {
            std::cerr << "usage: test_screen_walk SHIMS_DIR SNAPSHOT_DIR\n";
            EXPECT(false);
            return;
        }
        const std::filesystem::path snapshots = argv[2];
        const bool update = std::getenv("TONA_UPDATE_SCREENS") != nullptr;
        const char* only = std::getenv("TONA_WALK_ONLY");
        tona::test::set_env("TZ", "UTC");
        tona::test::unset_env("TONA_UPDATE_BASE");
        constexpr double kNoticeableMs = 100;  // the wait from which a user notices a screen
        const auto t0 = std::chrono::steady_clock::now();
        World world(argv[1]);
        const std::vector<Screen> screens = all_screens();
        sc::Findings findings;
        std::vector<Reached> reached;
        std::vector<std::string> known;
        for (const Screen& screen : screens) {
            known.push_back(small_snapshot_path(screen));
            if (!screen.small_only) known.push_back(screen.path + ".txt");
            if (only && screen.path != only) continue;
            Reached r;
            const auto s0 = std::chrono::steady_clock::now();
            const sc::Findings f = walk_screen(screen, world, snapshots, update, r);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
            // a wait over 100 ms is noticeable; the walk of a screen shows it in every state it reaches
            if (ms > kNoticeableMs) std::cout << "slow walk: " << screen.path << " " << static_cast<int>(ms) << " ms\n";
            findings.insert(findings.end(), f.begin(), f.end());
            const sc::Findings k = screen.probe_keys ? check_keys(screen, world) : sc::Findings{};
            findings.insert(findings.end(), k.begin(), k.end());
            reached.push_back(r);
        }
        if (!only) {
            for (const sc::Findings& f : {check_coverage(screens, reached), check_distinct(screens, reached)})
                findings.insert(findings.end(), f.begin(), f.end());
            const sc::Findings stale = sc::stale_snapshots(snapshots, known, update);
            findings.insert(findings.end(), stale.begin(), stale.end());
        }
        for (const std::string& f : findings) std::cerr << f << "\n";
        EXPECT(findings.empty());
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << screens.size() << " screens, " << findings.size() << " findings, " << secs << " s\n";
    });
}
