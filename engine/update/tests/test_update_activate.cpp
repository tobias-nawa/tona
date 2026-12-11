// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for version_less() strict weak ordering and prune() retention with stable, -rc.N, and stray directories.
#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "testing/test_support.h"
#include "update/activate.h"
#include "update/fsutil.h"
#include "update/layout.h"

namespace fs = std::filesystem;
namespace up = tona::update;
using namespace tona::test;

namespace {

void test_version_less_strict_weak_ordering() {
    const std::vector<std::string> items = {
        "",           "1.0",        "1.0.0-rc.0",  "a",     "bak",        "zzz",   "0.9.0",      "0.10.0",
        "1.0.0-rc.1", "1.0.0-rc.2", "1.0.0-rc.10", "1.0.0", "1.0.1-rc.1", "1.0.1", "2.0.0-rc.1", "2.0.0",
    };

    const auto eq = [](const std::string& a, const std::string& b) {
        return !up::version_less(a, b) && !up::version_less(b, a);
    };

    for (const auto& a : items) {
        EXPECT(!up::version_less(a, a));  // irreflexivity
        for (const auto& b : items) {
            if (up::version_less(a, b)) EXPECT(!up::version_less(b, a));  // asymmetry
            for (const auto& c : items) {
                if (up::version_less(a, b) && up::version_less(b, c)) EXPECT(up::version_less(a, c));  // transitivity
                if (eq(a, b) && eq(b, c)) EXPECT(eq(a, c));  // transitivity of equivalence
            }
        }
    }

    // Specific expected orderings across unparseable, -rc.N, and stable versions
    EXPECT(up::version_less("a", "bak"));
    EXPECT(up::version_less("zzz", "0.9.0"));
    EXPECT(up::version_less("1.0.0-rc.0", "0.9.0"));  // rc.0 is invalid, sorts before valid semvers
    EXPECT(up::version_less("0.9.0", "0.10.0"));
    EXPECT(up::version_less("1.0.0-rc.1", "1.0.0-rc.2"));
    EXPECT(up::version_less("1.0.0-rc.2", "1.0.0-rc.10"));
    EXPECT(up::version_less("1.0.0-rc.10", "1.0.0"));
    EXPECT(up::version_less("1.0.0", "1.0.1-rc.1"));
    EXPECT(up::version_less("1.0.1-rc.1", "1.0.1"));

    // std::sort on reversed input yields exact expected ascending order
    std::vector<std::string> sorted(items.rbegin(), items.rend());
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return up::version_less(a, b); });
    EXPECT(sorted == items);
}

void test_prune_mixed_rc_stable_and_stray() {
    TempDir dir("activate-prune-rc");
    const up::Layout layout{dir.path()};
    fs::create_directories(layout.versions());
    fs::create_directories(layout.runtime_parent());

    const std::vector<std::string> entries = {
        "0.9.0", "1.0.0-rc.1", "1.0.0-rc.2", "1.0.0", "stray-dir", "zzz-backup",
    };
    for (const std::string& name : entries) fs::create_directories(layout.version(name));

    up::activate_version(layout, "1.0.0-rc.2");
    up::activate_version(layout, "1.0.0");
    EXPECT(up::linked_version(layout, "current") == "1.0.0");
    EXPECT(up::linked_version(layout, "previous") == "1.0.0-rc.2");

    up::prune(layout);

    // kKeepVersions == 3: current (1.0.0), previous (1.0.0-rc.2), and highest remaining (1.0.0-rc.1) survive
    EXPECT(fs::exists(layout.version("1.0.0")));
    EXPECT(fs::exists(layout.version("1.0.0-rc.2")));
    EXPECT(fs::exists(layout.version("1.0.0-rc.1")));
    EXPECT(!fs::exists(layout.version("0.9.0")));
    EXPECT(!fs::exists(layout.version("stray-dir")));
    EXPECT(!fs::exists(layout.version("zzz-backup")));
}

}  // namespace

int main() {
    return run("update_activate", [] {
        test_version_less_strict_weak_ordering();
        test_prune_mixed_rc_stable_and_stray();
    });
}
