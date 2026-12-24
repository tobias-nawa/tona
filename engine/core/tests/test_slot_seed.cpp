// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// core/experts/slot_seed.h: which experts start in the VRAM slots, from the user's profile or the index order.
#include <string>
#include <vector>

#include "core/experts/slot_seed.h"
#include "testing/test_support.h"

namespace {

using namespace tona::backend;

void test_slot_experts_and_runs() {
    const std::vector<int> hot_first = {6, 2, 3, 0, 1, 4, 5, 7};
    EXPECT(seeded_slot_experts(hot_first, 4) == (std::vector<int>{0, 2, 3, 6}));
    EXPECT(seeded_slot_experts({}, 3) == (std::vector<int>{0, 1, 2}));
    EXPECT(seeded_slot_experts(hot_first, 20).size() == 8);  // never more slots than experts
    std::vector<std::vector<int>> runs;
    for_each_expert_run({0, 2, 3, 4, 7}, [&](int slot, int expert, int n) { runs.push_back({slot, expert, n}); });
    EXPECT(runs == (std::vector<std::vector<int>>{{0, 0, 1}, {1, 2, 3}, {4, 7, 1}}));
}

void test_profile_hot_first() {
    tona::test::TempDir dir("slot-seed");
    const std::string path = (dir.path() / "profile.bin").string();
    const ExpertLayout layout = ExpertLayout::uniform(2, 4);
    // layer 0 picks expert 3 most, layer 1 expert 0 most
    EXPECT(write_expert_profile(path.c_str(), layout, {1, 2, 3, 9, 8, 1, 1, 1}));
    std::vector<std::string> log;
    const auto note = [&](const std::string& m) { log.push_back(m); };
    {
        tona::test::ScopedEnv e("TONA_EXPERT_PROFILE", path);
        const auto hot = profile_hot_first(layout, "", note);
        EXPECT(hot.size() == 2 && hot[0][0] == 3 && hot[1][0] == 0 && log.empty());
        // another layout: not this model's profile, the index order stays and one line says why
        EXPECT(profile_hot_first(ExpertLayout::uniform(3, 4), "", note).empty() && log.size() == 1);
    }
    {
        // the file of --profile wins over the environment
        tona::test::ScopedEnv e("TONA_EXPERT_PROFILE", "none");
        EXPECT(profile_hot_first(layout, path, note).size() == 2);
    }
    {
        tona::test::ScopedEnv e("TONA_EXPERT_PROFILE", "none");
        EXPECT(profile_hot_first(layout, "", note).empty());
    }
    {
        tona::test::ScopedEnv e("TONA_EXPERT_PROFILE", (dir.path() / "missing.bin").string());
        EXPECT(profile_hot_first(layout, "", note).empty());
    }
}

}  // namespace

int main() {
    test_slot_experts_and_runs();
    test_profile_hot_first();
    return tona::test::finish("slot_seed");
}
