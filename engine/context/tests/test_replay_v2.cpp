// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Deterministic CPU unit tests for replay_io, replay_variants, and tona-compact-replay (#74).
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "context/tools/compact_replay/replay_variants.h"

namespace {

using namespace tona::context;
using namespace tona::replay;

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr)

void test_replay_io_and_variants() {
    const auto tmp = std::filesystem::temp_directory_path() / "tona_replay_v2_test.json";
    std::vector<Message> msgs = {{"system", "System prompt.", "", {}}};
    msgs.push_back({"user", "Build ledgerd. Never edit vendor/.", "", {}});
    const std::string pad(600, 'a');
    for (int i = 0; i < 6; i++) {
        msgs.push_back({"user", "Step " + std::to_string(i), "", {}});
        msgs.push_back(
            {"assistant", "Calling read.", "", {{"c" + std::to_string(i), "Read", {{"file_path", "a.py"}}}}});
        msgs.push_back({"tool", "Result " + std::to_string(i) + " " + pad, "", {}, "c" + std::to_string(i)});
    }
    std::ofstream(tmp) << to_json(msgs).dump();
    const auto loaded = load_messages(tmp.string());
    std::filesystem::remove(tmp);
    CHECK(loaded.size() == msgs.size());
    CHECK(loaded[0].role == "system" && loaded[3].calls.size() == 1);

    const auto count = estimator(3.6);
    CHECK(count("") == 0 && count("abcd") >= 1);

    HarnessConfig cfg;
    cfg.n_ctx = 1000;
    cfg.overhead = 50;
    cfg.trigger = 0.5;
    cfg.keep_tail = 200;
    HarnessSim sim(cfg, count, nullptr);
    CHECK(sim.step(loaded));
    CHECK(!sim.last().msgs.empty() && sim.last().tokens > 0);

    const auto masked = mask_observations(loaded, 2, 400, count);
    CHECK(masked.size() == loaded.size());
    CHECK(masked[4].content == "[output omitted]");
    CHECK(masked.back().content != "[output omitted]");
}

}  // namespace

int main() {
    try {
        test_replay_io_and_variants();
        std::puts("test_replay_v2: all checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_replay_v2 exception: %s\n", e.what());
        return 1;
    }
}
