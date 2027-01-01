// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Start page details (#1498): one slot figure, a recent list that leaves an unknown agent empty, and an update failure
// that reads as a sentence.
#include "client/tests/client_testkit.h"
#include "client/tests/client_viewkit.h"
#include "client/views/screen.h"

using namespace tona::client;
using namespace tona::test;

namespace {

std::string g_data;

std::string start_text(const UiState& s) { return plain(render(s)); }

// Start page shows plain Chats count (no cold/parked/KV pool jargon), no priority label, and consistent GiB VRAM
void test_chats_and_vram_units() {
    nlohmann::json doc = nlohmann::json::parse(read_text(g_data + "/status-decode.json"));
    doc["kv_pool"] = {{"vram_kv_mb", 46.1}, {"gtt_kv_mb", 274.0}, {"headroom_mb", 2560.0}, {"slots_active", 2},
                      {"slots_cold", 3},    {"slots_parked", 1},  {"priority", "work"}};
    // 16.1 decimal GB on a 16 GiB card (17.16e9 bytes): must render in consistent GiB and never exceed 16 GB
    doc["system"]["gpu"]["vram_used"] = 16'100'000'000.0;
    doc["system"]["gpu"]["vram_total"] = 17'179'869'184.0;
    UiState s = test_state("status-decode.json", g_data);
    s.server = parse_status(doc, true, "");
    const std::string t = start_text(s);
    EXPECT(has(t, "Chats") && has(t, "2 / 4 active"));
    EXPECT(!has(t, "Slots") && !has(t, "cold") && !has(t, "parked") && !has(t, "KV pool"));
    EXPECT(!has(t, "priority work") && !has(t, "priority balanced"));
    EXPECT(has(t, "15.0 / 16 GB") && !has(t, "16.1 / 16 GB"));

    // Even if driver reports vram_used > vram_total, displayed value is clamped to total
    doc["system"]["gpu"]["vram_used"] = 18'000'000'000.0;
    s.server = parse_status(doc, true, "");
    EXPECT(has(start_text(s), "16.0 / 16 GB"));

    // Idle vs stopped copy avoids contradicting the running badge
    UiState idle = test_state("status-idle.json", g_data);
    EXPECT(has(start_text(idle), "Ready - no active requests") && !has(start_text(idle), "Nothing is running."));
    idle.server.up = false;
    EXPECT(has(plain(view_start(idle, 20)), "Server is stopped."));
}

// A request without a known agent: the agent column holds a dash, the project stays in the project column
void test_recent_without_an_agent() {
    UiState s = test_state("status-idle.json", g_data);
    s.server.recent.clear();
    s.server.recent.push_back({1700000000, "", "shop", 612, 121});
    s.server.recent.push_back({1700000100, "pi", "api-core", 1840, 114});
    std::string unknown_row, known_row;
    for (const std::string& l : render(s)) {
        const std::string p = plain({l});
        if (has(p, "612 tokens")) unknown_row = p;
        if (has(p, "1,840 tokens")) known_row = p;
    }
    EXPECT(!unknown_row.empty() && !known_row.empty());
    EXPECT(unknown_row.contains("shop") && unknown_row.find("–") < unknown_row.find("shop"));
    EXPECT(known_row.find("pi") < known_row.find("api-core"));
}

// Background update chatter ("No stable release yet") stays hidden; user-triggered checks and real updates show
void test_update_hints_and_suppression() {
    UiState s = test_state("status-idle.json", g_data);
    s.update.enabled = true, s.update.checks_on = true;
    s.update.message = "No stable release yet";
    EXPECT(!has(start_text(s), "No stable release yet"));  // background check: suppressed

    s.update.user_requested = true;
    EXPECT(has(start_text(s), "No stable release yet"));  // explicit u check: shown

    s.update.failed = true;
    s.update.message = "No update information found.";
    EXPECT(has(start_text(s), "No update information found. u tries again."));
    s.update.message = "signature check failed: wrong key";  // an older message without a period
    EXPECT(has(start_text(s), "signature check failed: wrong key. u tries again."));

    // Actual available update shows even from a background check
    s.update = {};
    s.update.enabled = true, s.update.available = true, s.update.version = "1.1.0";
    EXPECT(has(start_text(s), "Update 1.1.0 ready"));
}

}  // namespace

int main(int argc, char** argv) {
    return run("client_start_page", [argc, argv] {
        g_data = argc > 1 ? argv[1] : ".";
        test_chats_and_vram_units();
        test_recent_without_an_agent();
        test_update_hints_and_suppression();
    });
}
