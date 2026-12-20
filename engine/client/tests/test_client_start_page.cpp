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

// The KV pool adds cold and parked conversations to the one Slots line and keeps its own row for memory only
void test_one_slot_figure() {
    nlohmann::json doc = nlohmann::json::parse(read_text(g_data + "/status-decode.json"));
    doc["kv_pool"] = {{"vram_kv_mb", 46.1}, {"gtt_kv_mb", 274.0}, {"headroom_mb", 2560.0}, {"slots_active", 2},
                      {"slots_cold", 3},    {"slots_parked", 1},  {"priority", "work"}};
    UiState s = test_state("status-decode.json", g_data);
    s.server = parse_status(doc, true, "");
    const std::string t = start_text(s);
    int slot_lines = 0;
    for (size_t at = t.find("active"); at != std::string::npos; at = t.find("active", at + 1)) slot_lines++;
    EXPECT(has(t, "/ 4 active · 3 cold · 1 parked"));
    EXPECT(!has(t, "2 active, 3 cold") && !has(t, "· 2 active"));
    EXPECT(has(t, "KV pool") && has(t, "46 MB VRAM · 274 MB RAM") && slot_lines == 1);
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

// A failed update check ends with a period and then says what to press; no address, no HTTP jargon
void test_update_failure_reads_as_a_sentence() {
    UiState s = test_state("status-idle.json", g_data);
    s.update.enabled = true, s.update.checks_on = true, s.update.failed = true;
    s.update.message = "No update information found.";
    EXPECT(has(start_text(s), "No update information found. u tries again."));
    s.update.message = "signature check failed: wrong key";  // an older message without a period
    EXPECT(has(start_text(s), "signature check failed: wrong key. u tries again."));
}

}  // namespace

int main(int argc, char** argv) {
    return run("client_start_page", [argc, argv] {
        g_data = argc > 1 ? argv[1] : ".";
        test_one_slot_figure();
        test_recent_without_an_agent();
        test_update_failure_reads_as_a_sentence();
    });
}
