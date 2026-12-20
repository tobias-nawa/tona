// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The free space in the wizard of `tona setup`: read again while a page says there is too little of it, and not read at
// all while there is enough. Usage: test_tui_disk
#include <chrono>
#include <cstdint>
#include <string>

#include "tests/tui_driver.h"

using namespace tona::test;
using namespace tona::test::tui;

namespace {

// What the file system would answer, and how often the wizard asked
struct Disk {
    int64_t free = 0;
    int asked = 0;
};

void watch(Session& s, Disk& d, std::chrono::milliseconds every = std::chrono::milliseconds(0)) {
    s.wizard().set_free_disk_probe([&d] { return d.asked++, d.free; }, every);
}

in::Hardware pc_with(double free_bytes) {
    in::Hardware h = amd_pc();
    h.disk_free = static_cast<int64_t>(free_bytes);
    return h;
}

void test_machine_page_follows_freed_space() {
    Session s(pc_with(20e9), "tui-disk");  // below what the checklist asks for: the machine page shows
    Disk d{static_cast<int64_t>(20e9)};
    watch(s, d);
    SEE(s, "free 20.0 GB");
    SEE(s, " low\n");  // the mark of the row "Free disk"
    d.free = static_cast<int64_t>(80e9);
    SEE(s, "80.0 GB free");
    NOT_SEE(s, "need ");
    NOT_SEE(s, " low\n");
    // enough now: the screen is drawn again and nobody asks the file system
    const int asked = d.asked;
    s.screen(), s.screen();
    EXPECT(d.asked == asked);
}

void test_enough_space_is_never_read_again() {
    Session s(pc_with(500e9));
    Disk d{static_cast<int64_t>(1e9)};
    watch(s, d);
    s.keys("down space enter");
    SEE(s, "You chose");
    s.keys("o"), s.screen();
    s.keys("esc"), s.screen();
    EXPECT(d.asked == 0);
    SEE(s, "500.0 GB free");
}

void test_model_page_follows_freed_space() {
    Session s(pc_with(26e9));  // Inkling Mini and Ornith (33.6 GB) do not fit
    Disk d{static_cast<int64_t>(26e9)};
    watch(s, d);
    s.keys("enter down space enter");  // the machine page warns first and lets Enter go on
    SEE(s, "Not enough disk: need ");
    d.free = static_cast<int64_t>(90e9);
    SEE(s, "90.0 GB free");
    NOT_SEE(s, "Not enough disk");
}

void test_no_space_page_follows_the_disk() {
    Session s(pc_with(26e9));
    Disk d{static_cast<int64_t>(26e9)};
    watch(s, d);
    s.keys("enter down space enter enter");
    SEE(s, "Not enough space:");
    // still too little: the page stays and names the new number
    d.free = static_cast<int64_t>(27e9);
    SEE(s, "free 27.0 GB");
    SEE(s, "Not enough space:");
    // enough: back on the model page, where Enter installs
    d.free = static_cast<int64_t>(90e9);
    SEE(s, "You chose");
    NOT_SEE(s, "Not enough space:");
}

void test_waits_between_two_readings() {
    Session s(pc_with(20e9));
    Disk d{static_cast<int64_t>(80e9)};
    watch(s, d, std::chrono::hours(1));
    s.screen(), s.screen();
    EXPECT(d.asked == 0);
    SEE(s, "free 20.0 GB");
}

// A file system that does not answer keeps the number of the start
void test_failed_reading_keeps_the_number() {
    Session s(pc_with(20e9));
    Disk d{-1};
    watch(s, d);
    SEE(s, "free 20.0 GB");
    EXPECT(d.asked > 0);
}

// The wizard asks the probe of the tests (every port free), never the machine: with a Tona server on 8662 the first
// page would be the Machine page. The counter shows that the question went through the override.
void test_wizard_asks_the_test_probe_not_the_machine() {
    const int before = tona::test::port_probe_calls();
    Session s(pc_with(500e9));
    EXPECT(!s.screen().empty());
    EXPECT(tona::test::port_probe_calls() > before);
    NOT_SEE(s, "in use");
}

}  // namespace

int main() {
    return run("tui_disk", [] {
        test_machine_page_follows_freed_space();
        test_enough_space_is_never_read_again();
        test_model_page_follows_freed_space();
        test_no_space_page_follows_the_disk();
        test_waits_between_two_readings();
        test_failed_reading_keeps_the_number();
        test_wizard_asks_the_test_probe_not_the_machine();
        return 0;
    });
}
