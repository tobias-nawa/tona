// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Machine page and the page for a machine without a supported card in the wizard of `tona setup`: rows that agree
// with the preflight, the stop for an unreachable GPU, the step counter and the report. Usage: test_tui_machine
#include <string>

#include "core/flow.h"
#include "tests/tui/tui_driver.h"

using namespace tona::test;
using namespace tona::test::tui;

namespace {

void test_hardware_warning_shows_machine_page() {
    in::Hardware h = amd_pc();
    h.ram_total = static_cast<int64_t>(8e9);  // below the 16 GB the setup asks for: a warning, not a stop
    Session s(h);
    SEE(s, "Your machine");
    SEE(s, "Preflight");
    SEE(s, "1 / 3");
    SEE(s, "Memory          8 GB");
    SEE(s, " low");  // the row agrees with the preflight line under it
    SEE(s, "8 GB RAM (16 GB+ needed)");
    NOT_SEE(s, "Models  ");  // no model list before a choice
    s.keys("enter");
    SEE(s, "2 / 3");
    SEE(s, "Spoken languages");
    SEE(s, "Esc: what to check");  // the "!" of the strip says where to look
}

// No access to /dev/kfd: the page names the command, and Enter does not go on as if all were well
void test_no_gpu_access_stops_enter() {
    in::Hardware h = amd_pc();
    h.kfd_access = false;
    Session s(h);
    SEE(s, "✗ GPU access");
    SEE(s, "/dev/kfd not readable");
    NOT_SEE(s, "join render group");
    SEE(s, "sudo usermod -aG render $USER");
    SEE(s, "log out and");
    s.keys("enter");
    SEE(s, "1 / 3");
    SEE(s, "setup again");
    NOT_SEE(s, "Spoken languages");
    s.keys("enter enter");
    SEE(s, "1 / 3");
    s.keys("q");
    EXPECT(s.wizard().done());
}

void test_no_gpu() {
    Session s(nvidia_pc());
    SEE(s, "Support         not supported");
    SEE(s, "Tona does not support this graphics card yet.");
    NOT_SEE(s, "1 / 2");    // nothing follows this page: no step counter
    NOT_SEE(s, "Runtime");  // no row says "ready" for a check nobody makes
    NOT_SEE(s, "WSL");
    SEE(s, "docs/install.md#use-tona");
    SEE(s, "Key b shows a report to send with a new issue");
    SEE(s, "Preflight");
    SEE(s, "✗");
    SEE(s, "Quit, nothing is installed");
    NOT_SEE(s, "Continue anyway");
    s.keys("b");
    SEE(s, "Report for developers");
    SEE(s, "Send this report with a new issue");
    SEE(s, "RAM:     64 GB");  // the size the pages show, not "64.0 GB" or "68.7 GB"
    SEE(s, "VRAM 12 GB");
    s.keys("enter");
    EXPECT(s.wizard().done());
}

// Other programs hold the card's memory: the page says so and names the numbers, not only a VRAM limit
void test_busy_card_is_named() {
    in::Hardware h = amd_pc();
    h.gpus[0].vram_used = static_cast<int64_t>(14e9);
    Session s(h);
    SEE(s, "The graphics card is in use by another program (14.0 GB of ");
    SEE(s, "GB used)");
    SEE(s, "close that program");
    NOT_SEE(s, "VRAM limit");
    SEE(s, " low");  // the "In use" row agrees
}

// The header never says "3 / 2" or "1 / 1"
void test_page_counter() {
    const in::Selection sel = in::default_selection("pc-16gb-vram-64gb-ram");
    EXPECT(in::page_counter(in::Page::Tasks, in::page_order(sel)) == "1 / 2");
    EXPECT(in::page_counter(in::Page::Review, in::page_order(sel, true)) == "3 / 3");
    EXPECT(in::page_counter(in::Page::Machine, in::page_order(sel)).empty());  // not in the order
    EXPECT(in::page_counter(in::Page::Tasks, {in::Page::Tasks}).empty());      // one page
}

}  // namespace

int main() {
    return run("tui_machine", [] {
        test_hardware_warning_shows_machine_page();
        test_no_gpu_access_stops_enter();
        test_no_gpu();
        test_busy_card_is_named();
        test_page_counter();
        return 0;
    });
}
