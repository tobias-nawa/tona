// The wizard of `tona setup` operated by keys, end to end in the process: what a person sees after each key. One group
// per flow (model list, settings, confirm, cancel, the error pages, other machines). Usage: test_tui_flows
#include <future>
#include <string>

#include "tests/tui_driver.h"

using namespace tona::test;
using namespace tona::test::tui;

namespace {

constexpr const char* kToModels = "enter enter enter";  // Machine -> Tasks -> Languages -> Models

// The row with the cursor, of the model list
std::string cursor_row(Session& s) {
    const std::string t = s.screen();
    const size_t a = t.find("▌");
    return a == std::string::npos ? std::string() : t.substr(a, t.find('\n', a) - a);
}

void test_first_page_and_back() {
    Session s(amd_pc());
    SEE(s, "Your machine");
    SEE(s, "Support         supported");
    SEE(s, "Preflight");
    SEE(s, "✓");
    NOT_SEE(s, "Tier");
    SEE(s, "Graphics card   AMD gfx1200 · 16 GB");
    SEE(s, "1/6");
    s.keys("esc backspace");  // nothing is before the first page
    SEE(s, "1/6");
    s.keys("enter");
    SEE(s, "2/6");
    s.keys("esc");
    SEE(s, "1/6");
    s.keys("enter enter enter");
    SEE(s, "4/6");
    SEE(s, "Recommended for you");
}

void test_tasks_need_one() {
    Session s(amd_pc());
    s.keys("enter");
    SEE(s, "What do you want to do?");
    s.keys("space down space");  // both tasks off
    NOT_SEE(s, "[x]");
    s.keys("enter");
    SEE(s, "Choose at least one task.");
    s.keys("up space enter");  // coding on again: the language page follows
    SEE(s, "3/6");
}

void test_model_list_moves_and_toggles() {
    Session s(amd_pc());
    s.keys(kToModels);
    EXPECT(cursor_row(s).contains("Coder"));
    s.keys("down");
    EXPECT(cursor_row(s).contains("Bolt"));
    s.keys("down down down down");  // the list ends at the last row
    EXPECT(cursor_row(s).contains("Kolibri 1.1"));
    s.keys("k");
    EXPECT(cursor_row(s).contains("Ornith"));
    s.keys("j");
    EXPECT(cursor_row(s).contains("Kolibri 1.1"));
    s.keys("up up up up");  // and starts at the first
    EXPECT(cursor_row(s).contains("Coder"));
    SEE(s, "To download 84.6 GB");
    s.keys("down down space");  // Ornith on
    SEE(s, "[x] ◆ Ornith");
    SEE(s, "To download 106.3 GB");
    s.keys("space");
    SEE(s, "[ ] ◆ Ornith");
    SEE(s, "To download 84.6 GB");
}

void test_model_details_and_none_chosen() {
    Session s(amd_pc());
    s.keys(kToModels);
    s.keys("i");
    SEE(s, "Anchor: measured on RX 9060 XT 16 GB");
    s.keys("esc");
    SEE(s, "Recommended for you");
    NOT_SEE(s, "Anchor:");
    s.keys("space down space");  // Coder and Bolt off, the default of Ornith is off
    s.keys("enter");
    SEE(s, "Choose at least one model.");
    SEE(s, "4/6");
    s.keys("up space enter");
    SEE(s, "5/6");
}

void test_room_and_advanced() {
    Session s(amd_pc());
    s.keys(kToModels);
    s.keys("enter");
    SEE(s, "5/6");
    SEE(s, "What for");
    SEE(s, "Decode on this PC, estimated");
    s.keys("e");
    SEE(s, "Parallel agents");
    SEE(s, "(•) 2");
    s.keys("right");
    SEE(s, "(•) 3");
    EXPECT(s.wizard().settings().seqs == 3);
    s.keys("left left");
    SEE(s, "(•) 1");
    s.keys("esc");
    NOT_SEE(s, "Parallel agents");
    SEE(s, "Coder");
    s.keys("esc");
    SEE(s, "4/6");
}

void test_help_overlay() {
    Session s(amd_pc());
    s.keys("?");
    SEE(s, "Help");
    SEE(s, "back, leave a field");
    s.keys("enter");  // swallowed: help is not a page
    SEE(s, "Help");
    s.keys("esc");
    SEE(s, "Your machine");
    EXPECT(!s.wizard().done());
}

void test_confirm_runs_the_steps() {
    Session s(amd_pc());
    s.keys(kToModels);
    s.keys("enter enter");
    SEE(s, "Ready to set up");
    SEE(s, "Download and verify: Coder · 62.5 GB");
    s.keys("e");  // Advanced from the last page, back again
    SEE(s, "Parallel agents");
    s.keys("esc");
    SEE(s, "Ready to set up");
    s.keys("enter");
    s.wizard().wait_installed();
    SEE(s, "Tona is installed");
    SEE(s, "Last two things");
    EXPECT(!std::filesystem::exists(s.home() / ".zshrc"));  // nothing is written before Enter
    s.keys("enter");
    SEE(s, "What next");
#ifndef _WIN32
    EXPECT(std::filesystem::exists(s.home() / ".zshrc"));  // Windows edits the user PATH instead of a profile
#endif
    s.keys("enter");
    EXPECT(s.wizard().done());
}

void test_cancel() {
    {
        Session s(amd_pc());
        s.keys("q");
        EXPECT(s.wizard().done());
    }
    {
        Session s(amd_pc());
        s.keys(kToModels);
        s.keys("q");  // from any page
        EXPECT(s.wizard().done());
    }
    {  // while a step runs: q does not stop it, it says so; the run ends by itself
        Session s(amd_pc());
        std::promise<void> go;
        std::shared_future<void> gate = go.get_future().share();
        s.wizard().set_step_runner([gate](const in::Step&, const std::string&, const in::LineFn&) {
            gate.wait();
            return 0;
        });
        s.keys(kToModels);
        s.keys("enter enter enter");
        SEE(s, "Setting up Tona");
        s.keys("esc");  // back is refused while installing
        SEE(s, "Setting up Tona");
        s.keys("q");
        SEE(s, "Still running. Ctrl+C ends after the current step");
        EXPECT(!s.wizard().done());
        go.set_value();
        s.wizard().wait_installed();
        SEE(s, "Tona is installed");
    }
}

void test_failed_step_offers_resume() {
    Session s(amd_pc());
    s.wizard().set_step_runner([](const in::Step& st, const std::string&, const in::LineFn& l) {
        if (!st.title.starts_with("Fetch and verify")) return 0;
        l("Failed: connection reset by peer");
        return 1;
    });
    s.keys(kToModels);
    s.keys("enter enter enter");
    s.wizard().wait_installed();
    SEE(s, "Download failed");
    SEE(s, "connection reset by peer");
    SEE(s, "Resume");
    s.keys("down enter");  // Quit; the next run goes on
    EXPECT(s.wizard().done());
}

void test_no_gpu() {
    {
        Session s(nvidia_pc());
        SEE(s, "Tona has no backend for this graphics card yet.");
        SEE(s, "Support         not supported");
        SEE(s, "Preflight");
        SEE(s, "✗");
        SEE(s, "Quit, nothing is installed");
        SEE(s, "Continue anyway (unsupported hardware)");
        s.keys("b");
        SEE(s, "Report for developers");
        s.keys("enter");
        EXPECT(s.wizard().done());
    }
    {  // Non-blocking: user can continue past the unsupported hardware notice into setup
        Session s(nvidia_pc());
        SEE(s, "Continue anyway (unsupported hardware)");
        s.keys("down enter");
        EXPECT(!s.wizard().done());
        SEE(s, "What do you want to do?");
        SEE(s, "2/6");
        s.keys("esc");
        SEE(s, "Your machine");
        SEE(s, "Support         not supported");
    }
}

void test_not_enough_space() {
    in::Hardware h = amd_pc();
    h.disk_free = static_cast<int64_t>(70e9);  // Coder fits, Coder and Bolt do not
    Session s(h);
    s.keys(kToModels);
    s.keys("enter");
    SEE(s, "Not enough space:");
    SEE(s, "Nothing is downloaded before it fits.");
    s.keys("esc");  // back to the list
    SEE(s, "Recommended for you");
    s.keys("down space enter");  // Bolt off: fits
    SEE(s, "5/6");
}

// A Windows program plans the release install, which puts no step for `tona` on the command line (the command is
// current\bin\tona.exe, found through the user PATH); the simulated Windows machine on another platform plans the
// checkout steps, which link `tona` into ~/.local/bin.
#ifdef _WIN32
constexpr bool kWindowsHasCommandStep = false;
#else
constexpr bool kWindowsHasCommandStep = true;
#endif

void test_windows_machine() {
    Session s(amd_pc("windows"));
    SEE(s, "Your machine");
    s.keys(kToModels);
    SEE(s, "62.5 GB");
    NOT_SEE(s, "GiB");
    s.keys("enter enter");
    SEE(s, "Ready to set up");
    SEE(s, "Download    84.6 GB");
    if (kWindowsHasCommandStep)
        SEE(s, "Command tona in");
    else
        NOT_SEE(s, "Command tona in");
    NOT_SEE(s, "systemd");
    NOT_SEE(s, "GiB");
    s.keys("enter");
    s.wizard().wait_installed();
    SEE(s, "Tona is installed");
}

void test_mac_machine() {
    Session s(mac_pc());
    SEE(s, "Support         experimental");
    SEE(s, "Preflight");
    SEE(s, "Mac, 64 GB");
    s.keys(kToModels);
    SEE(s, "Ornith");
    SEE(s, "Bolt");
    s.keys("enter");
    SEE(s, "Decode on this Mac");
    NOT_SEE(s, "this PC");
}

void test_too_small_terminal_is_not_a_page() {
    // the wizard needs 80 x 24; a pty test covers the real size, here the size is the fallback of the environment
    Session s(amd_pc());
    EXPECT(s.screen().contains("Set up Tona"));
}

}  // namespace

int main() {
    return run("tui_flows", [] {
        test_first_page_and_back();
        test_tasks_need_one();
        test_model_list_moves_and_toggles();
        test_model_details_and_none_chosen();
        test_room_and_advanced();
        test_help_overlay();
        test_confirm_runs_the_steps();
        test_cancel();
        test_failed_step_offers_resume();
        test_no_gpu();
        test_not_enough_space();
        test_windows_machine();
        test_mac_machine();
        test_too_small_terminal_is_not_a_page();
        return 0;
    });
}
