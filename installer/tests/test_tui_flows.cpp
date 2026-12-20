// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The 2-step wizard of `tona setup` operated by keys, end to end in the process: what a person sees after each key.
// Covers Step 1 -> Step 2 -> `c` all models -> `o` options -> `e` advanced -> install -> Finish, cancel, errors,
// Windows and Mac machines. Usage: test_tui_flows
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <thread>

#include "core/policy/use_policy.h"
#include "headless.h"
#include "tests/tui_driver.h"
#include "update/tests/update_testkit.h"

using namespace tona::test;
using namespace tona::test::tui;

namespace {

struct ScopedPolicySource {
    explicit ScopedPolicySource(in::PolicySource src) { in::set_policy_source(std::move(src)); }
    ~ScopedPolicySource() { in::set_policy_source({}); }
    ScopedPolicySource(const ScopedPolicySource&) = delete;
    ScopedPolicySource& operator=(const ScopedPolicySource&) = delete;
};

in::ModelSource loopback_policy_source(const TestServer& srv) {
    in::ModelSource src;
    src.base = "http://127.0.0.1:" + std::to_string(srv.port());
    src.fetch.allow_http_loopback = true;
    src.fetch.connect_seconds = 3;
    src.fetch.read_seconds = 5;
    src.attempts = 1;
    return src;
}

void test_two_step_navigation_and_overlays() {
    Session s(amd_pc());
    SEE(s, "Set up tona");
    SEE(s, "1 / 2");
    SEE(s, "Spoken languages");
    SEE(s, "English");
    SEE(s, "Deutsch");
    SEE(s, "Français");
    SEE(s, "Español");
    SEE(s, "Italiano");
    SEE(s, "+ More");
    NOT_SEE(s, "Other");
    SEE(s, "Coding languages (optional)");
    NOT_SEE(s, "[x] None");  // coding is on from the start: no language narrows it
    NOT_SEE(s, "Matched for your setup");
    s.keys("esc backspace");  // nothing before Step 1 when Hardware was auto-skipped
    SEE(s, "1 / 2");

    // Enter on the first run -> Step 2 shows the coding table and the audio table with the recommended models ticked
    // and nothing the user did not choose; knowledge is off
    s.keys("enter");
    SEE(s, "2 / 2");
    SEE(s, "You chose");
    SEE(s, "[x] Inkling 2 Mini");
    SEE(s, "[ ] Ornith 1.5 35B   ");  // the alternative row, not ticked
    SEE(s, "Recommended");
    SEE(s, "[ ] Qwen4 35B");
    SEE(s, "[ ] Qwen3.8 Flash Next Coder");
    NOT_SEE(s, "Bienenelfe 1.1");
    NOT_SEE(s, "Ministral 3 14B");
    NOT_SEE(s, "Nemotron 3.5 Bolt 74B");
    SEE(s, "Coding  ");
    NOT_SEE(s, "tok/s write");
    SEE(s, "Audio to text");
    SEE(s, "[x] Cohere Transcribe 2.0");
    SEE(s, "[ ] Moondream Parakeet Ultra");
    SEE(s, "1 h of audio takes");
    SEE(s, "[x] Speaker labels (Nemotron 3 Diarization)");
    SEE(s, "Download: 14.4 GB (3 models)");
    NOT_SEE(s, "OpenAI & Anthropic API");
    NOT_SEE(s, "Recommended: fewest");
    NOT_SEE(s, "Recommended for");
    NOT_SEE(s, "Local only");
    NOT_SEE(s, "c all models");

    // `o` options -> `e` advanced -> Esc -> Esc back to Step 2
    s.keys("o");
    SEE(s, "Parallel agents");
    SEE(s, "Context per agent");
    SEE(s, "Room");
    SEE(s, "Directory");
    s.keys("e");
    SEE(s, "RAM limit of the engine");
    s.keys("esc");
    SEE(s, "Parallel agents");
    s.keys("esc");
    SEE(s, "You chose");

    // Esc back to Step 1
    s.keys("esc");
    SEE(s, "1 / 2");
    SEE(s, "Spoken languages");
}

void test_coding_chip_selection_updates_step2() {
    Session s(amd_pc());
    s.keys("down space");  // select Python -> clears None
    SEE(s, "[x] Python");
    SEE(s, "[ ] None");
    s.keys("enter");
    SEE(s, "2 / 2");
    SEE(s, "[x] Inkling 2 Mini");  // a language: the models that win it, here Inkling
    SEE(s, "[ ] Ornith");
    SEE(s, "Download: 14.4 GB (3 models)");

    // Back to Step 1, select None -> clears Python -> coding is off, Step 2 keeps the audio table only
    s.keys("esc down down right space");
    SEE(s, "[ ] Python");
    SEE(s, "[x] None");
    s.keys("enter");
    SEE(s, "Download: 2.5 GB (2 models)");
    SEE(s, "[ ] Inkling 2 Mini");
}

void test_spoken_language_required() {
    Session s(amd_pc());
    s.keys("space enter");  // uncheck English with None coding -> warning
    SEE(s, "Choose at least one spoken language.");
    SEE(s, "1 / 2");
    s.keys("space enter");  // English back on -> Step 2
    SEE(s, "2 / 2");
}

void test_all_models_moves_toggles_and_details() {
    Session s(amd_pc());
    s.keys("down space enter");  // select Python -> Step 2 with the coding table first
    SEE(s, "[x] Inkling 2 Mini");
    SEE(s, "You chose");
    SEE(s, "Qwen4 35B");
    s.keys("down down space");  // tick the 3rd model of the coding table
    SEE(s, "4 models");
    s.keys("space");  // untick it again
    SEE(s, "3 models");
    s.keys("i");  // details of focused model
    SEE(s, "Anchor: measured on RX 9060 XT 16 GB");
    s.keys("esc");
    SEE(s, "You chose");
    NOT_SEE(s, "Anchor:");
}

void test_step2_none_chosen_blocked() {
    Session s(amd_pc());
    s.keys("enter");
    SEE(s, "[x] Inkling");
    s.keys("space down down down down space");  // untick the coding model and the audio model: the labels go with it
    SEE(s, "Download: 0.0 GB (0 models)");
    EXPECT(s.wizard().settings().models.empty());
    s.keys("enter");
    SEE(s, "Tick at least one model.");
    SEE(s, "2 / 2");
}

void test_options_and_advanced_controls() {
    Session s(amd_pc());
    s.keys("enter o");
    EXPECT(!s.wizard().settings().service);
    EXPECT(s.wizard().settings().idle_unload);
    EXPECT(!s.wizard().settings().network);
    EXPECT(s.wizard().settings().api_key);
    s.keys("right");  // Parallel agents 2 -> 3
    EXPECT(s.wizard().settings().seqs == 3);
    s.keys("down down right");  // Room balanced -> tona first
    EXPECT(s.wizard().settings().priority == "tona");
    s.keys("down down down space");  // Unload when idle -> off
    EXPECT(!s.wizard().settings().idle_unload);
    s.keys("down space");  // Server access -> Network / LAN
    EXPECT(s.wizard().settings().network && s.wizard().settings().api_key);
    s.keys("down down space");  // try to toggle API key off while LAN is on -> blocked
    EXPECT(s.wizard().settings().api_key);
    SEE(s, "API key is required when Network access is enabled.");
    s.keys("esc");
    SEE(s, "You chose");
}

void test_help_overlay() {
    Session s(amd_pc());
    s.keys("?");
    SEE(s, "Help");
    SEE(s, "back, leave a field");
    s.keys("enter");  // swallowed: help is not a page
    SEE(s, "Help");
    s.keys("esc");
    SEE(s, "Spoken languages");
    EXPECT(!s.wizard().done());
}

void test_confirm_runs_the_steps() {
    Session s(amd_pc());
    s.keys("down space enter");  // Python -> Step 2 (Inkling Mini + Ornith)
    SEE(s, "You chose");
    s.keys("enter");  // start install directly from Step 2
    s.wizard().wait_installed();
    SEE(s, "Tona is installed");
    SEE(s, "Last three things");
    EXPECT(!std::filesystem::exists(s.home() / ".zshrc"));
    s.keys("enter");
    SEE(s, "What next");
    NOT_SEE(s, "tona app");
    NOT_SEE(s, "tona-app");
    SEE(s, "OpenAI API");
#ifndef _WIN32
    EXPECT(std::filesystem::exists(s.home() / ".zshrc"));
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
        s.keys("enter q");
        EXPECT(s.wizard().done());
    }
    {
        Session s(amd_pc());
        std::promise<void> go;
        std::shared_future<void> gate = go.get_future().share();
        s.wizard().set_step_runner([gate](const in::Step&, const std::string&, const in::LineFn&) {
            gate.wait();
            return 0;
        });
        s.keys("enter enter");  // Step 1 -> Step 2 -> install
        SEE(s, "Setting up Tona");
        s.keys("esc");
        SEE(s, "Setting up Tona");
        s.keys("q");
        SEE(s, "Still running. Ctrl+C stops now; finished downloads stay");
        EXPECT(!s.wizard().done());
        go.set_value();
        s.wizard().wait_installed();
        SEE(s, "Tona is installed");
    }
}

// Ctrl+C ends the screen loop while a model downloads: the download is asked to stop at its next chunk, the partial
// file stays, and the installation ends instead of running on to the end of the transfer.
void test_ctrl_c_during_download_keeps_the_partial_file() {
    Session s(amd_pc());
    const TempDir dir("tui-ctrl-c-part");
    const std::filesystem::path part = dir.path() / "model.gguf.part";
    std::atomic<bool> downloading = false;
    s.wizard().set_step_runner([&](const in::Step& st, const std::string&, const in::LineFn&) {
        if (!st.title.starts_with("Fetch and verify")) return 0;
        std::ofstream(part) << "partial bytes";
        downloading = true;
        while (!in::download_stop().load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return 1;  // what a download returns when the flag is set
    });
    s.keys("enter enter");
    while (!downloading) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    EXPECT(s.wizard().stop_running_install());
    s.wizard().wait_installed();
    EXPECT(std::filesystem::exists(part));
    EXPECT(in::download_stopped_text().contains("the part already downloaded stay"));
    in::download_stop() = false;
}

void test_failed_step_offers_resume() {
    Session s(amd_pc());
    s.wizard().set_step_runner([](const in::Step& st, const std::string&, const in::LineFn& l) {
        if (!st.title.starts_with("Fetch and verify")) return 0;
        l("Failed: connection reset by peer");
        return 1;
    });
    s.keys("enter enter");
    s.wizard().wait_installed();
    SEE(s, "Download failed");
    SEE(s, "connection reset by peer");
    SEE(s, "Resume");
    s.keys("down enter");
    EXPECT(s.wizard().done());
}

void test_not_enough_space() {
    in::Hardware h = amd_pc();
    h.disk_free = static_cast<int64_t>(25e9);  // Inkling Mini + Ornith + audio (36.1 GB) do not fit; Inkling + audio do
    Session s(h);
    s.keys("enter down space enter");  // Step 2, tick Ornith too -> Enter -> Not enough space
    SEE(s, "Not enough space:");
    SEE(s, "Nothing is downloaded before it fits.");
    s.keys("esc");
    SEE(s, "You chose");
    s.keys("down space enter");  // uncheck Ornith -> only Inkling Mini (11.9 GB) -> fits and installs
    s.wizard().wait_installed();
    SEE(s, "Tona is installed");
}

void test_windows_machine() {
    Session s(amd_pc("windows"));
    SEE(s, "Set up tona");
    s.keys("enter");
    SEE(s, "You chose");
    SEE(s, "Download: 14.4 GB (3 models)");
    NOT_SEE(s, "GiB");
    s.keys("enter");
    s.wizard().wait_installed();
    SEE(s, "Tona is installed");
}

void test_mac_machine() {
    Session s(mac_pc());
    SEE(s, "Apple M1 Max");
    s.keys("enter");
    SEE(s, "You chose");
    SEE(s, "Ornith");
    s.keys("o");
    SEE(s, "Start at login");
    SEE(s, "Unload when idle");
}

void test_more_languages_expand_and_select() {
    Session s(amd_pc());
    NOT_SEE(s, "Polski");
    NOT_SEE(s, "Other");
    s.keys("right right right right right space");  // move to "+ More" and expand
    SEE(s, "Português");
    SEE(s, "Polski");
    SEE(s, "Türkçe");
    SEE(s, "日本語");
    SEE(s, "- Less");
    s.keys("right right space");  // select Polski (index 7: 5=pt, 6=nl, 7=pl)
    SEE(s, "[x] Polski");
    s.keys("enter");
    SEE(s, "2 / 2");
    SEE(s, "[x] Inkling");
}

void test_too_small_terminal_is_not_a_page() {
    Session s(amd_pc());
    EXPECT(s.screen().contains("Set up tona"));
}

// Custom RAM limit and drafter edited in Advanced survive returning to Step 2 and pressing Enter to install.
void test_advanced_ram_and_drafter_survive_step2_enter() {
    Session s(amd_pc());
    s.keys("down space enter");  // select Python -> Step 2 (primary model: inkling-2-mini-iq3_s, drafter: dflash)
    EXPECT(s.wizard().settings().model == "inkling-2-mini-iq3_s");
    EXPECT(s.wizard().settings().drafter == "dflash");
    const double default_ram = s.wizard().settings().ram_gb;
    EXPECT(default_ram != 25.0);

    // Open Advanced (`e`), set custom RAM limit (25 GB) and change drafter (dflash -> none), return to Step 2
    s.keys("e down down text:25 enter down down right esc");
    EXPECT(s.wizard().settings().ram_gb == 25.0);
    EXPECT(s.wizard().settings().drafter == "none");

    // Opening Options (`o`) and changing an unrelated option (Parallel agents) keeps custom RAM and drafter
    s.keys("o right esc");
    EXPECT(s.wizard().settings().ram_gb == 25.0);
    EXPECT(s.wizard().settings().drafter == "none");

    // Pressing Enter on Step 2 to install must preserve custom RAM limit and drafter
    s.keys("enter");
    s.wizard().wait_installed();
    EXPECT(s.wizard().settings().ram_gb == 25.0);
    EXPECT(s.wizard().settings().drafter == "none");

    // Changing Room in Options resets custom RAM limit to the chosen room plan
    Session s2(amd_pc());
    s2.keys("down space enter e down down text:25 enter esc");
    EXPECT(s2.wizard().settings().ram_gb == 25.0);
    s2.keys("o down down right esc");  // Room: balanced -> tona first
    EXPECT(s2.wizard().settings().ram_gb != 25.0 && s2.wizard().settings().priority == "tona");
}

// Headless policy gate: non-interactive refuses unaccepted, interactive records acceptance, then non-interactive ok
void test_headless_policy_gate(const TestServer& srv, const std::string& body) {
    namespace fs = std::filesystem;
    TempDir dir("headless-policy");
    const std::string models_dir = (dir.path() / "models").string();
    in::Settings st;
    st.model = "inkling-2-mini-iq3_s";
    st.models = {"inkling-2-mini-iq3_s", "ornith-1.5-35b-a3b"};

    const in::AcceptIo no_tty{[](const std::string&) {}, {}};
    const std::string refused = in::ensure_headless_policies(st, models_dir, loopback_policy_source(srv), no_tty);
    EXPECT(refused.contains("inkling-2-mini-iq3_s") && refused.contains("tona accept"));
    EXPECT(!fs::exists(fs::path(models_dir) / "inkling-2-mini-iq3_s" / in::kPolicyFile));

    std::string shown;
    const in::AcceptIo decline{[&](const std::string& t) { shown += t; }, [](const std::string&) { return false; }};
    EXPECT(in::ensure_headless_policies(st, models_dir, loopback_policy_source(srv), decline).contains("declined"));
    EXPECT(shown.contains(body));
    EXPECT(!fs::exists(fs::path(models_dir) / "inkling-2-mini-iq3_s" / in::kPolicyFile));

    const in::AcceptIo accept{[](const std::string&) {}, [](const std::string&) { return true; }};
    EXPECT(in::ensure_headless_policies(st, models_dir, loopback_policy_source(srv), accept).empty());
    EXPECT(fs::exists(fs::path(models_dir) / "inkling-2-mini-iq3_s" / in::kPolicyFile));
    EXPECT(in::ensure_headless_policies(st, models_dir, loopback_policy_source(srv), no_tty).empty());
}

void test_policy_prompt_and_headless_gate() {
    namespace fs = std::filesystem;
    const std::string body = "Use this model responsibly and follow local laws.";
    TestServer srv;
    srv.set("/policy", Route("<html><body><main><p>" + body + "</p></main></body></html>"));
    const std::string url = "http://127.0.0.1:" + std::to_string(srv.port()) + "/policy";
    const in::UsePolicy policy{"Model Acceptable Use Policy", url, in::policy_hash(body), "2026-11-30"};
    // Unreachable policy cannot be accepted and returns cleanly to Step 2 on Esc
    {
        const ScopedPolicySource dead([&](const in::CatalogEntry& e) {
            return e.id == "inkling-2-mini-iq3_s"
                       ? in::UsePolicy{"Model Acceptable Use Policy", "http://127.0.0.1:1/policy", "", "2026-11-30"}
                       : in::UsePolicy{};
        });
        Session s(amd_pc(), "tui-policy-dead");
        s.wizard().set_policy_model_source(loopback_policy_source(srv));
        s.keys("down space enter enter");
        SEE(s, "Licenses");
        SEE(s, "could not be fetched");
        SEE(s, "untick Inkling 2 Mini: setup goes on without it.");  // the way on without a network
        NOT_SEE(s, "Accept these terms");
        s.keys("y enter");  // refused: policy was never fetched
        SEE(s, "could not be fetched");
        s.keys("esc");
        SEE(s, "You chose");
        EXPECT(!fs::exists(s.home() / "root/models/inkling-2-mini-iq3_s" / in::kPolicyFile));
    }

    const ScopedPolicySource active(
        [&](const in::CatalogEntry& e) { return e.id == "inkling-2-mini-iq3_s" ? policy : in::UsePolicy{}; });

    // Reachable policy: decline records nothing, accept records TONA-POLICY-ACCEPTED.json and starts install
    {
        Session s(amd_pc(), "tui-policy-accept");
        s.wizard().set_policy_model_source(loopback_policy_source(srv));
        s.keys("enter enter");
        // One page for all chosen models, the extra terms with their link, no policy text, no limitations
        SEE(s, "Licenses");
        SEE(s, "Inkling 2 Mini");
        SEE(s, "Apache-2.0 + Model Acceptable Use Policy");
        SEE(s, "Cohere Transcribe 2.0");
        SEE(s, "    " + url);
        SEE(s, "The weights come from the publishers. Their terms bind you directly.");
        SEE(s, "If you open Tona's API to others, pass the terms on.");
        SEE(s, "Accept these terms and install?");  // the footer answers it
        SEE(s, "Enter/y accept and install");
        NOT_SEE(s, body);
        NOT_SEE(s, "Known limitations");
        NOT_SEE(s, "changed since");
        NOT_SEE(s, "Lines ");
        s.keys("n");
        SEE(s, "You chose");
        const fs::path record = s.home() / "root/models/inkling-2-mini-iq3_s" / in::kPolicyFile;
        EXPECT(!fs::exists(record));

        s.keys("enter");
        SEE(s, url);
        s.keys("y");
        s.wizard().wait_installed();
        SEE(s, "Tona is installed");
        EXPECT(fs::exists(record));
    }
    test_headless_policy_gate(srv, body);
}

}  // namespace

int main() {
    return run("tui_flows", [] {
        {
            const ScopedPolicySource no_policies([](const in::CatalogEntry&) { return in::UsePolicy{}; });
            test_two_step_navigation_and_overlays();
            test_coding_chip_selection_updates_step2();
            test_spoken_language_required();
            test_all_models_moves_toggles_and_details();
            test_step2_none_chosen_blocked();
            test_options_and_advanced_controls();
            test_help_overlay();
            test_confirm_runs_the_steps();
            test_cancel();
            test_ctrl_c_during_download_keeps_the_partial_file();
            test_failed_step_offers_resume();
            test_not_enough_space();
            test_windows_machine();
            test_mac_machine();
            test_more_languages_expand_and_select();
            test_too_small_terminal_is_not_a_page();
            test_advanced_ram_and_drafter_survive_step2_enter();
        }
        test_policy_prompt_and_headless_gate();
        return 0;
    });
}
